// tiny-eco in Node: open a model folder, read a recording, or write live captions.
//
//   import * as ort from "onnxruntime-web";
//   import { open } from "./js/tiny-eco.mjs";
//   const eco = await open("tiny-eco", ort);            // the folder with model.json
//   console.log(await eco.transcribe(wave));             // wave: Float32Array, 16 kHz mono
//   const live = eco.captions();                         // live captions: feed audio as it arrives
//   for (...) console.log(await live.push(part));        //   returns the words that became final
//   console.log(await live.end());
//   await eco.close();
//
// Options: { context: false } reads without the word-context table, { graph: "fp32" | "int8" } picks another
// encoder file (default "fp16"), { threads: n } sets the encoder's threads (default 1).
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { Recognizer } from "./eco.js";
import { pieces, joinTexts } from "./chunk.js";
import { WordList } from "./listhead.mjs";
import { FilePrefixHead } from "./file_prefix.mjs";
import { LivePrefixReader } from "./live_prefix.mjs";
import { LiveCaptions } from "./live.js";
import { exactProjection } from "./head_projection.mjs";
import { WordContext } from "./word_context.mjs";

const whole = (bytes) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

export async function open(folder, ort, { context = true, graph = "fp16", threads = 1 } = {}) {
  const asset = (name) => fs.readFileSync(path.join(folder, name));
  const card = JSON.parse(asset("model.json"));
  if (!card.files[graph]) throw new Error(`No "${graph}" encoder in this model`);
  const bytes = asset(card.head.file);
  const weights = whole(bytes);
  const words = new WordList(gunzipSync(asset(card.words.file)).toString("utf8"));
  if (words.count !== card.words.words || bytes.length !== card.head.bytes) throw new Error("Incomplete model files");
  // The word list and the word-context table are stored data, not learned weights.
  const table = context ? asset(card.context.file) : null;
  if (table && table.length !== card.context.bytes) throw new Error("Incomplete model files");
  const wordContext = table ? new WordContext(whole(table)) : null;

  const filePrefix = () => new FilePrefixHead(card.head, weights, card.pieces, words, card.words, card.file_reader.blank_penalty);
  const fileHead = filePrefix();
  const liveHead = new LivePrefixReader({ ...card.head, no_sound_score: card.live_reader.blank_penalty },
    weights, card.pieces, words, card.words, filePrefix());
  if (wordContext) {
    fileHead.useContext(wordContext, card.context);
    liveHead.useContext(wordContext, card.context);
  }
  try {
    exactProjection(fileHead.prefix, await WebAssembly.compile(fs.readFileSync(new URL("./head_projection.wasm", import.meta.url))));
  } catch (e) {
    if (!(e instanceof WebAssembly.CompileError)) throw e; // without WebAssembly SIMD the plain JavaScript path is used
  }
  ort.env.wasm.numThreads = threads;
  const model = asset(card.files[graph]);
  const fileReader = await Recognizer.create(ort, card, model, fileHead);
  const liveReader = new Recognizer(ort, fileReader.session, card, liveHead);

  return {
    card,
    async transcribe(wave) {
      const text = [];
      for (const [a, b] of pieces(wave)) text.push((await fileReader.transcribe(wave.subarray(a, b), null, 0, true)).text);
      return joinTexts(text);
    },
    captions() {
      const captions = new LiveCaptions(liveReader, { head: true, inside: true, carryHead: true });
      return {
        // part: Float32Array of new audio. Returns the text that became final (often empty).
        async push(part) {
          let text = "";
          for (let i = 0; i < part.length; i += 1600) {
            captions.push(part.subarray(i, i + 1600));
            if (captions.due()) text += (await captions.step(false))?.finalAdd ?? "";
          }
          return text;
        },
        async end() { return (await captions.step(true))?.finalAdd ?? ""; },
      };
    },
    close: () => fileReader.session.release(),
  };
}
