// Runs tiny-eco off the main thread.
// in:  { type: "load" }                 out: { type: "status", text, progress }, then { type: "ready" }
// in:  { type: "punct-load" }           fetch tittle, once: out { type: "punct-ready" } or { type: "punct-error", message }
// in:  { type: "run", id, wave, punct } a whole recording (Float32Array, 16 kHz mono)
//                                       out: { type: "part", id, text, written, done, total } as it goes, then
//                                            { type: "result", id, text, written, seconds, ms }
// in:  { type: "live-start", port, punct }
//                                       captions for audio that is still arriving: `port` delivers
//                                       { samples } and at the end { end: true } (live-worklet.js)
//                                       out: { type: "caption", finalAdd, pending, written, seconds, ms } after
//                                            every update, { type: "live-done" } after the end
// punct: also write the text with marks, capitals and digits (tittle). `written` is then the text so far for a
// recording, and { fixedAdd, rest } for captions: fixedAdd never changes, rest replaces what may still change.
// in:  { type: "live-stop" }            drop the captions without a last pass
// Any failure: { type: "error", id, message }
import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import { Recognizer } from "./js/eco.js";
import { pieces, joinTexts } from "./js/chunk.js";
import { WordList } from "./js/listhead.mjs";
import { FilePrefixHead } from "./js/file_prefix.mjs";
import { LivePrefixReader } from "./js/live_prefix.mjs";
import { LiveCaptions } from "./js/live.js";
import { exactProjection } from "./js/head_projection.mjs";
import { WordContext } from "./js/word_context.mjs";
import { Punctuator, LiveWriter, readPieces } from "./tittle/tittle.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

const ASSETS = new URL("./assets/", import.meta.url);
let fileReader = null, liveReader = null, live = null, punctuator = null;
let queue = Promise.resolve();

async function load() {
  const card = await (await fetch(new URL("model.json", ASSETS))).json();
  const files = [card.files.fp16, card.head.file, card.words.file, card.context.file];
  const sizes = [card.sizes.fp16, card.head.bytes, card.words.bytes, card.context.bytes];
  const total = sizes.reduce((a, b) => a + b, 0);
  let got = 0;
  const progress = () => self.postMessage({ type: "status", text: `Downloading the model: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`, progress: Math.min(1, got / total) });
  const get = async (name, size) => {
    const response = await fetch(new URL(name, ASSETS));
    if (!response.ok) throw new Error(`could not download ${name} (${response.status})`);
    const bytes = new Uint8Array(size);
    const reader = response.body.getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > size) throw new Error(`${name} is not the file model.json describes`);
      bytes.set(value, at);
      at += value.length;
      got += value.length;
      progress();
    }
    if (at !== size) throw new Error(`${name} is not the file model.json describes`);
    return bytes;
  };
  const [model, head, packed, table] = await Promise.all(files.map((name, i) => get(name, sizes[i])));
  self.postMessage({ type: "status", text: "Starting the model…", progress: 1 });

  // The word list and the word-context table are stored data, not learned weights.
  const list = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
  const words = new WordList(list);
  if (words.count !== card.words.words) throw new Error("the word list is incomplete");
  const context = new WordContext(table.buffer);
  const filePrefix = () => new FilePrefixHead(card.head, head.buffer, card.pieces, words, card.words, card.file_reader.blank_penalty);
  const fileHead = filePrefix();
  const liveHead = new LivePrefixReader({ ...card.head, no_sound_score: card.live_reader.blank_penalty },
    head.buffer, card.pieces, words, card.words, filePrefix());
  fileHead.useContext(context, card.context);
  liveHead.useContext(context, card.context);
  try {
    const kernel = await fetch(new URL("./js/head_projection.wasm", import.meta.url));
    if (kernel.ok) exactProjection(fileHead.prefix, await WebAssembly.compile(await kernel.arrayBuffer()));
  } catch {
    // Without WebAssembly SIMD the plain JavaScript path is used.
  }
  fileReader = await Recognizer.create(ort, card, model, fileHead);
  liveReader = new Recognizer(ort, fileReader.session, card, liveHead);
  await fileReader.transcribe(new Float32Array(16000), null, 0, true); // one short run so the first real one is not slow
  return { type: "ready", params: card.params, bytes: total };
}

// tittle writes the marks, capitals and digits. It is fetched only when the switch is turned on.
async function loadPunct() {
  if (punctuator) return { type: "punct-ready" };
  const get = async (name) => {
    const response = await fetch(new URL("tittle/" + name, ASSETS));
    if (!response.ok) throw new Error(`could not download the punctuation model (${response.status})`);
    return response;
  };
  const [model, pieces, spellings] = await Promise.all([
    get("model.onnx").then((r) => r.arrayBuffer()), get("pieces.txt").then((r) => r.text()), get("spellings.json").then((r) => r.json())]);
  const made = await Punctuator.create(ort, new Uint8Array(model), readPieces(pieces), spellings);
  await made.text(["hello"]);
  punctuator = made;
  return { type: "punct-ready" };
}

async function run({ id, wave, punct }) {
  const started = performance.now();
  const cuts = pieces(wave);
  const text = [];
  // The written text grows with the parts: what is fixed stays, the last few words may still get other marks.
  const writer = punct && punctuator ? new LiveWriter(punctuator) : null;
  let joined = "", fixed = "", written = null;
  for (const [a, b] of cuts) {
    text.push((await fileReader.transcribe(wave.subarray(a, b), null, 0, true)).text);
    const now = joinTexts(text);
    if (writer) {
      const last = text.length === cuts.length;
      const add = now.startsWith(joined) ? now.slice(joined.length) : " " + now;
      const answer = await writer.update(add + (last ? "" : " "), "", last);
      fixed += answer.fixedAdd;
      written = (fixed + answer.rest).trim();
    }
    joined = now;
    self.postMessage({ type: "part", id, text: joined, written, done: text.length, total: cuts.length });
  }
  return { type: "result", id, text: joined, written, seconds: wave.length / 16000, ms: performance.now() - started };
}

// Runs caption passes for as long as one is due. Passes share the queue with file runs.
async function pump(l) {
  if (l.busy) return;
  l.busy = true;
  try {
    while (live === l && (l.ending || l.captions.due())) {
      await new Promise((resolve) => setTimeout(resolve, 0)); // take in the audio that is already waiting
      if (live !== l) break;
      const flush = l.ending;
      const started = performance.now();
      const job = queue.then(async () => {
let update = await l.captions.step(flush);
        if (!l.writer || (!update && !flush)) return update;
        // At the end the writer closes the text even when no audio was left to read.
        update ??= { end: l.captions.total, ran: false, finalAdd: "", pending: "" };
        update.written = await l.writer.update(update.finalAdd, update.pending, flush);
        return update;
      });
      queue = job.catch(() => {});
      const update = await job;
      if (update) {
        const written = update.written ? { fixedAdd: update.written.fixedAdd, rest: update.written.rest } : null;
        self.postMessage({ type: "caption", finalAdd: update.finalAdd, pending: update.pending, written, seconds: update.end / 16000,
          ms: update.ran ? performance.now() - started : null });
      }
      if (flush) {
        stopLive();
        self.postMessage({ type: "live-done" });
      }
    }
  } catch (error) {
    if (live === l) stopLive();
    self.postMessage({ type: "error", message: String(error?.message ?? error) });
  }
  l.busy = false;
}

function startLive(port, punct) {
  stopLive();
  if (!liveReader) throw new Error("the model is not loaded");
  const l = { port, captions: new LiveCaptions(liveReader, { head: true, inside: true, carryHead: true }),
    writer: punct && punctuator ? new LiveWriter(punctuator) : null, busy: false, ending: false };
  live = l;
  port.onmessage = ({ data }) => {
    if (live !== l) return;
    if (data.samples) l.captions.push(data.samples);
    if (data.end) l.ending = true;
    pump(l);
  };
}

function stopLive() {
  live?.port.close();
  live = null;
}

self.onmessage = ({ data }) => {
  if (data.type === "live-start" || data.type === "live-stop") {
    try {
      if (data.type === "live-start") startLive(data.port, data.punct);
      else stopLive();
    } catch (error) {
      self.postMessage({ type: "error", message: String(error?.message ?? error) });
    }
    return;
  }
  queue = queue
    .then(async () => {
      if (data.type === "load") self.postMessage(await load());
      else if (data.type === "run") self.postMessage(await run(data));
      else if (data.type === "punct-load") self.postMessage(await loadPunct());
    })
    .catch((error) => self.postMessage({ type: data.type === "punct-load" ? "punct-error" : "error", id: data.id, message: String(error?.message ?? error) }));
};
