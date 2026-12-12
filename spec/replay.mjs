// Reads a test vector with the JavaScript reader in ../js and no encoder: the encoder's recorded
// output goes in, text comes out. Used by make_vectors.mjs and check_vectors.mjs. Vector layout: READER.md.
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";

const whole = (bytes) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

export async function openBundle(folder) {
  const load = (name) => import(new URL("../js/" + name, import.meta.url).href);
  const [eco, chunk, listhead, filePrefix, livePrefix, live, wordContext, mel] = await Promise.all(
    ["eco.js", "chunk.js", "listhead.mjs", "file_prefix.mjs", "live_prefix.mjs", "live.js", "word_context.mjs", "mel.js"].map(load));
  const asset = (name) => fs.readFileSync(path.join(folder, name));
  const card = JSON.parse(asset("model.json"));
  const weights = whole(asset(card.head.file));
  const words = new listhead.WordList(gunzipSync(asset(card.words.file)).toString("utf8"));
  const table = new wordContext.WordContext(whole(asset(card.context.file)));
  return { eco, chunk, filePrefix, livePrefix, live, mel, card, weights, words, table };
}

// session: anything with run({ mel }) that gives { logits, rows } as the encoder does. kind: "file" or "live".
export async function read(bundle, kind, wave, session, withTable) {
  const { eco, chunk, filePrefix, livePrefix, live, card, weights, words, table } = bundle;
  const fileHead = new filePrefix.FilePrefixHead(card.head, weights, card.pieces, words, card.words, card.file_reader.blank_penalty);
  const head = kind === "live" ? new livePrefix.LivePrefixReader({ ...card.head, no_sound_score: card.live_reader.blank_penalty },
    weights, card.pieces, words, card.words, fileHead) : fileHead;
  if (withTable) head.useContext(table, card.context);
  const tensors = { Tensor: class { constructor(type, data, dims) { this.data = data; this.dims = dims; } } };
  const recognizer = new eco.Recognizer(session.ort ?? tensors, session, card, head);
  if (kind === "file") {
    const text = [];
    for (const [a, b] of chunk.pieces(wave)) text.push((await recognizer.transcribe(wave.subarray(a, b), null, 0, true)).text);
    return chunk.joinTexts(text);
  }
  const captions = new live.LiveCaptions(recognizer, { head: true, inside: true, carryHead: true });
  let text = "";
  for (let i = 0; i < wave.length; i += 1600) {
    captions.push(wave.subarray(i, i + 1600));
    if (captions.due()) text += (await captions.step(false))?.finalAdd ?? "";
  }
  text += (await captions.step(true))?.finalAdd ?? "";
  return text.trim();
}

export function packVector(kind, wave, records, V, D) {
  let size = 28 + wave.length * 4;
  for (const r of records) size += 4 + r.logits.length * 4 + r.rows.length * 4;
  const out = Buffer.alloc(size);
  out.write("ECOVEC01", 0, "latin1");
  [kind === "live" ? 1 : 0, wave.length, records.length, V, D].forEach((v, i) => out.writeUInt32LE(v, 8 + 4 * i));
  let at = 28;
  const floats = (a) => { Buffer.from(a.buffer, a.byteOffset, a.byteLength).copy(out, at); at += a.byteLength; };
  floats(wave);
  for (const r of records) {
    out.writeUInt32LE(r.steps, at);
    at += 4;
    floats(r.logits);
    floats(r.rows);
  }
  return out;
}

export function unpackVector(bytes) {
  if (bytes.toString("latin1", 0, 8) !== "ECOVEC01") throw new Error("Not a test vector");
  const [kind, samples, count, V, D] = [0, 1, 2, 3, 4].map((i) => bytes.readUInt32LE(8 + 4 * i));
  let at = 28;
  const floats = (n) => { const a = new Float32Array(whole(bytes.subarray(at, at + 4 * n))); at += 4 * n; return a; };
  const wave = floats(samples);
  const records = [];
  for (let i = 0; i < count; i++) {
    const steps = bytes.readUInt32LE(at);
    at += 4;
    records.push({ steps, logits: floats(steps * V), rows: floats(steps * D) });
  }
  if (at !== bytes.length) throw new Error("Test vector has the wrong length");
  return { kind: kind ? "live" : "file", wave, records, V, D };
}

// A stand-in for the encoder that hands out the recorded outputs in order.
export function recorded(vector) {
  let next = 0;
  return {
    used: () => next,
    run: async () => {
      const r = vector.records[next++];
      if (!r) throw new Error("The reader asked for more encoder passes than the vector holds");
      return { logits: { data: Float32Array.from(r.logits), dims: [1, r.steps, vector.V] }, rows: { data: Float32Array.from(r.rows), dims: [1, r.steps, vector.D] } };
    },
  };
}
