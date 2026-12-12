// Makes the test vectors (needs onnxruntime-web: npm install in the repo folder):
//   node spec/make_vectors.mjs MODEL_FOLDER OUT_FOLDER lookups.txt NAME=audio.f32 ...
// lookups.txt: one sentence of lower-case words per line. Audio: little-endian mono float32 at 16 kHz, ours to keep.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import * as ort from "onnxruntime-web";
import { openBundle, read, packVector } from "./replay.mjs";

const [here, out, lookupFile, ...clips] = process.argv.slice(2);
const bundle = await openBundle(here);
const { card, table } = bundle;
fs.mkdirSync(out, { recursive: true });

const lines = [];
for (const sentence of fs.readFileSync(lookupFile, "utf8").split("\n").map((s) => s.trim()).filter(Boolean)) {
  for (const start of ["start", "none"]) {
    let w = start === "start" ? table.bos : -1, p = -1;
    const units = sentence.split(" ").map((word) => { const u = table.score(w, p, table.id(word)); w = table.w; p = table.p; return u; });
    lines.push([start, sentence, units.join(" ")].join("\t"));
  }
}
fs.writeFileSync(path.join(out, "lookups.tsv"), lines.join("\n") + "\n");

ort.env.wasm.numThreads = 1;
const real = await ort.InferenceSession.create(fs.readFileSync(path.join(here, card.files.fp16)), { executionProviders: ["wasm"] });
const readings = [];
let first = true;
for (const clip of clips) {
  const [name, file] = clip.split("=");
  const wave = new Float32Array(new Uint8Array(fs.readFileSync(file)).buffer);
  if (first) {
    fs.writeFileSync(path.join(out, "mel-audio.f32"), Buffer.from(wave.buffer));
    fs.writeFileSync(path.join(out, "mel-expected.f32"), Buffer.from(bundle.mel.logMel(wave).data.buffer));
    first = false;
  }
  for (const kind of name.startsWith("live-") ? ["live"] : ["file"]) {
    const texts = [], counts = [];
    let records = [];
    for (const withTable of [true, false]) {
      records = [];
      const session = { ort, run: async (feeds) => {
        const o = await real.run(feeds);
        records.push({ steps: o.logits.dims[1], logits: Float32Array.from(o.logits.data), rows: Float32Array.from(o.rows.data) });
        return o;
      } };
      texts.push(await read(bundle, kind, wave, session, withTable));
      counts.push(records.length);
    }
    if (counts[0] !== counts[1]) throw new Error("The two readings used different encoder passes");
    const bytes = packVector(kind, wave, records, card.pieces.length, card.head.row_size);
    fs.writeFileSync(path.join(out, `${name}.ecv`), bytes);
    readings.push({ file: `${name}.ecv`, kind, seconds: +(wave.length / 16000).toFixed(2), encoder_passes: records.length,
      with_table: texts[0], alone: texts[1], sha256: createHash("sha256").update(bytes).digest("hex") });
    console.log(name, kind, records.length, "passes |", texts[0], "|", texts[1]);
  }
}
fs.writeFileSync(path.join(out, "readings.json"), JSON.stringify(readings, null, 1) + "\n");
await real.release();
