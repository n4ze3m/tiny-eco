// Checks the test vectors against the JavaScript reader in ../js, without the encoder and without
// onnxruntime: node check_vectors.mjs MODEL_FOLDER [VECTORS_FOLDER]. A reader in another language passes when it
// gives the same three things from the same files: table scores, log-mel values, and text.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { openBundle, read, unpackVector, recorded } from "./replay.mjs";

const folder = process.argv[2];
const vectors = process.argv[3] ?? path.join(path.dirname(fileURLToPath(import.meta.url)), "vectors");
if (!folder) throw new Error("Usage: node check_vectors.mjs MODEL_FOLDER [VECTORS_FOLDER]");
const bundle = await openBundle(folder);
let failed = 0;

const { table } = bundle;
let lookups = 0, wrong = 0;
for (const line of fs.readFileSync(path.join(vectors, "lookups.tsv"), "utf8").split("\n")) {
  if (!line) continue;
  const [start, sentence, expected] = line.split("\t");
  let w = start === "start" ? table.bos : -1, p = -1;
  const units = sentence.split(" ").map((word) => { const u = table.score(w, p, table.id(word)); w = table.w; p = table.p; return u; });
  lookups += units.length;
  if (units.join(" ") !== expected) wrong++;
}
console.log(`table: ${lookups} lookups, lines that differ: ${wrong}`);
failed += wrong;

const melWave = new Float32Array(new Uint8Array(fs.readFileSync(path.join(vectors, "mel-audio.f32"))).buffer);
const mel = Buffer.from(bundle.mel.logMel(melWave).data.buffer);
const melSame = mel.equals(fs.readFileSync(path.join(vectors, "mel-expected.f32")));
console.log(`log-mel: ${mel.length / 320} frames, ${melSame ? "every bit equal" : "DIFFERENT"}`);
failed += melSame ? 0 : 1;

for (const item of JSON.parse(fs.readFileSync(path.join(vectors, "readings.json"), "utf8"))) {
  const vector = unpackVector(fs.readFileSync(path.join(vectors, item.file)));
  for (const withTable of [true, false]) {
    const session = recorded(vector);
    const text = await read(bundle, vector.kind, vector.wave, session, withTable);
    const same = text === (withTable ? item.with_table : item.alone) && session.used() === vector.records.length;
    if (!same) failed++;
    console.log(`${same ? "same" : "DIFFERENT"}  ${item.file}  ${withTable ? "with the table" : "without the table"}`);
  }
}
console.log(failed ? `FAILED: ${failed}` : "ALL SAME");
process.exit(failed ? 1 : 0);
