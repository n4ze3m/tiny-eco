#!/usr/bin/env node
// Reads a recording with tiny-eco.
//
//   node read.mjs talk.wav                  the whole file
//   node read.mjs talk.wav --live           what live captions would write
//   node read.mjs talk.wav --no-context     without the word-context table
//   node read.mjs talk.wav --model DIR      the model folder (default ./tiny-eco)
//   node read.mjs talk.wav --graph fp32     another encoder file of the folder: fp16 (default), fp32 or int8
//
// Audio: a 16 kHz mono WAV file (16-bit or 32-bit float), or raw little-endian float32 samples (.f32).
import fs from "node:fs";
import * as ort from "onnxruntime-web";
import { open } from "./js/tiny-eco.mjs";

const args = process.argv.slice(2);
const flag = (name) => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true; };
const value = (name, fallback) => { const i = args.indexOf(name); return i < 0 ? fallback : args.splice(i, 2)[1]; };
const live = flag("--live"), noContext = flag("--no-context"), folder = value("--model", "tiny-eco"), graph = value("--graph", "fp16");
if (args.length !== 1 || args[0].startsWith("--")) {
  console.error("Usage: node read.mjs AUDIO [--live] [--no-context] [--model DIR] [--graph fp16|fp32|int8]");
  process.exit(2);
}

function readAudio(file) {
  const data = fs.readFileSync(file);
  if (data.toString("latin1", 0, 4) !== "RIFF" || data.toString("latin1", 8, 12) !== "WAVE") {
    if (data.length % 4) throw new Error("Raw audio must be little-endian mono float32 at 16 kHz");
    return new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.length));
  }
  let format = null, at = 12;
  while (at + 8 <= data.length) {
    const id = data.toString("latin1", at, at + 4), size = data.readUInt32LE(at + 4), start = at + 8;
    if (id === "fmt ") {
      format = { code: data.readUInt16LE(start), channels: data.readUInt16LE(start + 2), rate: data.readUInt32LE(start + 4), bits: data.readUInt16LE(start + 14) };
      if (format.code === 0xfffe) format.code = data.readUInt16LE(start + 24);
    } else if (id === "data") {
      if (!format) throw new Error("WAV file has no format chunk");
      if (format.channels !== 1 || format.rate !== 16000) throw new Error(`Audio must be 16 kHz mono; this file is ${format.rate} Hz with ${format.channels} channel(s). Try: ffmpeg -i in -ac 1 -ar 16000 out.wav`);
      const end = Math.min(data.length, start + size);
      if (format.code === 1 && format.bits === 16) {
        const wave = new Float32Array((end - start) >> 1);
        for (let i = 0; i < wave.length; i++) wave[i] = data.readInt16LE(start + 2 * i) / 32768;
        return wave;
      }
      if (format.code === 3 && format.bits === 32) {
        const wave = new Float32Array((end - start) >> 2);
        for (let i = 0; i < wave.length; i++) wave[i] = data.readFloatLE(start + 4 * i);
        return wave;
      }
      throw new Error("WAV samples must be 16-bit integers or 32-bit floats");
    }
    at = start + size + (size & 1);
  }
  throw new Error("WAV file has no audio");
}

const wave = readAudio(args[0]);
const eco = await open(folder, ort, { context: !noContext, graph });
try {
  if (live) {
    const captions = eco.captions();
    console.log(((await captions.push(wave)) + (await captions.end())).trim());
  } else {
    console.log(await eco.transcribe(wave));
  }
} finally {
  await eco.close();
}
