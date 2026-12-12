// Live audio for the recognizer: any number of channels at the audio context's rate in, 16 kHz mono out.
// Used by live-worklet.js on the audio thread.

import { Resampler } from "./resample.js";

export const RATE = 16000;

// A long low-pass close to 8 kHz: flat to about 7.6 kHz, nothing left above 8.1 kHz. With it the model writes
// the same text as from a 16 kHz file of the same sound.
const FILTER = { zeroCrossings: 96, cutoff: 0.49 };

export class LiveAudio {
  /**
   * rate: input rate in Hz. Audio is resampled 10 ms at a time, so the audio thread never has much to do
   * at once, and handed out in pieces of `batch` 16 kHz samples (0.1 s).
   */
  constructor(rate, batch = RATE / 10) {
    this.resampler = new Resampler(rate, RATE, FILTER);
    this.block = new Float32Array(Math.round(rate / 100));
    this.filled = 0;
    this.batch = new Float32Array(batch);
    this.ready = 0;
    this.peak = 0; // largest sample of the piece that was handed out last
  }

  /**
   * channels: one Float32Array per channel, all the same length (a render quantum, or any other size).
   * Returns 16 kHz samples when a piece is full, or null.
   */
  push(channels) {
    const count = channels.length;
    if (count === 0) return null;
    const n = channels[0].length;
    const { block } = this;
    let out = null;
    for (let i = 0; i < n; i++) {
      let sum = channels[0][i];
      for (let c = 1; c < count; c++) sum += channels[c][i];
      block[this.filled++] = sum / count;
      if (this.filled === block.length) {
        this.filled = 0;
        const full = this.collect(this.resampler.push(block));
        if (full) out = out ? join(out, full) : full;
      }
    }
    return out;
  }

  collect(samples) {
    let out = null;
    for (let at = 0; at < samples.length; ) {
      const take = Math.min(samples.length - at, this.batch.length - this.ready);
      this.batch.set(samples.subarray(at, at + take), this.ready);
      this.ready += take;
      at += take;
      if (this.ready === this.batch.length) {
        const full = this.hand();
        out = out ? join(out, full) : full;
      }
    }
    return out;
  }

  hand() {
    const piece = this.batch.slice(0, this.ready);
    this.ready = 0;
    let peak = 0;
    for (let i = 0; i < piece.length; i++) {
      const a = piece[i] < 0 ? -piece[i] : piece[i];
      if (a > peak) peak = a;
    }
    this.peak = peak;
    return piece;
  }

  /** The rest: what is still being collected and the resampler's tail. */
  flush() {
    const parts = [this.collect(this.resampler.push(this.block.subarray(0, this.filled))), this.collect(this.resampler.flush()), this.hand()];
    this.filled = 0;
    return parts.filter(Boolean).reduce(join, new Float32Array(0));
  }
}

function join(a, b) {
  const out = new Float32Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}
