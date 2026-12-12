// Streaming resampler to 16 kHz: windowed-sinc low-pass, one filter per fractional position.
// push() takes audio at the input rate in pieces of any size and returns the 16 kHz samples that
// are ready; flush() returns the tail.

const ZERO_CROSSINGS = 24;
const KAISER_BETA = 9;
const CUTOFF = 0.46;

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

function bessel0(x) {
  let sum = 1;
  let term = 1;
  for (let k = 1; k < 40; k++) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

export class Resampler {
  /**
   * zeroCrossings: length of the filter, in zero crossings of the sinc on each side. cutoff: where the low-pass
   * is half way down, as a share of the lower of the two rates. A longer filter can sit closer to 0.5.
   */
  constructor(inRate, outRate = 16000, { zeroCrossings = ZERO_CROSSINGS, cutoff = CUTOFF } = {}) {
    this.inRate = Math.round(inRate);
    this.outRate = outRate;
    this.same = this.inRate === outRate;
    const g = gcd(this.inRate, outRate);
    this.stepNum = this.inRate / g; // input position of output n is n * stepNum / stepDen
    this.stepDen = outRate / g;
    this.cutoff = cutoff * Math.min(this.inRate, outRate); // Hz
    this.half = Math.ceil((zeroCrossings / (2 * this.cutoff)) * this.inRate);
    this.filters = new Map();
    this.buffer = new Float32Array(0); // input samples from index this.base on
    this.base = 0;
    this.total = 0; // input samples seen
    this.next = 0; // next output index
  }

  filter(phase) {
    let taps = this.filters.get(phase);
    if (taps) return taps;
    const { half, inRate, cutoff } = this;
    taps = new Float32Array(2 * half + 1);
    const frac = phase / this.stepDen;
    const scale = (2 * cutoff) / inRate;
    const i0 = bessel0(KAISER_BETA);
    for (let j = -half; j <= half; j++) {
      const t = j - frac; // distance in input samples from the wanted position
      const r = t / (half + 1);
      const window = Math.abs(r) < 1 ? bessel0(KAISER_BETA * Math.sqrt(1 - r * r)) / i0 : 0;
      const x = Math.PI * scale * t;
      taps[j + half] = scale * (Math.abs(x) < 1e-9 ? 1 : Math.sin(x) / x) * window;
    }
    this.filters.set(phase, taps);
    return taps;
  }

  produce(limit, stop = Infinity) {
    // Emit every output whose filter fits inside input indices below `limit`, up to output index `stop`.
    const { half, stepNum, stepDen, buffer } = this;
    const out = new Float32Array(Math.ceil((buffer.length * stepDen) / stepNum) + 2);
    let count = 0;
    while (this.next < stop) {
      const pos = this.next * stepNum;
      const centre = Math.floor(pos / stepDen);
      if (centre + half >= limit) break;
      const taps = this.filter(pos - centre * stepDen);
      let sum = 0;
      const from = centre - half - this.base;
      for (let j = Math.max(0, -from); j < taps.length; j++) {
        const k = from + j;
        if (k >= buffer.length) break;
        sum += buffer[k] * taps[j];
      }
      out[count++] = sum;
      this.next++;
    }
    // Drop input that no later output needs.
    const keepFrom = Math.max(this.base, Math.floor((this.next * stepNum) / stepDen) - half);
    if (keepFrom > this.base) {
      this.buffer = this.buffer.slice(keepFrom - this.base);
      this.base = keepFrom;
    }
    return out.slice(0, count);
  }

  push(chunk) {
    if (this.same) return Float32Array.from(chunk);
    const joined = new Float32Array(this.buffer.length + chunk.length);
    joined.set(this.buffer);
    joined.set(chunk, this.buffer.length);
    this.buffer = joined;
    this.total += chunk.length;
    return this.produce(this.total);
  }

  flush() {
    if (this.same) return new Float32Array(0);
    // Outputs up to the end of the input, with silence after it.
    const wanted = Math.floor((this.total * this.stepDen) / this.stepNum);
    const { half, stepNum, stepDen } = this;
    const lastCentre = Math.floor(((wanted - 1) * stepNum) / stepDen);
    return wanted > this.next ? this.produce(lastCentre + half + 1, wanted) : new Float32Array(0);
  }
}

export function resample(wave, inRate, outRate = 16000, options = {}) {
  const r = new Resampler(inRate, outRate, options);
  const head = r.push(wave);
  const tail = r.flush();
  const out = new Float32Array(head.length + tail.length);
  out.set(head);
  out.set(tail, head.length);
  return out;
}
