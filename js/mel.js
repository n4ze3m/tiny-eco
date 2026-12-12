// Log-mel front end. Gives the same numbers as src/tiny_eco/features.py.
// 16 kHz mono, reflect-pad 200 samples each side, 400-sample frames, hop 160, periodic Hann window,
// 512-point FFT, power spectrum, 80 HTK-mel triangles from 0 to 8000 Hz, ln(max(x, 1e-10)).

export const SAMPLE_RATE = 16000;
export const N_FFT = 512;
export const WIN = 400;
export const HOP = 160;
export const N_MELS = 80;

const BINS = N_FFT / 2 + 1;
const PAD = WIN / 2;

function melFilterbank() {
  const hzToMel = (f) => 2595 * Math.log10(1 + f / 700);
  const melToHz = (m) => 700 * (10 ** (m / 2595) - 1);
  const lo = hzToMel(0);
  const hi = hzToMel(8000);
  const points = new Float64Array(N_MELS + 2);
  const step = (hi - lo) / (N_MELS + 1);
  for (let i = 0; i < N_MELS + 2; i++) points[i] = melToHz(i === N_MELS + 1 ? hi : lo + i * step);
  // For each mel bin keep only the FFT bins where the triangle is above zero.
  const bank = [];
  for (let m = 0; m < N_MELS; m++) {
    const left = points[m];
    const centre = points[m + 1];
    const right = points[m + 2];
    let first = -1;
    const weights = [];
    for (let k = 0; k < BINS; k++) {
      const f = (k * (SAMPLE_RATE / 2)) / (BINS - 1);
      const w = Math.fround(Math.max(0, Math.min((f - left) / (centre - left), (right - f) / (right - centre))));
      if (w > 0) {
        if (first < 0) first = k;
        while (first + weights.length < k) weights.push(0);
        weights.push(w);
      }
    }
    bank.push({ first: Math.max(first, 0), weights: Float64Array.from(weights) });
  }
  return bank;
}

const BANK = melFilterbank();
const WINDOW = Float64Array.from({ length: WIN }, (_, n) => Math.fround(0.5 - 0.5 * Math.cos((2 * Math.PI * n) / WIN)));

const FLOOR = Math.fround(1e-10);
const HALF = N_FFT / 2;
const COS = Float64Array.from({ length: HALF }, (_, i) => Math.cos((2 * Math.PI * i) / N_FFT));
const SIN = Float64Array.from({ length: HALF }, (_, i) => -Math.sin((2 * Math.PI * i) / N_FFT));
const REVERSED = new Uint16Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  let r = 0;
  for (let b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b);
  REVERSED[i] = r;
}

function fft(re, im) {
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let start = 0; start < N_FFT; start += size) {
      for (let j = 0, t = 0; j < half; j++, t += step) {
        const a = start + j;
        const b = a + half;
        const xr = re[b] * COS[t] - im[b] * SIN[t];
        const xi = re[b] * SIN[t] + im[b] * COS[t];
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

function reflect(i, n) {
  // numpy "reflect": mirror without repeating the edge sample, as often as needed.
  if (n === 1) return 0;
  const period = 2 * (n - 1);
  let j = ((i % period) + period) % period;
  return j < n ? j : period - j;
}

export function frameCount(samples) {
  return 1 + Math.floor((samples + 2 * PAD - WIN) / HOP);
}

/** wave: Float32Array at 16 kHz in [-1, 1]. Returns { data: Float32Array(frames * 80), frames }. */
export function logMel(wave) {
  const n = wave.length;
  if (n < 1) throw new Error("no audio");
  const frames = frameCount(n);
  const data = new Float32Array(frames * N_MELS);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(BINS);
  for (let f = 0; f < frames; f++) {
    re.fill(0);
    im.fill(0);
    const start = f * HOP - PAD;
    if (start >= 0 && start + WIN <= n) {
      for (let i = 0; i < WIN; i++) re[REVERSED[i]] = Math.fround(wave[start + i] * WINDOW[i]);
    } else {
      for (let i = 0; i < WIN; i++) {
        const j = start + i;
        const s = j >= 0 && j < n ? wave[j] : wave[reflect(j, n)];
        re[REVERSED[i]] = Math.fround(s * WINDOW[i]);
      }
    }
    fft(re, im);
    for (let k = 0; k < BINS; k++) power[k] = Math.fround(re[k] * re[k] + im[k] * im[k]);
    const row = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const { first, weights } = BANK[m];
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += power[first + k] * weights[k];
      data[row + m] = Math.log(Math.max(Math.fround(sum), FLOOR));
    }
  }
  return { data, frames };
}
