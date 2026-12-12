// Cuts long audio into pieces the model can take. The model was trained on clips up to about 35 s,
// so nothing longer than MAX_SECONDS goes in as one piece. Each cut is put at the quietest spot
// between MIN_SECONDS and MAX_SECONDS after the start of the piece.
//
// A cut depends only on the audio before start + MAX_SECONDS, so a growing recording gets the same
// cuts while it is being recorded as it gets afterwards as a whole.

export const RATE = 16000;
export const MAX_SECONDS = 30;
export const MIN_SECONDS = 20;
const WINDOW = 0.2 * RATE;
const HOP = 0.05 * RATE;

/** Where the piece starting at `start` should end, or -1 while fewer than MAX_SECONDS follow it. */
export function nextCut(data, length, start) {
  if (length - start <= MAX_SECONDS * RATE) return -1;
  const from = start + MIN_SECONDS * RATE;
  const to = start + MAX_SECONDS * RATE - WINDOW;
  let best = from;
  let lowest = Infinity;
  for (let at = from; at <= to; at += HOP) {
    let energy = 0;
    for (let i = at; i < at + WINDOW; i++) energy += data[i] * data[i];
    if (energy < lowest) {
      lowest = energy;
      best = at;
    }
  }
  return best + WINDOW / 2;
}

/** [start, end] sample ranges covering the first `length` samples. */
export function pieces(data, length = data.length) {
  const out = [];
  let start = 0;
  for (;;) {
    const cut = nextCut(data, length, start);
    if (cut < 0) break;
    out.push([start, cut]);
    start = cut;
  }
  out.push([start, length]);
  return out;
}

export function joinTexts(texts) {
  return texts.filter(Boolean).join(" ");
}
