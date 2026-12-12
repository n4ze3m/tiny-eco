import { readNormal } from "./head.mjs";
import { ListReader } from "./listhead.mjs";

// The ordinary search uses the word prior in the manifest. For a disputed span,
// reduce its preference for frequent, short rewrites and allow multiple words.
const RECHECK = Object.freeze({ alpha: 0.2, beta: 1 });
const RARE = Math.log(1e-6);
const FREQUENCY_GAP = Math.log(32);

function oneLetterApart(a, b) {
  if (a.length < 4 || a.length !== b.length || b.includes(" ")) return false;
  let differences = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) differences++;
  return differences === 1;
}

// Calibrate just the residual's output projection. File and live readers can share these
// arrays while using different blank penalties and separate scratch space.
export class CalibratedListReader extends ListReader {
  constructor(meta, weights, pieces, words, settings, calibrated = null) {
    super(meta, weights, pieces, words, settings);
    this.wo = calibrated?.wo ?? Float32Array.from(this.wo, v => 0.5 * v);
    this.bo = calibrated?.bo ?? Float32Array.from(this.bo, v => 0.5 * v);
  }
}

// Each file word search uses the trained head, the candidate history and the original frames for this span.
export class DictationHead extends CalibratedListReader {
  constructor(meta, weights, pieces, words, settings, blankPenalty = 0.75) {
    super({ ...meta, no_sound_score: blankPenalty }, weights, pieces, words, settings);
    this.rareNeighbors = new Map();
    // Every hidden activation is tanh, hence at most 1 in magnitude. Precompute the
    // largest advantage the residual could give each token over blank in any context.
    this.blankMargins = new Float64Array(this.V);
    for (let v = 1; v < this.V; v++) {
      let margin = this.bo[v] - this.bo[0];
      for (let j = 0; j < this.J; j++) margin += Math.abs(this.wo[v * this.J + j] - this.wo[j]);
      this.blankMargins[v] = margin + 1e-5;
    }
  }

  pick(t, d, flag) {
    const base = t * this.V;
    const blank = this.logits[base] - this.penalty;
    for (let v = 1; v < this.V; v++) {
      if (!(blank > this.logits[base + v] + this.blankMargins[v])) return super.pick(t, d, flag);
    }
    // The final projection cannot change this greedy decision. A later word-list
    // search can still obtain all scores from the original cached encoder features.
    this.project(t);
    return 0;
  }

  textOf(ids, start = 0) {
    let text = "";
    for (let i = start; i < ids.length; i++) if (ids[i] > 1) text += this.pieces[ids[i]];
    return text.replaceAll("▁", " ").trim();
  }

  // Skip a search when the dictionary contains no word that its acceptance rule could select.
  // Follow an identical prefix and suffix, taking exactly one different letter in between.
  hasRareAlternative(raw, terminal, frequency) {
    if (raw.length < 4) return false;
    if (this.rareNeighbors.has(terminal)) return this.rareNeighbors.get(terminal);
    const wl = this.wl;
    let prefix = 0, found = false;
    for (let i = 0; i < raw.length && !found; i++) {
      const letter = raw.charCodeAt(i);
      for (let alt = wl.first[prefix]; alt >= 0; alt = wl.next[alt]) {
        if (wl.code[alt] === letter || wl.best[alt] - frequency < FREQUENCY_GAP) continue;
        let node = alt;
        for (let j = i + 1; j < raw.length && node >= 0; j++) node = wl.step(node, raw.charCodeAt(j));
        if (node >= 0 && wl.word[node] - frequency >= FREQUENCY_GAP) { found = true; break; }
      }
      prefix = wl.step(prefix, letter);
      if (prefix < 0) return true;
    }
    this.rareNeighbors.set(terminal, found);
    return found;
  }

  check(word, end, out, picks, log) {
    let node = 0;
    for (let i = word.place; i < out.length && node >= 0; i++) {
      if (out[i] > 1) node = this.wl.walk(node, this.codes[out[i]]);
    }
    const frequency = node < 0 ? NaN : this.wl.word[node];
    if (node === 0 || frequency >= RARE) return null;

    let start = word.frame;
    while (start > 0 && word.frame - start < this.margin && picks[start - 1] === 0) start--;
    const inPiece = start > 0 && picks[start - 1] !== 0;
    const raw = this.textOf(out, word.place);
    const rare = Number.isFinite(frequency);
    if (rare && !this.hasRareAlternative(raw, node, frequency)) return null;
    let result = null;
    let requiredPrefix = "";
    if (!rare) {
      result = this.again(start, end, word.ctx, inPiece);
      if (!result) return null;
      const replacement = this.textOf(result.toks).replaceAll(" ", "");
      if (replacement.length * 2 <= raw.length) {
        const frames = this.logits.subarray(start * this.V, end * this.V);
        const acoustic = this.textOf(readNormal(frames, end - start, this.penalty, this.V)).replaceAll(" ", "");
        let n = 0;
        while (n < raw.length && raw[n] === acoustic[n]) n++;
        if (n >= 3 && !replacement.startsWith(raw.slice(0, n))) requiredPrefix = raw.slice(0, n);
      }
    }

    if (rare || requiredPrefix) {
      const candidate = this.again(start, end, word.ctx, inPiece, RECHECK);
      if (candidate) {
        const text = this.textOf(candidate.toks);
        if (requiredPrefix && text.replaceAll(" ", "").startsWith(requiredPrefix)) {
          result = candidate;
        } else if (rare && oneLetterApart(raw, text)) {
          let other = 0;
          for (const id of candidate.toks) other = this.wl.walk(other, this.codes[id]);
          if (other >= 0 && this.wl.word[other] - frequency >= FREQUENCY_GAP) result = candidate;
        }
      }
    }
    if (result && log) log.push([raw, this.textOf(result.toks)]);
    return result;
  }
}
