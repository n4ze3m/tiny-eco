// The reader with the word list inside it, in plain JavaScript (no dependencies).
// It is the head's reading, one choice per frame, which follows the word being written. When the next word
// begins, or the audio ends, and the finished word is not on the list, the frames of that one word are read again by a
// search that can only write listed words, scored with the head's own scores, and what it finds replaces the word.
// The corrected word is then the head's context and reading goes on.
//
//   const list = new WordList(text);                 // text: lines of WORD<tab>COUNT (words.tsv.gz, unpacked)
//   const reader = new ListReader(modelJson.head, headBinArrayBuffer, modelJson.pieces, list, modelJson.words);
//   const ids = reader.read(logits, rows, steps);    // as HeadReader.read in head.mjs
//   reader.read(logits, rows, steps, picks, log);    // log: an array that receives [word as first read, what is written]
//
// The list is fixed data, not learned weights. picks keeps the first reading's choices for a word that was replaced.
//
// For code that gets the frames bit by bit and finds the words itself, like live captions:
//   reader.readHead(logits, rows, steps, picks);     // the head's reading without the list (HeadReader.read)
//   list.has("word");                                // is it on the list
//   reader.readWord(logits, rows, steps, ctx, inPiece);  // one word's frames read again with the list: { toks } or null
// A word corrected this way does not change how the frames after it are read.
import { HeadReader } from "./head.mjs";

const NEG = -Infinity;
const SPACE = String.fromCharCode(0x2581);  // the mark in front of a piece that begins a word

// Every beginning of every listed word, as a tree over characters in flat arrays.
// word[n]: the log of the word's share of all counts if the letters up to node n are a listed word, else NaN.
// best[n]: the best of those logs that can still be reached from node n.
export class WordList {
  constructor(text) {
    const words = [], counts = [];
    let total = 0;
    for (const line of text.split("\n")) {
      const tab = line.indexOf("\t");
      if (tab <= 0) continue;
      const count = line.slice(tab + 1).trim();
      if (!count) continue;
      words.push(line.slice(0, tab));
      counts.push(Number(count));
      total += counts[counts.length - 1];
    }
    this.cap = 1 << 16;
    this.code = new Uint16Array(this.cap);
    this.first = new Int32Array(this.cap).fill(-1);
    this.next = new Int32Array(this.cap).fill(-1);
    this.best = new Float64Array(this.cap).fill(NEG);
    this.word = new Float64Array(this.cap).fill(NaN);
    this.size = 1;  // node 0: no letter yet
    this.count = 0;
    for (let i = 0; i < words.length; i++) {
      const w = words[i], logp = Math.log(counts[i] / total);
      let node = 0;
      if (logp > this.best[0]) this.best[0] = logp;
      for (let j = 0; j < w.length; j++) {
        const c = w.charCodeAt(j);
        let kid = this.step(node, c);
        if (kid < 0) {
          if (this.size === this.cap) this.grow();
          kid = this.size++;
          this.code[kid] = c;
          this.next[kid] = this.first[node];
          this.first[node] = kid;
        }
        node = kid;
        if (logp > this.best[node]) this.best[node] = logp;
      }
      if (Number.isNaN(this.word[node])) this.count += 1;
      this.word[node] = logp;
    }
  }

  grow() {
    const cap = this.cap * 2;
    const wider = (old, fill) => { const a = new old.constructor(cap).fill(fill); a.set(old); return a; };
    this.code = wider(this.code, 0);
    this.first = wider(this.first, -1);
    this.next = wider(this.next, -1);
    this.best = wider(this.best, NEG);
    this.word = wider(this.word, NaN);
    this.cap = cap;
  }

  // The node one character further, or -1.
  step(node, c) {
    for (let kid = this.first[node]; kid !== -1; kid = this.next[kid]) if (this.code[kid] === c) return kid;
    return -1;
  }

  // The node after the characters `codes`, or -1.
  walk(node, codes) {
    for (let i = 0; i < codes.length && node >= 0; i++) node = this.step(node, codes[i]);
    return node;
  }

  // True if `word` (its letters, without the word mark) is on the list.
  has(word) {
    let node = 0;
    for (let i = 0; i < word.length && node >= 0; i++) node = this.step(node, word.charCodeAt(i));
    return node >= 0 && !Number.isNaN(this.word[node]);
  }
}

// One candidate of the search: a sequence of pieces. node: where its last word stands in the list (-1: no word yet).
// closed: the list's score of its finished words. lm: closed plus the best its last word can still reach.
// pb, pnb: the share of its paths that end in silence / in a piece.
class Hyp {
  constructor(parent, tok, node, closed, lm, ctx, d) {
    this.parent = parent; this.tok = tok; this.node = node; this.closed = closed; this.lm = lm; this.ctx = ctx; this.d = d;
    this.kids = new Map();
    this.pb = 0; this.pnb = 0; this.npb = 0; this.npnb = 0;
    this.stamp = -1;
    this.score = NEG;
  }
}

export class ListReader extends HeadReader {
  // settings: the "words" card of model.json (alpha: weight of a word's log share, beta: bonus per word, and the
  // search's limits). The defaults are the shipped values.
  constructor(meta, buffer, pieces, wordList, settings = {}) {
    super(meta, buffer);
    const s = { alpha: 0.4, beta: 0, beam: 16, prune: 12, token_min: 1e-3, max_tokens: 8, skip_blank: 0.995, margin: 2, ...settings };
    this.wl = wordList;
    this.pieces = pieces;
    this.starts = pieces.map((p) => p.startsWith(SPACE));
    this.codes = pieces.map((p) => {
      const body = p.startsWith(SPACE) ? p.slice(1) : p;
      const codes = new Uint16Array(body.length);
      for (let i = 0; i < body.length; i++) codes[i] = body.charCodeAt(i);
      return codes;
    });
    this.alpha = s.alpha; this.beta = s.beta; this.width = s.beam; this.prune = s.prune; this.tokenMin = s.token_min;
    this.maxTokens = s.max_tokens; this.skipBlank = Math.fround(s.skip_blank); this.margin = s.margin;
    this.z = new Float64Array(this.V);
    this.p0 = new Float64Array(this.V);
    this.p1 = new Float64Array(this.V);
    this.q = new Float64Array(this.V);
    this.order = new Int32Array(this.maxTokens);
    this.e = new Float64Array(0);
    this.againCalls = 0;   // words read again, frames read again: for a speed report
    this.againFrames = 0;
  }

  // Cache this frame's encoder projection in order, including frames that can only emit blank.
  project(t) {
    const { J, D } = this;
    const at = t * J;
    if (t >= this.filled) {  // the head's view of the frame, kept for the search
      const x = t * D;
      for (let i = 0; i < J; i++) {
        let s = this.be[i];
        const row = i * D;
        for (let c = 0; c < D; c++) s += this.we[row + c] * this.rows[x + c];
        this.e[at + i] = s;
      }
      this.filled = t + 1;
    }
  }

  // The scores of frame t into this.z, for the context vector d and flag (0: the frame before was silence, 1: a piece).
  scores(t, d, flag) {
    const { J, V, h, z } = this;
    const at = t * J;
    this.project(t);
    const f = flag ? J : 0;
    for (let i = 0; i < J; i++) h[i] = Math.tanh(this.e[at + i] + d[i] + this.fl[f + i]);
    const base = t * V;
    for (let v = 0; v < V; v++) {
      let s = this.logits[base + v] + this.bo[v];
      const row = v * J;
      for (let i = 0; i < J; i++) s += this.wo[row + i] * h[i];
      z[v] = s;
    }
    z[0] -= this.penalty;
  }

  pick(t, d, flag) {
    this.scores(t, d, flag);
    const { V, z } = this;
    let k = 0, top = -Infinity;
    for (let v = 0; v < V; v++) if (z[v] > top) { top = z[v]; k = v; }
    return k;
  }

  read(logits, rows, steps, picks = null, log = null) {
    const { J } = this;
    if (!picks) picks = new Int32Array(steps);
    this.logits = logits; this.rows = rows; this.filled = 0;
    if (this.e.length < steps * J) this.e = new Float64Array(steps * J);
    let last = new Array(this.k).fill(0);
    let d = this.context(last);
    let prev = 0;
    let word = null;  // the open word: frame of its first piece, its place in out, the context before it, settled
    const out = [];
    let t = 0;
    while (t < steps) {
      const k = this.pick(t, d, prev ? 1 : 0);
      const fresh = k !== 0 && k !== prev;
      if (fresh && k > 1 && this.starts[k] && word && !word.settled) {  // the open word ends here
        word.settled = true;
        const got = this.check(word, t, out, picks, log);
        if (got) {  // the corrected word is the context now; this frame is read again
          out.length = word.place;
          for (const tok of got.toks) out.push(tok);
          last = new Array(this.k).fill(0).concat(out).slice(-this.k);
          prev = got.inPiece ? got.toks[got.toks.length - 1] : 0;
          picks[t - 1] = prev;
          d = this.context(last);
          continue;
        }
      }
      picks[t] = k;
      if (fresh) {
        if (k > 1 && this.starts[k]) word = { frame: t, place: out.length, ctx: last, settled: false };
        out.push(k);
        last = last.slice(1).concat(k);
        d = this.context(last);
      }
      prev = k;
      t += 1;
    }
    if (word && !word.settled) {
      const got = this.check(word, steps, out, picks, log);
      if (got) {
        out.length = word.place;
        for (const tok of got.toks) out.push(tok);
      }
    }
    return out;
  }

  // The head's reading without the list: HeadReader.read.
  readHead(logits, rows, steps, picks = null, history = null) {
    return super.read(logits, rows, steps, picks, history);
  }

  // One word by itself. logits, rows: its frames and nothing else (with the silent frames in front that go with it,
  // at most `margin`). ctx: the last K pieces read before the word; inPiece: the frame before the first one was a
  // piece. Gives what again() gives: { toks, inPiece }, or null when no listed reading is found.
  readWord(logits, rows, steps, ctx, inPiece) {
    this.logits = logits; this.rows = rows; this.filled = 0;
    if (this.e.length < steps * this.J) this.e = new Float64Array(steps * this.J);
    return this.again(0, steps, ctx, inPiece);
  }

  // The open word ends before frame b. null if it stays as read, else { toks, inPiece }.
  check(word, b, out, picks, log) {
    const wl = this.wl;
    let node = 0, letters = 0;
    for (let i = word.place; i < out.length; i++) {
      if (out[i] <= 1) continue;
      letters += this.codes[out[i]].length;
      node = wl.walk(node, this.codes[out[i]]);
    }
    if (!letters || (node >= 0 && !Number.isNaN(wl.word[node]))) return null;  // on the list
    let start = word.frame;
    while (start > 0 && word.frame - start < this.margin && picks[start - 1] === 0) start -= 1;
    const got = this.again(start, b, word.ctx, start > 0 && picks[start - 1] !== 0);
    if (got && log) {
      const text = (ids) => ids.map((k) => this.pieces[k]).join("").split(SPACE).join(" ").trim();
      log.push([text(out.slice(word.place).filter((k) => k > 1)), text(got.toks)]);
    }
    return got;
  }

  // Frames start to b read again, listed words only. ctx0: the pieces written before the word; inPiece: the frame
  // before was a piece.
  again(start, b, ctx0, inPiece, scoring = this) {
    const V = this.V;
    this.againCalls += 1;
    const active = [];
    for (let f = start; f < b; f++) {  // frames the normal reading takes for almost sure silence are left out
      const base = f * V;
      const z0 = this.logits[base] - this.penalty;
      let top = z0;
      for (let v = 1; v < V; v++) if (this.logits[base + v] > top) top = this.logits[base + v];
      let sum = Math.exp(z0 - top);
      for (let v = 1; v < V; v++) sum += Math.exp(this.logits[base + v] - top);
      if (Math.fround(Math.exp(z0 - top) / sum) < this.skipBlank) active.push(f);
    }
    if (!active.length) return null;
    this.againFrames += active.length;
    return this.search(active, ctx0, inPiece, scoring);
  }

  // What follows candidate h when piece tok is written, or null if that leaves the list.
  child(h, tok, scoring = this) {
    const wl = this.wl;
    let closed = h.closed, node;
    if (this.starts[tok]) {
      if (h.node >= 0) {  // the word before must be complete
        const logp = wl.word[h.node];
        if (Number.isNaN(logp)) return null;
        closed = h.closed + scoring.alpha * logp + scoring.beta;
      }
      node = wl.walk(0, this.codes[tok]);
    } else {
      if (h.node < 0) return null;
      node = wl.walk(h.node, this.codes[tok]);
    }
    if (node < 0) return null;
    const ctx = h.ctx.slice(1).concat(tok);
    return new Hyp(h, tok, node, closed, closed + scoring.alpha * wl.best[node], ctx, this.context(ctx));
  }

  // The probabilities of frame f into p, for the context vector d and flag.
  probs(f, d, flag, p) {
    const { V, z } = this;
    this.scores(f, d, flag);
    let top = -Infinity;
    for (let v = 0; v < V; v++) if (z[v] > top) top = z[v];
    let sum = 0;
    for (let v = 0; v < V; v++) { p[v] = Math.exp(z[v] - top); sum += p[v]; }
    for (let v = 0; v < V; v++) p[v] /= sum;
  }

  // The best listed reading of the frames `active`: { toks, inPiece } or null.
  search(active, ctx0, inPiece, scoring = this) {
    const { V, p0, p1, q, order, wl } = this;
    const kmax = this.maxTokens;
    const held = ctx0[ctx0.length - 1];
    const root = new Hyp(null, held ? held : -1, -1, 0, 0, ctx0, this.context(ctx0));
    if (inPiece) root.pnb = 1; else root.pb = 1;
    root.score = 0;
    let beam = [root];
    let lastf = active[0] - 1;
    for (let t = 0; t < active.length; t++) {
      const f = active[t];
      if (f !== lastf + 1) {  // a run of frames that are almost surely silent: everything now ends in silence
        for (const h of beam) { h.pb += h.pnb; h.pnb = 0; }
      }
      lastf = f;
      const touched = [];
      for (const h of beam) {
        const hpb = h.pb, hpnb = h.pnb;
        if (hpb > 0) this.probs(f, h.d, 0, p0); else p0.fill(0);
        if (hpnb > 0) this.probs(f, h.d, 1, p1); else p1.fill(0);
        if (h.stamp !== t) { h.stamp = t; h.npb = 0; h.npnb = 0; touched.push(h); }
        h.npb += hpb * p0[0] + hpnb * p1[0];
        const htok = h.tok;
        if (htok >= 0) h.npnb += hpnb * p1[htok];
        let count = 0;  // the likeliest new pieces, best first, the earlier piece first when two are equal
        for (let v = 1; v < V; v++) {
          const x = hpb * p0[v] + hpnb * p1[v];
          q[v] = x;
          if (x <= 0 || (count === kmax && x <= q[order[kmax - 1]])) continue;
          let j = count < kmax ? count++ : kmax - 1;
          while (j > 0 && q[order[j - 1]] < x) { order[j] = order[j - 1]; j -= 1; }
          order[j] = v;
        }
        const floor = this.tokenMin * (hpb + hpnb);
        for (let j = 0; j < count; j++) {
          const tok = order[j];
          if (q[tok] < floor) break;
          let c = h.kids.get(tok);
          if (c === undefined) { c = this.child(h, tok, scoring); h.kids.set(tok, c); }
          if (c === null) continue;
          if (c.stamp !== t) { c.stamp = t; c.npb = 0; c.npnb = 0; touched.push(c); }
          c.npnb += hpb * p0[tok] + (tok === htok ? 0 : hpnb * p1[tok]);
        }
      }
      let bestP = 0;
      for (const h of touched) if (h.npb + h.npnb > bestP) bestP = h.npb + h.npnb;
      if (bestP <= 0) return null;  // no listed reading is left
      const scale = 1 / bestP;
      let best = NEG;
      for (const h of touched) {
        h.pb = h.npb * scale; h.pnb = h.npnb * scale;
        const tot = h.pb + h.pnb;
        h.score = tot > 0 ? Math.log(tot) + h.lm : NEG;
        if (h.score > best) best = h.score;
      }
      const floor = best - this.prune;
      beam = touched.filter((h) => h.score >= floor);
      if (beam.length > this.width) {
        beam.sort((a, b) => b.score - a.score);
        beam.length = this.width;
      }
    }
    let winner = null, top = NEG;
    for (const h of beam) {
      if (h.node < 0 || h.pb + h.pnb <= 0) continue;  // nothing written, or no path left
      const logp = wl.word[h.node];
      if (Number.isNaN(logp)) continue;               // its last word is not complete
      const s = Math.log(h.pb + h.pnb) + (h.closed + scoring.alpha * logp + scoring.beta);
      if (s > top) { winner = h; top = s; }
    }
    if (!winner) return null;
    const toks = [];
    for (let h = winner; h.parent; h = h.parent) toks.push(h.tok);
    toks.reverse();
    return { toks, inPiece: winner.pnb > winner.pb };
  }
}
