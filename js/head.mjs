// The greedy reader for a model with a label-context head, in plain JavaScript (no dependencies).
// Same reading as HeadReader in src/tiny_eco/head.py: one choice per frame, repeats merged, the head's correction depends on
// the last K pieces written and on whether the frame before was a piece.
//
//   const reader = new HeadReader(modelJson.head, headBinArrayBuffer);
//   const ids = reader.read(logits, rows, steps);   // Float32Array (steps * 256), Float32Array (steps * 160)
//   reader.read(logits, rows, steps, picks);        // picks: Int32Array(steps), filled with the choice of every step
//                                                   // (0 = no sound), for code that works on steps, like live captions
//
// logits and rows are the two outputs of the exported graph for one recording.
export class HeadReader {
  constructor(meta, buffer) {
    const all = new Float32Array(buffer);
    const t = {};
    for (const x of meta.tensors) {
      const size = x.shape.reduce((a, b) => a * b, 1);
      t[x.name] = { data: all.subarray(x.offset, x.offset + size), shape: x.shape };
    }
    this.k = meta.k;
    this.groups = meta.groups;
    this.penalty = meta.no_sound_score;
    this.we = t["enc.weight"].data; this.be = t["enc.bias"].data;
    this.wo = t["out.weight"].data; this.bo = t["out.bias"].data;
    this.fl = t["flag.weight"].data;
    this.table = t["emb.weight"].data;
    this.wc = t["ctx.weight"].data; this.bc = t["ctx.bias"].data;
    this.wd = t["dec.weight"].data; this.bd = t["dec.bias"].data;
    [this.J, this.D] = t["enc.weight"].shape;      // 192, 160
    this.V = t["out.weight"].shape[0];             // 256
    this.P = t["emb.weight"].shape[1];             // 128
    this.per = t["ctx.weight"].shape[1];           // inputs per group
    this.cache = new Map();
    this.h = new Float32Array(this.J);
  }

  // What the joiner gets for the last K pieces written (0 = nothing yet).
  context(last) {
    const key = last.join(",");
    let d = this.cache.get(key);
    if (d) return d;
    const { P, per, k, J } = this;
    const outPer = P / this.groups;
    const mixed = new Float32Array(P);
    for (let oc = 0; oc < P; oc++) {
      const g = Math.floor(oc / outPer);
      let s = this.bc[oc];
      for (let c = 0; c < per; c++) {
        for (let j = 0; j < k; j++) s += this.wc[(oc * per + c) * k + j] * this.table[last[j] * P + g * per + c];
      }
      mixed[oc] = s > 0 ? s : 0;
    }
    d = new Float32Array(J);
    for (let i = 0; i < J; i++) {
      let s = this.bd[i];
      const row = i * P;
      for (let c = 0; c < P; c++) s += this.wd[row + c] * mixed[c];
      d[i] = s;
    }
    if (this.cache.size < 400000) this.cache.set(key, d);
    return d;
  }

  read(logits, rows, steps, picks = null, history = null) {
    const { J, D, V, h } = this;
    let last = history?.last ?? new Array(this.k).fill(0);
    let d = this.context(last);
    let prev = history?.prev ?? 0;
    const out = [];
    for (let t = 0; t < steps; t++) {
      const x = t * D;
      const flag = prev ? J : 0;
      for (let i = 0; i < J; i++) {
        let s = this.be[i];
        const row = i * D;
        for (let c = 0; c < D; c++) s += this.we[row + c] * rows[x + c];
        h[i] = Math.tanh(s + d[i] + this.fl[flag + i]);
      }
      let best = 0, top = -Infinity;
      const base = t * V;
      for (let v = 0; v < V; v++) {
        let s = logits[base + v] + this.bo[v];
        const row = v * J;
        for (let i = 0; i < J; i++) s += this.wo[row + i] * h[i];
        if (v === 0) s -= this.penalty;
        if (s > top) { top = s; best = v; }
      }
      if (picks) picks[t] = best;
      if (best && best !== prev) {
        out.push(best);
        last = last.slice(1).concat(best);
        d = this.context(last);
      }
      prev = best;
    }
    return out;
  }
}

// The normal reading of the same logits, for a side-by-side view.
export function readNormal(logits, steps, penalty = 0.5, V = 256) {
  const out = [];
  let prev = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0, top = -Infinity;
    for (let v = 0; v < V; v++) {
      const s = logits[t * V + v] - (v === 0 ? penalty : 0);
      if (s > top) { top = s; best = v; }
    }
    if (best && best !== prev) out.push(best);
    prev = best;
  }
  return out;
}
