// The SIMD lanes accumulate different outputs. Each lane keeps the JavaScript
// reader's input order and binary64 sums. The hidden activations are binary32.
export function exactProjection(reader, module) {
  const { J, D, V } = reader;
  if (J !== 192 || D !== 160 || V !== 256 || typeof reader.probabilities !== "function") return false;

  const kernel = new WebAssembly.Instance(module).exports;
  const memory = kernel.memory.buffer;
  const encoder = new Float64Array(memory, kernel.enc_ptr(), D * J);
  for (let c = 0; c < D; c++) {
    for (let j = 0; j < J; j++) encoder[c * J + j] = reader.we[j * D + c];
  }
  new Float64Array(memory, kernel.bias_ptr(), J).set(reader.be);
  new Float64Array(memory, kernel.out_ptr(), V * J).set(reader.wo);

  const row = new Float32Array(memory, kernel.acoustic_ptr(), D);
  const projected = new Float64Array(memory, kernel.projected_ptr(), J);
  const shortlisted = new Uint32Array(memory, kernel.ids_ptr(), 16);
  const hidden = new Float32Array(memory, kernel.hidden_ptr(), J);
  const scores = new Float64Array(memory, kernel.logits_ptr(), 16);
  const scalarProbabilities = reader.probabilities;
  let previousIds = null;

  reader.project = function (frame) {
    if (frame < this.filled) return;
    row.set(this.rows.subarray(frame * D, (frame + 1) * D));
    kernel.acoustic_projection();
    this.e.set(projected, frame * J);
    this.filled = frame + 1;
  };

  reader.probabilities = function (frame, ids, context, flag) {
    if (ids.length > shortlisted.length || ids[0] !== 0 || this.residualGate) {
      return scalarProbabilities.call(this, frame, ids, context, flag);
    }
    // LivePrefixReader constructs one immutable shortlist per frame. All its
    // surviving hypotheses can reuse the same transposed output weights.
    if (ids !== previousIds) {
      shortlisted.set(ids);
      kernel.gather(ids.length);
      previousIds = ids;
    }
    const at = frame * J;
    for (let j = 0; j < J; j++) {
      hidden[j] = Math.tanh(this.e[at + j] + context[j] + this.fl[flag * J + j]);
    }
    for (let i = 0; i < ids.length; i++) scores[i] = this.logits[frame * V + ids[i]] + this.bo[ids[i]];
    kernel.piece_projection(ids.length);
    scores[0] -= this.penalty;
    let peak = -Infinity;
    for (let i = 0; i < ids.length; i++) peak = Math.max(peak, scores[i]);
    let sum = 0;
    for (let i = 0; i < ids.length; i++) {
      scores[i] = Math.exp(scores[i] - peak);
      sum += scores[i];
    }
    for (let i = 0; i < ids.length; i++) scores[i] /= sum;
    return scores;
  };
  return true;
}

export async function enableFileProjection(reader) {
  try {
    const response = await fetch(new URL("./head_projection.wasm", import.meta.url));
    if (!response.ok) return false;
    return exactProjection(reader, await WebAssembly.compile(await response.arrayBuffer()));
  } catch {
    // A missing kernel or a browser without SIMD uses the reader's scalar methods.
    return false;
  }
}
