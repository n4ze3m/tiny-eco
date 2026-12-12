// Recognizer: log-mel -> ONNX model -> greedy CTC text. Works in a browser worker and in Node;
// the caller passes in the onnxruntime module.

import { logMel, N_MELS, SAMPLE_RATE } from "./mel.js";
import { ListWords } from "./live.js";

export const MIN_SAMPLES = 1600; // 0.1 s

/**
 * Silence penalty: takes `penalty` off the model's score for "nothing" (the blank) at every step, in place.
 * Above zero the model is less willing to stay silent. Done before decoding, so greedy and word-list
 * decoding both read the changed scores.
 */
export function penalizeBlank(logits, steps, vocab, penalty, blank = 0) {
  if (!penalty) return;
  for (let s = 0; s < steps; s++) logits[s * vocab + blank] -= penalty;
}

/** Best piece per step, repeats collapsed, blank dropped. */
export function greedyIds(logits, steps, vocab, blank = 0) {
  const ids = [];
  let prev = -1;
  for (let s = 0; s < steps; s++) {
    const row = s * vocab;
    let best = 0;
    let top = logits[row];
    for (let v = 1; v < vocab; v++) {
      if (logits[row + v] > top) {
        top = logits[row + v];
        best = v;
      }
    }
    if (best !== prev && best !== blank) ids.push(best);
    prev = best;
  }
  return ids;
}

export function piecesToText(ids, manifest) {
  let joined = "";
  for (const id of ids) if (id !== manifest.unknown) joined += manifest.pieces[id];
  return joined.replaceAll("▁", " ").split(" ").filter(Boolean).join(" ");
}

export class Recognizer {
  constructor(ort, session, manifest, head = null) {
    this.ort = ort;
    this.session = session;
    this.manifest = manifest;
    this.head = head;
  }

  /**
   * model: bytes (Uint8Array) of the ONNX file named in manifest.files.
   * head: a HeadReader from head.mjs for a model whose manifest has a `head` entry, or a ListReader from
   * listhead.mjs for one that also has a `words` entry (the model carries a word list); leave out for none.
   */
  static async create(ort, manifest, model, head = null) {
    const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    return new Recognizer(ort, session, manifest, head);
  }

  /**
   * wave: Float32Array at 16 kHz.
   * decoder: a ListDecoder from lexicon.js to write only listed words; leave out for greedy decoding.
   * penalty: silence penalty, see penalizeBlank; 0 leaves the model's scores as they are.
   * useHead: also read with the label-context head, if the model has one. `text` is then the head's reading,
   * and `normal` and `head` hold both readings of the same scores. The head reads the model's own scores with
   * its fixed no-sound score, whatever `penalty` says. With a word list the list decoder cannot follow the
   * head (the head's scores depend on what was written), so the head's words that are not on the list are
   * decoded again from their own steps on the normal scores, as live captions do (ListWords in live.js).
   * useWords: a head that carries its own word list reads with it (ListReader.read): `head` is then that reading,
   * `words` tells what the list did ({ again: words read again, changes: [word as first read, what is written] }),
   * and `decoder` only changes the normal reading. False reads with the head alone, as a model without a list.
   */
  async transcribe(wave, decoder = null, penalty = 0, useHead = false, useWords = true) {
    const seconds = wave.length / SAMPLE_RATE;
    if (wave.length < MIN_SAMPLES) return { text: "", normal: null, head: null, words: null, seconds, melMs: 0, modelMs: 0, decodeMs: 0, ms: 0 };
    const t0 = performance.now();
    const mel = logMel(wave);
    const t1 = performance.now();
    const input = new this.ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]);
    const { logits, rows } = await this.session.run({ mel: input });
    const [, steps, vocab] = logits.dims;
    const t2 = performance.now();
    const withHead = useHead && !!this.head && !!rows;
    const inside = withHead && useWords && !!this.head.readWord;
    const picks = withHead ? new Int32Array(steps) : null;
    let headIds = null;
    let words = null;
    if (inside) {
      const changes = [];
      const before = this.head.againCalls;
      headIds = this.head.read(logits.data, rows.data, steps, picks, changes);
      words = { again: this.head.againCalls - before, changes };
    } else if (withHead) {
      headIds = this.head.readHead ? this.head.readHead(logits.data, rows.data, steps, picks) : this.head.read(logits.data, rows.data, steps, picks);
    }
    penalizeBlank(logits.data, steps, vocab, penalty, this.manifest.blank);
    const normal = decoder
      ? decoder.decodeLogits(logits.data, steps, vocab)
      : piecesToText(greedyIds(logits.data, steps, vocab, this.manifest.blank), this.manifest);
    let head = null;
    if (withHead && decoder && !inside) {
      const listed = new ListWords(this.manifest, decoder);
      head = listed.add(picks, 0, steps, logits.data, vocab) + listed.flush();
    } else if (withHead) {
      head = piecesToText(headIds, this.manifest);
    }
    const t3 = performance.now();
    return { text: withHead ? head : normal, normal: withHead ? normal : null, head, words, seconds, melMs: t1 - t0, modelMs: t2 - t1, decodeMs: t3 - t2, ms: t3 - t0 };
  }

  /**
   * Best piece of every 40 ms step after the silence penalty, for live.js. wave: Float32Array at 16 kHz.
   * The features are computed before the first wait, so the caller may change `wave` afterwards.
   * scores: also give the model's scores of every step (steps x vocab, after the penalty), for word-list decoding.
   * useHead: the label-context head chooses the piece for each step using its own no-sound score.
   * With a committed history, the head starts at history.from with those previous pieces. By default it
   * starts at the first frame with empty history. `scores` stay the normal ones. A head that carries a
   * word list reads here without it: live.js corrects the words itself, once they are final (HeadWords).
   * raw: also give the model's scores as they are (`logits`) and the encoder's rows (`rows`), which that needs.
   */
  async frames(wave, penalty = 0, scores = false, useHead = false, raw = false, history = null) {
    if (wave.length < MIN_SAMPLES) return { ids: new Int32Array(0), melMs: 0, modelMs: 0, scores: null, vocab: 0, logits: null, rows: null };
    const t0 = performance.now();
    const mel = logMel(wave);
    const t1 = performance.now();
    const { logits, rows } = await this.session.run({ mel: new this.ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]) });
    const [, steps, vocab] = logits.dims;
    const data = logits.data;
    const { blank } = this.manifest;
    const ids = new Int32Array(steps);
    const withHead = useHead && !!this.head && !!rows;
    if (withHead && history && this.head.readHead) {
      const from = Math.min(history.from, steps);
      if (history.windowEvidence) history.windowEvidence.merge(data, rows.data, steps, vocab, this.head.D, history.windowStart, from);
      this.head.readHead(data.subarray(from * vocab), rows.data.subarray(from * this.head.D), steps - from, ids.subarray(from), history);
    } else if (withHead && this.head.readHead) this.head.readHead(data, rows.data, steps, ids);
    else if (withHead) this.head.read(data, rows.data, steps, ids);
    for (let s = 0; s < steps && !withHead; s++) {
      const row = s * vocab;
      let best = -1;
      let top = -Infinity;
      for (let v = 0; v < vocab; v++) {
        const score = v === blank ? data[row + v] - penalty : data[row + v];
        if (score > top) {
          top = score;
          best = v;
        }
      }
      ids[s] = best;
    }
    let kept = null;
    if (scores) {
      kept = Float32Array.from(data);
      penalizeBlank(kept, steps, vocab, penalty, blank);
    }
    return { ids, melMs: t1 - t0, modelMs: performance.now() - t1, scores: kept, vocab, logits: raw ? data : null, rows: raw && rows ? rows.data : null };
  }
}
