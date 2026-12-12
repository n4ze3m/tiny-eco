// Captions while the audio is still arriving.
//
// Every `hop` seconds the last `window` seconds are recognised again. A 40 ms frame becomes final once
// `delay` seconds of audio have arrived after it; newer frames are shown too but may still change.
// Windows start on the hop grid, which is also a frame boundary. Greedy decoding after the silence penalty,
// or with `head` the step-by-step reading of the label-context head (head.mjs).
//
// Two things that do not change what a pass reads:
//  - step() always works on the newest audio. If a pass took longer than a hop, the hops that went by in
//    the meantime get no pass of their own.
//  - the silence gate: while nothing but silence is left to read, no pass runs (see quiet()).
//
//  - with a word list (`decoder`): final text is handed out word by word, and a word that is not on the list
//    is decoded again from its own frames with the list (see ListWords). Without one nothing changes.
//  - with a model that carries its own word list (`inside`): the same word by word, but the word is read again
//    by the model's reader with the head's scores (see HeadWords).
//
// Works in a browser worker and in Node. One step() at a time: wait for it before calling the next.

import { SAMPLE_RATE } from "./mel.js";

export const FRAMES_PER_SECOND = 25;
const FRAME_SAMPLES = SAMPLE_RATE / FRAMES_PER_SECOND;

// A sample counts as sound above this level (-54 dB of full scale). A paused or muted tab gives exact zeros.
export const QUIET_PEAK = 0.002;
// The gate may close once every frame up to this long after the last sound is final.
const QUIET_TAIL = 0.8;

/** Text of a growing run of frame ids: repeats collapsed, blank dropped, pieces joined. Gives only what is new. */
export class PieceText {
  constructor(manifest) {
    this.manifest = manifest;
    this.prev = -1;
    this.space = false; // a word boundary is waiting for the next letter
    this.any = false; // some text was written before
  }

  copy() {
    return Object.assign(new PieceText(this.manifest), this);
  }

  /** ids[from..to) follow the frames given so far. Returns the text they add. */
  add(ids, from = 0, to = ids.length) {
    const { blank, unknown, pieces } = this.manifest;
    let out = "";
    for (let i = from; i < to; i++) {
      const id = ids[i];
      if (id === this.prev) continue;
      this.prev = id;
      if (id === blank || id === unknown) continue;
      for (const ch of pieces[id]) {
        if (ch === "▁") {
          this.space = true;
        } else {
          if (this.space && this.any) out += " ";
          this.space = false;
          this.any = true;
          out += ch;
        }
      }
    }
    return out;
  }
}

// With a word list: a word also counts as complete once this many final frames of silence follow it (1 s),
// so the last word before a pause does not wait for the next speaker.
const CLOSE_FRAMES = 25;
// Frames of silence in front of a word that are decoded with it.
const MARGIN = 2;
// A word that never ends is written as it is after this many frames.
const MAX_WORD_FRAMES = 250;

/**
 * Final frames to final text, word by word, for a caption loop with a word list.
 *
 * The frames are cut into words as greedy decoding reads them: a word begins at the frame where a piece
 * with the word marker first shows. A word is complete once the next word has begun in final frames (or
 * after CLOSE_FRAMES of silence, or at the end). A complete word that is on the list is written as it is.
 * One that is not is decoded again from its own frames, with up to MARGIN silent frames in front, by the
 * ListDecoder, which can only write listed words; if that gives nothing the greedy word stays.
 * Text that was handed out is never changed.
 */
export class ListWords {
  constructor(manifest, decoder) {
    this.manifest = manifest;
    this.decoder = decoder;
    this.margin = MARGIN;
    this.ids = []; // final frames not yet written
    this.rows = []; // their scores, null where nobody read the audio
    this.prev = -1; // the frame before them
    this.any = false; // some text was written before
    this.checked = 0; // words decoded again
    this.changed = 0; // of those, the ones that came out different
    this.log = null; // set to [] to keep [greedy word, written word] of every word decoded again (tests)
  }

  /** Adds final frames ids[from..to) with their scores and gives the text of the words they complete. */
  add(ids, from, to, scores, vocab) {
    for (let i = from; i < to; i++) {
      this.ids.push(ids[i]);
      this.rows.push(scores ? scores.slice(i * vocab, (i + 1) * vocab) : null);
    }
    return this.write(false);
  }

  /** Adds silent frames nobody read. */
  addBlank(count) {
    for (let i = 0; i < count; i++) {
      this.ids.push(this.manifest.blank);
      this.rows.push(null);
    }
    return this.write(false);
  }

  /** The audio has ended: every word is complete. */
  flush() {
    return this.write(true);
  }

  /** Text of the frames not yet written followed by frames ids[from..to), which may still change. */
  pending(ids, from, to) {
    const text = new PieceText(this.manifest);
    text.prev = this.prev;
    text.any = this.any;
    return text.add(this.ids) + text.add(ids, from, to);
  }

  starts(id, prev) {
    const { blank, unknown, pieces } = this.manifest;
    return id !== prev && id !== blank && id !== unknown && pieces[id].startsWith("▁");
  }

  write(all) {
    const { blank } = this.manifest;
    const n = this.ids.length;
    const cuts = [0];
    let prev = this.prev;
    let sound = -1; // the last frame that is not silence
    for (let i = 0; i < n; i++) {
      if (i > 0 && this.starts(this.ids[i], prev)) cuts.push(i);
      if (this.ids[i] !== blank) sound = i;
      prev = this.ids[i];
    }
    const last = cuts.at(-1);
    let done = last; // frames before this one belong to complete words
    if (all || n - last > MAX_WORD_FRAMES || sound < last || n - 1 - sound >= CLOSE_FRAMES) done = n;
    let out = "";
    for (let c = 0; c < cuts.length && cuts[c] < done; c++) out += this.word(cuts[c], c + 1 < cuts.length ? cuts[c + 1] : n);
    if (done > 0) {
      // Silent frames at the end stay, as the margin in front of the next word.
      let keep = 0;
      while (keep < this.margin && keep < done && this.ids[done - 1 - keep] === blank) keep++;
      const cut = all ? n : done - keep;
      if (cut > 0) this.drop(cut);
    }
    return out;
  }

  /** Forgets the first `cut` frames. */
  drop(cut) {
    this.prev = this.ids[cut - 1];
    this.ids.splice(0, cut);
    this.rows.splice(0, cut);
  }

  /** True when `word` is on the list. */
  has(word) {
    return this.decoder.lex.has(word);
  }

  /** The word in frames [a, b) decoded again with the list: the listed word or words, "" when it finds none. */
  again(a, b) {
    const { blank, pieces } = this.manifest;
    let from = a;
    while (from > 0 && a - from < this.margin && this.ids[from - 1] === blank) from--;
    const vocab = pieces.length;
    const scores = new Float32Array((b - from) * vocab);
    for (let i = from; i < b; i++) {
      if (this.rows[i]) scores.set(this.rows[i], (i - from) * vocab);
      else scores.fill(-30, (i - from) * vocab, (i - from + 1) * vocab).fill(0, (i - from) * vocab + blank, (i - from) * vocab + blank + 1);
    }
    return this.decoder.decodeLogits(scores, b - from, vocab);
  }

  /** The word in frames [a, b), as it is written. */
  word(a, b) {
    const { blank, unknown, pieces } = this.manifest;
    let prev = a > 0 ? this.ids[a - 1] : this.prev;
    const glued = !this.starts(this.ids[a], prev); // letters that carry on the word before
    let greedy = "";
    for (let i = a; i < b; i++) {
      const id = this.ids[i];
      if (id !== prev && id !== blank && id !== unknown) greedy += pieces[id].replaceAll("▁", "");
      prev = id;
    }
    if (!greedy) return "";
    if (glued) {
      this.any = true;
      return greedy;
    }
    let word = greedy;
    if (!this.has(greedy)) {
      const listed = this.again(a, b);
      this.checked++;
      if (listed && listed !== greedy) {
        word = listed;
        this.changed++;
      }
      this.log?.push([greedy, word]);
    }
    const out = (this.any ? " " : "") + word;
    this.any = true;
    return out;
  }
}

/**
 * ListWords for a model that carries its own word list. `reader` is the model's ListReader (listhead.mjs) and the
 * frames are the head's reading without the list (ListReader.readHead). A complete word that is not on the model's
 * list is read again from its own frames by the reader's search, which is scored with the head's scores and starts
 * from the last pieces the head read before the word (ListReader.readWord). A corrected word does not change how
 * later frames are read.
 */
export class HeadWords extends ListWords {
  constructor(manifest, reader) {
    super(manifest, null);
    this.reader = reader;
    this.margin = reader.margin;
    this.logits = []; // of every frame kept: the model's scores and the encoder's row; null where nobody read the audio
    this.enc = [];
    this.last = new Array(reader.k).fill(0); // the last pieces of the head's reading before the frames kept
    this.priorTail = reader.piecePrior || reader.useContext ? [] : null; // a word-context table needs the words before the frames kept
  }

  /** Adds final frames ids[from..to) with the model's scores (logits) and the encoder's rows of the same pass. */
  add(ids, from, to, logits, rows) {
    const { V, D } = this.reader;
    for (let i = from; i < to; i++) {
      this.ids.push(ids[i]);
      this.logits.push(logits.slice(i * V, (i + 1) * V));
      this.enc.push(rows.slice(i * D, (i + 1) * D));
    }
    return this.write(false);
  }

  addBlank(count) {
    for (let i = 0; i < count; i++) {
      this.ids.push(this.manifest.blank);
      this.logits.push(null);
      this.enc.push(null);
    }
    return this.write(false);
  }

  drop(cut) {
    const { blank } = this.manifest;
    let prev = this.prev;
    for (let i = 0; i < cut; i++) {
      const id = this.ids[i];
      if (id !== prev && id !== blank) {
        this.last = this.last.slice(1).concat(id);
        if (this.priorTail) this.priorTail.push(id);
      }
      prev = id;
    }
    if (this.priorTail?.length > 24) this.priorTail = this.priorTail.slice(-24);
    this.prev = prev;
    this.ids.splice(0, cut);
    this.logits.splice(0, cut);
    this.enc.splice(0, cut);
  }

  has(word) {
    return this.reader.wl.has(word);
  }

  // Head state after all committed frames, including any still buffered inside an unfinished word.
  history(from, missingFrames) {
    const blank = this.manifest.blank;
    let last = this.last;
    let prev = this.prev < 0 ? blank : this.prev;
    const tail = this.priorTail?.slice();
    for (const id of this.ids) {
      if (id !== prev && id !== blank) {
        last = last.slice(1).concat(id);
        if (tail) tail.push(id);
      }
      prev = id;
    }
    const history = { last, prev: missingFrames ? blank : prev, from };
    if (tail) history.priorTail = missingFrames ? [] : tail.slice(-24);
    return history;
  }

  again(a, b) {
    const { blank, pieces } = this.manifest;
    const { V, D } = this.reader;
    let from = a;
    while (from > 0 && a - from < this.margin && this.ids[from - 1] === blank) from--;
    // What the head had read in front of the word: its last pieces, and whether the frame before was a piece.
    let last = this.last;
    let prev = this.prev;
    for (let i = 0; i < a; i++) {
      const id = this.ids[i];
      if (id !== prev && id !== blank) last = last.slice(1).concat(id);
      prev = id;
    }
    const before = from > 0 ? this.ids[from - 1] : this.prev;
    const n = b - from;
    const logits = new Float32Array(n * V);
    const rows = new Float32Array(n * D);
    for (let i = from; i < b; i++) {
      if (this.logits[i]) {
        logits.set(this.logits[i], (i - from) * V);
        rows.set(this.enc[i], (i - from) * D);
      } else {
        logits.fill(-30, (i - from) * V, (i - from + 1) * V); // nobody read this frame: silence
        logits[(i - from) * V + blank] = 0;
      }
    }
    const got = this.reader.readWord(logits, rows, n, last, before !== blank && before >= 0);
    return got ? got.toks.map((k) => pieces[k]).join("").replaceAll("▁", " ").trim() : "";
  }
}

export class LiveCaptions {
  /**
   * recognizer: a Recognizer from eco.js.
   * window, delay, hop: seconds. penalty: silence penalty.
   * gate: skip passes while the audio is silent. record: keep every final frame id in this.finalIds (tests).
   * decoder: an outside word-list decoder; final text then comes word by word and words that are not on
   * its list are decoded again with it (ListWords). Leave out for plain greedy text.
   * head: every pass takes its steps from the recognizer's label-context head (Recognizer.frames). Each pass
   * starts with an empty history.
   * inside: with `head`, for a model that carries its own word list: final text comes word by word and a word
   * that is not on the model's list is read again by the model's reader (HeadWords). `decoder` is then not used.
   */
  constructor(recognizer, { window = 8, delay = 1.2, hop = 0.4, penalty = 0.5, gate = true, record = false, decoder = null, head = false, inside = false, carryHead = false } = {}) {
    this.rec = recognizer;
    this.head = head;
    this.inside = head && inside && !!recognizer.head?.readWord;
    this.window = Math.trunc(window * SAMPLE_RATE);
    this.delay = delay;
    this.hop = Math.trunc(hop * SAMPLE_RATE);
    this.penalty = penalty;
    this.gate = gate;
    this.tail = Math.round(QUIET_TAIL * SAMPLE_RATE);
    this.buffer = new Float32Array(this.window + 4 * this.hop); // audio from sample `offset` on
    this.held = 0; // samples in the buffer
    this.offset = 0;
    this.total = 0; // samples received
    this.tick = 0; // samples covered by the last pass
    this.finalFrames = 0;
    this.pendingFrames = 0;
    this.text = new PieceText(recognizer.manifest); // text of the final frames
    this.words = this.inside ? new HeadWords(recognizer.manifest, recognizer.head) : decoder ? new ListWords(recognizer.manifest, decoder) : null;
    this.carryHead = this.inside && carryHead;
    this.loudEnd = -this.tail; // sample after the last one above QUIET_PEAK
    this.finalIds = record ? [] : null;
  }

  /** Adds 16 kHz samples. Recognises nothing; audio older than any pass can need is dropped here. */
  push(samples) {
    const n = samples.length;
    for (let i = n - 1; i >= 0; i--) {
      if (samples[i] > QUIET_PEAK || samples[i] < -QUIET_PEAK) {
        this.loudEnd = this.total + i + 1;
        break;
      }
    }
    const total = this.total + n;
    const end = total - (total % this.hop);
    const keep = Math.max(this.offset, end - this.window - this.hop);
    const drop = Math.min(this.held, keep - this.offset);
    if (drop > 0) {
      this.buffer.copyWithin(0, drop, this.held);
      this.held -= drop;
    }
    this.offset = keep;
    const skip = Math.max(0, keep - this.total);
    if (this.held + n - skip > this.buffer.length) {
      const bigger = new Float32Array(this.held + n - skip);
      bigger.set(this.buffer.subarray(0, this.held));
      this.buffer = bigger;
    }
    this.buffer.set(skip ? samples.subarray(skip) : samples, this.held);
    this.held += n - skip;
    this.total = total;
  }

  /** True when a hop boundary has been reached that no pass has covered. */
  due() {
    return this.total - (this.total % this.hop) > this.tick;
  }

  /** Nothing but silence is left to read: every frame up to QUIET_TAIL after the last sound is final. */
  quiet() {
    return this.gate && this.finalFrames * FRAME_SAMPLES >= this.loudEnd + this.tail;
  }

  /** x, y: what the word step needs of the pass: its scores and the vocabulary size, or with `inside` the model's scores and the encoder's rows. */
  commit(ids, from, to, x, y) {
    if (this.finalIds) for (let i = from; i < to; i++) this.finalIds.push(ids[i]);
    this.finalFrames += to - from;
    return this.words ? this.words.add(ids, from, to, x, y) : this.text.add(ids, from, to);
  }

  /** Silent final frames nobody read. Gives text only with a word list, when the silence completes a word. */
  commitBlank(count) {
    if (count <= 0) return "";
    if (this.finalIds) for (let i = 0; i < count; i++) this.finalIds.push(this.rec.manifest.blank);
    this.finalFrames += count;
    this.text.prev = this.rec.manifest.blank;
    return this.words ? this.words.addBlank(count) : "";
  }

  /**
   * One pass over the newest audio, if one is due. flush: the audio has ended, make everything final.
   * Returns null when there was nothing to do, else
   * { end, ran, skipped, lost, finalAdd, pending, melMs, modelMs, checked, corrected, listMs }:
   *   finalAdd  text that became final in this pass; it is never taken back
   *   pending   text of the frames after it, which may still change
   *   ran       false when the silence gate skipped the pass
   *   skipped   hop boundaries since the last pass that got no pass of their own
   *   lost      frames that fell out of the window before any pass read them (passes slower than the window)
   *   checked   with a word list: words of this pass that were not on it and were decoded again;
   *             corrected: how many of them came out different; listMs: the time that took
   */
  async step(flush = false) {
    const end = flush ? this.total : this.total - (this.total % this.hop);
    if (flush ? !(this.total > 0 && (this.total > this.tick || this.pendingFrames > 0)) : end <= this.tick) return null;
    const update = { end, ran: false, skipped: Math.max(0, Math.ceil((end - this.tick) / this.hop) - 1), lost: 0, finalAdd: "", pending: "", melMs: 0, modelMs: 0, checked: 0, corrected: 0, listMs: 0 };
    const due = Math.trunc((end / SAMPLE_RATE - this.delay) * FRAMES_PER_SECOND);
    const words = this.words;
    const before = words && [words.checked, words.changed];
    // Word-list time is everything in this pass after the model; it is all synchronous.
    const listed = (started) => {
      if (!words) return update;
      update.checked = words.checked - before[0];
      update.corrected = words.changed - before[1];
      update.listMs = performance.now() - started;
      return update;
    };

    if (this.quiet()) {
      const started = performance.now();
      if (!flush) update.finalAdd = this.commitBlank(due - this.finalFrames);
      else if (words) update.finalAdd = words.flush();
      if (words) update.pending = words.pending([], 0, 0);
      this.pendingFrames = 0;
      this.tick = end;
      return listed(started);
    }

    let start = Math.max(0, end - this.window);
    start -= start % this.hop;
    const first = start / FRAME_SAMPLES;
    // The features are computed before frames() first waits, so audio pushed meanwhile cannot disturb this view.
    const history = this.carryHead ? words.history(Math.max(0, this.finalFrames - first), this.finalFrames < first) : null;
    if (history && this.windowEvidence) {
      history.windowEvidence = this.windowEvidence;
      history.windowStart = first;
    }
    if (this.rec.head) this.rec.head.finishOpen = flush; // a reader with a word-context table finishes its last word when the audio ends
    const { ids, melMs, modelMs, scores, vocab, logits, rows } = await this.rec.frames(this.buffer.subarray(start - this.offset, end - this.offset), this.penalty, !!words && !this.inside, this.head, this.inside, history);
    const started = performance.now();
    update.ran = true;
    update.melMs = melMs;
    update.modelMs = modelMs;
    if (this.finalFrames < first) {
      update.lost = first - this.finalFrames;
      update.finalAdd += this.commitBlank(update.lost);
    }
    const have = this.finalFrames;
    const limit = Math.min(flush ? first + ids.length : Math.max(have, due), first + ids.length);
    if (limit > have) update.finalAdd += this.inside ? this.commit(ids, have - first, limit - first, logits, rows) : this.commit(ids, have - first, limit - first, scores, vocab);
    if (flush && words) update.finalAdd += words.flush();
    const rest = Math.min(Math.max(this.finalFrames - first, 0), ids.length);
    update.pending = words ? words.pending(ids, rest, ids.length) : this.text.copy().add(ids, rest, ids.length);
    this.pendingFrames = ids.length - rest;
    this.tick = end;
    return listed(started);
  }
}
