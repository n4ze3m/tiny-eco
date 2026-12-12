// The word-context table of a model bundle (context.bin), in plain JavaScript (no dependencies).
//
// The table is fixed data, not learned weights. For a word and the two words before it, it gives how much likelier
// the word is there than on its own: log10 P(word | two words before) - log10 P(word), as a whole number of units
// (table.scale units are one log10). Layout and lookup are written down in context/FORMAT.md.
//
//   const table = new WordContext(arrayBuffer);   // the file's bytes; they are used where they are
//   let w = table.bos, p = -1;                    // the start of a sentence; (-1, -1) is "no words before"
//   const units = table.score(w, p, table.id("hello"));
//   w = table.w; p = table.p;                     // the state after that word
const MAGIC = "ECOCTX01";

export class WordContext {
  constructor(buffer) {
    if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) throw new Error("The word-context table needs a little-endian machine");
    const view = new DataView(buffer);
    for (let i = 0; i < 8; i++) if (view.getUint8(i) !== MAGIC.charCodeAt(i)) throw new Error("Not a word-context table");
    const u = (at) => view.getUint32(at, true);
    if (u(8) !== 1 || u(96) !== buffer.byteLength) throw new Error("Unreadable word-context table");
    const V = this.words = u(12), A = this.pairs = u(16), L = this.leaves = u(20), T = this.triples = u(24);
    this.bos = u(28);
    this.scale = u(32);
    this.bias = u(36);
    const at = (i) => u(40 + 4 * i);
    this.wordEnd = new Uint32Array(buffer, at(0), V);
    this.text = new Uint8Array(buffer, at(1), u(92));
    this.pairFirst = new Uint32Array(buffer, at(2), V + 1);
    this.leafFirst = new Uint32Array(buffer, at(3), V + 1);
    this.wordBack = new Uint8Array(buffer, at(4), V);
    this.pairWord = new Uint16Array(buffer, at(5), A);
    this.pairScore = new Uint8Array(buffer, at(6), A);
    this.pairBack = new Uint8Array(buffer, at(7), A);
    this.tripleFirst = new Uint32Array(buffer, at(8), A + 1);
    this.leafWord = new Uint16Array(buffer, at(9), L);
    this.leafScore = new Uint8Array(buffer, at(10), L);
    this.tripleWord = new Uint16Array(buffer, at(11), T);
    this.tripleScore = new Uint8Array(buffer, at(12), T);
    this.w = -1;  // the state after the last score()
    this.p = -1;
  }

  // The table's id of a word (its letters, lower case, without the word mark), or -1.
  id(word) {
    const { text, wordEnd } = this, n = word.length;
    let low = 0, high = this.words;
    while (low < high) {
      const mid = (low + high) >> 1, start = mid ? wordEnd[mid - 1] : 0, size = wordEnd[mid] - start;
      let order = 0;
      for (let i = 0; i < size && i < n && !order; i++) order = text[start + i] - word.charCodeAt(i);
      if (!order) order = size - n;
      if (order < 0) low = mid + 1;
      else if (order > 0) high = mid;
      else return mid;
    }
    return -1;
  }

  // Word x (an id, or -1 for a word the table lacks) after the state (w: the word before or -1, p: the pair of
  // the two words before or -1). Returns the score in units and leaves the state after x in this.w and this.p.
  score(w, p, x) {
    const bias = this.bias, back = p >= 0 ? this.pairBack[p] - bias : 0;
    if (x < 0) {
      this.w = this.p = -1;
      return back + (w >= 0 ? this.wordBack[w] - bias : 0);
    }
    let q = -1, lower = 0;
    if (w >= 0) {
      q = find(this.pairWord, this.pairFirst[w], this.pairFirst[w + 1], x);
      if (q >= 0) lower = this.pairScore[q] - bias;
      else {
        const leaf = find(this.leafWord, this.leafFirst[w], this.leafFirst[w + 1], x);
        lower = (leaf >= 0 ? this.leafScore[leaf] : this.wordBack[w]) - bias;
      }
    }
    this.w = x;
    this.p = q;
    if (p >= 0) {
      const t = find(this.tripleWord, this.tripleFirst[p], this.tripleFirst[p + 1], x);
      if (t >= 0) return this.tripleScore[t] - bias;
    }
    return back + lower;
  }
}

// Index of x in words[low..high) (ascending), or -1.
function find(words, low, high, x) {
  const end = high;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (words[mid] < x) low = mid + 1;
    else high = mid;
  }
  return low < end && words[low] === x ? low : -1;
}
