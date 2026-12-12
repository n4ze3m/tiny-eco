"""Read the word-context table (context.bin). Layout and lookup: FORMAT.md.

The same lookup as js/word_context.mjs, written apart from it so that each checks the other.

  table = WordContext("context.bin")
  w, p = table.bos, -1                    # the start of a sentence; (-1, -1) is no words before
  units, w, p = table.score(w, p, table.id("hello"))   # units / table.scale is in log10
"""
import struct
from pathlib import Path


def find(words, low, high, x):
    """Index of x in words[low:high] (ascending), or -1."""
    end = high
    while low < high:
        mid = (low + high) >> 1
        if words[mid] < x:
            low = mid + 1
        else:
            high = mid
    return low if low < end and words[low] == x else -1


class WordContext:
    def __init__(self, path):
        d = Path(path).read_bytes()
        if d[:8] != b"ECOCTX01":
            raise ValueError("not a word-context table")
        version, V, A, L, T, self.bos, self.scale, self.bias = struct.unpack_from("<8I", d, 8)
        off = struct.unpack_from("<13I", d, 40)
        text, total = struct.unpack_from("<2I", d, 92)
        if version != 1 or total != len(d):
            raise ValueError("unreadable word-context table")
        m = memoryview(d)
        wide = lambda at, n: m[at:at + 4 * n].cast("I")
        half = lambda at, n: m[at:at + 2 * n].cast("H")
        self.words, self.pairs, self.leaves, self.triples = V, A, L, T
        self.word_end, self.text = wide(off[0], V), d[off[1]:off[1] + text]
        self.pair_first, self.leaf_first, self.word_back = wide(off[2], V + 1), wide(off[3], V + 1), m[off[4]:off[4] + V]
        self.pair_word, self.pair_score, self.pair_back = half(off[5], A), m[off[6]:off[6] + A], m[off[7]:off[7] + A]
        self.triple_first = wide(off[8], A + 1)
        self.leaf_word, self.leaf_score = half(off[9], L), m[off[10]:off[10] + L]
        self.triple_word, self.triple_score = half(off[11], T), m[off[12]:off[12] + T]

    def word(self, i):
        return self.text[self.word_end[i - 1] if i else 0:self.word_end[i]].decode()

    def id(self, word):
        """The table's id of a word, or -1."""
        want, low, high = word.encode(), 0, self.words
        while low < high:
            mid = (low + high) >> 1
            if self.text[self.word_end[mid - 1] if mid else 0:self.word_end[mid]] < want:
                low = mid + 1
            else:
                high = mid
        return low if low < self.words and self.text[self.word_end[low - 1] if low else 0:self.word_end[low]] == want else -1

    def score(self, w, p, x):
        """Word x after the state (w: the word before or -1, p: the pair of the two words before or -1).
        Returns (score in units, w and p after x)."""
        back = (self.pair_back[p] - self.bias if p >= 0 else 0)
        if x < 0:
            return back + (self.word_back[w] - self.bias if w >= 0 else 0), -1, -1
        q, lower = -1, None
        if w >= 0:
            q = find(self.pair_word, self.pair_first[w], self.pair_first[w + 1], x)
            if q >= 0:
                lower = self.pair_score[q] - self.bias
            else:
                leaf = find(self.leaf_word, self.leaf_first[w], self.leaf_first[w + 1], x)
                lower = self.leaf_score[leaf] - self.bias if leaf >= 0 else self.word_back[w] - self.bias
        if p >= 0:
            t = find(self.triple_word, self.triple_first[p], self.triple_first[p + 1], x)
            if t >= 0:
                return self.triple_score[t] - self.bias, x, q
        return back + (0 if lower is None else lower), x, q
