# The word-context table (`context.bin`)

One file of fixed data among the model files, beside the word list. It is not learned weights. For a word and the
two words before it, it stores how much likelier the word is there than on its own:

    score = log10 P(word | two words before) - log10 P(word)

as a whole number of units, 16 units to one log10. The reader adds this score to a candidate when the candidate
finishes a word. Nothing else is needed at run time: no n-gram library, no Python, no decompression. The file is
used where it lies in memory.

This page is the whole contract: the file layout, the lookup, and how the reader uses the result. A port is right
when it reproduces `vectors/lookups.jsonl` (lookups) and `vectors/readings/` (encoder output in, text out).

## 1. File layout

All integers are little-endian. `u8`, `u16`, `u32` are unsigned.

Header, 128 bytes:

| Offset | Type | Field |
|---|---|---|
| 0 | 8 bytes | the letters `ECOCTX01` |
| 8 | u32 | version, 1 |
| 12 | u32 | `V`, number of words |
| 16 | u32 | `A`, number of pairs that have triples ("pairs") |
| 20 | u32 | `L`, number of pairs without triples ("leaves") |
| 24 | u32 | `T`, number of triples |
| 28 | u32 | `bos`, the id of the sentence-start mark `<s>` |
| 32 | u32 | `scale`, units per log10 (16) |
| 36 | u32 | `bias` (128): a stored score byte `b` means `b - bias` units |
| 40 | 13 × u32 | the byte offset of each array below, in the order of the table |
| 92 | u32 | `W`, bytes of word text |
| 96 | u32 | size of the whole file in bytes |
| 100 | 28 bytes | zero |

Arrays. Each starts at a multiple of 4 bytes; the gaps are zero.

| # | Name | Type and length | Meaning |
|---|---|---|---|
| 0 | `word_end` | u32 × V | word `i` is the bytes `text[word_end[i-1] .. word_end[i])`, with `word_end[-1] = 0` |
| 1 | `text` | u8 × W | the words one after another: lower-case `a`–`z` and `'`, and the mark `<s>` |
| 2 | `pair_first` | u32 × (V+1) | the pairs whose first word is `i` are `pair_first[i] .. pair_first[i+1]` |
| 3 | `leaf_first` | u32 × (V+1) | the leaves whose first word is `i` are `leaf_first[i] .. leaf_first[i+1]` |
| 4 | `word_back` | u8 × V | backoff score of word `i` |
| 5 | `pair_word` | u16 × A | second word of the pair; ascending inside one first word |
| 6 | `pair_score` | u8 × A | score of the second word after the first |
| 7 | `pair_back` | u8 × A | backoff score of the pair |
| 8 | `triple_first` | u32 × (A+1) | the triples that begin with pair `j` are `triple_first[j] .. triple_first[j+1]` |
| 9 | `leaf_word` | u16 × L | second word of the leaf; ascending inside one first word |
| 10 | `leaf_score` | u8 × L | score of the second word after the first |
| 11 | `triple_word` | u16 × T | third word; ascending inside one pair |
| 12 | `triple_score` | u8 × T | score of the third word after the first two |

Words are in ascending byte order, and a word's id is its place in that order, so a word is found by binary search
over `word_end` and `text`. The mark `<s>` is a word of the table like any other; text never contains it.

A pair is stored either as a pair (8 bytes: it has triples and a backoff) or as a leaf (3 bytes: it has neither).
A triple is 3 bytes. A word is 13 bytes and its letters.

## 2. Lookup

The state is two integers: `w`, the id of the word before (or −1), and `p`, the index in the pair arrays of the
two words before (or −1). At the start of a sentence the state is `(bos, −1)`. With no words before it is
`(−1, −1)`. `find(array, from, to, x)` is the index of `x` in `array[from .. to)`, or −1 (binary search).
`S(b) = b − bias`.

    score(w, p, x):                      # x: id of the next word, or −1 if the table lacks the word
        back = p >= 0 ? S(pair_back[p]) : 0
        if x < 0:
            result = back + (w >= 0 ? S(word_back[w]) : 0)
            next state = (−1, −1)
            return result
        q = −1
        lower = 0
        if w >= 0:
            q = find(pair_word, pair_first[w], pair_first[w+1], x)
            if q >= 0:
                lower = S(pair_score[q])
            else:
                l = find(leaf_word, leaf_first[w], leaf_first[w+1], x)
                lower = l >= 0 ? S(leaf_score[l]) : S(word_back[w])
        next state = (x, q)
        if p >= 0:
            t = find(triple_word, triple_first[p], triple_first[p+1], x)
            if t >= 0: return S(triple_score[t])
        return back + lower

The result is an integer, so two implementations cannot disagree. This is the backoff rule of an ARPA n-gram with
the word's own probability taken out: a stored triple answers alone; otherwise the pair's backoff is added to the
score of the shorter context, and so on down. Against KenLM on the n-gram the table was made from, the result is
within one unit (`context/check_table.py`: a result is one rounded number or the sum of two).

## 3. How the reader uses it

The reader is the model's prefix search (`js/live_prefix.mjs`). With the table on it keeps `width` candidates instead of
three. Each candidate (a sequence of pieces) carries, beside what the search already keeps:

- `units`: the sum of the table scores of its finished words (integer)
- `count`: how many words it has finished (integer)
- `off`: how many of those are not on the model's word list (integer)
- the table state `(w, p)` after its finished words
- `open`: the letters of the word it is writing, and whether they still begin a word of the model's word list

When a candidate is extended by a piece that begins a word, the open word is finished first:

    units += score(w, p, id of the open word in the table, or −1)       (w, p) = next state
    count += 1
    off   += 1 if the open word is not on the model's word list

and the new piece's letters become the open word. Any other piece adds its letters to the open word. A candidate
with no open letters finishes nothing.

With the settings of the `context` card of `model.json` (`weight`, `word_cost`, `unlisted`, `partial`, `width`,
`prune`), all arithmetic in IEEE doubles, in this order:

    unit    = weight * ln(10) / scale
    penalty = weight * ln(10) * unlisted
    rank    = unit * units + word_cost * count + penalty * off
    if open is not empty and begins no word of the word list:
        rank = rank + partial * max(1, letters(open) / 6)
    key     = ln(share) + rank

`share` is the candidate's probability mass after the frame (blank-ending plus piece-ending), as in the search
without the table. After every frame the candidates are sorted by `key`, highest first, ties in the order they
were created in that frame; the first `width` are kept, then, from the end, any whose `key` is more than `prune`
below the best. The kept masses are divided by the best candidate's mass, as before.

At the end of a file piece every kept candidate finishes its open word, and the winner is the one with the
highest `ln(share) + unit * units + word_cost * count + penalty * off` (no `partial` term); of two equal ones, the
one that stands earlier in the kept order. The rest of file reading (the frame alignment of the winner, the
word-list check of each word) is unchanged.

Where the words before come from:

- A file piece starts a sentence: state `(bos, −1)`, nothing open.
- A live pass reads the frames after the committed ones. Live captions keep the last 24 committed pieces (every
  piece that was written, the unknown-piece mark included). If there are fewer than 24, the state starts at
  `(bos, −1)`; if there are 24, older ones were dropped, so it starts at `(−1, −1)` and pieces before the first
  word start are skipped. The unknown-piece mark has no letters and is passed over. The words in those pieces are
  scored in order to reach the state (their scores are not added: every candidate shares them), and the letters
  after the last word start are the open word. A live pass leaves the last word open, except the final pass when
  the audio ends, which finishes it as a file piece does.
- After audio that no pass read (the reader fell behind and frames were lost), the kept pieces are not used: the
  state starts at `(bos, −1)` with nothing open.

With the table off the reader is the model's three-candidate search, unchanged.

## 4. Where the numbers come from

`context/build_table.py` makes the file from a 3-gram ARPA file (KenLM `lmplz`). It keeps the n-gram words that
are on the model's word list (at most 65,534, so an id fits 16 bits), keeps the pairs and triples that add most
per byte, recomputes the backoffs so that the kept entries are a probability distribution again, and rounds every
score to 1/16 log10. What an entry adds is its occurrences in the n-gram's text times the square of the change of
score it makes (`--power 2`): a change of a step or two almost never decides a word, so such entries must not buy
their place by number alone. The text behind the shipped table, and the command that made it, are recorded in
`context/SOURCES.md`.
