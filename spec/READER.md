# The tiny-eco reader, written down

This is what a program has to do to turn audio into text with the tiny-eco model files, in enough detail to write it in any
language. The reference is the JavaScript reader in this repository's `js/` folder. The folder `vectors/` holds
inputs with the outputs the reference gives; a reader that gives the same outputs from those files is right.

Only the encoder needs a library (ONNX Runtime, any build). Everything else is arithmetic on arrays.

## 1. The model files

| File | What it is |
|---|---|
| `model.json` | The card: the 256 pieces, where the head's tensors are, and every setting named below |
| `tiny-eco.fp16.onnx` | The encoder. Input `mel` (1 × frames × 80, float32). Outputs `logits` (1 × steps × 256) and `rows` (1 × steps × 160). One step is 40 ms |
| `head.bin` | The head's tensors, little-endian float32. `head.tensors` in the card gives each one's name, shape and offset (counted in floats) |
| `words.tsv.gz` | The word list: gzip of lines `WORD<tab>COUNT`. Stored data, not learned weights |
| `context.bin` | The word-context table. Stored data, not learned weights. Layout and lookup: `context/FORMAT.md` |

Piece 0 is "no sound" (the blank), piece 1 is the unknown piece. A piece that begins with `▁` (U+2581) begins a
word. A piece's letters are the piece without that mark.

## 2. Number rules

These matter because the search compares sums of many small numbers and a different last bit can change a word.

- Sums are binary64 and are added in the order written here. No fused multiply-add.
- Where this text says "stored as float32", round to binary32 at that point.
- `exp`, `log` and `tanh` are the fdlibm routines (`e_exp.c`, `e_log.c`, `s_tanh.c` with `s_expm1.c`). That is what
  JavaScript engines compute. A C library's own versions can differ in the last bit.
- Text lengths and letters are UTF-16 code units. The model's pieces are ASCII apart from the mark, so bytes work.

A reader that breaks these rules still works and will write the same text almost always. The vectors need them.

## 3. Log-mel

16 kHz mono float32. Mirror 200 samples at each end (without repeating the edge sample). Frames of 400 samples
every 160; `frames = 1 + floor(samples / 160)`. For each frame:

1. Multiply by the periodic Hann window `0.5 − 0.5·cos(2πn/400)`, the window stored as float32, the product
   stored as float32.
2. 512-point transform (radix 2, bit-reversed input, twiddles `cos(2πi/512)` and `−sin(2πi/512)`).
3. Power `re² + im²` of bins 0 to 256, stored as float32.
4. 80 triangles on the HTK mel scale from 0 to 8000 Hz (`mel = 2595·log10(1 + f/700)`), weights stored as
   float32, bin k at `k·8000/256` Hz.
5. `log(max(sum stored as float32, 1e-10 stored as float32))`, stored as float32.

Check: `vectors/mel-audio.f32` gives `vectors/mel-expected.f32`, every bit.

## 4. The head

Tensors: `enc` (192 × 160 and bias), `out` (256 × 192 and bias), `flag` (2 × 192), `emb` (256 × 128),
`ctx` (128 × per × 2 and bias, in `groups` groups), `dec` (192 × 128 and bias). **`out.weight` and `out.bias`
are halved once when loaded** (stored as float32).

- **Frame view.** `e[t][i] = enc.bias[i] + Σ_c enc.weight[i][c] · rows[t][c]`, c ascending.
- **Context vector** of the last two pieces written `(a, b)` (0 = nothing yet): for each of the 128 outputs `oc`,
  with `g = floor(oc / (128 / groups))`:
  `s = ctx.bias[oc] + Σ_c Σ_j ctx.weight[oc][c][j] · emb[last[j]][g·per + c]` (c outer, j inner);
  `mixed[oc] = max(s, 0)` stored as float32. Then `d[i] = dec.bias[i] + Σ_c dec.weight[i][c] · mixed[c]`, stored
  as float32.
- **Scores of frame t** for a context vector `d` and a flag (1 when the frame before was a piece, else 0):
  `h[i] = tanh(e[t][i] + d[i] + flag.weight[flag][i])` stored as float32;
  `z[v] = (logits[t][v] + out.bias[v]) + Σ_i out.weight[v][i] · h[i]`, i ascending; then `z[0] −= penalty`.
  Probabilities are `exp(z − max z)` divided by their sum.

`penalty` is `file_reader.blank_penalty` when reading a file and `live_reader.blank_penalty` for live captions.

## 5. The search

One call reads `steps` frames and gives one piece per frame (0 for no sound). It keeps candidates; a candidate is
a sequence of pieces with two numbers, the share of its paths that end in silence and in a piece, and the same two
for its single best path.

Start: one empty candidate with share 1 on "ends in silence" (on "ends in a piece" when a live pass continues
after a piece). Its last two pieces are `(0, 0)`, or the last two committed pieces in a live pass.

For each frame:

1. **Pieces looked at:** 0, then the twelve pieces with the highest `logits[t][v] + out.bias[v]` (v ≥ 1, best
   first, the lower id first among equals), then the last piece of every candidate that is not in yet.
2. For each candidate and each of its two endings with a non-zero share, compute the probabilities of those
   pieces (section 4, over those pieces only). Piece 0 keeps the candidate and ends in silence. A piece equal to
   the candidate's last piece, coming from "ends in a piece", keeps the candidate. Any other piece extends it.
   Shares add; the best path takes the larger product and remembers where it came from. New candidates are kept in
   the order they first appear.
3. **Rank** (stable sort, best first):
   - Without the table: by total share. Keep 3.
   - With the table: by `ln(total share) + rank` (below). Keep `context.width`, then drop from the end every
     candidate more than `context.prune` under the best, but never the best.
4. Divide all shares by the best candidate's total share.

At the end the best candidate wins. With the table, when the audio ends here (a file piece, or the last live
pass), each kept candidate's open word is finished first and the winner is the best of
`ln(total share) + unit·units + word_cost·words + penalty·unlisted`. The answer is the frame-by-frame pieces of
the winner's best path, taken from the ending with the larger best-path value.

### The table's part of the rank

Per candidate: `units` (sum of table scores of its finished words), `words` (how many), `unlisted` (how many are
not on the word list), the table state, and the letters of the word being written with their place in the word
list's tree (−1 once they begin no listed word).

With `unit = weight · ln 10 / scale` and `penalty = weight · ln 10 · unlisted_setting`:

    rank = unit · units + word_cost · words + penalty · unlisted
    if the open word has letters and begins no listed word:  rank += partial · max(1, letters / 6)

A piece that begins a word finishes the word before it: look the word up in the table (`FORMAT.md`), add its
score, move the state. The settings are `context.weight`, `word_cost`, `unlisted`, `partial`, `width`, `prune`.
The first word of a file piece follows the sentence-start state.

## 6. The word list

Read the lines in order. `logp = log(count / total of all counts)`. Build a tree over the letters; a node holds
`word` (logp if the letters so far are a listed word) and `best` (the highest logp reachable below it).

**One word read again with the list** (frames a to b, the two pieces before the word, whether the frame before
was a piece):

1. Leave out frames where the plain probability of no sound, `softmax(logits with logits[0] − penalty)[0]` stored
   as float32, is not below `words.skip_blank`. If none are left there is no reading.
2. Search those frames with full probabilities (section 4, all 256 pieces). A candidate carries its tree node and
   `closed` (the list's score of its finished words) and `lm = closed + alpha · best[node]`. From each candidate
   take the `max_tokens` likeliest new pieces, best first, stopping under `token_min` times the candidate's share.
   A piece that begins a word is allowed only if the word before is complete, and then
   `closed += alpha · word + beta`. A piece that leaves the tree is not allowed. When frames were skipped between
   two used frames, every candidate's "ends in a piece" share moves to "ends in silence".
3. After each frame scale by the best total share; score `ln(share) + lm`; keep those within `words.prune` of the
   best, at most `words.beam` (stable sort).
4. The winner is the best complete word sequence by `ln(share) + closed + alpha · word + beta`.

## 7. Reading a file

Cut audio longer than 30 s: the cut goes in the middle of the quietest 0.2 s window (step 0.05 s) that starts
between 20 s and 29.8 s after the piece's start. A piece shorter than 0.1 s gives no text. For each piece:
log-mel, encoder, search (section 5), then walk the frame pieces and build the text. A word begins at a new piece
with the mark. When a word ends (the next begins, or the audio ends):

- Find its node in the tree. On the list with `word ≥ log(1e−6)`: keep it.
- Take up to `words.margin` silent frames in front of the word along.
- **Not on the list:** read it again (section 6). If that gives nothing, keep the word. If the new reading has at
  most half the letters, compare with the plain greedy reading of the same frames: when the first three or more
  letters agree with the original word and the new reading does not begin with them, read once more with
  `alpha = 0.2, beta = 1` and take that only if it begins with those letters; otherwise keep the first new reading.
- **On the list but rare:** only if the list has a word that differs in exactly one letter and is at least 32
  times as frequent, read again with `alpha = 0.2, beta = 1`; take the result only if it is such a word.

Join the pieces, the mark as a space, single spaces. Join the texts of the pieces of a file with a space.

## 8. Live captions

Audio arrives 0.1 s at a time. Every 0.4 s one pass reads the last 8 s again (the window starts on the 0.4 s
grid). A frame is final 1.2 s after it arrived; at the end everything is final.

- A pass starts the search at the first frame that is not yet final, with the last two final pieces, the flag of
  the last final frame, and with the table the last 24 final pieces (their words give the table state; with 24
  or more the sentence start is unknown and letters before the first word start are dropped).
- Final frames are cut into words. A word is complete when the next word begins in final frames, after 25 silent
  final frames, after 250 frames, or at the end. A complete word that is not on the list is read again
  (section 6) from its own frames with up to `words.margin` silent frames in front; a different listed result
  replaces it. Text that was written is never changed.
- While every frame up to 0.8 s after the last sample above 0.002 is final, no pass runs and the frames that
  come due count as silence.

## 9. Test vectors

`vectors/` was made by `make_vectors.mjs` from speech synthesized from sentences written for this purpose
(three recordings have added noise, so that the table changes the text). `check_vectors.mjs MODEL_FOLDER` replays them
with the reference reader and no encoder.

| File | In | Out |
|---|---|---|
| `lookups.tsv` | `start` or `none` (the state before), a sentence | the table's score of each word, in units |
| `mel-audio.f32` | float32 audio | `mel-expected.f32`, frames × 80 float32 |
| `*.ecv` | audio and the encoder's output for every pass | `readings.json`: text with the table and without it |

An `.ecv` file, little-endian: `ECOVEC01`; uint32 kind (0 file, 1 live), samples, records, V, D; the audio
(float32 × samples); then for each encoder pass in order: uint32 steps, logits (float32 × steps × V), rows
(float32 × steps × D). The reader runs on the audio as usual and takes the next record wherever it would call the
encoder.

The encoder itself is not in the vectors. Two ONNX Runtime builds give slightly different float values, so text
from audio can differ in a rare word between platforms; text from the recorded encoder output must not.
