"""Does the word-context table give what KenLM gives on the n-gram it was made from?

  python check_table.py TABLE.bin KENLM.bin [VECTORS.jsonl] [WALKS]

KENLM.bin: build_binary (no quantisation) of the ARPA file that `build_table.py make --arpa` wrote beside the table.
Random walks are taken through the table: from the start of a sentence or from no words, each next word a stored
continuation of the words before, any word of the table, or a word the table lacks. For every step the table's
score (units / scale) is compared with KenLM's log10 P(word | words before) - log10 P(word). A table score is one
rounded number or the sum of two, so the two must agree to within one unit. VECTORS.jsonl receives the walks and
the table's scores, for other implementations to check themselves against.
"""
import json
import random
import sys

import kenlm

from table import WordContext


def main(table_path, model_path, vectors=None, walks=200000):
    t, m = WordContext(table_path), kenlm.Model(model_path)
    rng = random.Random(20261211)
    null, state, out = kenlm.State(), kenlm.State(), kenlm.State()
    m.NullContextWrite(null)
    alone = {}
    worst, kinds, steps, over = 0.0, {"triple": 0, "pair": 0, "leaf": 0, "backoff": 0, "missing": 0}, 0, 0
    dest = open(vectors, "w") if vectors else None
    for walk in range(int(walks)):
        start = rng.random() < 0.5
        if start:
            m.BeginSentenceWrite(state)
            w, p = t.bos, -1
        else:
            m.NullContextWrite(state)
            w, p = -1, -1
        words, scores = [], []
        for _ in range(rng.randint(1, 10)):
            r = rng.random()
            if p >= 0 and r < 0.45 and t.triple_first[p + 1] > t.triple_first[p]:
                x = t.triple_word[rng.randrange(t.triple_first[p], t.triple_first[p + 1])]
            elif w >= 0 and r < 0.75 and t.pair_first[w + 1] > t.pair_first[w]:
                x = t.pair_word[rng.randrange(t.pair_first[w], t.pair_first[w + 1])]
            elif w >= 0 and r < 0.85 and t.leaf_first[w + 1] > t.leaf_first[w]:
                x = t.leaf_word[rng.randrange(t.leaf_first[w], t.leaf_first[w + 1])]
            elif r < 0.96:
                x = rng.randrange(t.words)
            else:
                x = -1
            if x == t.bos:
                continue
            word = t.word(x) if x >= 0 else "qzx" + "abcdefgh"[rng.randrange(8)] + "qq"
            if x < 0 and t.id(word) >= 0:
                continue
            if x >= 0 and t.id(word) != x:
                raise SystemExit("the table does not find its own word " + word)
            if word not in alone:
                alone[word] = m.BaseScore(null, word, out)
            reference = m.BaseScore(state, word, out) - alone[word]
            state, out = out, state
            # which entry answers, for the report
            kind = "missing"
            if x >= 0:
                if p >= 0 and x in t.triple_word[t.triple_first[p]:t.triple_first[p + 1]]:
                    kind = "triple"
                elif w >= 0 and x in t.pair_word[t.pair_first[w]:t.pair_first[w + 1]]:
                    kind = "pair"
                elif w >= 0 and x in t.leaf_word[t.leaf_first[w]:t.leaf_first[w + 1]]:
                    kind = "leaf"
                else:
                    kind = "backoff"
            units, w, p = t.score(w, p, x)
            gap = abs(units / t.scale - reference) * t.scale
            worst = max(worst, gap)
            over += gap > 1.0001
            kinds[kind] += 1
            steps += 1
            words.append(word)
            scores.append(units)
        if dest and walk < 20000:
            dest.write(json.dumps({"start": start, "words": words, "units": scores}) + "\n")
    report = dict(walks=int(walks), steps=steps, answered_by=kinds, worst_gap_in_units=round(worst, 4), steps_over_one_unit=over,
                  unit_in_log10=1 / t.scale, table=dict(words=t.words, pairs=t.pairs, leaves=t.leaves, triples=t.triples))
    print(json.dumps(report))
    if over:
        raise SystemExit("the table and KenLM disagree")


if __name__ == "__main__":
    main(*sys.argv[1:])
