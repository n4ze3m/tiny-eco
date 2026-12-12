"""Build the word-context table (context.bin) from a 3-gram ARPA file.

The table is fixed data, not learned weights. Layout and lookup: FORMAT.md. Three steps, each kept on disk:

  python build_table.py parse ARPA WORDS.tsv.gz COUNTS.json WORK
      Reads the n-gram. Keeps the 65,534 most frequent of its words that are on the model's word list
      (COUNTS.json: {"WORD": count in the n-gram's text}), and the n-grams made only of those words.
  python build_table.py count WORK TEXT[:WEIGHT] ...
      How often each kept word pair and triple occurs in the n-gram's own text (one upper-case line per utterance).
  python build_table.py make WORK OUT.bin BYTES [--arpa OUT.arpa] [--raw] [--passes N] [--power P] [--word-cost] [--keep-backoffs]
      Writes a table of at most BYTES bytes (0: everything). Entries are kept by what they add per byte:
      occurrences in the text times how far the stored score is from the score the table gives without the entry.
      Backoff scores are then recomputed so that every context's probabilities sum to one again, which also makes
      a pair without triples need no backoff. --raw keeps the n-gram's own backoffs and drops nothing.
      --power P raises the change of score to the power P (the shipped table: 2). --word-cost and --keep-backoffs
      are two other ways of choosing that were measured and not kept.
      --arpa writes the n-gram the table was made from, so that KenLM can be asked the same questions.
"""
import gzip
import json
import struct
import sys
from array import array
from multiprocessing import Pool
from pathlib import Path

import numpy as np

M = 1 << 17          # word ids are packed into one integer with this base
CAP = 65534          # words; with the sentence-start mark every id fits 16 bits
SCALE, BIAS = 16, 128  # a stored byte b means (b - BIAS) / SCALE in log10
MAGIC = b"ECOCTX01"
HEADER = 128
PAIR, LEAF, TRIPLE, WORD = 8, 3, 3, 13  # bytes per entry (a word also has its letters)


def parse(arpa, wordlist, counts_json, work):
    listed = set()
    with gzip.open(wordlist, "rt", encoding="utf8") as f:
        for line in f:
            tab = line.find("\t")
            if tab > 0:
                listed.add(line[:tab])
    counts = json.load(open(counts_json))
    special = {"<unk>", "<s>", "</s>"}
    uni, order, get, bos, words, ranked = {}, 0, None, 0, None, None
    k2, v2, o2, k3, v3, seen = array("q"), array("d"), array("d"), array("q"), array("d"), [0, 0]
    with open(arpa, encoding="utf8") as f:
        for line in f:
            if line.startswith("\\"):
                order = int(line[1]) if line[1].isdigit() else 0
                if order == 2:  # every word is known now
                    ranked = sorted((w for w in uni if w not in special and w.lower() in listed), key=lambda w: (-counts.get(w, 0), w))
                    words = sorted(w.lower() for w in ranked[:CAP])
                    ids = {w.upper(): i for i, w in enumerate(words, 1)}
                    bos = len(words) + 1
                    ids["<s>"] = bos
                    get = ids.get
                continue
            if order == 0 or line == "\n":
                continue
            parts = line.rstrip("\n").split("\t")
            if order == 1:
                uni[parts[1]] = (float(parts[0]), float(parts[2]) if len(parts) > 2 else 0.0)
            elif order == 2:
                seen[0] += 1
                a, b = parts[1].split(" ")
                a, b = get(a, 0), get(b, 0)
                if a and b and b != bos:
                    k2.append(a * M + b)
                    v2.append(float(parts[0]))
                    o2.append(float(parts[2]) if len(parts) > 2 else 0.0)
            else:
                seen[1] += 1
                a, b, c = parts[1].split(" ")
                a, b, c = get(a, 0), get(b, 0), get(c, 0)
                if a and b and c and b != bos and c != bos:
                    k3.append((a * M + b) * M + c)
                    v3.append(float(parts[0]))
    p1 = np.zeros(bos + 1)
    b1 = np.zeros(bos + 1)
    for w, i in ids.items():
        p1[i], b1[i] = uni[w]
    bkey, bp, bbo = np.array(k2, dtype=np.int64), np.array(v2), np.array(o2)
    at = np.argsort(bkey, kind="stable")
    bkey, bp, bbo = bkey[at], bp[at], bbo[at]
    tkey, tp = np.array(k3, dtype=np.int64), np.array(v3)
    at = np.argsort(tkey, kind="stable")
    tkey, tp = tkey[at], tp[at]
    parent = np.minimum(np.searchsorted(bkey, tkey // M), len(bkey) - 1)
    if not np.array_equal(bkey[parent], tkey // M):
        raise SystemExit("a triple's first two words are not a pair of the n-gram")
    Path(work).mkdir(parents=True, exist_ok=True)
    np.savez(Path(work) / "parsed.npz", words=np.array(words), p1=p1, b1=b1, unk=uni["<unk>"][0], end=uni["</s>"][0],
             bkey=bkey, bp=bp, bbo=bbo, tkey=tkey, tp=tp)
    left = 1 - (10 ** p1[1:bos]).sum() - 10 ** uni["</s>"][0]
    print(json.dumps(dict(ngram_words=len(uni), on_model_list=len(ranked), words=len(words), pairs=len(bkey), triples=len(tkey),
                          ngram_pairs=seen[0], ngram_triples=seen[1], probability_outside_the_words=round(float(left), 6))))


class Ids(dict):
    def __missing__(self, key):
        return 0


def count_chunk(job):
    path, start, end, bos = job
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    toks = (b"<s> " + data.replace(b"\n", b" </s> <s> ")).split()
    ids = np.fromiter(map(IDS.__getitem__, toks), dtype=np.int64, count=len(toks))
    a, b, c = ids[:-2], ids[1:-1], ids[2:]
    out = []
    for key, table in (((ids[:-1] * M + ids[1:])[(ids[:-1] > 0) & (ids[1:] > 0) & (ids[1:] != bos)], BKEY),
                       (((a * M + b) * M + c)[(a > 0) & (b > 0) & (c > 0) & (b != bos) & (c != bos)], TKEY)):
        u, n = np.unique(key, return_counts=True)
        at = np.minimum(np.searchsorted(table, u), len(table) - 1)
        hit = table[at] == u
        out.append((at[hit], n[hit]))
    return out, len(toks)


def count(work, sources):
    global IDS, BKEY, TKEY
    d = np.load(Path(work) / "parsed.npz")
    words = [str(w) for w in d["words"]]
    IDS = Ids({w.upper().encode(): i for i, w in enumerate(words, 1)})
    bos = len(words) + 1
    IDS[b"<s>"] = bos
    BKEY, TKEY = d["bkey"], d["tkey"]
    c2 = np.zeros(len(BKEY), dtype=np.int64)
    c3 = np.zeros(len(TKEY), dtype=np.int64)
    seen = {}
    for source in sources:
        path, _, weight = source.partition(":")
        weight = int(weight or 1)
        size, jobs, at = Path(path).stat().st_size, [], 0
        with open(path, "rb") as f:
            while at < size:
                f.seek(min(size, at + (32 << 20)))
                f.readline()
                end = min(size, f.tell())
                jobs.append((path, at, end, bos))
                at = end
        tokens = 0
        with Pool(8) as pool:
            for (two, three), n in pool.imap_unordered(count_chunk, jobs):
                c2[two[0]] += two[1] * weight
                c3[three[0]] += three[1] * weight
                tokens += n
        seen[path] = dict(weight=weight, tokens_with_marks=tokens)
        print(path, seen[path], flush=True)
    np.savez(Path(work) / "counts.npz", c2=c2, c3=c3)
    print(json.dumps(dict(pairs_never_seen=int((c2 == 0).sum()), triples_never_seen=int((c3 == 0).sum()),
                          pair_occurrences=int(c2.sum()), triple_occurrences=int(c3.sum()))))


def load(work):
    d = np.load(Path(work) / "parsed.npz")
    c = np.load(Path(work) / "counts.npz") if (Path(work) / "counts.npz").exists() else None
    g = dict(words=[str(w) for w in d["words"]], p1=d["p1"], b1=d["b1"], unk=float(d["unk"]), end=float(d["end"]),
             bkey=d["bkey"], bp=d["bp"], bbo=d["bbo"], tkey=d["tkey"], tp=d["tp"])
    g["ba"], g["bb"] = g["bkey"] // M, g["bkey"] % M
    g["tb"], g["tc"] = g["tkey"] // M % M, g["tkey"] % M
    g["tpar"] = np.searchsorted(g["bkey"], g["tkey"] // M)
    suffix = g["tb"] * M + g["tc"]
    at = np.minimum(np.searchsorted(g["bkey"], suffix), len(g["bkey"]) - 1)
    g["tsuf"] = np.where(g["bkey"][at] == suffix, at, -1)
    g["c2"], g["c3"] = (c["c2"], c["c3"]) if c is not None else (None, None)
    return g


def renormalise(g, keep2, keep3):
    """Backoffs that make the kept entries a distribution again: (b1 per word id, bo2 per pair)."""
    B, n = len(g["bkey"]), len(g["p1"])
    P1, P2, P3 = 10 ** g["p1"], 10 ** g["bp"], 10 ** g["tp"]
    P1[0] = 0
    top = np.bincount(g["ba"][keep2], weights=P2[keep2], minlength=n)
    low = np.bincount(g["ba"][keep2], weights=P1[g["bb"][keep2]], minlength=n)
    if (top >= 1).any() or (low >= 1).any():
        raise SystemExit("a word's kept pairs take all of the probability")
    b1 = np.log10((1 - top) / (1 - low))
    has = (g["tsuf"] >= 0) & keep2[np.maximum(g["tsuf"], 0)]
    q = np.where(has, P2[np.maximum(g["tsuf"], 0)], 10 ** b1[g["tb"]] * P1[g["tc"]])
    top = np.bincount(g["tpar"][keep3], weights=P3[keep3], minlength=B)
    low = np.bincount(g["tpar"][keep3], weights=q[keep3], minlength=B)
    if (top >= 1).any() or (low >= 1).any():
        raise SystemExit("a pair's kept triples take all of the probability")
    return b1, np.log10((1 - top) / (1 - low))


def choose(g, b1, bo2, keep2, target, power=1.0, word_cost=False):
    """Which pairs and triples to keep within `target` bytes, by occurrences times change of score per byte.

    power: the change of score is raised to this power (2: a few large changes beat many small ones).
    word_cost: a word stays only if what its entries are worth above their own bytes pays for its record.
    """
    B = len(g["bkey"])
    L2 = g["bp"] - g["p1"][g["bb"]]
    L3 = g["tp"] - g["p1"][g["tc"]]
    has = (g["tsuf"] >= 0) & keep2[np.maximum(g["tsuf"], 0)]
    alt3 = bo2[g["tpar"]] + np.where(has, L2[np.maximum(g["tsuf"], 0)], b1[g["tb"]])
    imp3 = g["c3"] * np.abs(L3 - alt3) ** power
    gain2 = np.abs(L2 - b1[g["ba"]]) ** power
    lengths = np.array([0] + [len(w) for w in g["words"]] + [3])
    n = len(lengths)

    def core(theta, allowed):
        ok2 = allowed[g["ba"]] & allowed[g["bb"]]
        k3 = (imp3 >= TRIPLE * theta) & ok2[g["tpar"]] & allowed[g["tc"]]
        kids = np.bincount(g["tpar"][k3], minlength=B)
        worth = np.bincount(g["tpar"][k3], weights=imp3[k3], minlength=B)
        covered = np.bincount(g["tsuf"][k3 & (g["tsuf"] >= 0)], weights=g["c3"][k3 & (g["tsuf"] >= 0)], minlength=B)
        imp2 = np.maximum(g["c2"] - covered, 0) * gain2
        parent = (kids > 0) & (worth >= theta * (PAIR - LEAF + TRIPLE * kids)) & (imp2 + worth >= theta * (PAIR + TRIPLE * kids))
        k2 = (parent | (imp2 >= LEAF * theta)) & ok2
        k3 &= parent[g["tpar"]]
        return k2, k3, parent, imp2

    def select(theta):
        allowed = np.ones(n, dtype=bool)
        for _ in range(4 if word_cost else 1):
            k2, k3, parent, imp2 = core(theta, allowed)
            used = np.zeros(n, dtype=bool)
            used[-1] = True
            for ids in (g["ba"][k2], g["bb"][k2], g["tc"][k3]):
                used[ids] = True
            if not word_cost:
                break
            # What each kept entry is worth above its own bytes, credited to the words it needs.
            kids = np.bincount(g["tpar"][k3], minlength=B)
            worth = np.bincount(g["tpar"][k3], weights=imp3[k3], minlength=B)
            over2 = np.where(parent, imp2 + worth - theta * (PAIR + TRIPLE * kids), imp2 - theta * LEAF)[k2]
            value = np.bincount(g["ba"][k2], weights=over2, minlength=n) + np.bincount(g["bb"][k2], weights=over2, minlength=n) \
                + np.bincount(g["tc"][k3], weights=imp3[k3] - theta * TRIPLE, minlength=n)
            poor = used & (value < theta * (WORD + lengths))
            poor[-1] = False
            if not poor.any():
                break
            allowed &= ~poor
        # 56: the two extra index entries and the triple index's extra entry (12 bytes) and at most 3 bytes of padding after each of 13 sections and the file.
        size = HEADER + 56 + used.sum() * WORD + lengths[used].sum() + parent.sum() * PAIR + (k2 & ~parent).sum() * LEAF + k3.sum() * TRIPLE
        return k2, k3, int(size)

    low, high = 0.0, float(max(imp3.max(), (g["c2"] * gain2).max()) + 1)
    if select(low)[2] <= target:
        return select(low)
    for _ in range(60):
        mid = (low + high) / 2
        if select(mid)[2] <= target:
            high = mid
        else:
            low = mid
    return select(high)


def code(values, what, report):
    q = np.rint(np.asarray(values) * SCALE)
    report[what + "_clamped"] = int(((q < -BIAS) | (q > 255 - BIAS)).sum())
    return (np.clip(q, -BIAS, 255 - BIAS) + BIAS).astype(np.uint8)


def make(work, out, target, arpa=None, raw=False, passes=2, power=1.0, word_cost=False, keep_backoffs=False):
    g = load(work)
    B, T, N = len(g["bkey"]), len(g["tkey"]), len(g["words"])
    bos = N + 1
    keep2, keep3 = np.ones(B, dtype=bool), np.ones(T, dtype=bool)
    b1, bo2 = g["b1"].copy(), g["bbo"].copy()
    report = dict(target=target, raw=raw, power=power, word_cost=word_cost, keep_backoffs=keep_backoffs)
    if not raw:
        if target:
            for _ in range(passes):
                keep2, keep3, _ = choose(g, b1, bo2, keep2, target, power, word_cost)
                if keep_backoffs:  # the n-gram's own backoffs, for words and for pairs that keep triples
                    b1, bo2 = g["b1"].copy(), np.where(np.bincount(g["tpar"][keep3], minlength=B) > 0, g["bbo"], 0.0)
                else:
                    b1, bo2 = renormalise(g, keep2, keep3)
        else:
            b1, bo2 = renormalise(g, keep2, keep3)
    kids = np.bincount(g["tpar"][keep3], minlength=B)
    parent = keep2 & ((kids > 0) | (np.rint(bo2 * SCALE) != 0))
    if not raw and (parent & (kids == 0)).any():
        raise SystemExit("a pair without triples has a backoff")
    leaf = keep2 & ~parent
    # Final ids: the words in use and the sentence-start mark, in byte order.
    used = np.zeros(N + 2, dtype=bool)
    used[bos] = True
    for ids in (g["ba"][keep2], g["bb"][keep2], g["tc"][keep3]):
        used[ids] = True
    if raw or not target:
        used[1:] = True
    names = [None] + g["words"] + ["<s>"]
    order = sorted((i for i in range(1, N + 2) if used[i]), key=lambda i: names[i].encode())
    new = np.full(N + 2, -1, dtype=np.int64)
    new[order] = np.arange(len(order))
    V = len(order)
    pa = np.flatnonzero(parent)
    pa = pa[np.lexsort((new[g["bb"][pa]], new[g["ba"][pa]]))]
    place = np.full(B, -1, dtype=np.int64)
    place[pa] = np.arange(len(pa))
    lf = np.flatnonzero(leaf)
    lf = lf[np.lexsort((new[g["bb"][lf]], new[g["ba"][lf]]))]
    tr = np.flatnonzero(keep3)
    tr = tr[np.lexsort((new[g["tc"][tr]], place[g["tpar"][tr]]))]
    L2 = g["bp"] - g["p1"][g["bb"]]
    L3 = g["tp"] - g["p1"][g["tc"]]
    text = b"".join(names[i].encode() for i in order)
    sections = [
        np.cumsum([len(names[i].encode()) for i in order]).astype("<u4"),
        np.frombuffer(text, dtype=np.uint8),
        np.searchsorted(new[g["ba"][pa]], np.arange(V + 1)).astype("<u4"),
        np.searchsorted(new[g["ba"][lf]], np.arange(V + 1)).astype("<u4"),
        code(b1[order], "word_backoffs", report),
        new[g["bb"][pa]].astype("<u2"),
        code(L2[pa], "pair_scores", report),
        code(bo2[pa], "pair_backoffs", report),
        np.searchsorted(place[g["tpar"][tr]], np.arange(len(pa) + 1)).astype("<u4"),
        new[g["bb"][lf]].astype("<u2"),
        code(L2[lf], "leaf_scores", report),
        new[g["tc"][tr]].astype("<u2"),
        code(L3[tr], "triple_scores", report),
    ]
    offsets, at = [], HEADER
    for s in sections:
        at += -at % 4
        offsets.append(at)
        at += s.nbytes
    total = at + (-at % 4)
    head = MAGIC + struct.pack("<7I", 1, V, len(pa), len(lf), len(tr), int(new[bos]), SCALE) + struct.pack("<I", BIAS) \
        + struct.pack("<13I", *offsets) + struct.pack("<2I", len(text), total)
    head += b"\0" * (HEADER - len(head))
    blob = bytearray(total)
    blob[:HEADER] = head
    for o, s in zip(offsets, sections):
        blob[o:o + s.nbytes] = s.tobytes()
    Path(out).write_bytes(blob)
    report.update(bytes=total, words=V, pairs=len(pa), leaves=len(lf), triples=len(tr),
                  pair_occurrences_kept=round(float(g["c2"][keep2].sum() / max(1, g["c2"].sum())), 4) if g["c2"] is not None else None,
                  triple_occurrences_kept=round(float(g["c3"][keep3].sum() / max(1, g["c3"].sum())), 4) if g["c3"] is not None else None)
    if arpa:
        P1 = 10 ** g["p1"]
        rest = 1 - sum(P1[i] for i in order if i != bos) - 10 ** g["end"] - 10 ** g["unk"]
        with open(arpa, "w") as f:
            f.write(f"\\data\\\nngram 1={V + 2}\nngram 2={len(pa) + len(lf)}\nngram 3={len(tr)}\n\n\\1-grams:\n")
            f.write(f"{np.log10(10 ** g['unk'] + max(rest, 0)):.7f}\t<unk>\t0\n{g['end']:.7f}\t</s>\t0\n")
            for i in order:
                f.write(f"{g['p1'][i]:.7f}\t{names[i]}\t{b1[i]:.7f}\n")
            f.write("\n\\2-grams:\n")
            for i in pa:
                f.write(f"{g['bp'][i]:.7f}\t{names[g['ba'][i]]} {names[g['bb'][i]]}\t{bo2[i]:.7f}\n")
            for i in lf:
                f.write(f"{g['bp'][i]:.7f}\t{names[g['ba'][i]]} {names[g['bb'][i]]}\n")
            f.write("\n\\3-grams:\n")
            for i in tr:
                p = g["tpar"][i]
                f.write(f"{g['tp'][i]:.7f}\t{names[g['ba'][p]]} {names[g['bb'][p]]} {names[g['tc'][i]]}\n")
            f.write("\n\\end\\\n")
    print(json.dumps(report))
    Path(str(out) + ".json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    step, args = sys.argv[1], sys.argv[2:]
    if step == "parse":
        parse(*args)
    elif step == "count":
        count(args[0], args[1:])
    elif step == "make":
        opts = dict(raw="--raw" in args)
        if "--arpa" in args:
            opts["arpa"] = args[args.index("--arpa") + 1]
        if "--passes" in args:
            opts["passes"] = int(args[args.index("--passes") + 1])
        if "--power" in args:
            opts["power"] = float(args[args.index("--power") + 1])
        opts["word_cost"] = "--word-cost" in args
        opts["keep_backoffs"] = "--keep-backoffs" in args
        make(args[0], args[1], int(args[2]), **opts)
    else:
        raise SystemExit(__doc__)
