"""Does the text behind the word-context table share word runs with the seven public test sets?  Counts only.

  .venv/bin/python screen_sources.py PCM_FOLDER OUT.json TEXT [TEXT ...]

PCM_FOLDER holds the test manifests (TAG.json, rows with "text"). Each TEXT is one source of the table's n-gram, one
utterance per line, upper case, letters and apostrophes. A line is flagged when it shares a run of 8 words with a
reference of a set. Nothing but counts is printed or saved."""
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

N = 8
KEEP = re.compile(r"[^a-z' ]+")
RUNS = {}


def clean(text):
    return KEEP.sub(" ", text.lower()).upper().split()


def scan(job):
    path, start, end = job
    lines = flagged_any = 0
    per_set, found = Counter(), set()
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            raw = f.readline()
            if not raw:
                break
            lines += 1
            w = raw.decode("utf8", "replace").split()
            hit = 0
            for i in range(len(w) - N + 1):
                m = RUNS.get(" ".join(w[i:i + N]))
                if m:
                    hit |= m
                    found.add(" ".join(w[i:i + N]))
            if hit:
                flagged_any += 1
                for b in range(len(SETS)):
                    if hit >> b & 1:
                        per_set[SETS[b]] += 1
    return lines, flagged_any, dict(per_set), found


pcm, out = Path(sys.argv[1]), sys.argv[2]
SETS = sorted({p.stem.split("--")[0] for p in pcm.glob("*.json")})
ref_runs = Counter()
for p in sorted(pcm.glob("*.json")):
    bit = 1 << SETS.index(p.stem.split("--")[0])
    for row in json.loads(p.read_bytes()):
        w = clean(row.get("text") or "")
        for i in range(len(w) - N + 1):
            key = " ".join(w[i:i + N])
            RUNS[key] = RUNS.get(key, 0) | bit
for key, m in RUNS.items():
    for b in range(len(SETS)):
        if m >> b & 1:
            ref_runs[SETS[b]] += 1
report = dict(run_length=N, sets=SETS, distinct_reference_runs=dict(ref_runs), sources={})
print("reference runs", dict(ref_runs), flush=True)
for text in sys.argv[3:]:
    size = os.path.getsize(text)
    parts = 16
    jobs = [(text, size * k // parts, size * (k + 1) // parts) for k in range(parts)]
    with Pool(8) as pool:
        got = pool.map(scan, jobs)
    lines = sum(g[0] for g in got)
    per = Counter()
    found = set()
    for g in got:
        per.update(g[2])
        found |= g[3]
    matched = Counter()
    for key in found:
        for b in range(len(SETS)):
            if RUNS[key] >> b & 1:
                matched[SETS[b]] += 1
    report["sources"][Path(text).name] = dict(lines=lines, lines_sharing_a_run=sum(g[1] for g in got), lines_by_set=dict(per),
                                              reference_runs_found=dict(matched))
    print(Path(text).name, report["sources"][Path(text).name], flush=True)
Path(out).write_text(json.dumps(report, indent=1) + "\n")
print("SCREENDONE")
