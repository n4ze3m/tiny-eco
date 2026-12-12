"""Turn a Parquet speech dataset (columns: text, audio bytes, optional id and split) into log-mel features.

  python train/prepare.py --parquet my_data/ --out feats --name mine [--stats]

Rows whose split is "test" go to NAME-test; everything else goes to NAME. Text is normalised to the model's
target form (lower-case letters, apostrophes, spaces); rows that cannot be normalised are skipped.
--stats also writes stats.json, the mean and spread of every log-mel band, which a model trained from scratch
needs. To continue from the released weights, leave it out: the trainers take the released values.
"""
import argparse
import io
import json
import sys
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eco.features import SAMPLE_RATE, log_mel
from tiny_eco.text import normalise_text


def rows(files):
    for path in files:
        pf = pq.ParquetFile(path)
        cols = [c for c in ("id", "text", "split", "audio") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                yield row.get("id", ""), row["text"], row.get("split") or "train", row["audio"]["bytes"]


def work(job):
    uid, text, split, blob = job
    target = normalise_text(text)
    if target is None:
        return uid, None, split, None
    wave, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return uid, target, split, log_mel(wave).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True, help="files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stats", action="store_true", help="write stats.json from the training rows")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.parquet):
        files += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = {"train": args.name, "test": f"{args.name}-test"}
    handles = {k: open(out / f"{v}.mel.f16", "wb") for k, v in names.items()}
    index = {k: [] for k in names}
    offset = {k: 0 for k in names}
    skipped = 0
    total, total_sq, count = np.zeros(80), np.zeros(80), 0
    with Pool(args.workers) as pool:
        for uid, text, split, mel in pool.imap(work, rows(files), chunksize=8):
            if mel is None:
                skipped += 1
                continue
            key = "test" if split == "test" else "train"
            handles[key].write(mel.tobytes())
            if args.stats and key == "train":
                m = mel.astype(np.float64)
                total, total_sq, count = total + m.sum(0), total_sq + (m**2).sum(0), count + len(m)
            index[key].append({"id": uid, "speed": 1.0, "off": offset[key], "n": len(mel), "text": text})
            offset[key] += len(mel)
    for key, name in names.items():
        handles[key].close()
        (out / f"{name}.index.json").write_text(json.dumps(index[key]))
        print(name, "utterances", len(index[key]), "hours", round(offset[key] / 360000, 2), flush=True)
    if args.stats and count:
        mean = total / count
        (out / "stats.json").write_text(json.dumps({"mean": mean.tolist(), "std": np.sqrt(total_sq / count - mean**2).tolist()}))
    print("skipped", skipped, "rows whose text could not be normalised", flush=True)


if __name__ == "__main__":
    main()
