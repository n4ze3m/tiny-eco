"""Stage 1: train the CTC encoder on prepared log-mel features and report word error rates.

  python train/train_encoder.py --data feats --train NAME [NAME:K ...] --dev DEV --test TEST --out runs/encoder ...

--data holds the sets made by prepare.py, stats.json and (made on the first run if missing) the word pieces
bpe256.model. --init-from continues from a model folder (the released tiny-eco, or the output of a later stage)
or from another run's last.pt; with a model folder its word pieces and feature statistics are used.
Writes last.pt (the averaged weights), ckpt.pt (to resume), results.json, and copies of stats.json and
bpe256.model, so the folder is all the next stage needs. train/README.md has the settings of the released model.
"""
import argparse
import copy
import json
import math
import queue
import random
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eco.augment import augment, edges
from tiny_eco.features import mel_from_u8
from tiny_eco.model import N_MELS, TinyEco, pair_mean
from common import load_start
from tiny_eco.muon import Muon, Pair, is_matrix


TEACHER_DIMS = 256


class Split:
    def __init__(self, data_dir, name, teacher_layers=(), *, mask_teacher_padding=False):
        self.index = json.loads((data_dir / f"{name}.index.json").read_text())
        self.mask_teacher_padding = mask_teacher_padding
        # Features are stored as float16, or for the very large sets as one byte per value.
        self.compact = not (data_dir / f"{name}.mel.f16").exists()
        if self.compact:
            self.mel = np.memmap(data_dir / f"{name}.mel.u8", dtype=np.uint8, mode="r").reshape(-1, N_MELS)
        else:
            self.mel = np.memmap(data_dir / f"{name}.mel.f16", dtype=np.float16, mode="r").reshape(-1, N_MELS)
        # Teacher targets are optional: a set built without them simply takes no part in distillation.
        self.teach = None
        paths = [data_dir / f"{name}.t{layer}.u8" for layer in teacher_layers]
        if paths and all(p.exists() for p in paths):
            self.teach = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, TEACHER_DIMS) for p in paths]

    def rows(self, it):
        part = self.mel[it["off"] : it["off"] + it["n"]]
        return mel_from_u8(part) if self.compact else part

    def batch(self, items):
        n = max(it["n"] for it in items)
        x = np.zeros((len(items), n, N_MELS), np.float16)
        for i, it in enumerate(items):
            x[i, : it["n"]] = self.rows(it)
        return torch.from_numpy(x), torch.tensor([it["n"] for it in items])

    def teacher_rows(self, it):
        if self.teach is None or "tn" not in it:
            return None
        length = it["tn"]
        if self.mask_teacher_padding:
            # Our mel has 1 + samples // 160 frames. The Granite teacher stacks
            # pairs, then drops odd frames at two strides. This also fixes old indexes.
            length = min(length, it["n"] // 8)
        if length == 0:
            return None
        return [t[it["toff"] : it["toff"] + length] for t in self.teach]


class Mix:
    """Several prepared sets used as one. A spec is NAME or NAME:W. W is how often each clip of that set is
    used per pass: 3 repeats it three times, 0.3 uses a fresh random 30% of it on every pass."""

    def __init__(self, data_dir, specs, teacher_layers=(), *, mask_teacher_padding=False):
        self.parts, self.index, self.weights, self.tagged = [], [], [], []
        self.layers = len(teacher_layers)
        for spec in specs:
            name, _, weight = spec.partition(":")
            part = Split(data_dir, name, teacher_layers, mask_teacher_padding=mask_teacher_padding)
            items = [dict(it, src=len(self.parts)) for it in part.index]
            self.tagged.append(items)
            self.weights.append(float(weight or 1))
            self.parts.append(part)
        self.index = self.one_pass()

    def one_pass(self, rng=random):
        """The clips of one pass over the data, with each set's weight applied."""
        chosen = []
        for items, weight in zip(self.tagged, self.weights):
            whole, part = int(weight), weight - int(weight)
            chosen += items * whole
            if part > 0:
                chosen += rng.sample(items, int(round(part * len(items))))
        return chosen

    def batch(self, items):
        n = max(it["n"] for it in items)
        x = np.zeros((len(items), n, N_MELS), np.float16)
        for i, it in enumerate(items):
            x[i, : it["n"]] = self.parts[it["src"]].rows(it)
        return torch.from_numpy(x), torch.tensor([it["n"] for it in items])

    def teacher_batch(self, items):
        """Teacher targets for a batch: (B, frames, layers * dims) uint8 and the frame counts (0 = none)."""
        rows = [self.parts[it["src"]].teacher_rows(it) for it in items]
        longest = max((len(r[0]) for r in rows if r is not None), default=1)
        t = np.full((len(items), longest, self.layers * TEACHER_DIMS), 128, np.uint8)
        tn = np.zeros(len(items), np.int64)
        for i, r in enumerate(rows):
            if r is not None:
                tn[i] = len(r[0])
                t[i, : tn[i]] = np.concatenate(r, axis=1)
        return torch.from_numpy(t), torch.from_numpy(tn)


def length_batches(index, max_frames, shuffle, rng=random):
    order = sorted(index, key=lambda it: it["n"] * (rng.uniform(0.95, 1.05) if shuffle else 1.0))
    batches, cur, longest = [], [], 0
    for it in order:
        longest = max(longest, it["n"])
        if cur and longest * (len(cur) + 1) > max_frames:
            batches.append(cur)
            cur, longest = [], it["n"]
        cur.append(it)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def train_stream(split, sp, max_frames, prefetch=12, threads=4, teacher=False, order_seed=None):
    def batches(rng):
        while True:
            yield from length_batches(split.one_pass(rng), max_frames, shuffle=True, rng=rng)

    def read(items):
        x, n = split.batch(items)
        tokens = [sp.encode(it["text"]) for it in items]
        return (x, n, tokens) + (split.teacher_batch(items) if teacher else ())

    if order_seed is not None:
        # Paired runs consume identical batches even when worker completion order differs.
        order = batches(random.Random(order_seed))
        with ThreadPoolExecutor(max_workers=threads) as executor:
            pending = deque(executor.submit(read, next(order)) for _ in range(prefetch))
            while True:
                batch = pending.popleft().result()
                pending.append(executor.submit(read, next(order)))
                yield batch

    q, plan = queue.Queue(prefetch), queue.Queue(4 * threads)

    def planner():
        for items in batches(random):
            plan.put(items)

    def fill():
        while True:
            q.put(read(plan.get()))

    threading.Thread(target=planner, daemon=True).start()
    for _ in range(threads):
        threading.Thread(target=fill, daemon=True).start()
    while True:
        yield q.get()


def spec_augment(x, lengths, freq_masks=2, freq_width=27, time_masks=10, time_ratio=0.05):
    b, t, m = x.shape
    dev = x.device
    keep = torch.ones(b, t, m, dtype=torch.bool, device=dev)
    bins = torch.arange(m, device=dev)[None, :]
    for _ in range(freq_masks):
        width = torch.randint(0, freq_width + 1, (b, 1), device=dev)
        start = (torch.rand(b, 1, device=dev) * (m - width)).long()
        keep &= ~((bins >= start) & (bins < start + width))[:, None, :]
    frames = torch.arange(t, device=dev)[None, :]
    for _ in range(time_masks):
        width = (torch.rand(b, 1, device=dev) * time_ratio * lengths[:, None]).long()
        start = (torch.rand(b, 1, device=dev) * (lengths[:, None] - width)).long()
        keep &= ~((frames >= start) & (frames < start + width))[:, :, None]
    return x * keep


def normalise(x, lengths, mean, std):
    x = (x.float() - mean) / std
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    return x * valid[:, :, None]


def short_turn_loss(model, split, sp, mean, std, seed):
    # Draw real, unpadded recordings from the supplemental training set. The draw
    # depends on the global step so a resumed job uses the same clips at that step.
    items = random.Random(seed).sample(split.index, min(64, len(split.index)))
    x, lengths = split.batch(items)
    device = mean.device
    x, lengths = x.to(device), lengths.to(device)
    tokens = [sp.encode(it["text"]) for it in items]
    target_lengths = torch.tensor([len(ids) for ids in tokens])
    targets = torch.tensor([t for ids in tokens for t in ids], device=device, dtype=torch.long)
    # Keep gradients, but use the decode path. A batch of only very short clips
    # should not update the running BatchNorm mean and variance of the main mix.
    training = model.training
    model.eval()
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(normalise(x, lengths, mean, std), lengths)
    finally:
        model.train(training)
    logp = logits.float().log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(logp, targets, model.output_lengths(lengths).cpu(), target_lengths, blank=0)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, split, sp, mean, std, device, max_frames=120000, examples=0, chunk=None):
    model.eval()
    errors = words = 0
    shown = []
    for items in length_batches(split.index, max_frames, shuffle=False):
        x, n = split.batch(items)
        x, n = x.to(device), n.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(normalise(x, n, mean, std), n, chunk=chunk)
        best = logits.argmax(-1).cpu()
        out_len = model.output_lengths(n).cpu()
        for i, it in enumerate(items):
            ids = torch.unique_consecutive(best[i, : out_len[i]])
            hyp = sp.decode([t for t in ids.tolist() if t != 0])
            ref = it["text"].split()
            errors += edit_distance(ref, hyp.split())
            words += len(ref)
            if len(shown) < examples:
                shown.append((it["text"], hyp))
    return 100.0 * errors / words, shown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs="+", default=["train-clean-100"], help="set names; NAME:K repeats a set")
    ap.add_argument("--short-turns", help="extra CTC loss on 64 real short turns every 32 steps, from this prepared set")
    ap.add_argument("--dev", nargs="+", default=["dev-clean", "dev-other"])
    ap.add_argument("--test", nargs="+", default=["test-clean", "test-other"])
    ap.add_argument("--minutes", type=float, required=True, help="training time budget")
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--factor", type=int, default=8)
    ap.add_argument("--squeeze", type=int, nargs=2)
    ap.add_argument("--full-rate-middle", action="store_true", help="keep the middle skip and process its blocks at full frame rate")
    ap.add_argument("--kernel", type=int, default=9, help="depthwise conv kernel size")
    ap.add_argument("--inter", type=int, nargs="+", help="layers whose input also feeds the CTC head")
    ap.add_argument("--selfcond", action="store_true", help="feed each intermediate guess back into the model")
    ap.add_argument("--inter-weight", type=float, default=0.3)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--batch-frames", type=int, default=80000)
    ap.add_argument("--loader-threads", type=int, default=4, help="threads reading training batches; raise it when the data is larger than memory")
    ap.add_argument("--ordered-batches", action="store_true", help="load in parallel and deliver batches in seeded order")
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--kd", type=float, default=0.0, help="weight of the teacher feature loss (0 = off)")
    ap.add_argument("--kd-layers", type=int, nargs="+", default=[8, 16], help="teacher layers stored with the data")
    ap.add_argument("--kd-taps", type=int, nargs="+", default=[7, 11], help="our layers whose outputs copy them")
    ap.add_argument("--mask-teacher-padding", action="store_true",
                    help="ignore trailing padded frames in existing Granite 80 ms teacher features")
    ap.add_argument("--muon", action="store_true", help="train the weight matrices with Muon instead of AdamW")
    ap.add_argument("--clip", type=float, default=2.0, help="gradient norm limit")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--time-masks", type=int, default=10)
    ap.add_argument("--branch-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, help="fixed number of steps instead of a time budget")
    ap.add_argument("--stop-at", type=int, help="end early at this step, keeping the schedule of the full run")
    ap.add_argument("--resume", help="checkpoint (ckpt.pt) to continue from")
    ap.add_argument("--cr", type=float, default=0.0, help="weight of the CR-CTC consistency loss (0 = off)")
    ap.add_argument("--time-ratio", type=float, default=0.05, help="largest time mask as a share of the clip")
    ap.add_argument("--augment", action="store_true", help="tempo, reverb, noise and microphone changes on the fly")
    ap.add_argument("--augment-strength", type=float, default=1.0, help="scales how often echo and noise are added")
    ap.add_argument("--tempo-prob", type=float, default=0.6)
    ap.add_argument("--tempo-mode", default="linear", choices=["linear", "bicubic"])
    ap.add_argument("--band-limit", type=float, default=0.0, help="how often a clip is made telephone-like")
    ap.add_argument("--gain-range", type=float, nargs=2, default=[-1.5, 1.5], help="loudness range, natural-log units")
    ap.add_argument("--edges", type=float, default=0.0,
                    help="how often clip edges are cut tight or padded with silence (1.0 = about 60%% of clips per side)")
    ap.add_argument("--share", help="weight sharing pattern, for example 0000111122223333")
    ap.add_argument("--ff-mult", type=float, default=4.0)
    ap.add_argument("--noise", default="noise", help="name of a noise bank in the data folder, used if it exists")
    ap.add_argument("--init-from", help="start from a model folder or a last.pt file (fine-tuning)")
    ap.add_argument("--streaming", action="store_true", help="causal convolutions and random chunked attention")
    ap.add_argument("--chunks", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12], help="chunk sizes in 80 ms frames")
    ap.add_argument("--eval-chunk", type=int, default=4, help="chunk size for the streaming score")
    ap.add_argument("--hard-cuts", action="store_true", help="on every second update, clips start or end in the middle of running speech (needs rapidfuzz)")
    ap.add_argument("--join-clips", action="store_true", help="on every fifth update, the clips of a batch are joined into long ones")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    assert not (args.kd and args.cr), "distillation and the consistency loss are not combined"
    start_from = None
    if args.init_from and Path(args.init_from).is_dir():
        # A model folder brings its own word pieces and feature statistics: the weights only fit those.
        start_from = load_start(args.init_from)
        shutil.copyfile(start_from["pieces"], data / f"bpe{args.vocab}.model")
        (data / "stats.json").write_text(json.dumps({"mean": start_from["mean"].tolist(), "std": start_from["std"].tolist()}))
    train = Mix(data, args.train, args.kd_layers if args.kd else (), mask_teacher_padding=args.mask_teacher_padding)
    sp_path = data / f"bpe{args.vocab}.model"
    if not sp_path.exists():
        texts = sorted({it["text"] for it in train.index})
        (data / "train_text.txt").write_text("\n".join(texts))
        spm.SentencePieceTrainer.train(
            input=str(data / "train_text.txt"),
            model_prefix=str(data / f"bpe{args.vocab}"),
            vocab_size=args.vocab,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
        )
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    short_turns = Split(data, args.short_turns) if args.short_turns else None
    if short_turns is not None:
        if not short_turns.index:
            raise ValueError("short-turn training set is empty")
        if args.factor != 4 or any(not 0 < it["n"] < 50 for it in short_turns.index):
            raise ValueError("--short-turns expects clips below 50 mel frames and a factor-4 encoder")
        for it in short_turns.index:
            ids = sp.encode(it["text"])
            need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if not ids or sp.unk_id() in ids or need > (it["n"] + 3) // 4:
                raise ValueError(f"short-turn training label does not fit clip {it['id']}")
        print(f"extra short-turn loss on {len(short_turns.index)} training clips", flush=True)

    stats = json.loads((data / "stats.json").read_text())
    for name in ("stats.json", f"bpe{args.vocab}.model"):
        shutil.copyfile(data / name, out / name)
    mean = torch.tensor(stats["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(stats["std"], device=device, dtype=torch.float32)

    model = TinyEco(
        args.vocab, args.d, args.layers, args.factor, k=args.kernel, squeeze=args.squeeze, inter=args.inter,
        dropout=args.dropout, branch_scale=args.branch_scale, causal=args.streaming,
        share=args.share, ff_mult=args.ff_mult, selfcond=args.selfcond,
        full_rate_middle=args.full_rate_middle,
    ).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in model.parameters())
    print(f"parameters {params / 1e6:.2f}M  device {device}  train hours {sum(i['n'] for i in train.index) / 360000:.1f}", flush=True)

    kd_heads, kd_weight = None, None
    if args.kd:
        # The teacher has 80 ms frames. Our layers have them in the squeezed middle of a 40 ms model, and
        # outside the squeezed middle of an 80 ms model.
        inside = [bool(args.squeeze and args.squeeze[0] <= t < args.squeeze[1]) for t in args.kd_taps]
        pool_for_teacher = args.full_rate_middle and args.factor == 4
        factors = [args.factor * (2 if reduced and not args.full_rate_middle else 1) for reduced in inside]
        if not pool_for_teacher and any(factor != 8 for factor in factors):
            raise ValueError("the copied layers must align with the teacher's 80 ms frames")
        with_teacher = sum(it["n"] for it in train.index if train.parts[it["src"]].teach is not None and "tn" in it)
        print(f"teacher targets for {100 * with_teacher / sum(it['n'] for it in train.index):.1f}% of the training audio", flush=True)
        kd_heads = torch.nn.ModuleList(torch.nn.Linear(args.d, TEACHER_DIMS) for _ in args.kd_taps).to(device)
        pca = np.load(data / "teacher_pca.npz")
        # Weight each stored direction by how much the teacher varies along it, so distances mean what they
        # meant in the teacher's own space.
        scales = [torch.from_numpy(pca[f"scale{layer}"]).float() for layer in args.kd_layers]
        kd_weight = torch.stack([sc / sc.pow(2).mean().sqrt() for sc in scales]).to(device)
    named = list(model.named_parameters())
    matrices = [p for n, p in named if args.muon and is_matrix(n, p)]
    chosen = {id(p) for p in matrices}
    decay = [p for n, p in named if p.ndim > 1 and id(p) not in chosen]
    no_decay = [p for n, p in named if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )
    # The teacher heads get an optimizer of their own, so a run without them can be continued with them.
    kd_opt = torch.optim.AdamW(kd_heads.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0) if args.kd else None
    if matrices:
        opt = Pair(opt, Muon(matrices, lr=args.lr, weight_decay=args.weight_decay))
        print(f"Muon on {len(matrices)} matrices ({sum(p.numel() for p in matrices) / 1e6:.2f}M parameters)", flush=True)

    bank = None
    if args.augment and (data / f"{args.noise}.mel.f16").exists():
        raw = np.memmap(data / f"{args.noise}.mel.f16", dtype=np.float16, mode="r").reshape(-1, N_MELS)
        bank = torch.exp(torch.from_numpy(np.array(raw)).float().to(device))
        print(f"noise bank {len(bank) / 360000:.1f} hours", flush=True)

    def ctc(logits, out_len, targets, target_len):
        logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        return F.ctc_loss(logp, targets, out_len, target_len, blank=0, zero_infinity=True)

    budget = args.minutes * 60
    total_steps = args.steps
    stream = train_stream(train, sp, args.batch_frames, prefetch=max(12, 2 * args.loader_threads),
                          threads=args.loader_threads, teacher=bool(args.kd),
                          order_seed=args.seed if args.ordered_batches else None)
    log = []
    start = time.time()
    step = 0
    running = 0.0
    kd_running = 0.0
    if args.init_from:
        weights = start_from["encoder"].state_dict() if start_from else torch.load(args.init_from, map_location=device)["model"]
        # Parts the old model did not have (such as the self-conditioning layer) keep their fresh start.
        missing = model.load_state_dict(weights, strict=False)
        assert not missing.unexpected_keys and all(k.startswith("cond.") for k in missing.missing_keys), missing
        ema.load_state_dict(model.state_dict())
        print(f"started from {args.init_from}", flush=True)
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        step, total_steps, log, running = state["step"], state["total_steps"], state["log"], state["running"]
        if kd_heads is not None and "kd_heads" in state:
            kd_heads.load_state_dict(state["kd_heads"])
            kd_opt.load_state_dict(state["kd_opt"])
        if args.steps and args.steps != total_steps:
            # A new length for the rest of the run: the schedule is stretched or shortened to end there.
            print(f"run length changed from {total_steps} to {args.steps} steps", flush=True)
            total_steps = args.steps
        print(f"resumed at step {step} of {total_steps}", flush=True)
    hard_cuts = None
    if args.hard_cuts:
        from tiny_eco.hard_cuts import HardCuts, move_teacher
        hard_cuts = HardCuts(sp, device)
        print(f"hard cuts on every {hard_cuts.period}. update: {hard_cuts.s}", flush=True)
    if args.join_clips:
        from tiny_eco.join_clips import SETTINGS as JOIN_SETTINGS, join
        print(f"joined clips on every {JOIN_SETTINGS['period']}. update: {JOIN_SETTINGS}", flush=True)
    probe_start, probe_step = None, step + 50
    short_sum, short_count = 0.0, 0

    while True:
        step += 1
        if step == probe_step:
            probe_start = time.time()
        if total_steps is None and step == probe_step + 150:
            rate = 150 / (time.time() - probe_start)
            total_steps = max(step + 1, int(step + rate * (budget - (time.time() - start)) * 0.97))
            print(f"speed {rate:.2f} steps/s -> total steps {total_steps}", flush=True)
        if total_steps is None or step < args.warmup:
            lr = args.lr * min(1.0, step / args.warmup)
        else:
            progress = (step - args.warmup) / max(1, total_steps - args.warmup)
            lr = args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))
        for g in opt.param_groups + (kd_opt.param_groups if kd_opt else []):
            g["lr"] = lr

        x, n, tokens, *teach = next(stream)
        x, n = x.to(device, non_blocking=True), n.to(device)
        join_ok, joined = None, False
        if args.join_clips and step % JOIN_SETTINGS["period"] == 0:
            # Before anything else: the clips of this batch become a few long clips.
            x, n, tokens, teach, join_ok, joined = join(x, n, tokens, teach)
        cut_front = None
        if hard_cuts is not None and step % hard_cuts.period == 0:
            # On the clean clip, before any other change: the averaged weights say where the words are.
            x, n, tokens, cut_front, was_cut = hard_cuts(ema, x, n, tokens, mean, std, normalise, long=joined)
            if step % 1000 == 0 or not hard_cuts.reported:
                print(hard_cuts.report(step), flush=True)
        target_len = torch.tensor([len(t) for t in tokens])
        targets = torch.tensor([t for seq in tokens for t in seq], device=device)
        model.train()
        rate = 1.0
        if args.kd:
            target = (teach[0].to(device).float() - 128) / 32
            teach_ok = torch.arange(target.shape[1], device=device)[None, :] < teach[1].to(device)[:, None]
            if join_ok is not None:  # between joined clips there are frames the teacher never saw
                teach_ok = teach_ok & join_ok.to(device)
            if cut_front is not None:
                target, teach_ok = move_teacher(target, teach_ok, n, cut_front, was_cut)
        if args.edges > 0:
            # Before the other changes, so that silence is found in the clean clip and noise covers the new edges.
            x, n, moved = edges(x.float(), n, strength=args.edges)
            if args.kd:  # the teacher's 80 ms frames move with the clip
                source = torch.arange((int(n.max()) + 7) // 8 + 1, device=device)[None, :] - (moved // 8)[:, None]
                inside = (source >= 0) & (source < target.shape[1])
                source = source.clamp(0, target.shape[1] - 1)
                teach_ok = teach_ok.gather(1, source) & inside
                target = target.gather(1, source[:, :, None].expand(-1, -1, target.shape[2]))
        if args.augment:
            x, n, rate = augment(
                x, n, bank, args.augment_strength, tempo_prob=args.tempo_prob, tempo_mode=args.tempo_mode,
                band_prob=args.band_limit, gain_low=args.gain_range[0], gain_high=args.gain_range[1],
                return_rate=True,
            )
        views = 2 if args.cr > 0 else 1
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            base = normalise(x, n, mean, std)
            feats = torch.cat(
                [spec_augment(base, n, time_masks=args.time_masks, time_ratio=args.time_ratio) for _ in range(views)]
            )
            chunk = random.choice(args.chunks) if args.streaming and random.random() < 0.5 else None
            if args.kd:
                logits, inter, tapped = model(feats, n.repeat(views), chunk=chunk, taps=args.kd_taps)
                if pool_for_teacher:
                    # Project the full-rate hidden states onto the existing 80 ms teacher time grid.
                    valid = torch.arange(tapped[0].size(1), device=device)[None, :] < model.output_lengths(n)[:, None]
                    tapped = [pair_mean(t, valid) for t in tapped]
                guesses = [head(t).float() for head, t in zip(kd_heads, tapped)]
            else:
                logits, inter = model(feats, n.repeat(views), chunk=chunk)
        out_len = model.output_lengths(n).cpu()
        all_out, all_targets, all_target_len = out_len.repeat(views), targets.repeat(views), target_len.repeat(views)
        loss = ctc(logits, all_out, all_targets, all_target_len)
        if inter:
            inter_loss = sum(ctc(z, all_out, all_targets, all_target_len) for z in inter) / len(inter)
            loss = (1 - args.inter_weight) * loss + args.inter_weight * inter_loss
        if args.kd:
            if rate != 1.0:
                frames = max(1, int(round(target.shape[1] / rate)))
                target = F.interpolate(target.transpose(1, 2), size=frames, mode="linear", align_corners=False).transpose(1, 2)
                teach_ok = F.interpolate(teach_ok[:, None].float(), size=frames, mode="nearest")[:, 0] > 0.5
            frames = min(target.shape[1], guesses[0].shape[1])
            ours = (out_len.to(device) + 1) // 2 if args.factor == 4 else out_len.to(device)
            valid = teach_ok[:, :frames] & (torch.arange(frames, device=device)[None, :] < ours[:, None])
            kd_loss = 0.0
            for k, guess in enumerate(guesses):
                want = target[:, :frames, k * TEACHER_DIMS : (k + 1) * TEACHER_DIMS] * kd_weight[k]
                got = guess[:, :frames]
                distance = (got - want).abs().mean(-1) + 1 - F.cosine_similarity(got, want, dim=-1)
                kd_loss = kd_loss + (distance * valid).sum() / valid.sum().clamp_min(1) / len(guesses)
            ctc_only = loss.item()
            loss = loss + args.kd * kd_loss
            kd_running = kd_loss.item() if kd_running == 0.0 else 0.98 * kd_running + 0.02 * kd_loss.item()
        if views == 2:
            b = x.shape[0]
            logp = F.log_softmax(logits.float(), dim=-1)
            a, c = logp[:b], logp[b:]
            kl = F.kl_div(a, c.detach(), reduction="none", log_target=True).sum(-1)
            kl = kl + F.kl_div(c, a.detach(), reduction="none", log_target=True).sum(-1)
            valid = torch.arange(logits.shape[1], device=device)[None, :] < out_len.to(device)[:, None]
            loss = loss + args.cr * 0.5 * (kl * valid).sum() / valid.sum()
        if short_turns is not None and step % 32 == 0:
            short_loss = short_turn_loss(model, short_turns, sp, mean, std, args.seed + step)
            loss = loss + 0.5 * short_loss
            short_sum += short_loss.detach().item()
            short_count += 1
        opt.zero_grad(set_to_none=True)
        if kd_opt:
            kd_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if kd_opt:
            kd_opt.step()

        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        shown = ctc_only if args.kd else loss.item()
        running = shown if running == 0.0 else 0.98 * running + 0.02 * shown
        if step % 200 == 0:
            extra = f" teacher {kd_running:.3f}" if args.kd else ""
            print(f"step {step} loss {running:.3f}{extra} lr {lr:.2e} min {(time.time() - start) / 60:.1f}", flush=True)
        done = (total_steps is not None and step >= total_steps) or (args.stop_at is not None and step >= args.stop_at)
        if step % args.eval_every == 0 or done:
            row = {"step": step, "minutes": round((time.time() - start) / 60, 1), "loss": round(running, 3)}
            if short_count:
                row["short_train_ctc"] = round(short_sum / short_count, 3)
                short_sum, short_count = 0.0, 0
            for name in args.dev:
                row[name] = round(evaluate(ema, Split(data, name), sp, mean, std, device)[0], 2)
                if args.streaming:
                    wer = evaluate(ema, Split(data, name), sp, mean, std, device, chunk=args.eval_chunk)[0]
                    row[f"{name}@{args.eval_chunk * 80}ms"] = round(wer, 2)
            log.append(row)
            print(json.dumps(row), flush=True)
            torch.save({"model": ema.state_dict(), "args": vars(args), "step": step}, out / "last.pt")
            state = {
                "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "step": step, "total_steps": total_steps, "log": log, "running": running, "args": vars(args),
            }
            if kd_heads is not None:
                state["kd_heads"], state["kd_opt"] = kd_heads.state_dict(), kd_opt.state_dict()
            torch.save(state, out / "ckpt.tmp")
            (out / "ckpt.tmp").replace(out / "ckpt.pt")
        if done:
            break

    final = {"params_m": round(params / 1e6, 2), "steps": step, "train_minutes": round((time.time() - start) / 60, 1)}
    for name in args.dev + args.test:
        wer, shown = evaluate(ema, Split(data, name), sp, mean, std, device, examples=3)
        final[name] = round(wer, 2)
        if args.streaming:
            wer_s = evaluate(ema, Split(data, name), sp, mean, std, device, chunk=args.eval_chunk)[0]
            final[f"{name}@{args.eval_chunk * 80}ms"] = round(wer_s, 2)
        for ref, hyp in shown:
            print(f"[{name}] ref: {ref}\n[{name}] hyp: {hyp}", flush=True)
    (out / "results.json").write_text(json.dumps({"final": final, "log": log, "args": vars(args)}, indent=1))
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
