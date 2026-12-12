"""Stage 2: train the label-context head on a trained encoder, alone or together with the encoder.

  python train/train_head.py --start runs/encoder --data feats --sets NAME [NAME:WEIGHT ...] --out runs/head --minutes 240
  python train/train_head.py --start runs/head --data feats --sets ... --out runs/joint --train-encoder 2e-5 --cuts 0.3

--start is an encoder run (train_encoder.py) or a model folder; a head it already has is trained further. The
encoder's rows are computed without gradient and only the head learns, with the exact loss
(tiny_eco.head.ctc_context_loss: every alignment brings its own last two pieces). With --train-encoder the encoder
learns too, with a share of the ordinary CTC loss so that the reading without the head stays good; its CTC layer is
kept as it is. Half of the clips of every batch get spectrum masking, half are as stored.

Held back from training: about 1 clip in 100 (the check slice), the clips listed in --skip-ids, clips over 30 s and
clips that cannot be aligned. Every --check-every minutes the check clips are read with the plain CTC reading and
with the head, and the model folder (tiny-eco.pt, bpe256.model) is written to --out.

  --selftest   only the start-up checks on a few batches (loss against the ordinary CTC loss, readers, padding), then exit"""
import argparse
import gzip
import hashlib
import json
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import attention_is_trained, load_start, new_head, save_model  # noqa: E402
from tiny_eco.head import V, HeadReader, ctc_context_loss, ctc_ids, new_parameters, wer_table  # noqa: E402

OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def in_check(clip_id):
    return int(hashlib.sha256(("check:" + str(clip_id)).encode()).hexdigest()[:8], 16) % 100 == 0


class Feats:
    """One prepared set: what is needed of its clip list, and its stored log-mel rows."""

    def __init__(self, folder, spec, sp, out_frames, dropped):
        from tiny_eco.model import N_MELS
        name, _, weight = spec.partition(":")
        self.name, self.weight = name, float(weight or 1)
        rows = json.loads((folder / f"{name}.index.json").read_text())
        f16 = folder / f"{name}.mel.f16"
        self.compact = not f16.exists()
        self.mel = np.memmap(folder / f"{name}.mel.u8" if self.compact else f16, dtype=np.uint8 if self.compact else np.float16, mode="r").reshape(-1, N_MELS)
        tokens = sp.encode([r["text"] for r in rows])
        frames = out_frames(torch.tensor([r["n"] for r in rows])).tolist()
        self.reasons = dict(rows=len(rows), skipped_id=0, too_long=0, cannot_align=0, check_slice=0)
        self.train, self.check = [], []
        for r, ids, t in zip(rows, tokens, frames):
            need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if str(r["id"]) in dropped:
                self.reasons["skipped_id"] += 1
            elif r["n"] > 3000:
                self.reasons["too_long"] += 1
            elif not ids or 0 in ids or t < need or r["n"] < 10:
                self.reasons["cannot_align"] += 1
            elif in_check(r["id"]):
                self.reasons["check_slice"] += 1
                self.check.append((r["off"], r["n"], t, np.asarray(ids, np.int16), r["text"], str(r["id"])))
            else:
                self.train.append((r["off"], r["n"], t, np.asarray(ids, np.int16)))
        self.reasons.update(train=len(self.train), train_hours=round(sum(c[1] for c in self.train) / 360000, 1))

    def rows(self, off, n):
        part = self.mel[off:off + n]
        if self.compact:
            from tiny_eco.features import mel_from_u8
            return mel_from_u8(part)
        return np.asarray(part)


def one_pass(sets, rng):
    """(set number, clip) for one weighted pass, as the trainer's mix does it."""
    chosen = []
    for s, part in enumerate(sets):
        whole, rest = int(part.weight), part.weight - int(part.weight)
        items = [(s, c) for c in part.train]
        chosen += items * whole
        if rest > 0:
            chosen += rng.sample(items, int(round(rest * len(items))))
    return chosen


def plan_batches(items, budget, rng, most=256):
    """Batches of similar length holding at most `budget` lattice cells (clips x frames x pieces + 1)."""
    order = sorted(items, key=lambda it: (it[1][2] // 25, len(it[1][3]) + rng.random()))
    out, cur, tmax, umax = [], [], 0, 0
    for it in order:
        t, u = max(tmax, it[1][2]), max(umax, len(it[1][3]) + 1)
        if cur and (t * u * (len(cur) + 1) > budget or len(cur) >= most):
            out.append(cur)
            cur, t, u = [], it[1][2], len(it[1][3]) + 1
        cur.append(it)
        tmax, umax = t, u
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def collate(sets, batch):
    n = torch.tensor([c[1] for _, c in batch])
    x = np.zeros((len(batch), int(n.max()), sets[0].mel.shape[1]), np.float16)
    ul = torch.tensor([len(c[3]) for _, c in batch])
    y = torch.zeros(len(batch), int(ul.max()), dtype=torch.long)
    for i, (s, c) in enumerate(batch):
        x[i, :c[1]] = sets[s].rows(c[0], c[1])
        y[i, :len(c[3])] = torch.from_numpy(c[3].astype(np.int64))
    return torch.from_numpy(x), n, y, ul


def stream(sets, budget, seed, threads=4, ahead=16):
    """Endless batches, read ahead by a few threads. Yields (x, n, y, ul, clips in the pass, number of the pass)."""
    plan, ready = queue.Queue(ahead * 2), queue.Queue(ahead)

    def planner():
        rng, number = random.Random(seed), 0
        while True:
            items = one_pass(sets, rng)
            number += 1
            for batch in plan_batches(items, budget, rng):
                plan.put((batch, len(items), number))

    def fill():
        while True:
            batch, size, number = plan.get()
            ready.put((*collate(sets, batch), size, number))

    threading.Thread(target=planner, daemon=True).start()
    for _ in range(threads):
        threading.Thread(target=fill, daemon=True).start()
    while True:
        yield ready.get()


def spec_augment(x, lengths, freq_masks=2, freq_width=27, time_masks=5, time_ratio=0.05):
    """The encoder trainer's masking, with five time masks."""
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


@torch.no_grad()
def ctc_path(logp, y, frames, ul):
    """Best CTC path of the labels through the frames, as ctc_path_torch, with the walk over the frames in numpy on the
    CPU: the same walk in torch on the GPU took most of each training step. Returns (B, T) states on the CPU."""
    b, t, _ = logp.shape
    u = y.shape[1]
    s = 2 * u + 1
    ext = torch.zeros(b, s, dtype=torch.long, device=y.device)
    ext[:, 1::2] = y
    em = np.ascontiguousarray(logp.gather(2, ext[:, None, :].expand(b, t, s)).float().permute(1, 0, 2).cpu().numpy())  # (T, B, S)
    yn = y.cpu().numpy()
    blocked = np.ones((b, s), dtype=bool)  # no step over a no-sound state between two equal pieces
    blocked[:, 3::2] = yn[:, 1:] == yn[:, :-1]
    last = frames.long().cpu().numpy() - 1
    ends = {}
    for i, k in enumerate(last):
        ends.setdefault(int(k), []).append(i)
    neg = np.float32(-1e30)
    a = np.full((b, s), neg, dtype=np.float32)
    a[:, 0], a[:, 1] = em[0, :, 0], em[0, :, 1]
    final = a.copy()
    p1, p2 = np.full((b, s), neg, dtype=np.float32), np.full((b, s), neg, dtype=np.float32)
    bps = np.zeros((max(t - 1, 1), b, s), dtype=np.uint8)
    for k in range(1, t):
        p1[:, 1:] = a[:, :-1]
        p2[:, 2:] = a[:, :-2]
        p2[blocked] = neg
        m1 = p1 > a
        best = np.where(m1, p1, a)
        m2 = p2 > best
        bps[k - 1] = np.where(m2, 2, m1)
        a = np.where(m2, p2, best) + em[k]
        if k in ends:
            final[ends[k]] = a[ends[k]]
    rows = np.arange(b)
    end = 2 * ul.long().cpu().numpy()
    state = np.where(final[rows, end] >= final[rows, end - 1], end, end - 1)
    path = np.full((b, t), -1, dtype=np.int64)
    for k in range(t - 1, -1, -1):
        active = k <= last
        path[active, k] = state[active]
        if k:
            state = np.where(active, state - bps[k - 1][rows, state], state)
    return torch.from_numpy(path)


def ctc_path_torch(logp, y, frames, ul):
    """Best CTC path of the labels through the frames. logp (B, T, V). Returns (B, T) states: 2k + 1 is piece k, even is no sound, -1 past the end."""
    b, t, _ = logp.shape
    u = y.shape[1]
    s = 2 * u + 1
    dev = y.device
    ext = torch.zeros(b, s, dtype=torch.long, device=dev)
    ext[:, 1::2] = y
    em = logp.gather(2, ext[:, None, :].expand(b, t, s))
    skip = torch.zeros(b, s, dtype=torch.bool, device=dev)
    skip[:, 3::2] = y[:, 1:] != y[:, :-1]
    neg = -1e30
    a = em.new_full((b, s), neg)
    a[:, 0] = em[:, 0, 0]
    a[:, 1] = em[:, 0, 1]
    final = a.clone()
    last = (frames.long() - 1)[:, None]
    bps = []
    for k in range(1, t):
        p1 = torch.cat([a.new_full((b, 1), neg), a[:, :-1]], 1)
        p2 = torch.cat([a.new_full((b, 2), neg), a[:, :-2]], 1).masked_fill(~skip, neg)
        best, bp = torch.stack([a, p1, p2], 0).max(0)
        a = best + em[:, k]
        bps.append(bp.to(torch.uint8))
        final = torch.where(last == k, a, final)
    end = (2 * ul.long())[:, None]
    state = torch.where(final.gather(1, end) >= final.gather(1, end - 1), end, end - 1)[:, 0]
    path = torch.full((b, t), -1, dtype=torch.long, device=dev)
    rows = torch.arange(b, device=dev)
    for k in range(t - 1, -1, -1):
        active = k <= last[:, 0]
        path[:, k] = torch.where(active, state, path[:, k])
        if k:
            state = torch.where(active, state - bps[k - 1][rows, state].long(), state)
    return path


def cut_batch(x, n, y, ul, path, frames, word_start, rng, share, need_frames):
    """A share of the clips cut between two words (at the start, the end or both), labels cut to match.
    The cut sits midway between the last frame of one word and the first frame of the next, in the best CTC path."""
    path, frames = path.cpu().numpy(), frames.cpu().numpy()
    xs, ys, made = [], [], 0
    for i in range(len(n)):
        u, m = int(ul[i]), int(n[i])
        labels = y[i, :u]
        xi, yi = x[i, :m], labels
        if rng.random() < share and u >= 6:
            p = path[i, :frames[i]]
            idx = np.nonzero(p % 2 == 1)[0]
            pk = p[idx] // 2
            first, lastf = np.full(u, -1), np.full(u, -1)
            first[pk[::-1]] = idx[::-1]
            lastf[pk] = idx
            ks = [k for k in range(1, u) if word_start[int(labels[k])]]
            if ks and (first >= 0).all():
                mode = rng.randrange(3)  # 0 cut the start, 1 cut the end, 2 both
                ka = rng.choice(ks) if mode != 1 else 0
                kb = rng.choice(ks) if mode != 0 else u
                if ka > kb:
                    ka, kb = kb, ka
                at = lambda k: 0 if k == 0 else m if k == u else min(m, 4 * ((int(lastf[k - 1]) + int(first[k]) + 1) // 2))
                ma, mb = at(ka), at(kb)
                if kb - ka >= 3 and mb - ma >= 100 and (ka, kb) != (0, u):
                    part = labels[ka:kb]
                    need = len(part) + int((part[1:] == part[:-1]).sum())
                    if int(need_frames(torch.tensor([mb - ma]))[0]) >= need:
                        xi, yi, made = x[i, ma:mb], part, made + 1
        xs.append(xi)
        ys.append(yi)
    n2, ul2 = torch.tensor([len(v) for v in xs]), torch.tensor([len(v) for v in ys])
    x2 = torch.zeros(len(xs), int(n2.max()), x.shape[2], dtype=x.dtype)
    y2 = torch.zeros(len(ys), int(ul2.max()), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ys)):
        x2[i, :len(a)] = a
        y2[i, :len(b)] = b
    return x2, n2, y2, ul2, made


class Encoder:
    """The encoder of a starting point. rows(x, n) gives the last block's output, the CTC scores' input, and the frame counts."""

    def __init__(self, start, device):
        self.model = start["encoder"].eval().requires_grad_(False).to(device)
        self.mean, self.std = start["mean"].to(device), start["std"].to(device)
        self.grab = {}
        self.model.head.register_forward_pre_hook(lambda module, args: self.grab.__setitem__("x", args[0]))
        self.ctc = (self.model.head.weight.detach().float().clone(), self.model.head.bias.detach().float().clone())
        self.device = device

    def train_all_but_ctc(self):
        """The encoder learns too (--train-encoder). It stays in eval mode: no dropout, batch norm on its stored
        averages, so a clip's rows do not depend on its batch. The CTC layer stays as it is: the head's base scores
        and the plain reading keep using the layer as it was trained in stage 1."""
        self.model.requires_grad_(True)
        self.model.head.requires_grad_(False)
        return [p for p in self.model.parameters() if p.requires_grad]

    @torch.no_grad()
    def rows(self, x, n, masked=None):
        return self.rows_grad(x, n, masked)

    def rows_grad(self, x, n, masked=None):
        x, n = x.to(self.device), n.to(self.device)
        return self.encode_features(self.features(x, n, masked), n)

    def features(self, x, n, masked=None):
        feats = (x.float() - self.mean) / self.std
        feats = feats * (torch.arange(feats.shape[1], device=self.device)[None, :] < n[:, None])[:, :, None]
        if masked is not None:
            feats = torch.where(masked.to(self.device)[:, None, None], spec_augment(feats, n), feats)
        return feats

    def encode_features(self, feats, n):
        self.model(feats, n)
        return self.grab.pop("x").float(), self.model.output_lengths(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="folder with the prepared sets")
    ap.add_argument("--start", required=True, type=Path, help="an encoder run or a model folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", nargs="+", required=True, help="training sets, NAME or NAME:WEIGHT")
    ap.add_argument("--skip-ids", type=Path, help="clip ids to leave out, for example labels known to be wrong (a JSON list, .json or .json.gz)")
    ap.add_argument("--new-head", action="store_true", help="start a fresh head even when --start has one")
    ap.add_argument("--k", type=int, default=2, help="how many written pieces the head sees")
    ap.add_argument("--p", type=int, default=128)
    ap.add_argument("--j", type=int, default=192)
    ap.add_argument("--groups", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=240)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budget", type=int, default=500000, help="largest batch in lattice cells")
    ap.add_argument("--check-every", type=float, default=30, help="minutes")
    ap.add_argument("--check-most", type=int, default=400, help="check clips per set")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cuts", type=float, default=0.0, help="share of the training clips cut between two words")
    ap.add_argument("--train-encoder", type=float, default=0.0, help="learning rate for the encoder; 0 keeps it frozen")
    ap.add_argument("--ctc-weight", type=float, default=0.3, help="with --train-encoder: weight of the ordinary CTC loss, which keeps the reading without the head")
    args = ap.parse_args()

    import sentencepiece as spm
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    dev = torch.device(args.device)
    # A GPU runs convolutions in a lower-precision mode (TF32) unless told otherwise. With it the rows of a clip moved by
    # up to 0.07 with the batch it was in, which fails the padding check below. The head is used on a
    # CPU, so it is trained on rows computed in true 32-bit arithmetic.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_head.log"
    log = log_path.open("a")

    def say(**kw):
        line = json.dumps(kw)
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)

    origin = load_start(args.start)
    if attention_is_trained(origin["attention"]):
        raise SystemExit("this model has trained local attention, which the head reads through: continue it with train_attention.py")
    sp = spm.SentencePieceProcessor(model_file=str(origin["pieces"]))
    enc = Encoder(origin, dev)
    encoder_parameters = sum(p.numel() for p in enc.model.parameters())
    resumed = origin["head"] is not None and not args.new_head
    shape = origin["head_config"] if resumed else dict(k=args.k, p=args.p, j=args.j, groups=args.groups)
    args.k = shape["k"]
    fresh = lambda: new_head(origin, enc.model, **shape).to(dev)
    head = fresh()
    extra = new_parameters(head)
    if resumed:
        head.load_state_dict(origin["head"])
    dropped = set()
    if args.skip_ids:
        raw = args.skip_ids.read_bytes()
        dropped = set(map(str, json.loads(gzip.decompress(raw) if args.skip_ids.suffix == ".gz" else raw)))
    sets = [Feats(args.data, spec, sp, enc.model.output_lengths, dropped) for spec in args.sets]
    say(event="start", head=shape, new_parameters=extra,
        total_parameters=encoder_parameters + extra, device=str(dev), minutes=args.minutes, budget=args.budget, lr=args.lr,
        resumed=resumed, encoder_lr=args.train_encoder, ctc_weight=args.ctc_weight if args.train_encoder else None, skipped_ids=len(dropped), sets={s.name: dict(weight=s.weight, **s.reasons) for s in sets},
        weighted_train_hours=round(sum(s.weight * s.reasons["train_hours"] for s in sets), 1))

    # Check clips: encoder rows once, as stored (no masking).
    check_parts = []
    for s in sets:
        picked = sorted(s.check, key=lambda c: hashlib.sha256(c[5].encode()).hexdigest())[:args.check_most]
        check_parts += [(s, picked[i:i + 32]) for i in range(0, len(picked), 32)]

    def check_rows():
        got = []
        for s, part in check_parts:
            x, n, _, _ = collate([s], [(0, c) for c in part])
            rows, frames = enc.rows(x, n)
            got += [(s.name, c[4], rows[j, :frames[j]].cpu().numpy()) for j, c in enumerate(part)]
        return got

    check = check_rows()
    cw, cb = (v.cpu().numpy() for v in enc.ctc)
    normal = wer_table((s, ref, sp.decode(ctc_ids(x, cw, cb))) for s, ref, x in check)
    say(event="check", step=0, clips=len(check), normal_reading=normal)

    def read_check(penalty):
        reader = HeadReader(head, penalty)
        return wer_table((s, ref, sp.decode(reader.ids(x))) for s, ref, x in check)

    # Start-up checks. They also run at the start of every real run and stop it if something is off.
    small = args.selftest and dev.type == "cpu"  # a CPU self-test keeps its batches small to stay quick
    batches = stream(sets, min(args.budget, 60000) if small else args.budget, args.seed, threads=args.threads)

    def mixed():  # a batch whose clips differ in length, so that the padding check means something
        for _ in range(200):
            got = next(batches)
            if len(got[1]) > 1 and int(got[1].min()) < int(got[1].max()):
                break
        return got

    def padding_gap(x, n):  # the shortest clip's rows alone against its rows in the batch
        short = int(n.argmin())
        rows, frames = enc.rows(x, n)
        alone, alone_frames = enc.rows(x[short:short + 1, :int(n[short])], n[short:short + 1])
        return float((alone[0, :alone_frames[0]] - rows[short, :frames[short]]).abs().max())

    more_gaps = []
    for _ in range(3):  # three more batches than the one below: one batch says too little
        x, n, _, _, _, _ = mixed()
        more_gaps.append(padding_gap(x, n))
    x, n, y, ul, _, _ = mixed()
    short = int(n.argmin())
    rows, frames = enc.rows(x, n)
    y_dev, ul_dev = y.to(dev), ul.to(dev)
    with torch.no_grad():
        d = fresh()  # untrained: must equal the plain reading
        ours = float(ctc_context_loss(d.joint(rows, d.context(y_dev), 0), d.joint(rows, d.context(y_dev), 1), y_dev, frames, ul_dev))
        logp = torch.log_softmax(F.linear(rows, *enc.ctc), -1).transpose(0, 1)
        plain = float(F.ctc_loss(logp, y_dev, frames.cpu(), ul, blank=0, reduction="sum"))
        same_text = all(HeadReader(d, 0.5).ids(xc) == ctc_ids(xc, cw, cb) for _, _, xc in check[::7])
        last = tuple(int(v) for v in y[0, :args.k].tolist()) if y.shape[1] >= args.k else (0,) * args.k
        torch_ctx = head.context(torch.tensor([list(last)], device=dev))[0, args.k].cpu().numpy()
        reader_ctx = HeadReader(head).context(last)
        alone, alone_frames = enc.rows(x[short:short + 1, :int(n[short])], n[short:short + 1])
        padding = max(float((alone[0, :alone_frames[0]] - rows[short, :frames[short]]).abs().max()), *more_gaps)
    checks = dict(batch_clips=len(n), shortest_and_longest_frames=[int(n.min()), int(n.max())], loss_ours=round(ours, 3), loss_ordinary_ctc=round(plain, 3), untrained_head_reads_like_normal=same_text,
                  context_reader_against_torch=float(np.abs(torch_ctx - reader_ctx).max()), padding_changes_rows_by=padding, padding_batches=len(more_gaps) + 1,
                  low_precision_convolutions=bool(torch.backends.cudnn.allow_tf32))
    ok = (abs(ours - plain) <= 2e-3 * abs(plain) + 0.05 and same_text and checks["context_reader_against_torch"] < 1e-4 and padding < 0.05)
    say(event="start-check", ok=ok, **checks)
    if not ok:
        raise SystemExit("start-up check failed")
    word_start = [sp.id_to_piece(i).startswith("\u2581") for i in range(V)]
    cut_rng = random.Random(args.seed + 1)
    cut_count = [0, 0]

    timed = bool(os.environ.get("STEP_TIMES"))  # where a training step's time goes, printed with each train line
    spent = dict(waiting_for_batch=0.0, encoder_for_cuts=0.0, path=0.0, cutting=0.0, training=0.0)

    def clock():
        if timed and dev.type == "cuda":
            torch.cuda.synchronize()
        return time.time()

    def prepare(x, n, y, ul):
        """The batch as trained on: with --cuts, a share of its clips cut between two words."""
        if args.cuts > 0:
            ta = clock()
            rows, frames = enc.rows(x, n)
            logp = torch.log_softmax(F.linear(rows, *enc.ctc), -1)
            t0 = clock()
            path = ctc_path(logp, y.to(dev), frames, ul.to(dev))
            tb = clock()
            if os.environ.get("PATH_CHECK"):  # the numpy walk against the torch walk, and the time of each
                t1 = time.time()
                slow = ctc_path_torch(logp, y.to(dev), frames, ul.to(dev)).cpu()
                print(json.dumps(dict(event="path-check", clips=len(n), frames=int(frames.max()), same=bool((slow == path).all()),
                                      differing_clips=int((slow != path).any(1).sum()), numpy_s=round(t1 - t0, 3), torch_s=round(time.time() - t1, 3))), flush=True)
            x, n, y, ul, made = cut_batch(x, n, y, ul, path, frames, word_start, cut_rng, args.cuts, enc.model.output_lengths)
            spent["encoder_for_cuts"] += t0 - ta
            spent["path"] += tb - t0
            spent["cutting"] += clock() - tb
            cut_count[0] += made
            cut_count[1] += len(n)
        return x, n, y, ul

    if args.selftest:
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.0)
        first = None
        for step in range(1, 31):
            x, n, y, ul, _, _ = next(batches)
            x, n, y, ul = prepare(x, n, y, ul)
            rows, frames = enc.rows(x, n, torch.rand(len(n)) < 0.5)
            y_dev, ul_dev = y.to(dev), ul.to(dev)
            d = head.context(y_dev)
            loss = ctc_context_loss(head.joint(rows, d, 0), head.joint(rows, d, 1), y_dev, frames, ul_dev) / int(ul.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            first = float(loss) if first is None else first
        moved = float(head.out.weight.abs().max())
        say(event="selftest", steps=30, first_loss=round(first, 4), last_loss=round(float(loss), 4), head_moved=moved > 0, finite=math.isfinite(float(loss)), clips_cut=cut_count[0], clips=cut_count[1])
        if not (moved > 0 and math.isfinite(float(loss))):
            raise SystemExit("self-test failed")
        if args.train_encoder:  # three steps with the encoder learning: it must move, the CTC layer must not
            params = enc.train_all_but_ctc()
            opt2 = torch.optim.AdamW([dict(params=list(head.parameters()), lr=1e-3), dict(params=params, lr=args.train_encoder)], weight_decay=0.0)
            before = [p.detach().clone() for p in params]
            for _ in range(3):
                x, n, y, ul, _, _ = next(batches)
                x, n, y, ul = prepare(x, n, y, ul)
                rows, frames = enc.rows_grad(x, n, torch.rand(len(n)) < 0.5)
                y_dev, ul_dev = y.to(dev), ul.to(dev)
                d = head.context(y_dev)
                loss = ctc_context_loss(head.joint(rows, d, 0), head.joint(rows, d, 1), y_dev, frames, ul_dev)
                plain = F.ctc_loss(torch.log_softmax(F.linear(rows, *enc.ctc), -1).transpose(0, 1), y_dev, frames.cpu(), ul, blank=0, reduction="sum", zero_infinity=True)
                opt2.zero_grad(set_to_none=True)
                ((loss + args.ctc_weight * plain) / int(ul.sum())).backward()
                opt2.step()
            moved_most = max(float((p.detach() - q).abs().max()) for p, q in zip(params, before))
            same_ctc = bool((enc.model.head.weight.detach().float() == enc.ctc[0]).all() and (enc.model.head.bias.detach().float() == enc.ctc[1]).all())
            x, n, _, _, _, _ = mixed()
            say(event="selftest-encoder", finite=math.isfinite(float(loss)), encoder_moved_by=moved_most, ctc_layer_unchanged=same_ctc, tensors_trained=len(params),
                padding_changes_rows_by=padding_gap(x, n), loss_per_piece=round(float(loss) / int(ul.sum()), 4), ctc_loss_per_piece=round(float(plain) / int(ul.sum()), 4))
            if not (moved_most > 0 and same_ctc and math.isfinite(float(loss))):
                raise SystemExit("self-test with the encoder failed")
        print("SELFTEST OK", flush=True)
        return

    def save(step, final=False):
        save_model(args.out, origin, enc.model, head, stage="head", step=step, final=final, sets=args.sets,
                   encoder_trained=bool(args.train_encoder))
        return str(args.out / "tiny-eco.pt")

    groups_ = [dict(params=list(head.parameters()), lr=args.lr, top=args.lr)]
    if args.train_encoder:
        groups_.append(dict(params=enc.train_all_but_ctc(), lr=args.train_encoder, top=args.train_encoder))
    trained = [p for g in groups_ for p in g["params"]]
    opt = torch.optim.AdamW(groups_, weight_decay=0.0)
    start = last_check = time.time()
    step, seen, cells, run_loss, run_pieces, hours, skipped, run_plain = 0, 0, 0, 0.0, 0, 0.0, 0, 0.0
    mark = time.time()
    for x, n, y, ul, pass_clips, pass_number in batches:
        spent["waiting_for_batch"] += time.time() - mark
        tc = None
        frac = (time.time() - start) / (args.minutes * 60)
        if frac >= 1:
            break
        scale = min((step + 1) / 500, 0.5 * (1 + math.cos(math.pi * frac)))
        lr = args.lr * scale
        for g in opt.param_groups:
            g["lr"] = g["top"] * scale
        try:
            x, n, y, ul = prepare(x, n, y, ul)
            tc = clock()
            rows, frames = (enc.rows_grad if args.train_encoder else enc.rows)(x, n, torch.rand(len(n)) < 0.5)
            y_dev, ul_dev = y.to(dev), ul.to(dev)
            d = head.context(y_dev)
            loss = ctc_context_loss(head.joint(rows, d, 0), head.joint(rows, d, 1), y_dev, frames, ul_dev)
            total = loss
            if args.train_encoder and args.ctc_weight:
                plain_logp = torch.log_softmax(F.linear(rows, *enc.ctc), -1).transpose(0, 1)
                plain_loss = F.ctc_loss(plain_logp, y_dev, frames.cpu(), ul, blank=0, reduction="sum", zero_infinity=True)
                total = loss + args.ctc_weight * plain_loss
                run_plain += float(plain_loss)
            opt.zero_grad(set_to_none=True)
            (total / int(ul.sum())).backward()
        except OUT_OF_MEMORY:
            mark = time.time()  # one batch too large for the card: leave it out and carry on
            skipped += 1
            rows = frames = d = loss = total = plain_logp = plain_loss = None
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            say(event="batch-left-out", step=step, clips=len(n), frames=int(n.max()), pieces=int(ul.max()), left_out_so_far=skipped)
            if skipped > 200 and skipped > 0.05 * (step + skipped):  # a few in a long run are fine; one in twenty is not
                raise SystemExit("too many batches do not fit the card")
            continue
        torch.nn.utils.clip_grad_norm_(trained, 5.0)
        opt.step()
        step += 1
        seen += len(n)
        hours += float(n.sum()) / 360000
        cells += len(n) * rows.shape[1] * (y.shape[1] + 1)
        run_loss += float(loss)
        run_pieces += int(ul.sum())
        spent["training"] += clock() - tc
        mark = time.time()
        if not math.isfinite(run_loss):
            say(event="stopped", step=step, reason="loss is not finite")
            raise SystemExit("loss is not finite")
        if step % 200 == 0:
            took = time.time() - start
            say(event="train", step=step, minutes=round(took / 60, 1), clips=seen, audio_hours=round(hours, 1), pass_number=pass_number,
                loss_per_piece=round(run_loss / run_pieces, 4), ctc_loss_per_piece=round(run_plain / run_pieces, 4) if args.train_encoder else None, lr=round(lr, 6), cells_per_second=round(cells / took),
                gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev.type == "cuda" else None, clips_cut=cut_count[0])
            run_loss, run_pieces, run_plain = 0.0, 0, 0.0
            if timed:
                say(event="step-times", step=step, seconds_per_step={k: round(v / step, 4) for k, v in spent.items()})
        if time.time() - last_check > args.check_every * 60:
            if args.train_encoder:  # the rows changed with the encoder: both readings again
                check = check_rows()
                say(event="check", step=step, minutes=round((time.time() - start) / 60, 1), audio_hours=round(hours, 1), head=read_check(0.5),
                    normal_reading=wer_table((s, ref, sp.decode(ctc_ids(x, cw, cb))) for s, ref, x in check))
            else:
                say(event="check", step=step, minutes=round((time.time() - start) / 60, 1), audio_hours=round(hours, 1), head=read_check(0.25))
            say(event="saved", step=step, file=save(step))
            last_check = time.time()
    if args.train_encoder:
        check = check_rows()
        final = {str(p): read_check(p) for p in (0.25, 0.5, 0.75)}
        say(event="done", step=step, clips=seen, audio_hours=round(hours, 1), head_by_no_sound_score=final, normal_reading_at_start=normal,
            normal_reading_now=wer_table((s, ref, sp.decode(ctc_ids(x, cw, cb))) for s, ref, x in check))
    else:
        final = {str(p): read_check(p) for p in (0.0, 0.25, 0.5, 0.75)}
        say(event="done", step=step, clips=seen, audio_hours=round(hours, 1), head_by_no_sound_score=final, normal_reading=normal)
    say(event="saved", step=step, file=save(step, final=True))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
