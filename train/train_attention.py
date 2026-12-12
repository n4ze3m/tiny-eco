"""Stage 3: add local acoustic attention and train it together with the encoder and the head.

  python train/train_attention.py --start runs/joint --data feats --sets NAME [NAME:WEIGHT ...] --out runs/final --steps 1024
  python train/train_attention.py --start tiny-eco --data feats --sets mine --out runs/mine --steps 1024      # fine-tune the release

--start is a model folder: the output of train_head.py, or the released model, whose attention is trained further.
A fresh attention changes nothing at first (its output layer starts at zero), so step 1 equals the start.

The objective, per batch:
  the label-context loss on the scores the reader uses (the head reads the attended rows, half of its correction is
  added, and "no sound" is lowered by 1)
  + 0.3 x the ordinary CTC loss, so the reading without the head stays good
  + 0.2 x a term that keeps the plain CTC scores, pooled over three frames, close to those of the starting encoder.
The encoder's CTC layer is kept as it is. Learning rates: head 6e-5, encoder 5e-6, attention 8e-4, a 32-step warm-up
and a cosine fall to 12%.

This script is the objective and schedule of the released model's last stage, written for prepared sets. The released
weights were trained with it on short windows cut from long recordings, part of them private; that cutting is not here.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import attention_is_trained, load_start, new_head, save_model  # noqa: E402
from tiny_eco.attention import LocalHeadAttention  # noqa: E402
from tiny_eco.head import ctc_context_loss, ctc_ids, wer_table  # noqa: E402
from train_head import Encoder, Feats, collate, stream  # noqa: E402

RATES = dict(head=6e-5, encoder=5e-6, attention=8e-4)


def reader_scores(head, ctc, rows, attended, y):
    """The two score tables (after no sound, after a piece) the loss sums over, as the reader computes them."""
    acoustic = F.linear(rows, *ctc)[:, :, None, :]
    context = head.context(y)[:, None] + head.enc(attended)[:, :, None]
    tables = [acoustic + 0.5 * head.out(torch.tanh(context + flag)) for flag in head.flag.weight]
    for table in tables:
        table[..., 0] = table[..., 0] - 1.0
    return tables


def pooled(rows, ctc, frames):
    """Softened CTC probabilities averaged over three frames: (B, T / 3, V) and which of them hold speech frames."""
    p = (F.linear(rows, *ctc) / 2.0).softmax(-1)
    mask = torch.arange(p.shape[1], device=p.device)[None, :] < frames[:, None]
    extra = (-p.shape[1]) % 3
    p = F.pad(p * mask[:, :, None], (0, 0, 0, extra))
    count = F.pad(mask, (0, extra)).reshape(len(p), -1, 3).sum(-1)
    return (p.reshape(len(p), -1, 3, p.shape[-1]).sum(2) / count.clamp_min(1)[:, :, None]).clamp_min(1e-8), count > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="folder with the prepared sets")
    ap.add_argument("--start", required=True, type=Path, help="a model folder with an encoder and a head")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", nargs="+", required=True, help="training sets, NAME or NAME:WEIGHT")
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--budget", type=int, default=120000, help="largest batch in lattice cells")
    ap.add_argument("--check-every", type=int, default=256, help="steps between checks and saves")
    ap.add_argument("--check-most", type=int, default=200, help="check clips per set")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    import sentencepiece as spm
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    torch.backends.cudnn.allow_tf32 = False  # the model is used on a CPU: train on true 32-bit rows
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train_attention.log").open("a")

    def say(**kw):
        line = json.dumps(kw)
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)

    start = load_start(args.start)
    if start["head"] is None:
        raise SystemExit("this start has no head: run train_head.py first")
    sp = spm.SentencePieceProcessor(model_file=str(start["pieces"]))
    teacher = Encoder(dict(start, encoder=copy.deepcopy(start["encoder"])), dev)  # the start, kept as it is
    enc = Encoder(start, dev)
    head = new_head(start, enc.model).to(dev)
    head.load_state_dict(start["head"])
    attention = LocalHeadAttention(start["architecture"]["d"]).to(dev)
    continued = attention_is_trained(start["attention"])
    if start["attention"] is not None:
        attention.load_state_dict(start["attention"])
    groups = [dict(params=list(head.parameters()), top=RATES["head"]), dict(params=enc.train_all_but_ctc(), top=RATES["encoder"]),
              dict(params=list(attention.parameters()), top=RATES["attention"])]
    for g in groups:
        g["lr"] = g["top"]
    trained = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sets = [Feats(args.data, spec, sp, enc.model.output_lengths, set()) for spec in args.sets]
    say(event="start", device=str(dev), steps=args.steps, attention_continued=continued,
        parameters=sum(p.numel() for m in (enc.model, head, attention) for p in m.parameters()),
        sets={s.name: dict(weight=s.weight, **s.reasons) for s in sets})

    check_parts = []
    for s in sets:
        picked = sorted(s.check, key=lambda c: hashlib.sha256(c[5].encode()).hexdigest())[:args.check_most]
        check_parts += [(s, picked[i:i + 16]) for i in range(0, len(picked), 16)]

    def losses(x, n, y, ul):
        """(label-context loss, ordinary CTC loss, the term that holds the plain scores) and the rows, for one batch."""
        y, ul = y.to(dev), ul.to(dev)
        with torch.no_grad():
            base, frames = teacher.rows(x, n)
            p0, mask = pooled(base, teacher.ctc, frames)
            weight = (1 - p0[:, :, 0]).clamp_min(0.05) * mask
        rows, frames = enc.rows_grad(x, n)
        attended = attention(rows, frames)
        with_head = ctc_context_loss(*reader_scores(head, enc.ctc, rows, attended, y), y, frames, ul)
        plain = F.ctc_loss(F.linear(rows, *enc.ctc).log_softmax(-1).transpose(0, 1), y, frames.cpu(), ul.cpu(), reduction="sum", zero_infinity=True)
        p, _ = pooled(rows, enc.ctc, frames)
        hold = 4 * ((p0 * (p0.log() - p.log())).sum(-1) * weight).sum() / weight.sum()
        return with_head, plain, hold, (rows, attended, frames)

    @torch.no_grad()
    def check(step):
        total, pieces, texts = 0.0, 0, []
        cw, cb = (v.cpu().numpy() for v in enc.ctc)
        for s, part in check_parts:
            x, n, y, ul = collate([s], [(0, c) for c in part])
            with_head, _, _, (rows, _, frames) = losses(x, n, y, ul)
            total, pieces = total + float(with_head), pieces + int(ul.sum())
            texts += [(s.name, c[4], sp.decode(ctc_ids(rows[j, :frames[j]].cpu().numpy(), cw, cb))) for j, c in enumerate(part)]
        say(event="check", step=step, clips=len(texts), loss_per_piece=round(total / max(1, pieces), 4), plain_reading=wer_table(texts))

    def save(step, final=False):
        save_model(args.out, start, enc.model, head, attention, stage="attention", step=step, final=final, sets=args.sets)

    check(0)
    batches = stream(sets, args.budget, args.seed, threads=args.threads)
    began, run, run_pieces = time.time(), 0.0, 0
    for step in range(1, args.steps + 1):
        x, n, y, ul, _, _ = next(batches)
        scale = min(1.0, step / 32) * (0.12 + 0.88 * (1 + math.cos(math.pi * (step - 1) / max(1, args.steps - 1))) / 2)
        for g in opt.param_groups:
            g["lr"] = g["top"] * scale
        with_head, plain, hold, (rows, attended, _) = losses(x, n, y, ul)
        if step == 1 and not continued and not torch.equal(attended, rows):
            raise SystemExit("a fresh attention must leave the rows as they are")
        loss = (with_head + 0.3 * plain) / int(ul.sum()) + 0.2 * hold
        if not torch.isfinite(loss):
            raise SystemExit(f"the loss is not finite at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 5.0)
        opt.step()
        run, run_pieces = run + float(with_head.detach()), run_pieces + int(ul.sum())
        if step in (1, 4) or step % 64 == 0:
            say(event="train", step=step, loss=round(float(loss.detach()), 4), loss_per_piece=round(run / run_pieces, 4), minutes=round((time.time() - began) / 60, 1))
            run, run_pieces = 0.0, 0
        if step % args.check_every == 0 and step < args.steps:
            check(step)
            save(step)
    if not torch.count_nonzero(attention.output.weight):
        raise SystemExit("the attention did not learn")
    check(args.steps)
    save(args.steps, final=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
