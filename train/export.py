"""Turn a trained model folder into the files the reader loads.

  python train/export.py runs/final --reader-from tiny-eco

Reads runs/final/tiny-eco.pt and bpe256.model and writes next to them:
  tiny-eco.onnx   input "mel" (1, frames, 80) raw log-mel; outputs "logits" (1, steps, 256) and "rows" (1, steps, 160),
                  the encoder's last rows after local attention, which the head reads
  head.bin        the head's weights, 32-bit floats, little endian, in the order of model.json "head".tensors
  model.json      the card the reader opens
The reader's settings, the word list (words.tsv.gz) and the word-context table (context.bin) are taken from the
folder given by --reader-from. They are text data, not weights, and fit any model with the same word pieces.
Only the 32-bit graph is written: read with `node read.mjs AUDIO --model runs/final --graph fp32`.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tiny_eco.reference import load, parameters  # noqa: E402

ORDER = ["enc.weight", "enc.bias", "out.weight", "out.bias", "flag.weight", "emb.weight", "ctx.weight", "ctx.bias", "dec.weight", "dec.bias"]
READER = ("reader", "words", "live_reader", "file_reader", "context")


class Graph(nn.Module):
    """The same function as tiny_eco.reference, with the two squeeze steps written in simple operations:
    avg_pool1d(ceil_mode=True, count_include_pad=False) leaves a last odd frame as it is, and repeating the last
    frame before pooling gives the same numbers; repeat_interleave(2) is written as stack + flatten."""

    def __init__(self, reference):
        super().__init__()
        self.m, self.attention = reference.encoder, reference.attention
        self.register_buffer("mean", reference.mean)
        self.register_buffer("std", reference.std)
        if self.m.cond is not None or list(self.m.order) != list(range(len(self.m.blocks))):
            raise SystemExit("export covers the released architecture only (no self-conditioning, no shared layers)")

    def forward(self, mel):
        m = self.m
        x = m.sub((mel - self.mean) / self.std)
        skip = None
        for i, block in enumerate(m.blocks):
            if m.squeeze and i == m.squeeze[0]:
                skip = x
                if not m.full_rate_middle:
                    x = F.avg_pool1d(torch.cat((x, x[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
            if m.squeeze and i == m.squeeze[1]:
                if not m.full_rate_middle:
                    x = torch.stack((x, x), 2).flatten(1, 2)[:, : skip.shape[1]]
                x = x + skip
            x = block(x, None, None)
        return m.head(x), self.attention(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reader-from", type=Path, required=True, help="a model folder whose reader settings, word list and table to use")
    args = ap.parse_args()
    import onnxruntime as ort
    import sentencepiece as spm

    model, head = load(args.folder)
    sp = spm.SentencePieceProcessor(model_file=str(args.folder / "bpe256.model"))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    like = json.loads((args.reader_from / "model.json").read_text())
    if like["pieces"] != pieces:
        raise SystemExit("the word pieces differ from those of --reader-from: its word list and table do not fit this model")

    graph, path = Graph(model).eval(), args.folder / "tiny-eco.onnx"
    torch.onnx.export(graph, (torch.randn(1, 203, 80),), str(path), input_names=["mel"], output_names=["logits", "rows"],
                      dynamic_axes={"mel": {0: "batch", 1: "frames"}, "logits": {0: "batch", 1: "steps"}, "rows": {0: "batch", 1: "steps"}},
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng, worst = np.random.default_rng(0), 0.0
    for frames in (1, 7, 8, 9, 16, 17, 50, 123, 801, 1000, 1608, 2999):
        mel = (rng.standard_normal((1, frames, 80)) * 4 - 6).astype(np.float32)
        with torch.no_grad():
            want = model(torch.from_numpy(mel))
        got = session.run(["logits", "rows"], {"mel": mel})
        for a, b in zip(want, got):
            if tuple(a.shape) != b.shape:
                raise SystemExit(f"the graph gives another shape at {frames} frames")
            worst = max(worst, float(np.abs(a.numpy() - b).max()))
    if worst > 0.002:
        raise SystemExit(f"the graph differs from PyTorch by {worst}")

    state = {k: v.detach().float().numpy() for k, v in head.state_dict().items()}
    tensors, blob = [], b""
    for key in ORDER:
        a = np.ascontiguousarray(state[key], dtype="<f4")
        tensors.append(dict(name=key, shape=list(a.shape), offset=len(blob) // 4))
        blob += a.tobytes()
    (args.folder / "head.bin").write_bytes(blob)

    attention = model.attention
    card = dict(name=args.folder.name, version="0", params=parameters(model, head), sample_rate=16000, frame_ms=like["frame_ms"],
                files=dict(fp32=path.name), sizes=dict(fp32=path.stat().st_size), blank=0, unknown=sp.unk_id(), pieces=pieces,
                outputs=["logits", "rows"],
                head=dict(file="head.bin", bytes=len(blob), parameters=sum(p.numel() for p in head.parameters()), k=head.k, groups=head.groups,
                          no_sound_score=like["head"]["no_sound_score"], row_size=state["enc.weight"].shape[1], tensors=tensors),
                **{key: like[key] for key in READER if key in like},
                attention=dict(parameters=sum(p.numel() for p in attention.parameters()), heads=attention.heads, width=attention.width,
                               offsets=list(attention.offsets), output="rows"))
    for key in ("words", "context"):
        if key in like and args.reader_from.resolve() != args.folder.resolve():
            shutil.copyfile(args.reader_from / like[key]["file"], args.folder / like[key]["file"])
    (args.folder / "model.json").write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(dict(folder=str(args.folder), parameters=card["params"], graph_mb=round(card["sizes"]["fp32"] / 1e6, 1),
                          graph_differs_from_pytorch_by=round(worst, 6))))


if __name__ == "__main__":
    main()
