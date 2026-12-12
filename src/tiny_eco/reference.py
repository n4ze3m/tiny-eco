"""The released weights in PyTorch: log-mel in, the two things the reader needs out.

  from tiny_eco.reference import load
  model, head = load("tiny-eco")              # the folder with tiny-eco.pt
  logits, rows = model(mel)                   # mel (1, frames, 80) raw log-mel; logits (1, steps, 256), rows (1, steps, 160)

`model` is the encoder with its CTC layer and local acoustic attention, the same function as the ONNX graphs.
`head` is the label-context head (tiny_eco.head.Head) that the reader applies on top; its tensors are the ones in
head.bin. Check that this code and the ONNX graph agree:

  python -m tiny_eco.reference tiny-eco
"""
import sys
from pathlib import Path

import torch
from torch import nn

from .attention import LocalHeadAttention
from .head import Head, new_parameters
from .model import from_args


class Reference(nn.Module):
    def __init__(self, encoder, attention, mean, std):
        super().__init__()
        self.encoder, self.attention = encoder, attention
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, mel):
        grab = {}
        hook = self.encoder.head.register_forward_pre_hook(lambda module, args: grab.__setitem__("rows", args[0]))
        try:
            logits = self.encoder((mel - self.mean) / self.std)
        finally:
            hook.remove()
        return logits, self.attention(grab["rows"])


def load(folder):
    saved = torch.load(Path(folder) / "tiny-eco.pt", map_location="cpu", weights_only=True)
    config = saved["config"]
    encoder = from_args(config["encoder"])
    encoder.load_state_dict(saved["encoder"])
    attention = LocalHeadAttention(config["encoder"]["d"])
    attention.load_state_dict(saved["attention"])
    head = Head((encoder.head.weight.detach(), encoder.head.bias.detach()), **config["head"])
    head.load_state_dict(saved["head"])
    model = Reference(encoder, attention, saved["feature_mean"], saved["feature_std"])
    return model.eval(), head.eval()


def parameters(model, head):
    return sum(p.numel() for p in model.parameters()) + new_parameters(head)


if __name__ == "__main__":
    import numpy as np
    import onnxruntime as ort

    folder = Path(sys.argv[1])
    model, head = load(folder)
    print("learned parameters:", parameters(model, head))
    session = ort.InferenceSession(str(folder / "tiny-eco.onnx"), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    worst = 0.0
    for frames in (7, 203, 801):
        mel = torch.randn(1, frames, 80) * 4 - 6
        with torch.no_grad():
            want = model(mel)
        got = session.run(["logits", "rows"], {"mel": mel.numpy()})
        for a, b in zip(want, got):
            worst = max(worst, float(np.abs(a.numpy() - b).max()))
    print("largest difference from tiny-eco.onnx:", round(worst, 6))
    if worst > 0.002:
        raise SystemExit("PyTorch and ONNX disagree")
