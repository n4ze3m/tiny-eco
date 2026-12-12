"""Local acoustic attention: each encoder row looks at seven nearby rows before the head reads it."""
import torch
from torch import nn


class LocalHeadAttention(nn.Module):
    offsets = (-4, -2, -1, 0, 1, 2, 4)
    heads = 2
    width = 16

    def __init__(self, channels=160):
        super().__init__()
        self.qkv = nn.Linear(channels, 3 * self.heads * self.width, bias=False)
        self.output = nn.Linear(self.heads * self.width, channels, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(len(self.offsets), self.heads))
        self.register_buffer("frame_offsets", torch.tensor(self.offsets), persistent=False)
        # Loading an existing encoder and head starts from exactly their old outputs.
        nn.init.zeros_(self.output.weight)

    def forward(self, rows, lengths=None):
        batch, steps, _ = rows.shape
        q, k, v = self.qkv(rows).reshape(batch, steps, 3, self.heads, self.width).unbind(2)
        frames = torch.arange(steps, device=rows.device)[:, None] + self.frame_offsets
        valid = (frames >= 0) & (frames < steps)
        if lengths is not None:
            valid = valid.unsqueeze(0) & (frames.unsqueeze(0) < lengths[:, None, None])
        else:
            valid = valid.unsqueeze(0)
        indices = frames.clamp(0, steps - 1)
        scores = (q.unsqueeze(2) * k[:, indices]).sum(-1) / self.width**0.5
        scores = (scores + self.position_bias).masked_fill(~valid.unsqueeze(-1), -10000.)
        pooled = (scores.softmax(2).unsqueeze(-1) * v[:, indices]).sum(2)
        return rows + self.output(pooled.flatten(2))


class WithHeadAttention(nn.Module):
    def __init__(self, encoder, attention):
        super().__init__()
        self.encoder = encoder
        self.attention = attention

    def forward(self, mel):
        logits, rows = self.encoder(mel)
        return logits, self.attention(rows)
