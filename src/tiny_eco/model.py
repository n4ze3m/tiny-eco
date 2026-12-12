import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS = 80


def subsampled_length(n, stages):
    for _ in range(stages):
        n = (n + 1) // 2
    return n


def pair_mean(x, valid):
    """Average successive frames. An odd last frame keeps its own value in a padded batch."""
    pooled = F.avg_pool1d(x.transpose(1, 2), 2, 2, ceil_mode=True, count_include_pad=False).transpose(1, 2)
    if valid is None:
        return pooled
    has_partner = F.pad(valid, (0, 1), value=False)[:, 1::2]
    return torch.where(has_partner[:, :, None], pooled, x[:, ::2])


class Subsample(nn.Module):
    def __init__(self, d, factor, c=64):
        super().__init__()
        self.stages = int(math.log2(factor))
        layers = [nn.Conv2d(1, c, 3, 2, 1), nn.ReLU()]
        for _ in range(self.stages - 1):
            layers += [nn.Conv2d(c, c, 3, 2, 1, groups=c), nn.Conv2d(c, c, 1), nn.ReLU()]
        self.conv = nn.Sequential(*layers)
        self.out = nn.Linear(c * subsampled_length(N_MELS, self.stages), d)

    def forward(self, x, lengths=None):
        x = x.unsqueeze(1)
        if lengths is None:
            x = self.conv(x)
        else:
            for layer in self.conv:
                if isinstance(layer, nn.Conv2d) and layer.stride[0] == 2:
                    # Each clip ends at its own length at every stride. A bias or a
                    # partly overlapping filter can give its padding a nonzero value.
                    valid = torch.arange(x.shape[2], device=x.device) < lengths[:, None]
                    x = x.masked_fill(~valid[:, None, :, None], 0)
                    lengths = (lengths + 1) // 2
                x = layer(x)
        return self.out(x.permute(0, 2, 1, 3).flatten(2))


def rotary_tables(t, dim, device, dtype):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    angles = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def attention_mask(valid, t, chunk, device):
    """Boolean mask, True where attention is allowed.

    valid: (B, T) real-frame mask or None. chunk: frames per chunk, or None for full context.
    With a chunk size, a frame sees everything up to the end of its own chunk and nothing after.
    """
    mask = None
    if chunk:
        idx = torch.arange(t, device=device)
        end = (torch.div(idx, chunk, rounding_mode="floor") + 1) * chunk
        mask = (idx[None, :] < end[:, None])[None, None]
    if valid is not None:
        pad = valid[:, None, None, :]
        mask = pad if mask is None else mask & pad
    return mask


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x, mask):
        b, t, d = x.shape
        dh = d // self.h
        qkv = self.qkv(x).view(b, t, 3, self.h, dh).permute(2, 0, 3, 1, 4)
        cos, sin = rotary_tables(t, dh, x.device, x.dtype)
        q, k, v = rotate(qkv[0], cos, sin), rotate(qkv[1], cos, sin), qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ConvModule(nn.Module):
    """Depthwise conv block. causal=True looks only at past frames, which streaming needs."""

    def __init__(self, d, k, causal=False):
        super().__init__()
        self.left = k - 1 if causal else 0
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=0 if causal else k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, 1)

    def forward(self, x, valid):
        x = F.glu(self.pw1(x.transpose(1, 2)), dim=1)
        if valid is not None:
            x = x * valid[:, None, :]
        if self.left:
            x = F.pad(x, (self.left, 0))
        return self.pw2(F.silu(self.bn(self.dw(x)))).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, d, dropout, mult=4.0):
        super().__init__()
        hidden = int(round(mult * d))
        self.a = nn.Linear(d, hidden)
        self.b = nn.Linear(hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.b(self.drop(F.silu(self.a(x))))


class Block(nn.Module):
    def __init__(self, d, heads, k, dropout, causal, ff_mult=4.0):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4, self.n5 = (nn.LayerNorm(d) for _ in range(5))
        self.ff1 = FeedForward(d, dropout, ff_mult)
        self.att = Attention(d, heads, dropout)
        self.conv = ConvModule(d, k, causal)
        self.ff2 = FeedForward(d, dropout, ff_mult)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, valid, out_norm=None):
        x = x + 0.5 * self.drop(self.ff1(self.n1(x)))
        x = x + self.drop(self.att(self.n2(x), mask))
        x = x + self.drop(self.conv(self.n3(x), valid))
        x = x + 0.5 * self.drop(self.ff2(self.n4(x)))
        return (out_norm or self.n5)(x)


class TinyEco(nn.Module):
    """Conformer-style encoder with a CTC head, 80 ms output frames by default.

    squeeze=(i, j): layers i..j-1 run at half the frame rate.
    full_rate_middle: keep those layers at the original rate, retaining the same skip connection.
    inter: index (or list of indexes) of the layers whose input also feeds the CTC head (extra training loss).
        These must sit where the model runs at full frame rate.
    selfcond: the guess made at each `inter` point is added back into the features, so later layers can
        see which word pieces the model already leans towards. Then the guess is also made at inference.
    branch_scale: scales the last layer of every residual branch at the start; 0.1 avoids a long flat start.
    causal: convolutions look only backwards. Together with forward(chunk=N) this gives a streaming model:
        each frame then depends only on audio up to the end of its own N-frame chunk. N must be even
        when squeeze is used.
    share: weight sharing. A string such as "0000111122223333" gives, for each layer in running order,
        which stored block it uses; the model then has as many layers of work as the string is long but
        only as many blocks of weights as it has distinct characters. Each pass keeps its own output
        normalisation. With share set, `layers` is ignored.
    ff_mult: width of the feed-forward parts relative to d.
    """

    def __init__(
        self, vocab, d=160, layers=16, factor=8, heads=4, k=9, squeeze=None, inter=None, dropout=0.1,
        branch_scale=1.0, causal=False, share=None, ff_mult=4.0, selfcond=False, full_rate_middle=False,
    ):
        super().__init__()
        self.sub = Subsample(d, factor)
        if share:
            names = sorted(set(share))
            self.order = [names.index(c) for c in share]
            layers = len(names)
            self.out_norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.order)
        else:
            self.order = list(range(layers))
            self.out_norms = None
        self.blocks = nn.ModuleList(Block(d, heads, k, dropout, causal, ff_mult) for _ in range(layers))
        if branch_scale != 1.0:
            with torch.no_grad():
                for block in self.blocks:
                    for last in (block.ff1.b, block.att.o, block.conv.pw2, block.ff2.b):
                        last.weight.mul_(branch_scale)
                        last.bias.zero_()
        self.squeeze = tuple(squeeze) if squeeze else None
        self.full_rate_middle = full_rate_middle
        if full_rate_middle and not self.squeeze:
            raise ValueError("full_rate_middle requires the bounds of the middle skip connection")
        self.inter = [] if inter is None else [inter] if isinstance(inter, int) else list(inter)
        if self.squeeze:
            assert not any(self.squeeze[0] < i < self.squeeze[1] for i in self.inter), "inter inside the squeezed part"
        self.head = nn.Linear(d, vocab)
        self.cond = None
        if selfcond:
            self.cond = nn.Linear(vocab, d)
            nn.init.zeros_(self.cond.weight)
            nn.init.zeros_(self.cond.bias)
        self.drop = nn.Dropout(dropout)

    def output_lengths(self, lengths):
        return subsampled_length(lengths, self.sub.stages)

    def forward(self, mel, lengths=None, chunk=None, taps=None):
        """taps: layer indexes whose outputs are also returned (training only), for distillation."""
        x = self.drop(self.sub(mel, lengths))
        t = x.shape[1]
        valid = None
        if lengths is not None:
            valid = torch.arange(t, device=x.device)[None, :] < self.output_lengths(lengths)[:, None]
        full = (attention_mask(valid, t, chunk, x.device), valid)
        mask, cur_valid = full
        skip, inter, tapped = None, [], []
        for i, which in enumerate(self.order):
            block = self.blocks[which]
            if self.squeeze and i == self.squeeze[1]:
                if not self.full_rate_middle:
                    x = x.repeat_interleave(2, dim=1)[:, : skip.shape[1]]
                x = x + skip
                mask, cur_valid = full
            if i in self.inter and (self.training or self.cond is not None):
                guess = self.head(x)
                if self.training:
                    inter.append(guess)
                if self.cond is not None:
                    x = x + self.cond(torch.softmax(guess.float(), dim=-1).to(x.dtype))
            if self.squeeze and i == self.squeeze[0]:
                skip = x
                if not self.full_rate_middle:
                    x = pair_mean(x, valid)
                    cur_valid = None if valid is None else valid[:, ::2]
                    mask = attention_mask(cur_valid, x.shape[1], chunk // 2 if chunk else None, x.device)
            x = block(x, mask, cur_valid, None if self.out_norms is None else self.out_norms[i])
            if taps and i in taps:
                tapped.append(x)
        logits = self.head(x)
        if self.training:
            return (logits, inter, tapped) if taps else (logits, inter)
        return logits


def from_args(a, dropout=0.0):
    """Builds the model a checkpoint was trained with, from the arguments stored inside it."""
    return TinyEco(
        a["vocab"], a["d"], a["layers"], a["factor"], k=a.get("kernel", 9), squeeze=a["squeeze"], inter=a["inter"],
        dropout=dropout, causal=a.get("streaming", False), share=a.get("share"), ff_mult=a.get("ff_mult", 4.0),
        selfcond=a.get("selfcond", False), full_rate_middle=a.get("full_rate_middle", False),
    )
