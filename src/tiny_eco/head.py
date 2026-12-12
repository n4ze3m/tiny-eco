"""The label-context head: a small residual on the CTC scores, its exact loss and a greedy reader.

The encoder gives a row of 160 values per 40 ms frame, and a CTC layer turns each row into scores for 256 pieces
(piece 0 is "no sound"). The head adds a correction to those scores. The correction depends on the row, on the last K
pieces written, and on whether the frame before was a piece. It starts at zero, and the CTC reading rules stay: one
choice per frame, repeats merged, "no sound" between doubled pieces. With k=2, p=128, j=192 and groups=32 the head has
139,392 parameters."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, V = 160, 256
NEG = -1e30


class Head(nn.Module):
    def __init__(self, ctc, k=2, p=128, j=192, groups=32):
        super().__init__()
        self.k, self.groups = k, groups
        self.flag = nn.Embedding(2, j)
        nn.init.zeros_(self.flag.weight)
        self.emb = nn.Embedding(V, p)
        self.ctx = nn.Conv1d(p, p, k, groups=groups)
        self.enc = nn.Linear(D, j)
        self.dec = nn.Linear(p, j)
        self.out = nn.Linear(j, V)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("cw", ctc[0].clone())
        self.register_buffer("cb", ctc[1].clone())

    def context(self, ys):
        """ys (B, U) pieces written -> (B, U + 1, J): what the joiner gets before piece 1, 2, ... and after the last."""
        e = self.emb(F.pad(ys, (self.k, 0))).transpose(1, 2)
        return self.dec(torch.relu(self.ctx(e)).transpose(1, 2))

    def joint(self, x, d, before):
        """x (B, T, D) encoder rows, d (B, U + 1, J), before 0 / 1: the frame before was no sound / a piece."""
        h = self.enc(x)[:, :, None] + d[:, None] + self.flag.weight[before]
        return self.out(torch.tanh(h)) + F.linear(x, self.cw, self.cb)[:, :, None]


def new_parameters(head):
    return sum(p.numel() for p in head.parameters())


def ctc_context_loss(z0, z1, y, frames, pieces, *, per_clip=False, state_log_weights=None):
    """Summed negative log likelihood of the labels under the CTC rules, with scores that depend on the pieces written.

    z0, z1 (B, T, U + 1, V): scores at every frame and every count of pieces written, when the frame before was
    no sound / a piece. y (B, U) labels, frames (B,) and pieces (B,) the true lengths. Sums over all alignments.
    The normaliser is taken out before the picks so the full table of log probabilities is never stored."""
    b, t, u1, _ = z0.shape
    u = u1 - 1
    pick = y[:, None, :, None].expand(b, t, u, 1)
    n0, n1 = z0.logsumexp(-1), z1.logsumexp(-1)
    quiet0, quiet1 = z0[..., 0] - n0, z1[..., 0] - n1
    next0 = z0[:, :, :u].gather(-1, pick)[..., 0] - n0[:, :, :u]
    next1 = z1[:, :, :u].gather(-1, pick)[..., 0] - n1[:, :, :u]
    hold1 = z1[:, :, 1:].gather(-1, pick)[..., 0] - n1[:, :, 1:]
    if state_log_weights is not None:
        # A shared additive weight on every outgoing arc measures the occupancy of that state.
        q, p = state_log_weights
        quiet0, quiet1 = quiet0 + q, quiet1 + p
        next0, next1, hold1 = next0 + q[:, :, :u], next1 + p[:, :, :u], hold1 + p[:, :, 1:]
    doubled = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=y.device), y[:, 1:] == y[:, :-1]], 1)
    next1 = next1.masked_fill(doubled[:, None, :], NEG)
    # time first, so one frame is one cheap index
    quiet0, quiet1, next0, next1, hold1 = (v.transpose(0, 1).contiguous() for v in (quiet0, quiet1, next0, next1, hold1))
    quiet = z0.new_full((b, u1), NEG)
    quiet[:, 0] = 0.0
    piece = z0.new_full((b, u1), NEG)
    never = z0.new_full((b, 1), NEG)
    rows = []
    for k in range(t):
        new_quiet = torch.logaddexp(quiet + quiet0[k], piece + quiet1[k])
        arrive = torch.logaddexp(quiet[:, :u] + next0[k], piece[:, :u] + next1[k])
        piece = torch.cat([never, torch.logaddexp(piece[:, 1:] + hold1[k], arrive)], 1)
        quiet = new_quiet
        rows.append(torch.logaddexp(quiet, piece))
    i = torch.arange(b, device=y.device)
    losses = -torch.stack(rows, 1)[i, frames.long() - 1, pieces.long()]
    return losses if per_clip else losses.sum()


def ctc_ids(x, cw, cb, penalty=0.5):
    """The plain greedy CTC reading of encoder rows x (T, D), as numpy."""
    z = x @ cw.T + cb  # the normaliser is the same for every piece of a frame, so the raw scores choose the same piece
    z[:, 0] -= penalty
    ids = z.argmax(1).tolist()
    return [k for i, k in enumerate(ids) if k and (i == 0 or ids[i - 1] != k)]


class HeadReader:
    """Greedy reading with the head: one choice per frame, repeats merged, context moved on at every new piece."""

    def __init__(self, head, penalty=0.25):
        s = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in head.state_dict().items()}
        self.k, self.penalty, self.cache = head.k, penalty, {}
        self.we, self.be, self.wo, self.bo = s["enc.weight"], s["enc.bias"], s["out.weight"], s["out.bias"]
        self.cw, self.cb, self.fl = s["cw"], s["cb"], s["flag.weight"]
        self.table, self.wd, self.bd = s["emb.weight"], s["dec.weight"], s["dec.bias"]
        p, per, k = s["ctx.weight"].shape  # (out channels, in channels per group, K)
        g = head.groups
        self.g, self.per = g, per
        self.wc, self.bc = s["ctx.weight"].reshape(g, p // g, per, k), s["ctx.bias"]

    def context(self, last):
        d = self.cache.get(last)
        if d is None:
            e = self.table[list(last)].reshape(self.k, self.g, self.per)  # (K, groups, in per group)
            mixed = np.einsum("gock,kgc->go", self.wc, e).reshape(-1) + self.bc
            d = np.maximum(mixed, 0) @ self.wd.T + self.bd
            if len(self.cache) < 400000:
                self.cache[last] = d
        return d

    def ids(self, x, base=None, picks=None):
        """x (T, D) encoder rows. base: the CTC scores of the same frames if they are at hand (an exported graph gives them).
        picks: a list that receives the choice of every frame (0 = no sound)."""
        e = x @ self.we.T + self.be
        base = x @ self.cw.T + self.cb if base is None else np.array(base, dtype=np.float32)
        base[:, 0] -= self.penalty
        last, prev = (0,) * self.k, 0
        d, out, t, n = self.context(last), [], 0, len(x)
        while t < n:  # the scores of the next frames hold until a new piece changes the context
            m = min(n, t + 12)
            quiet = (base[t:m] + np.tanh(e[t:m] + d + self.fl[0]) @ self.wo.T + self.bo).argmax(1).tolist()
            after = (base[t:m] + np.tanh(e[t:m] + d + self.fl[1]) @ self.wo.T + self.bo).argmax(1).tolist()
            for i in range(m - t):
                k = after[i] if prev else quiet[i]
                if picks is not None:
                    picks.append(k)
                new = k and k != prev
                prev = k
                if new:
                    out.append(k)
                    last = last[1:] + (k,)
                    d = self.context(last)
                    m = t + i + 1
                    break
            t = m
        return out


def word_errors(ref, hyp):
    """Word edit distance between two strings."""
    a, b = ref.split(), hyp.split()
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def wer_table(triples):
    """(source, reference, written) -> WER per source in percent."""
    by = {}
    for source, ref, hyp in triples:
        t = by.setdefault(source, [0, 0])
        t[0] += word_errors(ref, hyp)
        t[1] += len(ref.split())
    return {k: round(100 * a / max(b, 1), 2) for k, (a, b) in sorted(by.items())}
