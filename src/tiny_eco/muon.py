"""Muon optimizer for the weight matrices, with AdamW for everything else.

Muon (Jordan 2024) replaces each matrix update by its nearest orthogonal matrix, found with a few
Newton-Schulz steps. The step is scaled as in Liu et al. 2025 ("Muon is scalable for LLM training"), so the
learning rate and weight decay mean the same as for AdamW and one schedule serves both.
Matrices of the same shape are stacked and handled in one go, which keeps the cost per step small.
"""
from collections import defaultdict

import torch


def orthogonalise(g, steps=5):
    """g: (N, A, B). Returns the approximate orthogonal factor of each matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, momentum=0.95):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            by_shape = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    by_shape[(p.shape[0], p[0].numel())].append(p)
            for (rows, cols), params in by_shape.items():
                grads = torch.stack([p.grad.reshape(rows, cols) for p in params]).float()
                bufs = []
                for p in params:
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = torch.zeros(rows, cols, device=p.device, dtype=torch.float32)
                    bufs.append(state["buf"])
                buf = torch.stack(bufs).mul_(group["momentum"]).add_(grads)
                for b, new in zip(bufs, buf):
                    b.copy_(new)
                update = orthogonalise(grads + group["momentum"] * buf)
                scale = 0.2 * max(rows, cols) ** 0.5
                for p, u in zip(params, update):
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(u.reshape(p.shape).to(p.dtype), alpha=-group["lr"] * scale)


def is_matrix(name, p):
    """Weights that act as plain matrices: linear layers and 1x1 convolutions, except the output layers."""
    if name.startswith(("head.", "cond.")):
        return False
    return p.ndim == 2 or (p.ndim == 3 and p.shape[-1] == 1)


class Pair:
    """Two optimizers driven as one."""

    def __init__(self, *opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, states):
        for o, s in zip(self.opts, states):
            o.load_state_dict(s)
