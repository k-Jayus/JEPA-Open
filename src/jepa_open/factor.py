"""Optional factorization of the response into independently evaluated task vectors."""

from pathlib import Path

import torch as t
from torch import nn

from .common import WEIGHTS


class Vector(nn.Module):
    def __init__(self, steps, width=48):
        super().__init__()
        self.first = nn.Conv2d(25 * (steps + 1), width, 1, bias=False)
        layers = [nn.BatchNorm2d(width), nn.SiLU()]
        for _ in range(4):
            layers.extend(
                [
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
        self.body = nn.Sequential(*layers, nn.Conv2d(width, 5, 1))

    def forward(self, x):
        return self.body(self.first(x.permute(0, 3, 1, 2))).mean((2, 3)) * 5


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", t.ones(25))
        self.register_buffer("mu", t.zeros(25))
        self.trajectory = Vector(3)
        self.target = Vector(1)

    def encode(self, x, u):
        diff = (u.unflatten(-1, (-1, 25)) - x.unsqueeze(-2)) / self.scale
        return t.cat([(x - self.mu) / self.scale, diff.flatten(-2)], -1)

    def forward(self, x, y, u):
        return self.trajectory(self.encode(x, u)), self.target(self.encode(x, y))

    @staticmethod
    def compare(a, b):
        d = a[..., :3] - b[..., :3]
        angle = t.atan2((0.3 * d[..., 2]).sin(), (0.3 * d[..., 2]).cos()) / 0.3
        offset = t.cat((d[..., :2], angle[..., None]), -1)
        risk = a[..., 3:].clamp(-6, 3).exp() + b[..., 3:].clamp(-6, 3).exp()
        sq = t.stack([d[..., :2].square().sum(-1), angle.square()], -1)
        return offset, sq, risk


class Separate(nn.Module):
    """Cache one response per command and combine with any goal from the same start."""

    def __init__(self, variant="roll", directory=WEIGHTS):
        super().__init__()
        if variant not in ("roll", "image", "last"):
            raise ValueError(variant)
        self.net = Pair()
        self.net.load_state_dict(
            t.load(
                Path(directory) / ("pair_DM_" + variant + ".pt"),
                map_location="cpu",
                weights_only=True,
            )
        )
        grid = t.load(Path(directory) / "grid.pt", map_location="cpu", weights_only=True)
        self.register_buffer("grid", grid["grid"])
        self.register_buffer("bias", grid["bias"])
        self.steps = (0, 2, 4) if variant == "roll" else (4, 4, 4)
        self.eval().requires_grad_(False)

    def project(self, x):
        if self.training or not t.isfinite(x).all():
            raise ValueError("Expected finite features in eval mode")
        return (x @ self.grid + self.bias).reshape(-1, 14, 14, 25)

    @t.inference_mode()
    def candidates(self, start, rollout, batch=256):
        b, k = rollout.shape[:2]
        if (
            start.shape != (b, self.grid.shape[0])
            or rollout.shape != (b, k, 5, self.grid.shape[0])
            or min(b, k, batch) < 1
        ):
            raise ValueError("Invalid candidate dimensions")
        x = self.project(start)
        parts = []
        for first in range(0, b * k, batch):
            v = rollout.flatten(0, 1)[first : first + batch]
            ids = t.arange(first, first + len(v), device=x.device) // k
            p = t.cat([self.project(v[:, i]) for i in self.steps], -1)
            parts.append(self.net.trajectory(self.net.encode(x[ids], p)))
        return t.cat(parts).reshape(b, k, 5)

    @t.inference_mode()
    def target(self, start, goal):
        if start.ndim != 2 or start.shape != goal.shape or start.shape[-1] != self.grid.shape[0]:
            raise ValueError("Invalid goal dimensions")
        return self.net.target(self.net.encode(self.project(start), self.project(goal)))[:, None]

    @staticmethod
    def select(v, g):
        if v.ndim != 3 or v.shape[-1] != 5 or g.shape != (len(v), 1, 5):
            raise ValueError("Incompatible vectors")
        d, s, r = Pair.compare(v, g)
        unit = s.new_tensor([30.0, 0.3 * 180 / t.pi])
        cost = (s + r).sqrt() * unit
        if not t.isfinite(cost).all():
            raise ValueError("Non-finite cost")
        return dict(
            cost=cost,
            choice=cost.argmin(1),
            offset=d * unit[[0, 0, 1]],
            mean_only=s.sqrt() * unit,
            residual_rms=r.sqrt() * unit,
        )

    def forward(self, start, goal, rollout, batch=256):
        return self.select(self.candidates(start, rollout, batch), self.target(start, goal))
