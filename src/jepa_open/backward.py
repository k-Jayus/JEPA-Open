"""Frozen PushT trajectory readout; accepts only visual coefficients, never simulated labels."""

from pathlib import Path

import torch as t
from torch import nn

from .common import WEIGHTS

ROOT = Path(__file__).resolve().parent


class Head(nn.Module):
    def __init__(self, d=25, steps=3, width=48, depth=4):
        super().__init__()
        self.d = d
        self.register_buffer("scale", t.ones(d))
        self.register_buffer("mu", t.zeros(d))
        self.encoder = nn.Sequential(
            nn.Conv2d((steps + 2) * d, width, 1, bias=False), nn.BatchNorm2d(width), nn.SiLU()
        )
        self.body = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                )
                for _ in range(depth)
            ]
        )
        self.out = nn.Conv2d(width, 7, 1)

    def forward(self, start, goal, future):
        delta = (future.unflatten(-1, (-1, self.d)) - start.unsqueeze(-2)) / self.scale
        x = t.cat(
            [(start - self.mu) / self.scale, (goal - start) / self.scale, delta.flatten(-2)], -1
        )
        x = self.encoder(x.permute(0, 3, 1, 2))
        for layer in self.body:
            x = layer(x)
        return self.out(x).mean((2, 3)) * 5


class Backward(nn.Module):
    """Candidate-wise readout calibrated for 25-step PushT in reference coordinates r.

    start, goal: [B,1023]. rollout: [B,K,5,1023], excludes the initial state.
    Use the unscaled-by-tau inputs (r, not w=r/tau) stored by the frozen pipeline.
    Returns two costs, in pixels and degrees, and two independent argmins.
    """

    def __init__(self, variant="DM_roll", directory=WEIGHTS):
        super().__init__()
        if variant not in {s + "_" + m for s in ("DM", "D") for m in ("roll", "last", "image")}:
            raise ValueError("Unknown calibration variant")
        path = Path(directory)
        ch = t.load(path / (variant + ".pt"), map_location="cpu", weights_only=True)
        grid = t.load(path / "grid.pt", map_location="cpu", weights_only=True)
        self.register_buffer("grid", grid["grid"])
        self.register_buffer("bias", grid["bias"])
        self.head = Head()
        self.head.load_state_dict(ch)
        self.steps = (0, 2, 4) if variant.endswith("roll") else (4, 4, 4)
        self.eval().requires_grad_(False)

    def project(self, r):
        return (r @ self.grid + self.bias).reshape(-1, 14, 14, self.head.d)

    def raw(self, start, goal, rollout, batch=256):
        if self.training:
            raise RuntimeError("Inference only, call .eval()")
        if rollout.ndim != 4 or rollout.shape[-2:] != (5, self.grid.shape[0]):
            raise ValueError("Expected [B,K,5,1023] projected trajectory")
        b, k = rollout.shape[:2]
        if (
            start.shape != (b, self.grid.shape[0])
            or goal.shape != start.shape
            or min(b, k, batch) < 1
        ):
            raise ValueError("Invalid initial, goal, or candidate batch")
        if not all(t.isfinite(a).all() for a in (start, goal, rollout)):
            raise ValueError("Non-finite input")
        x, g = self.project(start), self.project(goal)
        chunks = []
        for first in range(0, b * k, batch):
            segment = rollout.flatten(0, 1)[first : first + batch]
            ids = t.arange(first, first + len(segment), device=x.device) // k
            p = t.cat([self.project(segment[:, j]) for j in self.steps], -1)
            chunks.append(self.head(x[ids], g[ids], p))
        return t.cat(chunks).reshape(b, k, 7)

    @staticmethod
    def decode(raw):
        # The calibrated second moment is sum(mean**2) + predicted residual energy.
        second = t.stack((raw[..., :2].square().sum(-1), raw[..., 2].square()), -1)
        noise = raw[..., 3:5].clamp(-6, 3).exp()
        unit = raw.new_tensor([30.0, 0.3 * 180 / t.pi])
        cost = (second + noise).sqrt() * unit
        if not t.isfinite(cost).all():
            raise ValueError("Non-finite task costs")
        return dict(
            cost=cost,
            choice=cost.argmin(1),
            offset=raw[..., :3] * unit[[0, 0, 1]],
            residual_rms=noise.sqrt() * unit,
            mean_only=second.sqrt() * unit,
            direct=raw[..., 5:] * unit,
        )

    @t.inference_mode()
    def forward(self, start, goal, rollout, batch=256):
        return self.decode(self.raw(start, goal, rollout, batch))
