"""Portable paths and numeric conventions shared by replay and live evaluation."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WEIGHTS = ROOT / "checkpoints"
EXTERNAL = Path(os.getenv("JEPA_ASSETS", ROOT / ".external")).expanduser().resolve()
NAMES = (
    "search",
    "feedback",
    "physical",
    "response",
    "vit",
    "transfer",
    "retarget",
    "refinement",
    "single",
    "closed",
    "matching",
)
SIZES = dict(zip(NAMES, (50, 512, 2048, 2048, 1024, 512, 512, 2048, 2816, 3072, 1536)))
SEEDS = dict(
    zip(
        NAMES,
        (
            None,
            66400000,
            66100000,
            83920000,
            84130000,
            83920000,
            83920000,
            65351000,
            91300000,
            91400000,
            95200000,
        ),
    )
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=lambda a: a.tolist())
        f.write("\n")
    os.replace(f.name, path)


def errors(state, goal):
    d = np.asarray(state, dtype="f8") - np.asarray(goal, dtype="f8")
    angle = np.abs(np.arctan2(np.sin(d[..., 4]), np.cos(d[..., 4])))
    return np.stack([np.linalg.norm(d[..., 2:4], axis=-1), np.rad2deg(angle)], -1)


def success(state, goal):
    d = np.asarray(state, dtype="f8") - np.asarray(goal, dtype="f8")
    return (np.linalg.norm(d[..., :4], axis=-1) < 20) & (errors(state, goal)[..., 1] < 20)


def physical_components(y, pred):
    """Return SSE and response energy per mirror group and component."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    truth = y[:, :, 0] - y[:, :, 1]
    read = pred[:, :, 0] - pred[:, :, 1]

    def parts(a, b):
        return np.stack([((a - b) ** 2).sum(axis=(1, 2)), (a * a).sum(axis=(1, 2))], 1)

    return {
        name: parts(fn(truth), fn(read))
        for name, fn in (
            ("all", lambda z: z),
            ("sum", lambda z: z[:, :1] + z[:, 1:]),
            ("difference", lambda z: z[:, :1] - z[:, 1:]),
        )
    }


def response_rate(terms):
    sse, energy = terms.sum(0)
    require(energy > 0, "Zero measured action response")
    return 100 * (1 - sse / energy)
