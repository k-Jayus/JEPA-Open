"""Fit a local input map without changing the paper protocols or checkpoint directory."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .common import DATA, require, sha
from .model import frozen
from .reconstruct import Train, local_ridge

KEY = "user"
PAIRS = 1024


def load_encoder(path, checkpoint, device):
    """Import an explicitly selected, trusted local Python file. Never load code from YAML."""
    path = Path(path).resolve()
    require(path.is_file() and path.suffix == ".py", "Expected a trusted local .py file")
    spec = importlib.util.spec_from_file_location("_jepa_local_encoder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    require(hasattr(module, "MyEncoder"), "Define class MyEncoder in the encoder file")
    kwargs = {"checkpoint": Path(checkpoint).resolve()} if checkpoint else {}
    model = module.MyEncoder(**kwargs)
    require(callable(getattr(model, "encode", None)), "MyEncoder must implement encode(images)")
    if isinstance(model, torch.nn.Module):
        frozen(model, device)
    return model


class Features:
    """The plugin gets only an independent RGB batch, on the same path at fit and test time."""

    def __init__(self, model, device, batch):
        self.model = model
        self.device = device
        self.batch = batch
        self.shape = None
        require(batch > 0, "Use a positive encoder batch size")

    @torch.inference_mode()
    def __call__(self, rgb):
        images = np.asarray(rgb)
        require(
            images.dtype == np.uint8 and images.shape[-3:] == (224, 224, 3) and images.size,
            "Expected RGB uint8 at 224 x 224",
        )
        images = images.reshape(-1, 224, 224, 3)
        out = []
        for start in range(0, len(images), self.batch):
            batch = images[start : start + self.batch].copy()
            result = self.model.encode(batch)
            require(isinstance(result, (np.ndarray, torch.Tensor)), "Return an array or tensor")
            x = torch.as_tensor(result, device=self.device)
            require(
                x.is_floating_point() and x.ndim >= 2 and len(x) == len(batch) and x.numel(),
                "Expected floating features [batch, ...] with one nonempty row per image",
            )
            if self.shape is None:
                self.shape = tuple(x.shape[1:])
            require(tuple(x.shape[1:]) == self.shape, "Encoder changed its feature shape")
            x = x.float().flatten(1)
            require(torch.isfinite(x).all().item(), "Encoder returned nonfinite features")
            out.append(x)
        return torch.cat(out)


def fit_map(means):
    require(means.ndim == 2 and len(means) >= 2 and means.shape[1], "Invalid pair means")
    require(torch.isfinite(means).all().item(), "Nonfinite reference features")
    require((means != means[0]).any().item(), "All reference pair means are identical")
    mu, weight = local_ridge(means.double().cpu())
    require(np.isfinite(mu).all() and np.isfinite(weight).all(), "Nonfinite reference map")
    return mu, weight


@torch.inference_mode()
def fit_reference(encoder, assets):
    train = Train(assets)
    means = []
    done = 0
    for images in train.batches("pairs", PAIRS, max(1, encoder.batch // 2)):
        f = encoder(images).reshape(len(images), 2, -1).cpu()
        if done == 0:
            check = encoder(images[0, 0])[0].cpu()
            require(
                torch.allclose(f[0, 0], check, rtol=1e-3, atol=1e-4),
                "Features changed on a repeated image. Check preprocessing, eval mode and batch.",
            )
        means.append(f.mean(1, dtype=torch.float64))
        done += len(images)
        if done % 128 == 0 or done == PAIRS:
            print(f"Encoded {done}/{PAIRS} training pairs", flush=True)
    require(done == PAIRS, "Incomplete training pairs")
    return fit_map(torch.cat(means))


def map_identity(script, checkpoint, weights):
    return dict(
        version=1,
        encoder=sha(script),
        checkpoint=sha(checkpoint) if checkpoint else None,
        pairs=sha(DATA / "pairs.npz"),
        geometry=sha(weights / "geometry.npz"),
        basis=sha(weights / "basis.npz"),
    )


@torch.inference_mode()
def attach(net, script, checkpoint, batch, dest, reuse=None):
    """Install one encoder and its own fitted weights in this System instance only."""
    signature = map_identity(script, checkpoint, net.weights)
    model = load_encoder(script, checkpoint, net.device)
    name = getattr(model, "name", Path(script).stem)
    require(isinstance(name, str) and 0 < len(name) <= 96, "Use a short encoder name")
    encoder = Features(model, net.device, batch)
    ref = net.reference
    require(ref.L.shape == (PAIRS - 1, PAIRS), "Use the full 1,024-pair reference weights")
    # An independent, fixed RGB probe catches changed preprocessing or weights on reuse.
    probe = np.random.default_rng(1).integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
    observed = encoder(probe).cpu().numpy()
    if reuse is None:
        mu, weight = fit_reference(encoder, net.external)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            np.savez(f, mu=mu, weight=weight, probe=observed, identity=json.dumps(signature))
    else:
        dest = Path(reuse)
        with np.load(dest, allow_pickle=False) as f:
            require(json.loads(str(f["identity"])) == signature, "Encoder or reference changed")
            expected = f["probe"]
            require(
                observed.shape == expected.shape
                and np.allclose(observed, expected, rtol=1e-3, atol=1e-4),
                "Feature probe changed since fitting. Fit a new map.",
            )
            mu, weight = f["mu"], f["weight"]
    dim = observed.shape[1]
    require(
        mu.shape == (dim,)
        and weight.shape == (dim, PAIRS)
        and mu.dtype == weight.dtype == np.float32
        and np.isfinite(mu).all()
        and np.isfinite(weight).all(),
        "Invalid local map",
    )
    ref.maps[KEY] = (net.tensor(mu), net.tensor(weight))
    net.encoders[KEY] = encoder
    return dict(name=name, features=dim, map_sha256=sha(dest), **signature)


def coordinates(features, mu, weight):
    q = np.asarray(features)
    require(np.issubdtype(q.dtype, np.floating), "Supply floating query features")
    q = np.atleast_2d(q)
    require(q.ndim == 2 and q.shape[1] == len(mu) and len(q), "Expected query [B,D] or [D]")
    h = (q.astype(np.float32) - mu) @ weight
    h -= h.mean(1, keepdims=True)
    require(np.isfinite(h).all(), "Nonfinite query coefficients")
    return h
