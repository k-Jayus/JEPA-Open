"""Frozen model components. No simulator, archived outputs or task labels here."""

import math
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import Resize

from ._vendor.proprio import ProprioceptiveEmbedding
from ._vendor.visual_world_model import VWorldModel
from ._vendor.vit import ViTPredictor
from .backward import Backward
from .common import EXTERNAL, WEIGHTS, require
from .factor import Separate

PROPRIO_MEAN = [236.6155, 264.5674, -2.93032027, 2.54307914]
PROPRIO_STD = [101.1202, 87.0112, 74.84556075, 74.14009094]
FILES = {
    "D": "dinov2_vits14_pretrain.pth",
    "M": "mobilenet_v3_small-047dcff4.pth",
    "V": "vit_b_16-c867db91.pth",
    "world": "DW-P.pt",
}


def configure(device="auto", threads=2, memory=None):
    torch.set_num_threads(threads)
    torch.manual_seed(20261222)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda":
        require(
            torch.cuda.is_available(), "CUDA unavailable. Use --device cpu or check the driver."
        )
        if memory is not None:
            require(0 < memory <= 1, "GPU memory fraction must be in (0,1]")
            torch.cuda.set_per_process_memory_fraction(
                memory, device.index if device.index is not None else torch.cuda.current_device()
            )
    return device


def state(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} missing. See docs/ASSETS.md and scripts/assets.py.")
    return torch.load(path, map_location="cpu", weights_only=True)


def frozen(m, device):
    m.to(device)
    m.requires_grad_(False)
    m.eval()
    require(
        not any(p.requires_grad for p in m.parameters())
        and not any(v.training for v in m.modules()),
        "Module not frozen",
    )
    return m


def arr(x):
    return x.detach().cpu().numpy()


class Prepared(nn.Identity):
    name = "prepared_patch"
    emb_dim = 384


class Predictor:
    def __init__(self, device, external):
        torch.manual_seed(20261222)
        predictor = ViTPredictor(
            num_patches=196, num_frames=3, dim=404, depth=6, heads=16, mlp_dim=2048, dropout=0.1
        )
        wm = VWorldModel(
            224,
            3,
            1,
            Prepared(),
            ProprioceptiveEmbedding(1, 1, 4, 10),
            ProprioceptiveEmbedding(1, 1, 10, 10),
            None,
            predictor,
            10,
            10,
            1,
            1,
            1,
        )
        weights = state(external / FILES["world"])
        require(
            set(weights) == {"action_encoder", "proprio_encoder", "predictor"},
            "Incomplete predictor",
        )
        for tag, w in weights.items():
            getattr(wm, tag).load_state_dict(w, strict=True)
        self.wm = frozen(wm, device)

    def __call__(self, patches, body, actions):
        z, _ = self.wm.rollout(dict(visual=patches, proprio=body), actions)
        return z["visual"], z["proprio"]

    def target_body(self, proprio):
        return self.wm.encode_proprio(proprio[:, None])[:, 0]


class Encoder:
    def __init__(self, key, device, external):
        require(key in ("D", "M", "V"), f"Unknown visual encoder {key}")
        self.key = key
        self.device = device
        if key == "D":
            os.environ["XFORMERS_DISABLED"] = "1"
            from ._vendor.dinov2.hub.backbones import dinov2_vits14

            net = dinov2_vits14(pretrained=False)
            self.resize = Resize(196)
        else:
            net = (models.mobilenet_v3_small if key == "M" else models.vit_b_16)(weights=None)
        net.load_state_dict(state(external / FILES[key]), strict=True)
        if key == "M":
            net = net.features[:12].to(memory_format=torch.channels_last)
        self.net = frozen(net, device)

    def __call__(self, rgb, cpu_transform=False):
        v = torch.as_tensor(rgb, device="cpu" if cpu_transform else self.device)
        require(
            v.shape[-3:] == (224, 224, 3) and v.dtype == torch.uint8,
            "Expected RGB uint8 at 224x224",
        )
        v = v.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5)
        v = v.to(self.device)
        if self.key == "D":
            return self.net.forward_features(self.resize(v))["x_norm_patchtokens"]
        x = (
            (v + 1) * 0.5 - v.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / v.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=False, allow_tf32=False
        ):
            if self.key == "M":
                z = self.net(x.contiguous(memory_format=torch.channels_last)).permute(0, 2, 3, 1)
            else:
                p = self.net._process_input(x)
                z = self.net.encoder(
                    torch.cat((self.net.class_token.expand(len(x), -1, -1), p), dim=1)
                )[:, 1:]
        return z.contiguous().flatten(1)


class Reference:
    """The same index ordering is used in the local maps and DINO patch basis."""

    def __init__(self, device, weights):
        self.device = device
        self.weights = weights
        self.maps = {}
        with np.load(weights / "basis.npz") as a:
            self.mu, self.U, self.gain = [
                torch.as_tensor(a[k], device=device) for k in ("mu", "U", "gain")
            ]
        with np.load(weights / "geometry.npz") as a:
            self.L = torch.as_tensor(a["L"], device=device)
            self.tau = math.sqrt(float(a["c"]))

    def local(self, key):
        if key not in self.maps:
            with np.load(self.weights / (key + ".npz")) as a:
                self.maps[key] = tuple(
                    torch.as_tensor(a[k], device=self.device) for k in ("mu", "weight")
                )
        return self.maps[key]

    def project(self, patch):
        return (patch.flatten(-2) - self.mu) @ self.U

    def expand(self, code):
        return (self.mu + code @ self.U.T).unflatten(-1, (196, 384))

    def __call__(self, key, features):
        if key == "D":
            return self.project(features) * self.gain, None
        mu, w = self.local(key)
        z = features - mu
        h = z @ w
        return ((h - h.mean(-1, keepdim=True)) @ self.L.T) * self.tau, z


class Refinement:
    def __init__(self, device, weights):
        with np.load(weights / "refinement.npz") as z:
            self.Q, self.coef = [torch.as_tensor(z[k], device=device) for k in ("Q", "coef")]

    def __call__(self, feature, code):
        return code + (feature - (feature @ self.Q) @ self.Q.T) @ self.coef


@dataclass
class ImageCode:
    patches: torch.Tensor
    code: torch.Tensor


@dataclass
class Forecast:
    trajectory: torch.Tensor
    patches: torch.Tensor
    body: torch.Tensor


class Scores:
    """Select a task after feature generation. Only the published loss uses target body state."""

    @staticmethod
    def apply(head, v, g, task):
        vals = head.select(v, g)
        k = {"position": 0, "angle": 1}[task]
        return vals["cost"][0, :, k], vals["offset"][0]

    @staticmethod
    def published(pred, goal, target_body):
        return (pred.patches - goal.patches).square().mean((-1, -2)) + (
            pred.body - target_body
        ).square().mean(-1)


class System:
    """One predictor with replaceable encoders, maps, refinement, readouts and scoring."""

    def __init__(self, device, batch=32, weights=WEIGHTS, external=EXTERNAL):
        self.device = device
        self.batch = batch
        self.weights = Path(weights)
        self.external = Path(external)
        require(batch > 0, "Use a positive batch size")
        self.encoders = {}
        self.heads = {}
        self.scoring = Scores()
        self.calls = 0

    @cached_property
    def predictor(self):
        return Predictor(self.device, self.external)

    @cached_property
    def reference(self):
        return Reference(self.device, self.weights)

    @cached_property
    def refine(self):
        return Refinement(self.device, self.weights)

    @cached_property
    def static(self):
        with np.load(self.weights / "metric.npz") as a:
            s = a["static"]
            s = s / np.sqrt(np.trace(s.T @ a["C"] @ s)) / self.reference.tau
            act = a["D"] / np.sqrt(a["trace_MC"]) / self.reference.tau
        return {k: self.tensor(v).double() for k, v in [("static", s), ("action", act)]}

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def normalize(self, p):
        x = self.tensor(p).float()
        return (x - x.new_tensor(PROPRIO_MEAN)) / x.new_tensor(PROPRIO_STD)

    def encoder(self, key):
        if key not in self.encoders:
            self.encoders[key] = Encoder(key, self.device, self.external)
        return self.encoders[key]

    def encode(self, rgb, key):
        if key == "mean":
            n = math.prod(rgb.shape[:-3])
            r = self.reference
            return ImageCode(
                r.mu.view(1, 196, 384).expand(n, -1, -1), r.mu.new_zeros((n, r.U.shape[1]))
            )
        source = {"raw": "D", "M+": "M"}.get(key, key)
        feat = self.encoder(source)(rgb)
        ref = self.reference
        if key == "raw":
            return ImageCode(feat, ref.project(feat))
        code, z = ref(source, feat)
        if key == "M+":
            code = self.refine(z, code)
        return ImageCode(ref.expand(code), code)

    def forecast(self, source, proprio, actions):
        """Only the true current observation goes through the visual map."""
        cmd = self.tensor(actions).reshape(len(actions), -1, 10).float()
        p = self.normalize(proprio).reshape(1, 1, 4)
        x = source.patches[:, None]
        seq = []
        final = []
        body = []
        for u in cmd.split(self.batch):
            n = len(u)
            y, b = self.predictor(
                x.expand(n, -1, -1, -1).contiguous(), p.expand(n, 1, 4).contiguous(), u
            )
            seq.append(self.reference.project(y[:, 1:]))
            final.append(y[:, -1].contiguous())
            body.append(b[:, -1].contiguous())
        self.calls += 1
        return Forecast(torch.cat(seq)[None], torch.cat(final), torch.cat(body))

    @cached_property
    def linear_probe(self):
        with np.load(self.weights / "probe.npz") as z:
            return self.tensor(z["coef"]).double(), self.tensor(z["intercept"]).double()

    def describe_prediction(self, pred, choice):
        # Diagnostics only. The policy has already chosen its command index.
        w, b = self.linear_probe
        return arr(pred.trajectory[0, choice].double() / self.reference.tau @ w + b)

    def head(self, key):
        if key not in self.heads:
            if key == "joint":
                head = Backward(directory=self.weights)
            else:
                require(key in ("roll", "plus", "last", "image", "real3"), f"Unknown readout {key}")
                head = Separate(key if key in ("last", "image") else "roll", directory=self.weights)
                if key in ("real3", "plus"):
                    head.net.load_state_dict(state(self.weights / f"pair_DM_{key}.pt"), strict=True)
            self.heads[key] = frozen(head, self.device)
        return self.heads[key]

    def score(self, method, task, src, goal, pred, cache, goal_proprio=None):
        require(
            (goal_proprio is not None) == (method == "published"),
            "Unexpected goal proprioception access",
        )
        if method == "published":
            target = self.predictor.target_body(self.normalize(goal_proprio).reshape(1, 4))
            cost = self.scoring.published(pred, goal, target)
        elif method in ("static", "action"):
            d = pred.trajectory[0, :, -1].double() - goal.code.double()
            cost = (d @ self.static[method]).square().sum(-1)
        else:
            require(pred.trajectory.shape[2] == 5, "Five-step readout requires 25 simulation steps")
            head = self.head(method)
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=False, allow_tf32=False
            ):
                if method == "joint":
                    val = head(src.code, goal.code, pred.trajectory)["cost"][0]
                    cost = val[:, int(task == "angle")]
                else:
                    if method not in cache:
                        cache[method] = head.candidates(src.code, pred.trajectory)
                    g = head.target(src.code, goal.code)
                    cost, offset = self.scoring.apply(head, cache[method], g, task)
                    require(torch.isfinite(cost).all(), "Nonfinite task score")
                    return arr(cost), dict(
                        offset=arr(offset), candidates=arr(cache[method][0]), target=arr(g[0, 0])
                    )
        require(torch.isfinite(cost).all(), "Nonfinite task score")
        return arr(cost), {}
