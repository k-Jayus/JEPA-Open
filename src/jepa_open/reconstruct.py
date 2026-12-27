"""Rebuild our adapters and readouts. Frozen third-party parameters are never optimized."""

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.linalg import solve

from .common import DATA, EXTERNAL, WEIGHTS, dump, load, require, sha
from .factor import Pair
from .model import PROPRIO_MEAN, PROPRIO_STD, System, arr, state
from .simulation import MU, SD, check_pusher, fixed, init_env, run_commands


class Train:
    """Read only the registered training groups. Check video bytes before decoding."""

    def __init__(self, external):
        self.home = Path(external) / "pusht_noise/train"
        self.hashes = json.loads((DATA / "pusht.json").read_text())
        cv2.setNumThreads(1)

    def path(self, relative):
        p = self.home / relative
        if not p.exists():
            raise FileNotFoundError(f"{p} missing. Run scripts/assets.py --data first.")
        require(sha(p) == self.hashes[relative], f"Dataset mismatch {relative}")
        return p

    def frames(self, row):
        parent, ids, digest = row
        video = self.path(f"obses/episode_{int(parent):03d}.mp4")
        reader = cv2.VideoCapture(str(video))
        frames = []
        try:
            require(reader.isOpened(), f"Cannot decode episode {parent}")
            for i in ids:
                reader.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, image = reader.read()
                require(ok, f"Missing image {parent}/{i}")
                frames.append(image[:, :, ::-1])
        finally:
            reader.release()
        rgb = np.stack(frames)
        if digest is not None:
            x = (rgb.transpose(0, 3, 1, 2).astype("f4") / 255.0 - 0.5) / 0.5
            require(
                hashlib.sha256(np.ascontiguousarray(x)).hexdigest() == digest,
                f"Wrong reference pixels {parent}",
            )
        return rgb

    def batches(self, group, n, batch):
        a = load(group)
        require(0 < n <= len(a["parent"]), f"Invalid size for {group}")
        jobs = list(zip(a["parent"][:n], a["frame"][:n], a.get("rgb_digest", [None] * n)))
        # Bounded prefetch. Some OpenCV builds already parallelize video reads internally.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for start in range(0, n, batch):
                yield np.stack(list(pool.map(self.frames, jobs[start : start + batch])))

    @lru_cache(maxsize=3)
    def array(self, k):
        return state(self.path(k + ".pth")).float()

    def controls(self, group, n):
        s = load(group)
        ids = s["parent"][:n, None]
        frames = s["frame"][:n]
        proprio = torch.cat(
            (self.array("states")[ids, frames, :2], self.array("velocities")[ids, frames]), -1
        )
        p = (proprio - torch.tensor(PROPRIO_MEAN)) / torch.tensor(PROPRIO_STD)
        a = self.array("rel_actions")[ids, frames[:, :1] + np.arange(35)] / 100.0
        a = (a - torch.from_numpy(MU)) / torch.from_numpy(SD)
        return p, a.reshape(n, 7, 10)


def local_ridge(x):
    """Dual kernel ridge on centered pair means, with a mean-zero coefficient constraint."""
    mu = x.mean(0)
    x = x - mu
    scale = (x.square().sum() / len(x)).sqrt()
    x /= scale
    eye = torch.eye(len(x), dtype=x.dtype)
    center = eye - 1.0 / len(x)
    gram = center @ (x @ x.T) @ center
    reg = (gram + gram.T) * 0.5 + 0.01 * eye
    sol = torch.linalg.solve(reg, center)
    require(float((reg @ sol - center).abs().max()) < 1e-8, "Local ridge residual")
    weight = torch.empty((x.shape[1], len(x)), dtype=torch.float32)
    for j in range(0, len(weight), 2048):
        weight[j : j + 2048] = ((x[:, j : j + 2048].T @ sol) / scale).float()
    return mu.float().numpy(), weight.numpy()


def factor_reference(means):
    mu = means.mean(0)
    x = means - mu
    c = x.square().sum() / len(x)
    x.div_(c.sqrt())
    gram = x @ x.T
    lam, V = torch.linalg.eigh(gram)
    require(
        abs(float(lam[0])) < 1e-8 and lam[1] > lam[-1] * 1e-12, "Invalid centered reference rank"
    )
    lam = lam[1:].flip(0)
    V = V[:, 1:].flip(1)
    # Resolve only the sign ambiguity. No deployed coefficients are needed for re-fitting.
    if len(means) == 1024:
        gauge = load("signs")
        indices = torch.arange(len(lam))
        pivot = V[gauge["anchors"], indices]
        V *= torch.sign(pivot) * torch.from_numpy(gauge["signs"])
    L = lam.sqrt()[:, None] * V.T
    U = (x.T @ V) / lam.sqrt()
    residual = float((U.T @ U - torch.eye(len(lam), dtype=U.dtype)).abs().max())
    require(residual < 1e-7, "Nonorthogonal reference basis")
    return dict(
        mu=mu.float().numpy(),
        U=U.float().numpy(),
        gain=(lam / (lam + 0.01)).float().numpy(),
        L=L.numpy(),
        eigen=lam.numpy(),
        c=c.numpy(),
    ), residual


@torch.no_grad()
def references(net, train, n):
    dest = net.weights
    summary = {}
    for key in ("D", "M", "V"):
        encoder = net.encoder(key)
        rows = []
        for raw in train.batches("pairs", n, 24 if key == "D" else 16):
            y = encoder(raw, cpu_transform=True).reshape(len(raw), 2, -1).cpu()
            rows.append(y.mean(1, dtype=torch.float64))
        x = torch.cat(rows)
        del rows
        if key == "D":
            basis, res = factor_reference(x)
            np.savez(dest / "basis.npz", **basis)
            np.savez(dest / "geometry.npz", L=basis["L"].astype("f4"), c=basis["c"])
            summary["orthogonality"] = res
            del basis
        else:
            mu, w = local_ridge(x)
            np.savez(dest / f"{key}.npz", mu=mu, weight=w)
            summary[key + "_shape"] = list(w.shape)
        print(f"Rebuilt {key} from {len(x)} train pairs", flush=True)
        del x
    return summary


def window(x):
    return x[:, :7].unfold(1, 3, 1).transpose(-1, -2).reshape(-1, 3, x.size(-1))


@torch.no_grad()
def refine_mapping(net, train, n):
    """Three teacher refreshes on the same observed clips. Responses use t+3 through t+7."""
    ref = net.reference
    mu, w = ref.local("M")
    Q = torch.linalg.qr((w - w.mean(1, keepdim=True))[:, :-1].double(), mode="reduced").Q.float()
    p, a = train.controls("clips", n)
    p = net.tensor(p)
    a = net.tensor(a)
    features = []
    for raw in train.batches("clips", n, 64):
        rows = raw.reshape(-1, 224, 224, 3)
        features.append(
            torch.cat(
                [net.encoder("M")(rows[i : i + 512]) for i in range(0, len(rows), 512)]
            ).reshape(len(raw), 8, -1)
        )
    z = torch.cat(features) - mu
    del features
    h = z @ w
    h -= h.mean(-1, keepdim=True)
    base = (h @ ref.L.T) / (1.0 / ref.tau)
    v = z - (z @ Q) @ Q.T
    del h, z
    x = v[:, 3:].flatten(0, 1).contiguous()
    gram = x.T @ x
    reg = 0.02 * gram.diag().mean()
    require(float(reg) > 0, "Empty nullspace features")
    gram.diagonal().add_(reg)
    factor = torch.linalg.cholesky(gram.double())
    del gram
    coef = None
    report = []
    wm = net.predictor.wm
    for iteration in range(3):
        targets = []
        for j in range(0, n, 8):
            sl = slice(j, j + 8)
            code = base[sl]
            if coef is not None:
                code = code + v[sl] @ coef
            obs = dict(visual=ref.expand(window(code)), proprio=window(p[sl]))
            y = wm.predict(wm.encode(obs, window(a[sl])))[:, -1, :, :384]
            targets.append(ref.project(y).reshape(-1, 5, ref.U.shape[1]))
        res = (torch.cat(targets) - base[:, 3:]).flatten(0, 1)
        rhs = (x.T @ res).double()
        coef = torch.cholesky_solve(rhs, factor).float()
        coef = coef - Q @ (Q.T @ coef)
        before = float(res.double().square().mean())
        after = float((x @ coef - res).double().square().mean())
        require(
            math.isfinite(after) and after <= before + 1e-7,
            "Refinement solve increased residual error",
        )
        report.append(dict(iteration=iteration + 1, before=before, after=after))
        print(f"Refinement {iteration + 1}/3, residual MSE {before:.6g} to {after:.6g}", flush=True)
    conservation = float((Q.T @ coef).norm() / coef.norm().clamp_min(1.0e-12))
    require(conservation < 1.0e-4, "Reference conservation failure")
    np.savez(net.weights / "refinement.npz", Q=arr(Q), coef=arr(coef))
    return dict(history=report, relative_leak=conservation, regularization=float(reg))


@torch.no_grad()
def probe(net, train, n):
    inputs = load("probe_inputs")
    i = inputs["parent"][:n]
    j = inputs["frame"][:n, 0]
    state = train.array("states")[i, j].double().numpy()
    pos = state[:, 2:4]
    theta = state[:, 4]
    cos = np.cos(theta)
    sin = np.sin(theta)
    labels = np.c_[pos, cos, sin, pos + 285.0 / 7 * np.c_[-sin, cos], state[:, :2]]
    u = np.concatenate(
        [
            arr(
                net.reference.project(net.encoder("D")(rgb, cpu_transform=True)) / net.reference.tau
            )
            for rgb in train.batches("probe_inputs", n, 32)
        ]
    ).astype(float)
    a = u - u.mean(0)
    b = labels - labels.mean(0)
    reg = 0.01 * (a * a).sum() / u.shape[1]
    coef = np.linalg.solve(a.T @ a + reg * np.eye(u.shape[1]), a.T @ b)
    np.savez(
        net.weights / "probe.npz",
        coef=coef,
        intercept=labels.mean(0) - u.mean(0) @ coef,
        penalty=reg,
    )
    return dict(images=n, regularization=reg)


@torch.no_grad()
def metric(net, train, n):
    perm = load("geometry")["perm"] if n == 4096 else np.roll(np.arange(n), 1)
    require(not np.any(perm == np.arange(n)), "A shuffled future must come from a different clip")
    p, a = train.controls("geometry", n)
    altered = a.clone()
    altered[:, 2:] = a[perm, 2:]
    cmds = torch.stack([a, altered], 1)
    u = []
    end = []
    ref = net.reference
    idx = 0
    for rgb in train.batches("geometry", n, 8):
        sl = slice(idx, idx + len(rgb))
        idx += len(rgb)
        patches = net.encoder("D")(rgb, cpu_transform=True)
        u.append(arr(ref.project(patches) / ref.tau))
        y = patches.reshape(-1, 8, 196, 384)[:, :3].repeat_interleave(2, 0)
        body = net.tensor(p[sl, :3]).repeat_interleave(2, 0)
        patch, _ = net.predictor(y, body, net.tensor(cmds[sl]).reshape(-1, 7, 10))
        end.append(arr(ref.project(patch[:, -1]) / ref.tau))
    predicted = np.concatenate(end).astype(float)
    delta = predicted[::2] - predicted[1::2]
    sig = delta.T @ delta / (2 * len(delta))
    eig = np.load(net.weights / "basis.npz")["eigen"]
    u = np.concatenate(u).astype(float) * (eig / (eig + 0.01))
    w = u - u.mean(0)
    cov = w.T @ w / len(w)
    eigenvalues, v = np.linalg.eigh(cov)
    eigenvalues = eigenvalues.clip(0)
    keep = eigenvalues > eigenvalues.max() * 1.0e-8
    white = (v[:, keep] / np.sqrt(eigenvalues[keep])) @ v[:, keep].T
    static = (v / np.sqrt(eigenvalues + eigenvalues.mean())) @ v.T
    m = white @ sig @ white
    d, axes = np.linalg.eigh((m + m.T) * 0.5)
    trace = (m * cov.T).sum()
    require(trace > 0, "Empty action metric")
    np.savez(
        net.weights / "metric.npz",
        C=cov,
        D=axes * np.sqrt(d.clip(0)),
        static=static,
        trace_MC=trace,
    )
    return dict(clips=n, trace=trace)


@torch.no_grad()
def grid(net, train, n):
    """The 13 pose maps and 12 visual channels define the 25-channel spatial projection."""
    anchors = load("anchors")["seed"][:n]
    positions = []
    codes = []
    for start in range(0, len(anchors), 32):
        frames = []
        for seed in anchors[start : start + 32]:
            inputs, d = init_env(int(seed))
            frames.append(inputs["rgbg"])
            positions.append(d["goal"][2:5])
        codes.append(arr(net.encode(np.stack(frames), "D").code))
    u = arr(net.reference.U)
    x = (np.concatenate(codes) @ u.T).reshape(-1, 196, 384)
    poses = np.asarray(positions, dtype=float)
    theta = poses[:, 2:3]
    axis = np.stack([np.cos(theta), np.sin(theta)], 2)
    normal = np.stack([-np.sin(theta), np.cos(theta)], 2)
    points = np.stack(np.meshgrid(*[np.arange(14) * 512 / 14 + 256 / 14] * 2), -1).reshape(196, 2)
    delta = points[None] - poses[:, None, :2]
    a = (delta * axis).sum(-1)
    b = (delta * normal).sum(-1)
    dots = [
        np.exp(-((a - i) ** 2 + (b - j) ** 2) / (2 * 21**2))
        for i, j in [(0, 0), (0, 116), (-50, 14), (50, 14)]
    ]
    stem = np.exp(-((a / 24) ** 2 + (np.maximum(abs(b - 74) - 33, 0) / 17) ** 2) / 2)
    bar = np.exp(-((np.maximum(abs(a) - 46, 0) / 18) ** 2 + ((b - 15) / 20) ** 2) / 2)
    occ = np.maximum(bar, stem)
    target = np.stack(
        [
            occ,
            occ * axis[..., 0],
            occ * axis[..., 1],
            bar,
            stem,
            *dots,
            occ * np.cos(2 * theta),
            occ * np.sin(2 * theta),
            occ * np.cos(3 * theta),
            occ * np.sin(3 * theta),
        ],
        -1,
    )
    center = target.mean(0)
    flat = x.reshape(-1, 384)
    design = flat.astype(float)
    gram = design.T @ design
    w = solve(
        gram + np.eye(384) * 0.1 * np.trace(gram) / 384,
        design.T @ (target - center).reshape(len(flat), -1),
        assume_a="pos",
    )
    _, v = np.linalg.eigh((flat.T @ flat).astype(float))
    mat = np.c_[w, v[:, ::-1][:, :12]]
    lifted = (u.reshape(196, 384, -1).transpose(0, 2, 1) @ mat).transpose(1, 0, 2).copy()
    bias = np.c_[center, np.zeros((196, 12))]
    torch.save(
        dict(
            grid=torch.from_numpy(lifted.astype("f4").reshape(u.shape[1], -1)),
            bias=torch.from_numpy(bias.astype("f4").reshape(-1)),
        ),
        net.weights / "grid.pt",
    )
    return dict(anchors=n, channels=25)


def calibration_example(seed):
    src, d = fixed(seed, 4)
    ends = []
    observed = []
    for cmd in src["action"]:
        st, rgb = run_commands(seed, d, cmd)
        ends.append(st[-1])
        observed.append(rgb[[4, 14, 24]])
    check_pusher(ends, d["goal"])
    target = np.vstack([d["goal"], ends]).astype(float)[:, 2:5] - d["history"][-1, 2:5]
    target[:, 2] = np.angle(np.exp(target[:, 2] * 1j))
    return src, np.array(observed), target / np.array([30.0, 30.0, 0.3])


@torch.no_grad()
def calibration_batch(net, start, count):
    """One set of labels. R+ changes the M branch on both input roles only."""
    examples = [calibration_example(83730000 + i) for i in range(start, start + count)]
    data = {
        k: np.stack([s[k] for s, _, _ in examples]) for k in ("rgb0", "rgbg", "action", "prop0")
    }
    real = np.stack([x for _, x, _ in examples]).reshape(-1, 224, 224, 3)
    cmd = net.tensor(data["action"]).reshape(-1, 5, 10)
    pr = net.normalize(data["prop0"]).repeat_interleave(4, 0)[:, None]
    batch = {"labels": np.stack([a for _, _, a in examples]).astype("f4")}
    for key in ("D", "M", "M+"):
        src = net.encode(data["rgb0"], key)
        goal = net.encode(data["rgbg"], key)
        steps = []
        views = []
        use = real if key != "M+" else real[2::3]
        for i in range(0, len(use), 32):
            views.append(net.encode(use[i : i + 32], key).code)
        visual = torch.cat(views).reshape(count, 4, -1, src.code.shape[-1])
        patch = src.patches.repeat_interleave(4, 0)[:, None]
        for i in range(0, len(cmd), net.batch):
            sl = slice(i, i + net.batch)
            y, _ = net.predictor(patch[sl], pr[sl], cmd[sl])
            steps.append(net.reference.project(y[:, [1, 3, 5]]))
        batch[key + "_start"] = arr(src.code)
        batch[key + "_goal"] = arr(goal.code)
        batch[key + "_image"] = arr(visual[:, :, -1])
        batch[key + "_roll"] = arr(torch.cat(steps).reshape(count, 4, 3, -1))
        if key != "M+":
            batch[key + "_real3"] = arr(visual)
    return batch


def pair_loss(model, inputs, labels, ix, joint=False):
    x, goals, future = inputs
    device = x.device
    i = ix.repeat_interleave(4)
    j = torch.arange(4, device=device).repeat(len(ix))
    g = torch.randint(4, (len(i),), device=device)
    g = g + (g >= j + 1).long()
    a = x[i]
    b = goals[i, g]
    u = future[i, j]
    la = labels[i, j + 1]
    lb = labels[i, g]
    target = la - lb
    if joint:
        target[:, 2] = (torch.remainder(0.3 * target[:, 2] + math.pi, 2 * math.pi) - math.pi) / 0.3
        out = model(a, b, u)
        sq = (out[:, :3] - target).square()
        r = torch.stack([sq[:, :2].sum(-1), sq[:, 2]], -1)
        lv = out[:, 3:5].clamp(-6, 3)
        q = torch.stack([target[:, :2].norm(dim=-1), target[:, 2].abs()], -1)
        return (
            r.mean()
            + 0.25 * (r * torch.exp(-lv) + lv).mean()
            + 0.5 * (out[:, 5:] - q).square().mean()
        )
    va, vb = model(a, b, u)
    d, _, r = model.compare(va, vb)
    target[:, 2] = torch.atan2((target[:, 2] * 0.3).sin(), (target[:, 2] * 0.3).cos()) / 0.3

    def err(y):
        return torch.stack((y[..., :2].square().sum(-1), y[..., 2].square()), -1)

    q = err(d - target)
    anchor = err(va[:, :3] - la) + err(vb[:, :3] - lb)
    return q.mean() + 0.25 * (q / r + torch.log(r)).mean() + 0.25 * anchor.mean()


def train_head(net, arrays, kind, epochs):
    from .backward import Head

    device = net.device
    joint = kind == "joint"
    torch.manual_seed(102 if joint else 231)
    spatial = state(net.weights / "grid.pt")
    matrix = net.tensor(spatial["grid"])
    bias = net.tensor(spatial["bias"])

    def project(a):
        z = net.tensor(a).reshape(-1, matrix.shape[0]) @ matrix + bias
        return z.reshape(*a.shape[:-1], 14, 14, 25)

    labels = net.tensor(arrays["labels"])
    n = len(labels)
    inputs = []
    for e in ("D", "M+" if kind == "plus" else "M"):
        x = project(arrays[e + "_start"])
        goal = project(arrays[e + "_goal"])
        obs = project(arrays[e + "_image"])
        name = e + ("_real3" if kind == "real3" else "_roll")
        if kind == "image":
            p = obs.repeat(1, 1, 1, 1, 3)
        elif kind == "last":
            p = project(arrays[name][:, :, -1]).repeat(1, 1, 1, 1, 3)
        else:
            p = torch.cat([project(arrays[name][:, :, i]) for i in range(3)], -1)
        inputs.append((x, torch.cat([goal[:, None], obs], 1), p))
    model = (Head() if joint else Pair()).to(device, memory_format=torch.channels_last)
    u = torch.cat([row[0].flatten(0, 2) for row in inputs])
    model.scale.copy_(u.std(0).clamp_min(1.0e-5))
    model.mu.copy_(u.mean(0))
    del u
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    history = []
    for ep in range(epochs):
        model.train()
        losses = []
        for h, ix in enumerate(torch.randperm(n, device=device).split(64)):
            loss = pair_loss(model, inputs[(h + ep) % 2], labels, ix, joint)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        require(math.isfinite(history[-1]), f"Nonfinite loss in {kind}")
    name = "DM_roll" if joint else "pair_DM_" + kind
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, net.weights / (name + ".pt"))
    print(f"Rebuilt {kind}, {epochs} epochs, last loss {history[-1]:.5f}", flush=True)
    return dict(
        seed=102 if joint else 231,
        parameters=sum(p.numel() for p in model.parameters()),
        loss=history,
    )


def readouts(net, train, n):
    """Build batches from simulator and model, then fit each readout on exactly the same starts."""
    import tempfile

    epochs = 40 if n == 8192 else 2
    # Keep generated coefficients only during this stage. They are not release assets.
    with tempfile.TemporaryDirectory(dir=net.weights) as tmp:
        arrays = {}
        for j in range(0, n, 32):
            batch = calibration_batch(net, j, min(32, n - j))
            for k, x in batch.items():
                if k not in arrays:
                    arrays[k] = np.lib.format.open_memmap(
                        Path(tmp) / (k + ".npy"), mode="w+", dtype=x.dtype, shape=(n, *x.shape[1:])
                    )
                arrays[k][j : j + len(x)] = x
            if j % 256 == 0:
                print(f"Calibration {j + len(x)}/{n}", flush=True)
        return {
            k: train_head(net, arrays, k, epochs)
            for k in ("roll", "real3", "plus", "last", "image", "joint")
        }


STAGES = {
    "references": (references, 1024, 8),
    "refinement": (refine_mapping, 8192, 8),
    "probe": (probe, 2048, 8),
    "metric": (metric, 4096, 8),
    "grid": (grid, 1024, 8),
    "readouts": (readouts, 8192, 4),
}
OUTPUTS = {
    "references": ["basis.npz", "geometry.npz", "V.npz", "M.npz"],
    "refinement": ["refinement.npz"],
    "probe": ["probe.npz"],
    "metric": ["metric.npz"],
    "grid": ["grid.pt"],
    "readouts": [f"pair_DM_{k}.pt" for k in ("roll", "real3", "plus", "last", "image")]
    + ["DM_roll.pt"],
}


def reconstruct(device, out, quick=False, batch=32, external=EXTERNAL, resume=False):
    """All six stages form a self-consistent checkpoint directory, also in smoke mode."""
    root = Path(out).resolve()
    require(root != WEIGHTS.resolve(), "Refusing to overwrite the distributed checkpoints")
    root.mkdir(parents=True, exist_ok=True)
    inputs = Train(external)
    net = System(device, batch, root, external)
    from .model import FILES
    from .runs import fingerprint, software

    plans = [
        "pairs.npz",
        "geometry.npz",
        "signs.npz",
        "clips.npz",
        "anchors.npz",
        "probe_inputs.npz",
        "pusht.json",
    ]
    settings = dict(
        profile="miniature" if quick else "paper",
        batch=batch,
        **software(device),
        inputs=fingerprint([DATA / f for f in plans], DATA),
        external=fingerprint([Path(external) / f for f in FILES.values()], Path(external)),
    )
    log = root / "fit.json"
    report = dict(settings=settings, stages={})
    if log.exists():
        report = json.loads(log.read_text())
        require(
            resume and report["settings"] == settings,
            "Use --resume with matching settings or choose a new output directory",
        )
    else:
        require(not any(root.iterdir()), "Choose an empty reconstruction destination")
        dump(log, report)
    for stage, (fn, n, small_n) in STAGES.items():
        if stage in report["stages"]:
            files = report["stages"][stage]["sha256"]
            require(
                set(files) == set(OUTPUTS[stage])
                and all(sha(root / k) == v for k, v in files.items()),
                f"Invalid resumed stage {stage}",
            )
            print("Validated completed stage", stage, flush=True)
            continue
        started = time.monotonic()
        total = small_n if quick else n
        print(f"Fitting {stage} on {total} units", flush=True)
        stats = fn(net, inputs, total)
        report["stages"][stage] = dict(
            n=total,
            seconds=time.monotonic() - started,
            diagnostics=stats,
            sha256={f: sha(root / f) for f in OUTPUTS[stage]},
        )
        dump(log, report)
    # Reopen all exported heads, including the joint diagnostic, on one unseen physical bank.
    from .live import run_trial
    from .protocols import Policy

    policies = [
        Policy(k, "M+" if k == "plus" else "M", "M+" if k == "plus" else "M", k)
        for k in ("roll", "plus", "real3", "last", "image", "static", "action", "joint")
    ]
    trial = run_trial(net, "single", 0, quick=True, custom=policies, seed=99127001)
    require(
        len(trial["policies"]) == 8 and trial["forecast_banks"] == 2,
        "Unexpected post-fit evaluation",
    )
    report["fresh_evaluation"] = trial
    dump(log, report)
    return report
