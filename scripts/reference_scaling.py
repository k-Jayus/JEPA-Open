"""Reproduce the V21 panel from raw validation videos and fitted reference Gram matrices."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch

from jepa_open.common import DATA, EXTERNAL, dump, load, require
from jepa_open.model import System, arr, configure
from jepa_open.reconstruct import MU, SD, Train


def subset_coefficients(cross, K, ids):
    # Centering and normalizing again on each prefix is necessary. The full-dictionary
    # cross products are sufficient statistics for every ordered subset.
    local = K[np.ix_(ids, ids)]
    center = np.eye(len(ids)) - 1.0 / len(ids)
    gram = center @ local @ center
    scale = np.trace(gram) / len(ids)
    g = (cross[:, ids] - local.mean(0)) @ center / scale
    return g @ np.linalg.solve(gram / scale + 0.01 * np.eye(len(ids)), center)


@torch.inference_mode()
def evaluate(device, external, n, quick):
    net = System(device, 32, external=external)
    t = Train(external)
    t.home = Path(external) / "pusht_noise/val"
    t.hashes = json.loads((DATA / "validation.json").read_text())
    frames = np.stack([t.frames((i, [0, 25], None)) for i in range(n)])
    p = net.normalize(torch.cat((t.array("states")[:n, :1, :2], t.array("velocities")[:n, :1]), -1))
    u = net.tensor(
        (
            (t.array("rel_actions")[:n, :25] / 100.0 - torch.from_numpy(MU)) / torch.from_numpy(SD)
        ).reshape(n, 5, 10)
    )
    observed = net.encoder("D")(frames[:, 1], cpu_transform=True)

    def loss(patch):
        y, _ = net.predictor(patch[:, None], p, u)
        return arr((y[:, -1].double() - observed).square().mean((-1, -2)))

    res = {"raw": loss(net.encode(frames[:, 0], "raw").patches)}
    kernels = load("kernels")
    ref = net.reference
    with np.load(net.weights / "basis.npz") as b:
        L = b["L"]
    kernels["D"] = L.T @ L
    queries = {}
    for key in "DMV":
        src = net.encode(frames[:, 0], key)
        res[key] = loss(src.patches)
        feat = net.encoder(key)(frames[:, 0])
        if key == "D":
            queries[key] = arr(ref.project(feat)).astype(float) @ L / ref.tau
        else:
            mu, w = ref.local(key)
            h = arr((feat - mu) @ w).astype(float)
            h -= h.mean(1, keepdims=True)
            queries[key] = h @ (kernels[key] + np.eye(1024) * 0.01)
    for order in range(1 if quick else 5):
        perm = np.random.default_rng([20261222, 32, order]).permutation(1024)
        for count in (64,) if quick else (64, 256, 512):
            ids = perm[:count]
            dictionary = L[:, ids].T
            for e in "DMV":
                h = subset_coefficients(queries[e], kernels[e], ids)
                code = (h + 1.0 / count) @ dictionary * ref.tau
                patch = ref.expand(net.tensor(code.astype("f4")))
                res[f"{e}_r{order}_{count}"] = loss(patch)
    # Reference data are opened only after all predictions have been generated.
    with np.load(ROOT / "legacy/v1/validation.npz") as z:
        names = z["names"].tolist()
        values = z["mse"][:n, :, 1]
        diffs = {k: float(np.max(np.abs(values[:, names.index(k)] - v))) for k, v in res.items()}
    means = {k: float(v.mean()) for k, v in res.items()}
    curves = {}
    for key in "DMV":
        curves[key] = {
            str(c): np.mean(
                [
                    v
                    for k, v in means.items()
                    if k.startswith(key + "_r") and k.endswith("_" + str(c))
                ]
            )
            for c in ((64,) if quick else (64, 256, 512))
        }
        curves[key]["1024"] = means[key]
    return dict(n=n, per_video=res, max_abs=diffs, curves=curves, native=means["raw"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=EXTERNAL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "validation.json")
    parser.add_argument("--strict", action="store_true")
    a = parser.parse_args()
    report = evaluate(
        configure(a.device, 2, a.memory_fraction), a.assets, 1 if a.small else 21, a.small
    )
    dump(a.output, report)
    print(report["curves"])
    delta = max(report["max_abs"].values())
    print("Maximum per-video MSE difference", delta)
    if a.strict:
        require(delta < 1e-4, "V21 patch MSE outside tolerance")
