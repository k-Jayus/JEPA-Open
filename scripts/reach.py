"""Re-fit S12.2 readouts and recompute static and first-branch choices from archived 3D inputs."""

import argparse
import csv
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from jepa_open.common import dump, require
from jepa_open.historical.extra import fair

BASE = ROOT / "legacy/fair/redirection"
TASKS = ("reach", "reach-wall")
FITS = ("M", "D", "V", "MD", "MV", "DV", "MDV")


def load(name):
    with np.load(BASE / (name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def records(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def calibrate(inputs, heads):
    ref = {
        a: np.vstack([inputs[a + "_" + t].reshape(1024, 1024) for t in TASKS]).astype(float)
        for a in "MDV"
    }
    out = {}
    error = {}
    for key in [*FITS, *["shuffle" + str(i) for i in range(5)]]:
        perm = np.tile(np.arange(1024), (3, 1))
        fronts = key
        if key.startswith("shuffle"):
            fronts = "MDV"
            rng = np.random.default_rng(2026121921 + int(key[-1]))
            perm[[0, 2]] = np.array([rng.permutation(1024) for _ in range(2)])
        np.testing.assert_array_equal(perm, heads["perm_" + key])
        values = [ref[a][:, perm["MDV".index(a)]] for a in fronts]
        penalty = sum(0.01 * np.square(x - x.mean(0)).sum() / len(x) for x in values)
        x = np.vstack(values)
        y = np.tile(heads["y"], (len(fronts), 1))
        u = x - x.mean(0)
        w = np.linalg.solve(u.T @ u + penalty * np.eye(x.shape[1]), u.T @ (y - y.mean(0)))
        b = out[key] = np.vstack([w, y.mean(0) - x.mean(0) @ w])
        error[key] = float(np.max(abs(b - heads[key])))
        require(error[key] < 1e-10, "Coefficient mismatch for " + key)
    out["hand"] = heads["hand"]
    return out, error


def static(heads, features):
    ref = records("per_layout")
    n = 0
    for t in TASKS:
        goal = features[t + "_goal"]
        axis = goal[:, 1] - goal[:, 0]
        for k in FITS:
            rows = sorted(
                (r for r in ref if r["task"] == t and r["batch"] == "new" and r["head"] == k),
                key=lambda r: int(r["id"]),
            )
            require([int(r["id"]) for r in rows] == list(range(128)), "Missing layout")
            directions = []
            nearest = []
            for a in "MDV":
                x = features[a + "_new_" + t].astype(float)
                p = x @ heads[k][:-1] + heads[k][-1]
                d = np.linalg.norm(p - goal[:, None], axis=-1)
                rev = np.linalg.norm(p - goal[:, None, ::-1], axis=-1)
                pos = (((p[:, :, 1] - p[:, :, 0]) * axis[:, None]).sum(-1) > 0).all(1)
                directions.append(pos)
                nearest.append((d < rev).all((1, 2)))
                np.testing.assert_array_equal(pos, [bool(int(r[a])) for r in rows])
                np.testing.assert_allclose(
                    100 * d.mean((1, 2)), [float(r["cm_" + a]) for r in rows], atol=1e-8, rtol=1e-8
                )
            for label, group in [("same3", directions), ("closest3", nearest)]:
                np.testing.assert_array_equal(np.all(group, 0), [bool(int(r[label])) for r in rows])
            n += len(rows)
    return n


def actions(heads, features):
    plan = load("action")
    rows = records("action_cases")
    n = 0
    for t in TASKS:
        tag = t + "_"
        truth = plan[tag + "truth"]
        axis = truth[:, 1] - truth[:, 0]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        for j, (a, h, planner) in enumerate(plan[tag + "names"]):
            x = features[a + "_action_" + t].astype(float)
            goal = x @ heads[h][:-1] + heads[h][-1]
            np.testing.assert_allclose(goal, plan[tag + "loc"][j], atol=1e-9, rtol=1e-9)
            end = plan[tag + planner]
            cost = ((goal[:, :, :, None] - end[:, None, None]) ** 2).sum(-1)
            order = np.argsort(cost, axis=3, kind="stable")
            idx = np.sort(order[..., :10], -1)
            np.testing.assert_array_equal(idx, plan[tag + "picks"][j])
            n += idx.size // 10
            commands = (
                plan["raw"][np.arange(48)[:, None, None, None], idx]
                .astype(float)
                .mean(3)
                .astype("f")
            )
            np.testing.assert_array_equal(
                commands.transpose(1, 2, 0, 3, 4), plan[tag + "commands"][j]
            )
            # Realized motion is opened only after command selection.
            y = plan[tag + "states"][j, :, :, :, -1, 5:]
            proj = 100 * ((y[:, :, 1] - y[:, :, 0]) * axis[:, None]).sum(-1)
            distance = 100 * np.linalg.norm(y - truth[:, None], axis=-1).mean((1, 2))
            expected = sorted(
                [
                    r
                    for r in rows
                    if (r["task"], r["front"], r["head"], r["method"]) == (t, a, h, planner)
                ],
                key=lambda r: int(r["id"]),
            )
            require([int(r["id"]) for r in expected] == list(range(48)), "Missing action case")
            np.testing.assert_allclose(
                np.c_[proj, proj.mean(1), distance],
                [[float(r[k]) for k in ("poseA", "poseB", "mean_cm", "dist_cm")] for r in expected],
                rtol=1e-8,
                atol=1e-8,
            )
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reach")
    a = parser.parse_args()
    features = load("evaluation")
    heads, errors = calibrate(load("calibration"), load("heads"))
    total = static(heads, features)
    picks = actions(heads, features)
    require((total, picks) == (1792, 6912), "Incomplete S12.2 reproduction")
    report = dict(
        max_coefficient_errors=errors,
        static_layout_fit_rows=total,
        elite_sets=picks,
        source="archived features, planner predictions and simulator states",
        reach=fair(),
    )
    dump(a.output / "summary.json", report)
    np.savez(a.output / "heads.npz", **heads)
    print(f"PASS {len(errors)} re-fits, {total} static fit/layout rows, {picks} sets of ten elites")


if __name__ == "__main__":
    main()
