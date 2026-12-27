"""Historical protocols have different multiplicities and units; keep them separate."""

import csv

import numpy as np

from ..common import ROOT, load, require
from ..verify import match, paired, selected
from .bootstrap import bootstrap
from .gated import analyze

LEGACY = ROOT / "legacy"


def records(name):
    with (LEGACY / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def earlier_v2():
    calc = analyze("F", False) + analyze("L", False)
    ref = records("v2/results/tests_confirm.csv")
    require(len(calc) == len(ref) == 13, "Incomplete v2")
    for row, r in zip(calc, ref):
        for k, v in row.items():
            if isinstance(v, str):
                require(v == r[k], r["id"] + "/" + k)
            else:
                match(v, r[k], r["id"] + "/" + k)
    return calc


def earlier_response():
    src = load("response")
    out = {}
    for name, m in [("M", 20), ("secondary", 14)]:
        rows = records(f"response/{name}.csv")
        require(len(rows) == m, "Response multiplicity changed")
        for r in rows:
            base = r["reference"]
            method = r["method"]
            task = int(r["metric"] == "deg")
            a = src[method]
            b = a[:, ::-1] if base == "wrong" else src[base]
            key = "/".join((name, method, base, r["metric"]))
            stats = paired((selected(src["errors"], b) - selected(src["errors"], a))[:, task], m)
            for k, v in [
                ("gain", "gain"),
                ("lower", "lo"),
                ("upper", "hi"),
                ("p_adjusted", "adjusted"),
            ]:
                match(stats[k], r[v], key, atol=1.0e-300 if k == "p_adjusted" else 1.0e-8)
            out[key] = stats
    return out


def compact():
    n = 2048
    w = np.random.default_rng(925704).multinomial(n, np.full(n, 1 / n), size=5000).astype(float)
    result = {}
    rows = records("compact/replication.csv")
    for group in "XP":
        with np.load(LEGACY / f"compact/{group}_paired.npz") as d:
            require(all(d[k].shape == (5, n) for k in d.files), "Compact seed matrix")
            rates = {k: d[k].mean(0) * 100 for k in d.files}
        rates["both-obs"] = rates["null-both"] - rates["null"]
        rates["goal-base"] = rates["null-g"] - rates["base"]
        bs = {k: w @ v / n for k, v in rates.items()}
        out = {}
        for row in rows:
            if row["world"] != group or row["metric"] != "success":
                continue
            k, j = row["method"], row["reference"]
            scores = [
                rates[k].mean(),
                rates[j].mean(),
                (rates[k] - rates[j]).mean(),
                *np.percentile(bs[k] - bs[j], [2.5, 97.5]),
            ]
            match(
                scores,
                [row[f] for f in ("value", "baseline", "diff", "low", "high")],
                group + "/" + k + "/" + j,
            )
            out[k + " minus " + j] = scores
        require(len(out) == 14, "Compact endpoint contrasts missing")
        result[group] = out
    return result


def validation():
    with np.load(LEGACY / "v1/validation.npz") as z:
        names = z["names"].tolist()
        require(z["mse"].shape == (21, len(names), 2), "V21 shape")
        mse = z["mse"][:, :, 1].mean(0)
        out = {"raw": mse[names.index("raw")]}
        match(out["raw"], 0.1462, "V21 native", atol=0.00005)
        for key, published in [("D", [0.433, 0.187]), ("M", [0.433, 0.258]), ("V", [0.491, 0.241])]:
            vals = [
                np.mean([mse[names.index(f"{key}_r{r}_{n}")] for r in range(5)])
                for n in (64, 256, 512)
            ]
            vals.append(mse[names.index(key)])
            out[key] = vals
            match([vals[0], vals[-1]], published, "V21 " + key, atol=0.00051)
    return out


def fair():
    with np.load(LEGACY / "fair/reach/trajectories.npz") as z:
        distance = np.linalg.norm(z["tcp"] - z["goal"][:, None, None, None], axis=-1) * 100
        match(distance, z["dist"] * 100, "reach distance", atol=1.0e-5, rtol=1.0e-5)
        names = list(z["names"])
        require(distance.shape == (48, 4, 8, 100), "Reach48 shape")
        alive = distance[:, :, -1]
        stopped = distance[:, :, 1, -1]
    out = {}
    for i, role in enumerate(names):
        rows = sorted(
            [r for r in records("fair/reach/cases.csv") if r["group"] == role],
            key=lambda x: int(x["id"]),
        )
        match(alive[:, i, -1], [x["end_cm"] for x in rows], role, atol=1e-5)
        match(stopped[:, i], [x["stop15_cm"] for x in rows], role, atol=1e-5)
        holdout = np.array([int(x["pilot"]) == 0 for x in rows])
        require(holdout.sum() == 42, "Reach pilot mask")
        for subset, sel in [("48", np.ones(48, bool)), ("42", holdout)]:
            a = alive[sel, i]
            out[role + "/" + subset] = dict(
                end_cm=a[:, -1].mean(),
                stop15_cm=stopped[sel, i].mean(),
                ever=int((a[:, 1:] <= 5).any(1).sum()),
                terminal=int((a[:, -1] <= 5).sum()),
            )
    motion = records("fair/redirection/action_cases.csv")
    layouts = records("fair/redirection/per_layout.csv")
    for r in records("fair/S14c-reach-motion.csv"):
        task, planner, front = r["Task"], r["Planner"], r["Goal"]
        label = "/".join((task, planner, front))
        values = []
        for head in ("MDV", "hand"):
            rows = sorted(
                [
                    x
                    for x in motion
                    if (x["task"], x["method"], x["front"], x["head"])
                    == (task, planner, front, head)
                ],
                key=lambda x: int(x["id"]),
            )
            require([int(x["id"]) for x in rows] == list(range(48)), label)
            values.append(np.asarray([[float(x[k]) for x in rows] for k in ("mean_cm", "dist_cm")]))
        diff = (values[0] - values[1]).mean(-1) * np.array([1, -1])
        out[label] = diff
        match(
            diff, [x.split()[0] for x in (r["Proj. gain"], r["Distance gain"])], label, atol=0.0051
        )
    for r in records("fair/S14c-reach-static.csv"):
        rows = [
            x
            for x in layouts
            if (x["task"], x["head"], x["batch"]) == (r["Environment"], r["Fit"], "new")
        ]
        require(len(rows) == 128, "Static task size")
        counts = [sum(int(x[k]) for x in rows) for k in ("same3", "closest3")]
        match(
            counts,
            [r[k].split("/")[0] for k in ("All directions", "All nearest")],
            "FAIR redirection",
        )
        out["layouts/" + r["Environment"] + "/" + r["Fit"]] = counts
    return out


def historical():
    return dict(
        v1=bootstrap(),
        v2=earlier_v2(),
        response=earlier_response(),
        compact=compact(),
        validation=validation(),
        fair=fair(),
    )
