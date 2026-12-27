"""Recalculate the prespecified margin check and separate exploratory diagnostics."""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

from jepa_open.common import dump, load, require
from jepa_open.verify import match

SEEDS = {"J": range(91300000, 91302816), "H": range(91400000, 91403072)}


# Estimators from the follow-up analysis. All simulated trials remain paired by start.
def norm(x):
    return np.linalg.norm(x, axis=-1)


def physical(d):
    angle = np.rad2deg(abs(np.arctan2(np.sin(d[..., 4]), np.cos(d[..., 4]))))
    return np.stack([norm(d[..., 2:4]), angle], axis=-1)


def intervals(branch, measures):
    """Unadjusted, exploratory paired intervals. All 64 candidates stay in their start."""
    values = np.column_stack(list(measures.values())).astype(float)
    n = len(values)
    assert n == len(SEEDS[branch]) and np.isfinite(values).all()
    rng = np.random.Generator(np.random.PCG64({"J": 91900002, "H": 91900003}[branch]))
    reps = np.empty((20000, len(measures)))
    for a in range(0, len(reps), 125):
        ids = rng.integers(n, size=(125, n)) + n * np.arange(125)[:, None]
        w = np.bincount(ids.ravel(), minlength=ids.size).reshape(125, n)
        reps[a : a + 125] = w @ values / n
    lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
    return [
        dict(branch=branch, starts=n, measure=k, mean=v, low95=lower, high95=h)
        for k, v, lower, h in zip(measures, values.mean(0), lo, hi)
    ]


def rankings(e, scores):
    a, b = np.triu_indices(64, 1)
    order = np.sign(e[:, a] - e[:, b]).astype("i1")
    conflict = (order[..., 0] * order[..., 1]) < 0
    assert conflict.any(1).all()
    out = []
    for k, s in scores.items():
        choice = s.argmin(1)
        estimate = np.sign(s[:, a] - s[:, b]).astype("i1")
        for j, task in enumerate(("pos", "ang")):
            if not k.endswith(("shared", task)):
                continue
            sign = order[..., j]
            concord = sign * estimate
            correct = 0.5 + 0.5 * concord.sum(1) / (sign != 0).sum(1)
            opposed = 0.5 + 0.5 * (concord * conflict).sum(1) / conflict.sum(1)
            x = e[..., j]
            selected = x[np.arange(len(x)), choice]
            rank = (x < selected[:, None]).sum(1) + 0.5 * ((x == selected[:, None]).sum(1) + 1)
            out.append(
                dict(
                    policy=k,
                    task=task,
                    starts=len(e),
                    pairs=conflict.size,
                    conflict_pairs=conflict.sum(),
                    ordered_pct=100 * correct.mean(),
                    conflict_pct=100 * opposed.mean(),
                    physical_midrank=rank.mean(),
                    mean_selected_error=selected.mean(),
                )
            )
    return out


def position(data, scores):
    base = data["start"][:, 2:4]
    actual = data["ends"][..., 2:4] - base[:, None]
    goal = data["goal"][:, 2:4] - base
    decomposed, means, risk, gaps = {}, {}, {}, {}
    table, margins = [], []
    for k in "BCEFOTK":
        v, g = data[k + "_v"], data[k + "_g"]
        u = 30 * v[..., :2] - actual
        t = 30 * g[:, :2] - goal
        err = u - t[:, None]
        shared = err.mean(1)
        residual = err - shared[:, None]
        terms = dict(
            candidate_px=norm(u).mean(1),
            goal_px=norm(t),
            relative_px=norm(err).mean(1),
            total_px2=(norm(err) ** 2).mean(1),
            common_px2=norm(shared) ** 2,
            within_px2=(norm(residual) ** 2).mean(1),
        )
        np.testing.assert_allclose(terms["total_px2"], terms["common_px2"] + terms["within_px2"])
        table.append(dict(policy=k, starts=len(base), **{q: z.mean() for q, z in terms.items()}))
        decomposed[k] = terms
        means[k] = 30 * (v[..., :2] - g[:, None, :2])
        risk[k] = 900 * np.exp(np.clip(v[..., 3], -6, 3))
        score2 = norm(means[k]) ** 2 + risk[k] + 900 * np.exp(np.clip(g[:, None, 3], -6, 3))
        np.testing.assert_allclose(score2, scores[k + ".pos"] ** 2, atol=1e-6, rtol=1e-5)
    for i, j in [("B", "C"), ("C", "F"), ("C", "O"), ("C", "T"), ("E", "F")]:
        for q in decomposed[i]:
            gaps[f"{j}-{i}_{q}"] = decomposed[j][q] - decomposed[i][q]
        # Attribute movement of the cost margin between the two recorded choices.
        # This conditions on a switch and does not explain its physical benefit.
        s0, s1 = scores[i + ".pos"] ** 2, scores[j + ".pos"] ** 2
        a, b = s0.argmin(1), s1.argmin(1)
        sel = np.flatnonzero(a != b)

        def margin(x):
            return x[sel, a[sel]] - x[sel, b[sel]]

        diff = means[j] - means[i]
        avg = diff.mean(1, keepdims=True)
        both = means[j] + means[i]
        parts = [
            margin((both * avg).sum(-1)),
            margin((both * (diff - avg)).sum(-1)),
            margin(risk[j] - risk[i]),
        ]
        check = margin(s1 - s0)
        discrepancy = np.max(abs(check - sum(parts)))
        assert check.min() >= -1e-9 and discrepancy < 0.01
        v1, v2, v3 = [x.mean() for x in parts]
        margins.append(
            dict(
                old=i,
                new=j,
                changed=len(sel),
                mean_change_px2=check.mean(),
                common_px2=v1,
                within_px2=v2,
                energy_px2=v3,
                common_share_pct=100 * v1 / check.mean(),
                max_rounding_px2=discrepancy,
            )
        )
    return table, margins, intervals("J", gaps)


def endpoints(x):
    e, u = x
    return e[:, -1], u[:, -1]


def block(e):
    return (e < 20).all(-1)


def published(e, u):
    return (e[..., 1] < 20) & (np.hypot(e[..., 0], u) < 20)


def success(branch, name, x, y):
    e, u = endpoints(x)
    f, v = endpoints(y)
    obj0, obj1 = block(e), block(f)
    kept = obj0 & obj1
    pub0, pub1 = published(e, u), published(f, v)
    gain = pub1.astype(int) - pub0
    # Off-diagonal evaluations mix terminal components, never physical trajectories.
    swap_pusher = published(e, v).sum()
    swap_block = published(f, u).sum()
    return dict(
        branch=branch,
        comparison=name,
        starts=len(e),
        pusher0_px=u.mean(),
        pusher1_px=v.mean(),
        block0=obj0.sum(),
        block1=obj1.sum(),
        published0=pub0.sum(),
        published1=pub1.sum(),
        net=gain.sum(),
        both_block=kept.sum(),
        wins_both=(gain[kept] > 0).sum(),
        losses_both=(gain[kept] < 0).sum(),
        net_both=gain[kept].sum(),
        net_other=gain[~kept].sum(),
        mixed_pusher1_block0=swap_pusher,
        mixed_pusher0_block1=swap_block,
        pusher_first=swap_pusher - pub0.sum(),
        pusher_last=pub1.sum() - swap_block,
    )


def old_loop():
    with np.load(ROOT / "legacy/v2/results/loop_confirm/endpoints.npz") as raw:
        z = dict(raw)
    d = z["state"].astype(float) - z["goal"][:, None, None]
    e, u = physical(d), norm(d[..., :2])
    np.testing.assert_array_equal(block(e), z["block"])
    np.testing.assert_array_equal(published(e, u), z["published"])
    j, k = [z["roles"].tolist().index(s) for s in ("R19", "R22")]
    return success("L1", "R19 to R22", (e[:, j], u[:, j]), (e[:, k], u[:, k]))


def feedback(batch):
    flows, steps, measures = [old_loop()], [], {}
    for old, new in [
        ("P0.shared", "P+.shared"),
        ("A.shared", "D.shared"),
        ("B.pos", "C.pos"),
        ("E.pos", "F.pos"),
        ("C.pos", "F.pos"),
        ("B.ang", "C.ang"),
        ("E.ang", "F.ang"),
        ("C.ang", "F.ang"),
    ]:
        x, y = batch[old], batch[new]
        flows.append(success("H", f"{old} to {new}", x, y))
        e, u = endpoints(x)
        f, v = endpoints(y)
        tag = f"{new}-{old}_"
        measures[tag + "block_pp"] = 100 * (block(f).astype(float) - block(e))
        measures[tag + "published_pp"] = 100 * (published(f, v).astype(float) - published(e, u))
        measures[tag + "pusher_px"] = v - u
        for q, label in enumerate(("position_px", "angle_deg")):
            for t in range(5):
                a, b = x[0][:, t, q], y[0][:, t, q]
                diff = b - a
                tail = len(diff) // 100
                steps.append(
                    dict(
                        old=old,
                        new=new,
                        control=5 * t + 5,
                        metric=label,
                        starts=len(a),
                        old_mean=a.mean(),
                        new_mean=b.mean(),
                        new_minus_old=diff.mean(),
                        improved=(diff < 0).sum(),
                        tied=(diff == 0).sum(),
                        worse=(diff > 0).sum(),
                        median=np.median(diff),
                        per_tail=tail,
                        trimmed_1pct=np.sort(diff)[tail:-tail].mean(),
                    )
                )
    return flows, steps, intervals("H", measures)


def reference(file):
    with (ROOT / "results/diagnostics" / (file + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_table(name, values):
    for row, r in zip(values, reference(name), strict=True):
        require(row.keys() == r.keys(), "Column mismatch for " + name)
        for k, v in row.items():
            if isinstance(v, str):
                require(v == r[k], name + "/" + k)
            else:
                match(v, r[k], name + "/" + k)
    return len(values)


def margin_identity(a):
    """S5 compares two fixed candidates in dimensionless squared units."""
    np.testing.assert_array_equal(a["C_v"], a["T_v"])
    np.testing.assert_array_equal(a["F_v"], a["O_v"])
    margin = {}
    shift = {}
    for tag in "CTOF":
        v = a[tag + "_v"][:, :2]
        g = a[tag + "_g"][:, None]
        cost = (
            ((v[:, :, :2] - g[:, :, :2]) ** 2).sum(-1)
            + np.exp(v[:, :, 3].clip(-6, 3))
            + np.exp(g[:, :, 3].clip(-6, 3))
        )
        margin[tag] = cost[:, 0] - cost[:, 1]
        shift[tag] = v[:, 0, :2] - v[:, 1, :2]
    lhs = margin["F"] - margin["O"] - margin["T"] + margin["C"]
    rhs = 2 * (
        (shift["C"] * (a["T_g"] - a["C_g"])[:, :2]).sum(-1)
        - (shift["F"] * (a["F_g"] - a["O_g"])[:, :2]).sum(-1)
    )
    rows = reference("S18-margins")
    for k, v in {**margin, "lhs": lhs, "rhs": rhs, "residual": lhs - rhs}.items():
        match(v, [r[k] for r in rows], k, atol=1e-12, rtol=1e-12)
    return np.max(abs(lhs - rhs))


def read_j():
    replay = load("J_replay")
    data = {k: v.astype(float) for k, v in load("J_vectors").items()}
    data["goal"] = replay["goal"].astype(float)
    e = physical(data["ends"] - data["goal"][:, None])
    match(e, replay["errors"], "terminal errors")
    scores = dict(zip(replay["labels"], replay["scores"].astype(float).transpose(1, 0, 2)))
    decisions = 0
    for k in "BCEFOTK":
        v = data[k + "_v"]
        g = data[k + "_g"][:, None]
        d = v[:, :, :3] - g[:, :, :3]
        risk = np.exp(v[:, :, 3:].clip(-6, 3)) + np.exp(g[:, :, 3:].clip(-6, 3))
        pos = 30 * np.sqrt((d[:, :, :2] ** 2).sum(-1) + risk[:, :, 0])
        a = 0.3 * d[:, :, 2]
        ang = np.rad2deg(np.sqrt(np.arctan2(np.sin(a), np.cos(a)) ** 2 + 0.09 * risk[:, :, 1]))
        for task, r in [("pos", pos), ("ang", ang)]:
            stored = scores[k + "." + task]
            match(r, stored, k + task, atol=1e-4, rtol=1e-6)
            np.testing.assert_array_equal(stored.argmin(1), r.argmin(1))
            decisions += len(r)
    return data, e, scores, decisions


def read_h():
    trials = load("H")
    parts = [load("H_replay_17"), load("H_replay_12")]
    out = {}
    for key in parts[1]["labels"]:
        d = np.empty((3072, 5, 7))
        for p in parts:
            loc = list(p["labels"]).index(key)
            d[p["index"]] = p["state"][:, loc].astype(float) - p["goal"][:, None]
        e = physical(d)
        match(e, trials["series_" + key][:, 1:], key)
        out[key] = (e, norm(d[:, :, :2]))
    for row in reference("S19-at-step"):
        a = trials["series_" + row["policy"]][:, int(row["actual_t"]) // 5]
        match(a.mean(0), [row["position_px"], row["angle_deg"]], "H step means")
    for row in reference("S19-selected-actions"):
        values = trials["kind_" + row["policy"]]
        x = values.ravel() if row["start"] == "all" else values[:, int(row["start"]) // 5]
        match(
            np.bincount(x, minlength=3),
            [row[k + "_count"] for k in ("smooth", "short_push", "rest")],
            "Action counts",
        )
    for row in reference("S19-last-five"):
        path = trials["series_" + row["policy"]][:, :, int(row["task"] == "A")]
        delta = path[:, -2] - path[:, -1]
        match(
            [delta.mean(), (delta > 0).mean(), (delta == 0).mean(), (delta < 0).mean()],
            [row[k] for k in ("improvement", "positive", "zero", "negative")],
            "Last five controls",
        )
    return out


def roles():
    estimates = {}
    for name, arm in [("S18-roles", "J"), ("S19-published", "H")]:
        z = load(arm)
        for row in reference(name):
            i = int(row["task"] == "A")
            task = ["pos", "ang"][i]
            a = {
                k: z["err_" + k + "." + ("shared" if k.startswith("P") else task)][:, i]
                for k in (["C", "F", "O", "T"] if arm == "J" else ["C", "F", "P0", "P+"])
            }
            if arm == "J":
                a["O+T-C-F"] = a["O"] + a["T"] - a["C"] - a["F"]
            else:
                a["(C-F)-(P0-P+)"] = (a["C"] - a["F"]) - (a["P0"] - a["P+"])
            label = row["label"]
            if label not in a:
                x, y = label.split("-")
                a[label] = a[x] - a[y]
            k = arm + "/" + label + "/" + task
            estimates[k] = a[label].mean()
            match(estimates[k], row["mean"], k)
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diagnostics")
    args = parser.parse_args()
    data, errors, scores, n = read_j()
    residual = margin_identity(data)
    stats, margins, j_ci = position(data, scores)
    ranks = rankings(errors, scores)
    flows, steps, h_ci = feedback(read_h())
    tables = {
        "J-position": stats,
        "J-margins": margins,
        "J-ranking": ranks,
        "success": flows,
        "H-steps": steps,
        "descriptive": j_ci + h_ci,
    }
    totals = {name: check_table(name, rows) for name, rows in tables.items()}
    report = dict(
        reconstructed_J_decisions=n,
        max_squared_margin_residual=residual,
        checked_rows=totals,
        role_differences=roles(),
    )
    dump(args.output / "summary.json", report)
    for name, values in tables.items():
        with (args.output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print(
        f"PASS {n} five-vector decisions, maximum S5 residual {residual:.3g}, {sum(totals.values())} diagnostic rows"
    )


if __name__ == "__main__":
    main()
