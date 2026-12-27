"""CPU-only audit. Every reported contrast is reconstructed from rows before comparison."""

import csv

import numpy as np
from scipy.stats import t

from .common import (
    NAMES,
    ROOT,
    SEEDS,
    SIZES,
    errors,
    load,
    physical_components,
    require,
    response_rate,
    success,
)


def table(name):
    with (ROOT / "results" / "reference" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match(actual, expected, what, atol=1.0e-8, rtol=2.0e-8):
    require(np.isfinite(actual).all(), f"Nonfinite value in {what}")
    np.testing.assert_allclose(
        actual, np.asarray(expected, dtype="f8"), atol=atol, rtol=rtol, err_msg=what
    )


def paired(delta, m):
    """Bonferroni two-sided paired t inference, one independent row per start."""
    x = np.asarray(delta, dtype="f8")
    n = len(x)
    require(x.ndim == 1 and n >= 2 and np.isfinite(x).all() and m >= 1, "Invalid paired sample")
    sd = x.std(ddof=1)
    mean = x.mean()
    se = sd / np.sqrt(n)
    if not se:
        return dict(
            n=n,
            gain=mean,
            sd=sd,
            lower=None,
            upper=None,
            p_raw=None,
            p_adjusted=None,
            decision="zero variance",
        )
    half = t.ppf(1 - 0.025 / m, n - 1) * se
    p = 2 * t.sf(abs(mean / se), n - 1)
    return dict(
        n=n,
        gain=mean,
        sd=sd,
        lower=mean - half,
        upper=mean + half,
        p_raw=p,
        p_adjusted=min(1.0, p * m),
        win=int((x > 0).sum()),
        tie=int((x == 0).sum()),
        loss=int((x < 0).sum()),
        decision="positive" if mean > half else "negative" if mean < -half else "unresolved",
    )


def check_stats(stats, row, key):
    aliases = {
        "lower": ["low", "lo"],
        "upper": ["high", "hi"],
        "p_adjusted": ["adjusted"],
        "win": ["positive"],
        "tie": ["zero"],
        "loss": ["negative"],
    }
    for k, v in stats.items():
        if k == "decision":
            if k in row:
                require(v == row[k], key + " inconsistent decision")
            continue
        for field in [k] + aliases.get(k, []):
            if field in row:
                match(v, row[field], key + "/" + k, atol=1.0e-300 if k.startswith("p_") else 1.0e-8)
                break


def formal_deltas(q, arm):
    for j, task in enumerate(["pos", "ang"]):
        inv = ("ang", "pos")[j]

        def err(k, axis=task):
            suffix = "shared" if k in "AD" else axis
            return np.asarray(q["err_" + k + "." + suffix], float)[:, j]

        a, b, c, d, e, f = [err(k) for k in "ABCDEF"]
        for i, z in enumerate(
            (
                b - c,
                e - f,
                a - d,
                c - f,
                a - c,
                d - f,
                a - f,
                b - f,
                (e - f) - (b - c),
                err("C", inv) - c,
                err("F", inv) - f,
            ),
            1,
        ):
            yield f"{arm}{i:02d}." + ("P", "A")[j], z


def formal(arm):
    q = load(arm)
    key = "single" if arm == "J" else "closed"
    n = SIZES[key]
    np.testing.assert_array_equal(q["seed"], SEEDS[key] + np.arange(n))
    action_count = 0
    covered = []
    for bank in ["J_replay"] if arm == "J" else ["H_replay_17", "H_replay_12"]:
        rows = load(bank)
        idx = rows.get("index", np.arange(n))
        covered.extend(idx.tolist())
        require(np.isfinite(rows["scores"]).all(), "Invalid candidate scores")
        chosen = rows["scores"].argmin(-1)
        action_count += int(chosen.size)
        for col, tag in enumerate(rows["labels"]):
            np.testing.assert_array_equal(chosen[:, col], q["pick_" + tag][idx])
            if arm == "J":
                result = errors(rows["state"][:, col], rows["goal"])
                match(result, rows["errors"][idx, chosen[:, col]], tag + " candidate")
            else:
                path = errors(rows["state"][:, col], rows["goal"][:, None, :])
                result = path[:, -1]
                match(path, q["series_" + tag][idx, 1:], tag + " trajectory")
            match(result, q["err_" + tag][idx], tag + " terminal")
    require(sorted(covered) == list(range(n)), "Missing replay rows")
    require(action_count == {"J": 53504, "H": 190720}[arm], "Missing policy decisions")
    ref = {row["id"]: row for row in table("formal") if row["id"][0] == arm}
    summ = {}
    for tag, z in formal_deltas(q, arm):
        stats = paired(z, 44)
        check_stats(stats, ref[tag], tag)
        summ[tag] = stats
    require(set(summ) == set(ref) and len(summ) == 22, "Incomplete family")
    if arm == "H":
        for k in q:
            if k.startswith("series_"):
                match(q[k][:, -1], q[k.replace("series_", "err_")], k)
    return dict(
        n=n,
        decisions=action_count,
        means={k[4:]: v.mean(0) for k, v in q.items() if k.startswith("err_")},
        contrasts=summ,
    )


def matching_deltas(e):
    c, f, x, y = np.asarray(e, dtype=float).T
    return {"C-Y": c - y, "I": (f - y) - (c - x), "F-Y": f - y, "X-Y": x - y, "X-C": x - c}


def rebuild_scores(z):
    """Reimplement both task scores in float64 without loading the training code."""
    a = z["vectors"].astype(float)
    b = z["targets"].astype(float)[..., None, :]
    d = a[..., :3] - b[..., :3]
    rho = np.exp(np.clip(a[..., 3:], -6, 3)) + np.exp(np.clip(b[..., 3:], -6, 3))
    theta = d[..., 2] * 0.3
    pos = 30 * np.sqrt((d[..., :2] ** 2).sum(-1) + rho[..., 0])
    ang = np.rad2deg(np.sqrt(np.arctan2(np.sin(theta), np.cos(theta)) ** 2 + 0.09 * rho[..., 1]))
    pos[:, 4:] = ang[:, 4:]
    match(pos, z["scores"], "independent prediction scores", atol=1.0e-4, rtol=1.0e-6)
    np.testing.assert_array_equal(pos.argmin(-1), z["choice"])
    return int(z["choice"].size)


def matching():
    dev = load("development")
    z = load("matching")
    for a, seed, n in [(dev, 95100000, 256), (z, 95200000, 1536)]:
        np.testing.assert_array_equal(a["seed"], seed + np.arange(n))
    decisions = rebuild_scores(dev) + rebuild_scores(z)
    require(decisions == 40960, "Incomplete choice archive")
    e = errors(z["state"][:, :, -1], z["goal"][:, None])[..., 0]
    contrasts = {k: paired(d, 5) for k, d in matching_deltas(e).items()}
    rows = table("matching")
    require(len(rows) == 5, "Incomplete matching family")
    for r in rows:
        check_stats(contrasts[r["contrast"]], r, r["contrast"])
    return dict(
        n=len(e),
        decisions=decisions,
        means=dict(zip("CFXY", e.mean(0))),
        contrasts=contrasts,
        descriptive_C_minus_F=float((e[:, 0] - e[:, 1]).mean()),
    )


def search():
    a = load("search")
    must = a["must"].astype(bool)
    require(len(np.unique(a["parent"])) == 20 and must.sum() == 41, "O50 clusters")
    hits = {
        k: success(v, a["target"]) for k, v in a.items() if k not in ("parent", "target", "must")
    }
    for r in table("search"):
        name = {"Native": "raw", "Mean": "MEAN"}.get(r["Inputs"], r["Inputs"])
        cur = hits[name]
        require(
            r["Success"] == f"{cur.sum()}/50" and r["Block must move"] == f"{cur[must].sum()}/41",
            name,
        )
    for k, ct in [("XV", 7), ("MY", 12), ("obs_swap", 6), ("goal_swap", 13)]:
        match(hits[k].sum(), ct, k)
    return dict(n=50, parents=20, hits={k: int(z.sum()) for k, z in hits.items()})


def feedback():
    a = load("feedback")
    all_hits = success(a["states"], a["goal"][:, None, None])
    np.testing.assert_array_equal(all_hits, a["success"])
    rows = dict(zip(a["roles"], all_hits[:, :, -1].sum(0)))
    match(
        [rows[f"R{i}"] for i in [18, 19, 20, 21, 22, 23, 25, 26, 28, 29]],
        [306, 206, 191, 226, 234, 206, 258, 232, 57, 69],
        "L512 live and repeat",
    )
    return dict(n=512, hits=rows)


def refinement():
    a = load("refinement")
    np.testing.assert_array_equal(a["seed"], SEEDS["refinement"] + np.arange(2048))
    p = a["cost"].argmin(-1)
    np.testing.assert_array_equal(p, a["pick"])
    ok = success(a["end"][:, :, None], a["target"][:, None, :, None])
    require(np.all(ok.sum(-1) == 1), "Q2048 unique solution")
    hits = p == ok.argmax(-1)[:, None]
    np.testing.assert_array_equal(hits, a["hits"])
    counts = dict(zip(a["roles"], hits.sum((0, 2, 3))))
    match(
        [counts[k] for k in ["MM", "M__real_3", "real_3__M", "real_3__real_3"]],
        [6252, 6514, 6314, 6437],
        "four input roles",
    )
    return dict(n=2048, questions=8192, hits=counts)


def physical():
    a = load("physical")
    out = {}
    np.testing.assert_array_equal(a["seed"], SEEDS["physical"] + np.arange(2048))
    for i, k in enumerate(a["roles"]):
        c = physical_components(a["ends"][:, :, :, 1, 2:4], a["probe"][:, i, :, :, 1, :2])
        out[k] = {n: response_rate(z) for n, z in c.items()}
    for r in table("physical"):
        if r["feature"] == "position" and r["observation"] in out:
            match(out[r["observation"]][r["part"]], r["R"], r["observation"])
    return dict(n=2048, position=out)


def selected(errors, pick):
    require(pick.shape == (len(errors), 2), "Need one choice per task")
    return errors[np.arange(len(pick))[:, None], pick, np.arange(2)]


def response(name):
    z = load(name)
    route = "MM" if name == "response" else "VV"
    means = {}
    tests = {}
    for row in table("response"):
        if row["route"] != route:
            continue
        key = row["implementation"]
        pick = z["pair_real3" if route == "MM" and key == "real3" else key]
        correct = selected(z["errors"], pick)
        swap = selected(z["errors"], pick[:, ::-1])
        vals = np.r_[correct.mean(0), swap.mean(0)]
        means[key] = vals
        match(
            vals, [row[c] for c in ["position_px", "angle_deg", "swapped_px", "swapped_deg"]], key
        )
    if name == "vit":
        base = selected(z["errors"], z["roll"])
        for row in table("vit"):
            k = row["reference"]
            axis = int(row["metric"] == "deg")
            tag = k + "/" + row["metric"]
            pick = z["roll"][:, ::-1] if k == "wrong" else z[k]
            tests[tag] = paired((selected(z["errors"], pick) - base)[:, axis], 12)
            check_stats(tests[tag], row, tag)
        require(len(tests) == 12, "Incomplete VV replication")
    return dict(n=len(z["errors"]), means=means, contrasts=tests)


def transfer():
    z = load("transfer")
    means = {}
    rows = table("transfer")
    require(len(rows) == 18, "Nine routes and two tasks expected")
    e = load("response")["errors"][:512]
    for a in "DMV":
        for b in "DMV":
            name = a + b + "_"
            np.testing.assert_array_equal(z[name + "swapped"], z[name + "roll"][:, ::-1])
            for method, metric in [
                ("roll", "matched"),
                ("swapped", "swap"),
                ("real3", "real3"),
                ("static", "static"),
            ]:
                picks = z[name + method].astype(int)
                require(
                    np.array_equal(z[name + method], picks) and ((0 <= picks) & (picks < 64)).all(),
                    "Invalid index",
                )
                match(selected(e, picks), z[name + metric + "_error"], name + metric)
    for r in rows:
        k = r["route"]
        i = int(r["unit"] == "deg")
        tag = k + "/" + r["unit"]
        np.testing.assert_array_equal(z[k + "_seed"][:, i], 83920000 + np.arange(512))
        roll = z[k + "_matched_error"][:, i]
        swap = z[k + "_swap_error"][:, i]
        val = [
            roll.mean(),
            swap.mean(),
            z[k + "_real3_error"][:, i].mean(),
            z[k + "_static_error"][:, i].mean(),
            (swap - roll).mean(),
        ]
        match(val, [r[f] for f in ("roll", "swap", "real3", "static", "match")], tag)
        means[tag] = val
    return dict(n=512, means=means)


def retarget():
    z = load("retarget")
    pick = z["cost"].argmin(3)
    np.testing.assert_array_equal(pick, z["pick"])
    e = [load("response")["errors"][:512], z["second"]]
    means = {}
    for r in table("retarget"):
        i = int(r["unit"] == "deg")
        m = int(r["method"].startswith("pair"))
        v = pick[:, :, m, i]
        idx = np.arange(512)
        a, b = [
            np.mean([e[which][idx, v[:, which ^ swap], i] for which in (0, 1)], 0)
            for swap in (0, 1)
        ]
        key = r["method"] + "/" + r["unit"]
        val = [
            a.mean(),
            b.mean(),
            (b - a).mean(),
            (b - a).std(ddof=1) / np.sqrt(512),
            (v[:, 0] != v[:, 1]).mean(),
        ]
        match(val, [r[f] for f in ("correct", "swapped", "gain", "paired_se", "changed")], key)
        means[key] = val
    return dict(n=512, means=means)


AUDITS = dict(
    search=search,
    feedback=feedback,
    physical=physical,
    response=lambda: response("response"),
    vit=lambda: response("vit"),
    transfer=transfer,
    retarget=retarget,
    refinement=refinement,
    single=lambda: formal("J"),
    closed=lambda: formal("H"),
    matching=matching,
)


def verify(names=NAMES):
    result = {}
    for name in names:
        result[name] = AUDITS[name]()
        require(result[name]["n"] == SIZES[name], f"{name} incomplete")
        print(f"PASS {name:12s} {SIZES[name]:5d} starts", flush=True)
        if name == "matching":
            for tag, stat in result[name]["contrasts"].items():
                print(
                    f"     {tag:3s}  {stat['gain']:+.3f} px  [{stat['lower']:+.3f}, {stat['upper']:+.3f}]   {stat['decision']}"
                )
    return result
