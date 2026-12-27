"""Draw order from the original study, shared by all conditions of a layout."""

import csv
import hashlib
from collections import Counter

import numpy as np
from scipy.stats import beta

from ..common import ROOT
from . import rules

PLAN = ROOT / "legacy" / "v1"


def readcsv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


SIZES = dict(Q2048=2048, P2048=2048, F1024=1024, X512=512, L512=512)
BUDGET = 20000
SEED = 20261223


def streams(batch=250):
    rng = np.random.Generator(np.random.PCG64(SEED))
    for group, n in SIZES.items():
        for first in range(0, BUDGET, batch):
            yield group, rng.integers(n, size=(min(batch, BUDGET - first), n), dtype=np.int64)


def bootstrap_digest():
    hashes = {g: hashlib.sha256() for g in SIZES}
    states = {}
    count = Counter()
    for group, idx in streams():
        hashes[group].update(idx.astype("<i8", copy=False).tobytes())
        count[group] += len(idx)
    assert all(count[k] == BUDGET for k in SIZES)
    for key, n in SIZES.items():
        states[key] = dict(units=n, draws=count[key], sha256_le_i8=hashes[key].hexdigest())
    return states


def ci(boots, m=1):
    b = np.asarray(boots, dtype=float)
    assert b.ndim == 1
    b = b[np.isfinite(b)]
    if not len(b):
        return dict(count=0, lo=None, hi=None, degenerate=True)
    lo, hi = np.percentile(b, [2.5 / m, 100.0 - 2.5 / m], method="linear")
    return dict(count=len(b), lo=float(lo), hi=float(hi), degenerate=bool(lo == hi))


def exact_rate(hits, n, alpha=0.05):
    if not (0 <= hits <= n and n > 0):
        raise ValueError("Invalid count")
    return (
        0.0 if not hits else beta.ppf(alpha / 2, hits, n - hits + 1),
        1.0 if hits == n else beta.ppf(1 - alpha / 2, hits + 1, n - hits),
    )


def safe_ratio(num, den):
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def physical(true, pred):
    # [pair, start, command, dimension]. At step 5 use block origin for the primary contrast.
    y, z = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    if y.ndim != 4 or y.shape[1:3] != (2, 2) or y.shape != z.shape or not np.isfinite([y, z]).all():
        raise ValueError("Bad paired responses")
    y = y[:, :, 0] - y[:, :, 1]
    z = z[:, :, 0] - z[:, :, 1]

    def summarise(y, z):
        sse = np.square(y - z).reshape(len(y), -1).sum(1)
        baseline = np.square(y).reshape(len(y), -1).sum(1)
        return np.column_stack((sse, baseline))

    return np.stack((summarise(y, z), summarise(y[:, 0] - y[:, 1], z[:, 0] - z[:, 1])), axis=1)


def aggregate_p(effects):
    # Any leading batch dimension indexes complete draws, after summation across the resampled pairs.
    R = {k: 100 * (1 - safe_ratio(z[..., 0], z[..., 1])) for k, z in effects.items()}
    terms = []
    for front in ("M", "V"):
        for effect in (0, 1):
            terms.extend((R[front][..., effect], R[front][..., effect] - R["mean"][..., effect]))
    return dict(C02=np.stack(terms, axis=-1), C07=R["real_3"] - R["M"])


def factor_c10(errors):
    cfg = readcsv(PLAN / "decision-plan.csv")
    out = []
    for task in ("position", "angle"):
        cells = {
            r["cell"][1:]: np.asarray(errors[r["id"]], float)
            for r in cfg
            if r["job"] == "T35" and r["route"] == "MM" and r["task"] == task
        }
        # A contrast is defined only for starts with all its contributing endpoints.
        # An unavailable cell never removes a start from an unrelated contrast.
        used = [
            ("111", "000"),
            ("111", "100"),
            ("111", "011"),
            ("111", "011", "100", "000"),
            ("111", "001"),
            ("111", "011", "101", "001"),
        ]
        complete = {k: np.isfinite(x) for k, x in cells.items()}
        valid = np.stack([np.logical_and.reduce([complete[k] for k in keys]) for keys in used])
        terms = rules.joint({k: np.where(complete[k], x, 0.0) for k, x in cells.items()})["c10"]
        out.append(np.where(valid, terms, np.nan).T)
    return np.column_stack(out)


def f_contrasts(errors):
    # cost arrays are executed endpoint errors [start, scoring task]. mismatched is evaluated in the requested physical quantity.
    a, b, c, d = [
        np.asarray(errors[k], dtype=float)
        for k in ("action_only", "raw_plus", "static_plus", "dynamic_plus")
    ]
    if len(a.shape) != 2 or a.shape[1] != 2:
        raise ValueError("Separate position and angle columns required")
    switch = [
        np.asarray(errors[k + "_wrong"], float) - np.asarray(errors[k + "_matched"], float)
        for k in ("MM", "VM")
    ]
    return dict(
        C03=a - b,
        C04=np.stack((b - d, c - d), axis=-1).reshape(len(a), 4),
        C06=np.column_stack(switch),
    )


def p_terms(x):
    # Primary P comparisons are paired on complete mirror groups, separately for
    # the overall and interaction effects. Each entry holds SSE and true energy.
    effects = {k: np.asarray(x[k], float) for k in ("M", "V", "mean", "real_3")}
    if any(v.shape != effects["M"].shape or v.shape[1:] != (2, 2) for v in effects.values()):
        raise ValueError("Expected one pair of response statistics for each P effect")

    def paired(k, base, j):
        a = effects[k][:, j]
        b = effects[base][:, j] if base else None
        ok = np.isfinite(a).all(1)
        if base:
            ok &= np.isfinite(b).all(1)
            np.testing.assert_allclose(a[ok, 1], b[ok, 1], rtol=1.0e-10, atol=1.0e-10)
        num = a[:, 1] if b is None else b[:, 0]
        return np.where(ok[:, None], np.column_stack((num - a[:, 0], a[:, 1])), np.nan)

    return {
        "C02": np.stack(
            [paired(k, b, i) for k in ("M", "V") for i in (0, 1) for b in (None, "mean")], 1
        ),
        "C07": np.stack([paired("real_3", "M", i) for i in (0, 1)], 1),
    }


def counts(name, x):
    """Numbers of observed, paired units. Empty strata are never replaced."""
    if name == "P2048":
        return {f: np.isfinite(a[..., 0]).sum(0) for f, a in p_terms(x).items()}
    if name == "F1024":
        return {f: np.isfinite(a).sum(0) for f, a in f_contrasts(x).items()}
    if name == "L512":
        return {"C09": np.full(12, len(x["R19"])), "C10": np.isfinite(factor_c10(x)).sum(0)}
    if name == "X512":
        return {"C05": np.full(2, len(x["shared"]["by_head"]))}
    if name == "Q2048":
        return {"C01": np.full(2, np.count_nonzero(x["eligible"])), "C08": np.full(6, len(x["VM"]))}
    raise ValueError(name)


def execution(success, continuous, failed, reason):
    """After all retries, keep failures, require reason codes and retain the original row indices."""
    s = np.asarray(success, float)
    y = np.asarray(continuous, float)
    bad = np.asarray(failed, bool)
    r = np.asarray(reason, str)
    if s.ndim != 1 or any(x.shape != s.shape for x in (y, bad, r)):
        raise ValueError("One value per case required")
    if not np.isin(s[~bad], [0, 1]).all() or np.any(
        (bad | ~np.isfinite(y)) & (np.char.strip(r) == "")
    ):
        raise ValueError("Missing reason or non-binary success")
    return dict(
        success=np.where(bad, 0, s),
        continuous=np.where(bad | ~np.isfinite(y), np.nan, y),
        failed=bad,
        reason=r,
        total=len(s),
        observed=int(np.sum(~bad & np.isfinite(y))),
    )


def stats(group, x, weights):
    # weights [draw,case] are integer sampling counts. All conditions share them. Continuous execution failures are kept as missing with separate counts.
    def avg(a):
        a = np.asarray(a, dtype=float)
        assert a.ndim == 2 and weights.shape[1] == len(a)
        return safe_ratio(
            weights @ np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0),
            weights @ np.isfinite(a).astype(float),
        )

    if group == "Q2048":
        v = x["eligible"].astype(bool)
        b = np.stack([x[r] for r in ["VM", "MV"]], axis=1)
        q = np.where(v[:, None], b * 100 - 50.0, np.nan)
        return dict(
            C01=avg(q),
            C08=avg(rules.input_effects(*(x[r] * 100 for r in ["H00", "H10", "H01", "H11"])).T),
        )
    if group == "P2048":
        out = {}
        for fam, pairs in p_terms(x).items():
            terms = weights @ np.nan_to_num(pairs.reshape(len(pairs), -1))
            out[fam] = 100 * safe_ratio(terms[:, 0::2], terms[:, 1::2])
        return out
    if group == "F1024":
        return {k: avg(z) for k, z in f_contrasts(x).items()}
    if group == "X512":
        return dict(
            C05=np.stack([avg(rules.c05_components(x[k])) for k in ("shared", "dynamic")], axis=1)
        )
    if group == "L512":
        return dict(C09=avg(rules.c09_components(x)), C10=avg(factor_c10(x)))
    raise ValueError(group)


def reduce_families(family, draws, rows=None):
    entries = [r for r in readcsv(PLAN / "contrasts.csv") if r["family"] == family]
    m = len(entries)
    if any(int(r["family_size"]) != m for r in entries) or draws.shape[1] != m:
        raise ValueError("Family does not match plan")
    if family == "C09":
        return rules.c09_decisions(rows, draws)
    if family == "C05":
        return {r["id"]: rules.c05_decision(draws[:, i]) for i, r in enumerate(entries)}
    results = {}
    for j, r in enumerate(entries):
        b = draws[:, j]
        c = ci(b, m)
        ok = c["count"] > 0
        results[r["id"]] = dict(
            marginal=ci(b),
            adjusted=c,
            direction=(int(c["lo"] > 0) - int(c["hi"] < 0)) if ok else None,
        )
    if family in ("C02", "C04", "C06"):
        for j in range(0, m, 2):
            pair = [results[r["id"]] for r in entries[j : j + 2]]
            good = all(r["direction"] == 1 for r in pair)
            for r in pair:
                r["both_supported"] = good
    return results
