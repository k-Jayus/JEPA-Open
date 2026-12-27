"""Recreate the 54 registered estimates and confidence intervals from independent units."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from ..common import require
from . import estimators as ir
from .estimators import PLAN, readcsv


def estimate(tables, batch=250):
    if set(tables) != set(ir.SIZES):
        raise ValueError("Five complete groups required")
    if batch < 1:
        raise ValueError("Empty batch")
    target = json.loads((PLAN / "streams.json").read_text())
    sample = {g: hashlib.sha256() for g in tables}
    points = {}
    denominators = {}
    draws = defaultdict(list)
    for name, n in ir.SIZES.items():
        x = tables[name]
        denominators.update(ir.counts(name, x))
        for family, point in ir.stats(name, x, np.ones((1, n))).items():
            points[family] = point[0]
    for name, idx in ir.streams(batch):
        sample[name].update(idx.astype("<i8", copy=False).tobytes())
        n = idx.shape[1]
        w = np.bincount(
            (idx + n * np.arange(len(idx))[:, None]).ravel(), minlength=n * len(idx)
        ).reshape(len(idx), n)
        assert (w.sum(1) == n).all()
        for family, value in ir.stats(name, tables[name], w.astype(float)).items():
            draws[family].append(value)
    for name, digest in sample.items():
        if digest.hexdigest() != target[name]["sha256_le_i8"]:
            raise ValueError("Unexpected D3 draw sequence: " + name)
    results = {}
    metadata = readcsv(PLAN / "contrasts.csv")
    for family in sorted(draws):
        b = np.concatenate(draws[family])
        est = points[family]
        assert b.shape == (ir.BUDGET, *est.shape)
        rules = ir.reduce_families(
            family, b, ir.rules.c09_components(tables["L512"]) if family == "C09" else None
        )
        meta = [r for r in metadata if r["family"] == family]
        for j, row in enumerate(meta):
            v = rules[row["id"]]
            if family == "C05":
                v.update(
                    marginal=np.percentile(b[:, j], [2.5, 97.5], axis=0),
                    valid_draws=[len(b)] * 7,
                    degenerate=np.ptp(b[:, j], axis=0) == 0,
                )
            else:
                v.update(marginal=ir.ci(b[:, j]), valid_draws=int(np.isfinite(b[:, j]).sum()))
                if family == "C09":
                    v["degenerate"] = bool(np.ptp(b[:, j]) == 0)
            results[row["id"]] = dict(
                point=est[j],
                unit=row["unit"],
                family=family,
                paired_units=int(denominators[family][j]),
                planned_units=ir.SIZES[row["cases"]],
                **v,
            )
    assert list(results) == [r["id"] for r in metadata]
    return results


def bootstrap():
    def read(name):
        with np.load(PLAN / (name + ".npz"), allow_pickle=False) as z:
            return dict(z)

    tables = {k: read(k) for k in ir.SIZES if k != "X512"}
    tables["X512"] = {}
    for file, key in [("DMV", "shared"), ("dynamic", "dynamic")]:
        d = read(file)
        v = d["raw"]
        tables["X512"][key] = ir.rules.switch(v[..., :2], v[..., 2:], scale2=d["scale2"])
    actual = estimate(tables)
    ref = json.loads((PLAN / "primary.json").read_text())
    require(len(actual) == 54 and actual.keys() == ref.keys(), "Incomplete v1 family")

    def check(a, b, key):
        if isinstance(b, dict):
            require(a.keys() == b.keys(), key + " fields")
            for k, v in b.items():
                check(a[k], v, key + "/" + k)
        elif b is None or isinstance(b, str):
            require(a == b, key)
        else:
            np.testing.assert_allclose(a, b, atol=1.0e-10, rtol=1.0e-10, err_msg=key)

    check(actual, ref, "v1")
    return actual
