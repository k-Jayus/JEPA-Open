"""Original paired layout estimators and exact decisions."""

from itertools import product
from math import comb

import numpy as np


def _finite(x):
    arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Record invalid outcomes separately before aggregating scores")
    return arr


def switch(position, orientation, *, scale2=(1.0, 1.0), source=None, unit_angle=False):
    """Legacy v1 C05 (Table S7). Shapes [layout, encoder, position, angle, output=2].

    Use D, M, V in this order for C05. By default candidates come from the
    target encoder. A fixed source index and unit_angle are diagnostics only.
    All rates here are fractions. A failed head does not invalidate its peer.
    """
    p, e = (np.asarray(x, dtype=np.float64) for x in (position, orientation))
    if p.shape != e.shape or p.ndim != 5 or p.shape[2:] != (2, 2, 2) or min(p.shape) == 0:
        raise ValueError("Bad X512 arrays")
    ss = _finite(scale2)
    if ss.shape != (2,) or np.any(ss <= 0):
        raise ValueError("Both label variances must be positive")
    if source is not None and not 0 <= source < p.shape[1]:
        raise ValueError("Bad candidate encoder index")

    def candidates(x):
        z = x if source is None else x[:, source : source + 1]
        return np.flip(z, axis=3), np.flip(z, axis=2)  # A shares position, B shares angle

    def margin(x, valid, direction, variance):
        va, vb = candidates(valid)
        a, b = candidates(x)
        with np.errstate(invalid="ignore", over="ignore"):
            d = (np.square(x - b).sum(-1) - np.square(x - a).sum(-1)) * direction / variance
        good = valid & va & vb & np.isfinite(d)
        return np.where(good, d, np.nan), good

    lengths = np.hypot(e[..., 0], e[..., 1])
    valid_angle = np.isfinite(lengths) & (lengths >= 1e-8)
    if unit_angle:
        e = np.divide(e, lengths[..., None], out=np.zeros_like(e), where=valid_angle[..., None])
    mp, vp = margin(p, np.isfinite(p).all(-1), 1.0, ss[0])
    mt, vt = margin(e, valid_angle, -1.0, ss[1])
    margins = np.stack([mp, mt], axis=-1)
    valid = np.stack([vp, vt], axis=-1)
    hit = (margins > 0).all(-1)
    reverse = (margins < 0).all(-1)
    all_hit = hit.all(axis=1)
    all_reversed = reverse.all(axis=1)
    return dict(
        position_margin=mp,
        orientation_margin=mt,
        invalid=~(vp & vt),
        head_invalid=~valid,
        head_tie=valid & (margins == 0),
        tie=vp & vt & ((mp == 0) | (mt == 0)),
        success=hit,
        by_head=(margins > 0).mean((2, 3)),
        by_encoder=hit.mean((2, 3)),
        all_correct=all_hit.mean((1, 2)),
        all_reversed=all_reversed.mean((1, 2)),
        every_target=all_hit.all((1, 2)),
        correct_minus_reversed=(all_hit.astype(float) - all_reversed).mean((1, 2)),
        diagnostic=(source is not None or unit_angle),
    )


def c05_components(result):
    """One n_layouts x 7 array in pp. Each encoder contributes position then angle."""
    heads = _finite(result["by_head"])
    if result["diagnostic"] or heads.shape[1:] != (3, 2):
        raise ValueError("C05 needs three encoders, raw angle outputs and within-encoder choices")
    singles = heads.reshape(len(heads), 6) - 0.5
    return 100 * np.column_stack((singles, result["correct_minus_reversed"]))


def c05_decision(draws):
    """Paired layout bootstrap means of c05_components for one of two versions.

    Only the version-level conjunction is tested. The 14 component intervals
    across both versions do not have simultaneous coverage.
    """
    draws = _finite(draws)
    if draws.ndim != 2 or draws.shape[1] != 7 or not len(draws):
        raise ValueError("Expected bootstrap means for all seven C05 components")
    ci = np.percentile(draws, [1.25, 98.75], axis=0)
    return dict(adjusted=ci, supported=bool((ci[0] > 0).all()))


def input_effects(h00, h10, h01, h11):
    """C08 / first six C09 items in CSV order. Input rates are in percent."""
    b, o, g, both = _finite([h00, h10, h01, h11])
    return np.stack((o - b, g - b, both - b, both - g, both - o, (both - g) - (o - b)))


def paired_exact(wins, losses):
    """Two-sided conditional McNemar p value for a single binary contrast."""
    if any(not isinstance(x, (int, np.integer)) or x < 0 for x in (wins, losses)):
        raise ValueError("Use nonnegative discordant counts")
    n = int(wins) + int(losses)
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))


def c09_components(results):
    """One row of 12 differences in pp per paired L512 start, in CSV order."""
    r = {i: _finite(results[f"R{i}"]) for i in (19, 20, 21, 22, 30, 32, 37, 38, 39, 40)}
    if (
        r[19].ndim != 1
        or not len(r[19])
        or any(x.shape != r[19].shape or not np.isin(x, [0, 1]).all() for x in r.values())
    ):
        raise ValueError("C09 requires paired binary successes")
    first = input_effects(*(100 * r[i] for i in (19, 20, 21, 22)))
    extra = [100 * (r[22] - r[i]) for i in (30, 32)] + [
        100 * (r[21] - r[i]) for i in (37, 38, 39, 40)
    ]
    return np.column_stack((*first, *extra))


def c09_decisions(components, draws):
    """Pass per-start contrasts and their paired bootstrap means in pp.

    Direction is +1 or -1 only on agreement. C09.06 is an interaction and
    takes its direction from the adjusted bootstrap interval alone.
    """
    x, boot = _finite(components), _finite(draws)
    if any(y.ndim != 2 or y.shape[1] != 12 or not len(y) for y in (x, boot)):
        raise ValueError("Expected 12 columns in CSV order")
    ci = np.percentile(boot, [2.5 / 12, 100 - 2.5 / 12], axis=0)
    out = {}
    for j, (lo, hi) in enumerate(ci.T):
        sign = int(lo > 0) - int(hi < 0)
        row = dict(adjusted=(lo, hi), direction=sign)
        if j != 5:
            col = x[:, j]
            if not np.isin(col, [-100.0, 0.0, 100.0]).all():
                raise ValueError("Simple C09 terms must be paired changes in pp")
            wins, losses = int((col > 0).sum()), int((col < 0).sum())
            p = paired_exact(wins, losses)
            row.update(
                wins=wins,
                losses=losses,
                ties=len(col) - wins - losses,
                p=p,
                adjusted_p=min(1.0, 12 * p),
                agreement=(sign == 0 and p > 0.05 / 12)
                or (sign != 0 and p <= 0.05 / 12 and sign == int(np.sign(wins - losses))),
            )
            if p > 0.05 / 12 or sign != np.sign(wins - losses):
                row["direction"] = 0
        out[f"C09.{j + 1:02d}"] = row
    return out


def joint(errors):
    """Legacy v1 C10 (Table S7). Eight equal-shape MM errors in one task and unit."""
    keys = ["".join(bits) for bits in product("01", repeat=3)]
    if set(errors) != set(keys):
        raise ValueError("Complete MM three-factor design required")
    y = -_finite([errors[k] for k in keys])
    y0, y1, y2, y3, y4, y5, y6, y7 = y
    full = (y7 - y3) - (y4 - y0)
    i0, i1 = (y6 - y2) - (y4 - y0), (y7 - y3) - (y5 - y1)
    cube = y.reshape((2, 2, 2, *y.shape[1:]))
    differences = [np.take(cube, 1, i) - np.take(cube, 0, i) for i in range(3)]
    return dict(
        c10=np.stack((y7 - y0, y7 - y4, y7 - y3, full, y7 - y1, i1)),
        i0=i0,
        i1=i1,
        three_way=i1 - i0,
        conditional=differences,
        main=np.stack([d.mean((0, 1)) for d in differences]),
    )
