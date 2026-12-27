"""Primary and gate-kept secondary tests. All effects are paired gains, higher is better."""

import numpy as np

from ..common import ROOT


def load(path):
    with np.load(ROOT / "legacy/v2" / path, allow_pickle=False) as z:
        return dict(z)


from scipy.stats import binomtest
from scipy.stats import t as student

NREP = 20000
ALPHA = 0.025
TARGETS = {"F": 1792, "L": 2816}


def contrasts(kind, dev):
    if kind == "F":
        z = load("results/" + ("dev" if dev else "confirm") + "/M_balanced_series.npz")
        y = z["joint_plus_angle"]
        return [
            ("F1", "deg", "real_plus angle minus joint_plus angle", z["real_plus_angle"] - y),
            ("F2", "deg", "action angle minus joint_plus angle", z["action_angle"] - y),
            (
                "F3",
                "deg",
                "joint_plus angle reduction using matching head",
                z["joint_plus_ang_gain"],
            ),
            (
                "F4",
                "px",
                "joint_plus position reduction using matching head",
                z["joint_plus_pos_gain"],
            ),
            (
                "F5",
                "deg",
                "shuffled_plus angle minus joint_plus angle",
                z["shuffled_plus_angle"] - y,
            ),
            ("F6", "deg", "initial_plus angle minus joint_plus angle", z["initial_plus_angle"] - y),
            ("F7", "deg", "split_plus angle minus joint_plus angle", z["split_plus_angle"] - y),
            (
                "F8",
                "deg",
                "real_plus angle minus joint_equal angle",
                z["real_plus_angle"] - z["joint_equal_angle"],
            ),
            (
                "F9",
                "deg",
                "real_alone angle minus joint_alone angle",
                z["real_alone_angle"] - z["joint_alone_angle"],
            ),
        ]
    assert kind == "L"
    z = load("results/" + ("loop_dev" if dev else "loop_confirm") + "/contrasts.npz")
    return [
        ("L1", "pp", "R22 minus R19 block", z["block_both_base"]),
        ("L2", "pp", "R22 minus R19 published", z["published_both_base"]),
        ("L3", "pp", "R22 minus R32 block", z["block_both_old"]),
        ("L4", "pp", "R22 minus R34 block", z["block_both_shuffle"]),
    ]


def bootstrap(x, seed, nrep=NREP):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    rng = np.random.default_rng(seed)
    out = np.empty((nrep, x.shape[1]))
    for j in range(0, nrep, 128):
        m = min(128, nrep - j)
        idx = rng.integers(0, n, size=(m, n))
        freq = np.bincount((idx + n * np.arange(m)[:, None]).ravel(), minlength=m * n).reshape(m, n)
        out[j : j + m] = freq @ x / n
    return out


def analyze(kind, dev):
    cs = contrasts(kind, dev)
    mat = np.stack([c[3] for c in cs], 1)
    n = len(mat)
    assert n == ({"F": 256, "L": 64} if dev else TARGETS)[kind]
    assert np.isfinite(mat).all()
    bs = bootstrap(mat, 9018231 + (kind == "L") + 2 * dev)
    out = []
    for j, (name, unit, comparison, d) in enumerate(cs):
        gain = d.mean()
        sd = d.std(ddof=1)
        wins = int((d > 0).sum())
        losses = int((d < 0).sum())
        tie = n - wins - losses
        if kind == "F":
            test = "paired t"
            p = (
                float(2 * student.sf(abs(gain) * np.sqrt(n) / sd, n - 1))
                if sd > 0
                else float(gain == 0)
            )
        else:
            test = "exact McNemar"
            assert set(d) <= {0, 100, -100}
            p = (
                binomtest(wins, wins + losses, p=0.5, alternative="two-sided").pvalue
                if wins + losses
                else 1.0
            )
        k = 1 if j == 0 else len(cs) - 1
        alpha = ALPHA / k
        p_adj = min(1.0, 2 * k * p)
        if j:
            p_adj = max(p_adj, out[0]["p_fwer"]) if out[0]["gain"] > 0 else 1.0
        ok = (p <= alpha) and (j == 0 or out[0]["decision"] == "positive")
        decision = (
            "positive"
            if ok and gain > 0
            else "negative"
            if ok and gain < 0
            else "closed"
            if j and out[0]["decision"] != "positive"
            else "unresolved"
        )
        low, high, alo, ahi = np.quantile(bs[:, j], [0.025, 0.975, alpha / 2, 1 - alpha / 2])
        radius = student.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
        out.append(
            dict(
                id=name,
                level="primary" if not j else "secondary",
                set="development" if dev else "confirm",
                comparison=comparison,
                n=n,
                unit=unit,
                gain=gain,
                sd=sd,
                wins=wins,
                losses=losses,
                ties=tie,
                boot95_lo=low,
                boot95_hi=high,
                local_boot_lo=alo,
                local_boot_hi=ahi,
                local_t_lo=gain - radius,
                local_t_hi=gain + radius,
                test=test,
                p=float(p),
                threshold=alpha,
                p_fwer=p_adj,
                decision="development" if dev else decision,
            )
        )
    return out
