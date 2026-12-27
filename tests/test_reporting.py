"""Exercise complete-cohort report generation without running fresh trajectories."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jepa_open.common import SIZES, errors, load
from jepa_open.protocols import arms
from jepa_open.runs import summarise
from jepa_open.verify import check_stats, table


def summary(name, columns):
    # Raw success is unused by the error contrasts in these families.
    rows = [
        {
            "result": {
                "policies": {
                    k: dict(error=v[i], success=False) for k, v in columns.items() if i < len(v)
                }
            }
        }
        for i in range(SIZES[name])
    ]
    return summarise(name, rows, True)


class ReportingTests(unittest.TestCase):
    def test_joint(self):
        for arm, name in [("J", "single"), ("H", "closed")]:
            with self.subTest(arm=arm):
                a = load(arm)
                columns = {k[4:]: v for k, v in a.items() if k.startswith("err_")}
                self.assertEqual(set(columns), {p.name for p in arms(name)})
                out = summary(name, columns)
                self.assertEqual(len(out["contrasts"]), 22)
                if name == "closed":
                    self.assertEqual(out["outcomes"]["R.pos"]["n"], 256)
                for r in table("formal"):
                    if r["id"][0] == arm:
                        check_stats(out["contrasts"][r["id"]], r, r["id"])

    def test_matching(self):
        z = load("matching")
        trials = errors(z["state"][:, :, -1], z["goal"][:, None])
        out = summary("matching", {k + ".pos": trials[:, i] for i, k in enumerate("CFXY")})
        for r in table("matching"):
            check_stats(out["contrasts"][r["contrast"]], r, r["contrast"])

    def test_vit(self):
        z = load("vit")
        columns = {}
        for policy in arms("vit"):
            col = policy.readout if policy.readout != "action" else "act"
            idx = z[col][:, int(policy.task == "angle")]
            columns[policy.name] = z["errors"][np.arange(len(idx)), idx]
        out = summary("vit", columns)
        self.assertEqual(len(out["contrasts"]), 12)
        for r in table("vit"):
            tag = {"act": "action"}.get(r["reference"], r["reference"]) + (
                "/ang" if r["metric"] == "deg" else "/pos"
            )
            check_stats(out["contrasts"][tag], r, tag)


if __name__ == "__main__":
    unittest.main()
