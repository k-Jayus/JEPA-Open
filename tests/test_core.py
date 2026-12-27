"""CPU checks. Only NumPy and SciPy are needed for this module."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jepa_open.common import NAMES, SEEDS, SIZES, dump, errors, load, sha, success
from jepa_open.protocols import Policy, arms
from jepa_open.runs import merge, row_digest, summarise
from jepa_open.verify import formal_deltas, matching_deltas, paired, selected


class NumericTests(unittest.TestCase):
    def test_angle_wrap_and_threshold(self):
        goal = np.zeros(7)
        states = np.zeros((3, 7))
        states[:, 4] = np.deg2rad([-359, 719, -30])
        states[1, 2] = 20
        np.testing.assert_allclose(errors(states, goal), [[0, 1], [20, 1], [0, 30]])
        np.testing.assert_array_equal(success(states, goal), [True, False, False])

    def test_matching_sign_and_inference(self):
        d = matching_deltas([[13, 14, 15, 13.5]])
        self.assertEqual(d["C-Y"][0], -0.5)
        self.assertEqual(d["I"][0], 2.5)
        self.assertEqual(d["X-Y"][0], 1.5)
        self.assertIsNone(paired([0, 0, 0], 5)["p_adjusted"])
        with self.assertRaises(ValueError):
            paired([1, np.nan], 5)

    def test_prespecified_interaction(self):
        x = load("J")
        d = dict(formal_deltas(x, "J"))
        self.assertEqual(len(d), 22)
        np.testing.assert_allclose(d["J09.P"], d["J02.P"] - d["J01.P"])
        np.testing.assert_allclose(d["J04.A"], x["err_C.ang"][:, 1] - x["err_F.ang"][:, 1])
        expected = x["err_F.pos"][:, 1] - x["err_F.ang"][:, 1]
        np.testing.assert_allclose(d["J11.A"], expected)

    def test_select_each_task_on_its_own_axis(self):
        a = np.arange(12).reshape(2, 3, 2)
        np.testing.assert_array_equal(selected(a, np.array([[2, 1], [0, 2]])), [[4, 3], [6, 11]])

    def test_five_matching_tests_use_confirmation_only(self):
        from jepa_open.verify import matching

        m = matching()
        self.assertEqual(m["decisions"], 40960)
        self.assertEqual(len(m["contrasts"]), 5)
        self.assertEqual(m["contrasts"]["I"]["n"], 1536)
        self.assertAlmostEqual(m["contrasts"]["I"]["gain"], 2.044, places=3)
        self.assertEqual(m["contrasts"]["C-Y"]["decision"], "unresolved")
        self.assertEqual(m["contrasts"]["X-Y"]["decision"], "positive")


class StudyTests(unittest.TestCase):
    def test_arms(self):
        for k in set(NAMES) - {"physical"}:
            p = arms(k)
            self.assertEqual(len(p), len({q.name for q in p}))
        self.assertEqual(len(arms("transfer")), 45)
        self.assertEqual(len(arms("single")), 19)
        self.assertEqual(len(arms("closed")), 17)
        m = [(x.name, x.observation, x.goal, x.readout, x.task) for x in arms("matching")]
        self.assertEqual(
            m,
            [
                (tag + ".pos", a, a, h, "position")
                for tag, a, h in [
                    ("C", "M", "roll"),
                    ("F", "M+", "roll"),
                    ("X", "M", "plus"),
                    ("Y", "M+", "plus"),
                ]
            ],
        )
        with self.assertRaises(ValueError):
            Policy("../outside")
        with self.assertRaises(ValueError):
            Policy("typo", readout="new")

    def test_manifest(self):
        m = json.loads((ROOT / "experiments/manifest.json").read_text())
        self.assertEqual(set(m["studies"]), set(NAMES))
        for key, spec in m["studies"].items():
            self.assertEqual(spec["n"], SIZES[key])
            self.assertEqual(spec["first_seed"], SEEDS[key])
            for file in spec["inputs"] + spec["reference"] + spec["source"]:
                self.assertTrue((ROOT / file).is_file(), file)
            self.assertEqual(set(spec["commands"]), {"verify", "small", "full"})

    def test_no_inference_on_partial_results(self):
        policy = {"C.pos": {"error": [12.0, 3.0], "success": True}}
        row = {"result": {"policies": policy}, "comparison": {}}
        report = summarise("matching", [row], False)
        self.assertFalse(report["complete_paper_cohort"])
        self.assertNotIn("contrasts", report)
        self.assertIsNone(report["all_compared_passed"])

    def test_merge_refuses_missing_modified_and_unexpected_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = dict(
                study="matching",
                mode="full",
                indices=[0, 1],
                compare=True,
                identity={"runtime": {}, "weight_profile": "distributed"},
            )
            dump(root / "run.json", info)
            for i in range(2):
                row = dict(
                    study="matching",
                    index=i,
                    run=sha(root / "run.json"),
                    result={"policies": {"C.pos": {"error": [1.0, 0.0], "success": True}}},
                    comparison=dict(
                        compared=True,
                        passed=True,
                        different=[],
                        checks=1,
                        max_error_difference=0,
                        probe_difference=0,
                    ),
                )
                row["sha256"] = row_digest(row)
                dest = root / f"rows/{i:05d}.json"
                dump(dest, row)
                if i == 0:
                    with self.assertRaisesRegex(ValueError, "Missing row"):
                        merge(root)
            self.assertEqual(merge(root)["n"], 2)
            row["result"]["policies"]["C.pos"]["error"][0] = 5
            dump(dest, row)
            with self.assertRaisesRegex(ValueError, "edited row"):
                merge(root)
            dump(root / "rows/00002.json", row)
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                merge(root)

    def test_offline_examples(self):
        text = (ROOT / "demos/examples.js").read_text()
        d = json.loads(text.removeprefix("window.examples = ").strip().removesuffix(";"))
        self.assertEqual(set(d), {"matching", "retarget", "transfer", "single"})
        count = 0
        for study, samples in d.items():
            self.assertEqual(len(samples), 2)
            for start in samples:
                self.assertEqual(set(start["policies"]), {p.name for p in arms(study)})
                for policy in start["policies"].values():
                    self.assertEqual(len(policy["trajectory"]), 25)
                    for r in policy["rounds"]:
                        self.assertEqual(len(r["scores"]), 64)
                        self.assertEqual(int(np.argmin(r["scores"])), r["action"])
                        self.assertEqual(len(r["probe"]), 5)
                        count += 1
        self.assertEqual(count, 184)


if __name__ == "__main__":
    unittest.main()
