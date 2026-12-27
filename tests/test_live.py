"""Run the simulator and numerical tests locally. No upstream checkpoint is required here."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
HAVE_LIVE = all(find_spec(m) for m in ("torch", "yaml", "pymunk", "gym", "pygame", "torchvision"))


@unittest.skipUnless(HAVE_LIVE, "Requires the simulation environment")
class LiveTests(unittest.TestCase):
    def test_parse_and_reject_bad_configurations(self):
        from run import parse

        for f, expected in [("custom_experiment", "single"), ("custom_matching", "closed")]:
            family, p, ids = parse(ROOT / "configs" / (f + ".yaml"))
            self.assertEqual((family, len(p), len(ids)), (expected, 4, 1))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.yaml"
            for bad in [
                "scenario: feedback\npolicies: [{name: A, readout: roll}]",
                "scenario: rolling\npolicies: [{name: A, second: true}]",
                "scenario: fixed\npolicies: [{name: A}, {name: A}]",
                "scenario: fixed\npolicies: [{name: A, bogus: true}]",
                "scenario: none\npolicies: [{name: A}]",
            ]:
                path.write_text("seeds: [109]\n" + bad)
                with self.assertRaises(ValueError):
                    parse(path)

    def test_strict_euclidean_constraint(self):
        from jepa_open.simulation import check_pusher

        goal = np.zeros(7)
        a = np.zeros((2, 7))
        a[0, 0] = 0.00029
        check_pusher(a, goal)
        for indices, delta in [
            ([0], [0.0003]),
            ([0, 1], [0.00022, 0.00022]),
            ([5, 6], [0.00022, 0.00022]),
        ]:
            trial = a.copy()
            trial[1, indices] = delta
            with self.assertRaises(ValueError):
                check_pusher(trial, goal)

    def test_conditional_bank(self):
        from jepa_open.simulation import check_pusher, fixed, run_commands, second_goal

        src, truth = fixed(91300246)
        self.assertEqual(set(src), {"rgb0", "rgbg", "prop0", "propg", "action"})
        self.assertEqual(src["action"].shape, (64, 25, 2))
        state, image = second_goal(91300246, src, truth)
        self.assertFalse(np.array_equal(image, src["rgbg"]))
        end = run_commands(91300246, truth, src["action"][43])[0][-1]
        check_pusher([end, state], truth["goal"])

    def test_controls_stop_at_256(self):
        from jepa_open.live import paper_arms

        self.assertEqual(len(paper_arms("closed", 255)), 17)
        self.assertEqual(len(paper_arms("closed", 256)), 12)
        self.assertNotIn("R.pos", [p.name for p in paper_arms("closed", 256)])

    def test_task_swap_and_periodicity(self):
        import torch

        from jepa_open.factor import Separate

        v = torch.tensor([[[0.0, 0.0, 2.0, 0.0, 0.0], [1.0, 0.0, 2 * torch.pi / 0.3, 0.0, 0.0]]])
        g = torch.zeros(1, 1, 5)
        out = Separate.select(v, g)
        self.assertEqual(out["choice"].tolist(), [[0, 1]])
        self.assertAlmostEqual(float(out["mean_only"][0, 1, 1]), 0.0, places=4)
        with self.assertRaises(ValueError):
            Separate.select(v * float("nan"), g)

    def test_no_body_leak_or_shortened_forecast(self):
        from types import SimpleNamespace

        from jepa_open.model import System

        for method in ("static", "action", "joint", "real3", "roll", "plus", "last", "image"):
            with self.assertRaisesRegex(ValueError, "proprioception"):
                System.score(None, method, "position", None, None, None, {}, np.ones(4))
        with self.assertRaisesRegex(ValueError, "25 simulation steps"):
            System.score(
                None,
                "roll",
                "position",
                None,
                None,
                SimpleNamespace(trajectory=np.zeros((1, 64, 4, 2))),
                {},
            )

    def test_deployed_heads_are_frozen(self):
        import torch

        from jepa_open.model import System

        if not (ROOT / "checkpoints/grid.pt").is_file():
            self.skipTest("No local head bundle")
        net = System(torch.device("cpu"))
        for kind in ("roll", "plus", "real3", "last", "image", "joint"):
            model = net.head(kind)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertFalse(any(m.training for m in model.modules()))
            self.assertEqual(tuple(model.grid.shape), (1023, 14 * 14 * 25))

    def test_ridge_and_basis_reconstruction(self):
        import torch

        from jepa_open.reconstruct import factor_reference, local_ridge

        x = torch.tensor(np.random.default_rng(81).standard_normal((8, 31)))
        f, residual = factor_reference(x)
        self.assertEqual(f["U"].shape, (31, 7))
        self.assertLess(residual, 1e-8)
        mu, w = local_ridge(x)
        self.assertLess(np.max(np.abs(w.sum(axis=1))), 1.0e-6)
        np.testing.assert_allclose(mu, x.mean(0), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
