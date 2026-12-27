"""Local encoder contracts, independent ridge check and viewer interchange."""

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from jepa_open.common import DATA, dump, errors, sha
from jepa_open.encoder_replay import export_replay
from jepa_open.protocols import Policy
from jepa_open.runs import row_digest
from run_encoder import from_features, plan

LIVE = all(find_spec(x) for x in ("torch", "torchvision", "gym", "pygame", "pymunk", "cv2"))


class RunnerTests(unittest.TestCase):
    def test_included_replay_matches_case_18(self):
        pin = json.loads((ROOT / "configs/assets.json").read_text())["R50"]
        source = (ROOT / "examples/resnet50.py").read_text()
        self.assertIn(pin["sha256"], source)
        self.assertIn(pin["file"], source)
        replay = json.loads((ROOT / "examples/resnet50-case18.json").read_text())
        self.assertEqual(replay["mode"], "challenge")
        self.assertEqual(replay["seeds"], [1783])
        pair = replay["runs"]["user"]["pair"]
        self.assertEqual(pair[0], pair[1])
        self.assertTrue(pair[0].startswith("ResNet-50 "))
        self.assertEqual(replay["schema"], "jepa-open.encoder-replay.v1")
        self.assertEqual(replay["indices"], [18])
        self.assertFalse(replay["complete_challenge"])
        self.assertEqual((replay["rounds"], replay["candidates"], replay["elite"]), (30, 300, 30))
        route = replay["runs"]["user"]
        path = np.array(route["path"])[0]
        self.assertEqual(path.shape, (26, 5))
        with np.load(DATA / "targets.npz") as t:
            np.testing.assert_array_equal(path[0, :2], t["prop0"][18, 0, :2])
            np.testing.assert_array_equal(path[0, 2:], t["initial"][18, 2:5])
            np.testing.assert_array_equal(replay["goal"][0], t["goal"][18, :5])
        delta = path[-1] - replay["goal"][0]
        angle = abs((np.degrees(delta[4]) + 180) % 360 - 180)
        joint = np.linalg.norm(delta[:4])
        np.testing.assert_allclose(route["err"][0], [joint, angle])
        self.assertEqual(route["n"], int(joint < 20 and angle < 20))

    def test_policy_isolation_and_pairing(self):
        with self.assertRaises(ValueError):
            Policy("A", observation="user")
        args = SimpleNamespace(
            mode="planning", seed=17, count=2, start=3, matrix=True,
            observation="user", goal="user",
        )
        family, ids, policies, seeds = plan(args)
        self.assertEqual((family, ids, seeds), ("single", [3, 4], [20, 21]))
        self.assertEqual(len(policies), 8)
        kinds = {(p.observation, p.goal, p.task) for p in policies}
        self.assertEqual(kinds, {
            (a, b, t) for a in ("user", "M") for b in ("user", "M") for t in ("angle", "position")
        })
        args.goal = "V"
        with self.assertRaises(ValueError):
            plan(args)
        args.matrix, args.mode, args.count, args.start = False, "challenge", None, 0
        family, ids, policies, seeds = plan(args)
        self.assertEqual((family, ids, seeds), ("search", list(range(50)), None))
        self.assertEqual((policies[0].goal, policies[0].readout), ("V", "published"))
        args.start, args.count = 49, 2
        with self.assertRaises(ValueError):
            plan(args)

    def test_search_replay_budgets_and_physical_reset(self):
        # Synthetic endpoints exercise serialization only. No planner or external files.
        with TemporaryDirectory() as directory, np.load(DATA / "targets.npz") as t:
            root = Path(directory)
            policy = dict(name="user", observation="user", goal="V", readout="published")
            goal, initial, prop = t["goal"], t["initial"], t["prop0"]
            seed = t["seed"]
            for mode, budget, ids, complete in [
                ("preview", (2, 32, 4), list(range(50)), False),
                ("challenge", (30, 300, 30), [18], False),
                ("challenge", (30, 300, 30), list(range(50)), True),
            ]:
                identity = dict(
                    custom_encoder=dict(mode=mode, name="Mine"), external={"DW-P.pt": "test"}
                )
                spec = dict(study="search", identity=identity, indices=ids, policies=[policy])
                dump(root / "run.json", spec)
                token = sha(root / "run.json")
                for i in ids:
                    path = np.tile(goal[i].astype(float), (25, 1))
                    path[-1, 0] += 20
                    path[-1, 4] += np.deg2rad(359)
                    record = dict(trajectory=path, error=errors(path[-1], goal[i]), success=False)
                    data = dict(
                        policies={"user": record},
                        start=initial[i],
                        goal=goal[i],
                        seed=int(seed[i]),
                        rounds=budget[0],
                        candidates=budget[1],
                        elite=budget[2],
                    )
                    row = dict(study="search", index=i, run=token, result=data)
                    row["sha256"] = row_digest(row)
                    target = root / f"rows/{i:05d}.json"
                    dump(target, row)
                export_replay(root)
                replay = json.loads((root / "replay.json").read_text())
                self.assertEqual(replay["complete_challenge"], complete)
                self.assertEqual(replay["indices"], ids)
                route = replay["runs"]["user"]
                self.assertEqual(route["n"], 0)
                self.assertEqual(route["pair"], ["Mine", "ViT-B/16"])
                self.assertEqual(np.shape(route["path"]), (len(ids), 26, 5))
                np.testing.assert_array_equal(np.array(route["path"])[:, 0, :2], prop[ids, 0, :2])
                np.testing.assert_allclose(route["err"][0], [20, 1])
                self.assertEqual(sum(route["block_px"]), 0)
            row["result"]["rounds"] = 2
            row["sha256"] = row_digest(row)
            dump(target, row)
            with self.assertRaisesRegex(ValueError, "budget"):
                export_replay(root)


class FeatureTests(unittest.TestCase):
    def test_feature_only_matches_independent_primal_ridge(self):
        rng = np.random.default_rng(7)
        pairs, query = rng.normal(size=(12, 2, 6)), rng.normal(size=(4, 6))
        x = pairs.mean(1)
        mu = x.mean(0)
        x -= mu
        c = np.square(x).sum() / len(x)
        h = (query - mu) @ np.linalg.solve(x.T @ x + 0.01 * c * np.eye(6), x.T)
        with TemporaryDirectory() as directory:
            p = Path(directory) / "features.npz"
            np.savez(p, pairs=pairs, query=query)
            actual = from_features(p)
            np.testing.assert_allclose(actual, h, atol=1e-6)
            np.testing.assert_allclose(actual.sum(1), 0, atol=1e-6)
            j = p.with_suffix(".json")
            dump(j, dict(pairs=pairs, query=query[0]))
            np.testing.assert_allclose(from_features(j), h[:1], atol=1e-10)
            for bad in (pairs * 0, pairs * 0 + 0.1, pairs * np.nan, pairs[:, :1], pairs[:1]):
                np.savez(p, pairs=bad, query=query)
                with self.assertRaises(ValueError):
                    from_features(p)
            np.savez(p, pairs=pairs, query=query[:, :5])
            with self.assertRaises(ValueError):
                from_features(p)


@unittest.skipUnless(LIVE, "Requires the live environment")
class EncoderTests(unittest.TestCase):
    def test_feature_only_agrees_with_deployed_map(self):
        import torch

        from jepa_open.user_encoder import coordinates, fit_map

        rng = np.random.default_rng(11)
        pairs, query = rng.normal(size=(13, 2, 42)), rng.normal(size=(3, 42))
        mu, w = fit_map(torch.from_numpy(pairs.mean(axis=1)))
        with TemporaryDirectory() as directory:
            p = Path(directory) / "features.npz"
            np.savez(p, pairs=pairs, query=query)
            np.testing.assert_allclose(coordinates(query, mu, w), from_features(p), atol=1e-6)
        with self.assertRaisesRegex(ValueError, "identical"):
            fit_map(torch.ones(8, 4))

    def test_local_torch_plugin_is_frozen_and_batched(self):
        import torch

        from jepa_open.user_encoder import Features, load_encoder

        with TemporaryDirectory() as directory:
            p = Path(directory) / "encoder.py"
            p.write_text('''import torch
class MyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(3, 7)
    def encode(self, images):
        assert torch.is_inference_mode_enabled() and not self.training
        assert len(images) <= 2 and images.ndim == 4
        images[:, 0, 0] = 2
        return self.fc(torch.from_numpy(images[:, 0, 0]).float())
''')
            model = load_encoder(p, None, torch.device("cpu"))
            self.assertFalse(any(v.requires_grad for v in model.parameters()))
            features = Features(model, torch.device("cpu"), 2)
            x = np.zeros((3, 1, 224, 224, 3), dtype=np.uint8)
            self.assertEqual(features(x).shape, (3, 7))
            self.assertEqual(x.sum(), 0)
            self.assertEqual(features(x[0, 0]).shape, (1, 7))

    def test_reject_bad_shapes_and_nonfinite_outputs(self):
        from jepa_open.user_encoder import Features

        x = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        model = SimpleNamespace(encode=lambda _: np.ones((2, 3, 4)))
        encoder = Features(model, "cpu", 2)
        self.assertEqual(encoder(x).shape, (2, 12))
        for y in [np.ones((2, 12)), np.ones((1, 3, 4)), np.full((2, 3, 4), np.nan), x]:
            model.encode = lambda _, output=y: output
            with self.assertRaises(ValueError):
                encoder(x)


if __name__ == "__main__":
    unittest.main()
