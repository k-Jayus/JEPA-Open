"""Offline tests for the three repositories and independently assembled local profiles."""

import hashlib
import io
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import download
import export


class ReleaseTests(unittest.TestCase):
    def test_locked_files_and_roles(self):
        index = export.inventory(ROOT)
        code, audit, core, full = (
            set(export.selected(index, tier)) for tier in ("code", *export.PROFILES)
        )
        self.assertLess(code, audit)
        self.assertLess(audit, core)
        self.assertLess(core, full)
        self.assertEqual([len(audit - code), len(core - audit), len(full - core)], [42, 14, 26])
        self.assertIn(Path("legacy/fair/redirection/heads.npz"), audit - code)
        self.assertIn(Path("checkpoints/refinement.npz"), core - audit)
        self.assertIn(Path("legacy/compact/P.npz"), full - core)
        self.assertFalse(any(p.suffix in (".npz", ".pt") for p in code))
        self.assertNotIn(Path("DISTRIBUTION.json"), code)
        self.assertNotIn(Path("SHA256SUMS"), code)
        self.assertNotIn(Path("acceptance.json"), code)

    def test_github_links_need_no_binary_arrays(self):
        code = export.selected(export.inventory(ROOT), "code")
        files = {ROOT / p for p in code}
        dirs = {parent for p in files for parent in p.parents}
        for file in files:
            if file.suffix == ".md":
                for link in re.findall(r"\]\(([^\s)#]+)", file.read_text()):
                    if ":" not in link:
                        self.assertIn((file.parent / link).resolve(), files | dirs, (file, link))

    def test_missing_input_stops_export_before_copy(self):
        index = export.inventory(ROOT)
        for profile, name in [
            ("audit", "data/pairs.npz"),
            ("audit", "data/anchors.npz"),
            ("audit", "legacy/fair/reach/trajectories.npz"),
            ("core", "checkpoints/grid.pt"),
            ("all", "legacy/v1/real_1.npz"),
        ]:
            files = set(export.selected(index, profile)) - {Path(name)}
            with self.subTest(name=name), TemporaryDirectory() as folder:
                dest = Path(folder) / "export"
                with (
                    patch.object(export, "ROOT", Path(folder)),
                    patch.object(export, "inventory", return_value=index),
                    patch.object(export, "paths", return_value=files),
                ):
                    with self.assertRaisesRegex(ValueError, name):
                        export.export(dest, profile)
                self.assertFalse(dest.exists())

    def test_task_switch_rates_and_role_reversal(self):
        import numpy as np

        with np.load(ROOT / "data/J.npz") as j, np.load(ROOT / "data/J_replay.npz") as replay:
            a, b = j["pick_C.pos"], j["pick_C.ang"]
            candidates = replay["errors"]
            i = np.arange(len(a))
            x, y = candidates[i, a], candidates[i, b]
            conflict = (x[:, 0] - y[:, 0]) * (x[:, 1] - y[:, 1]) < 0
            right = conflict & (x[:, 0] < y[:, 0])
            best = candidates.min(1)
            opt = (x[:, 0] == best[:, 0]) & (y[:, 1] == best[:, 1])
            self.assertEqual((len(a), (a != b).sum(), conflict.sum()), (2816, 2564, 1029))
            self.assertEqual((right.sum(), opt.sum(), (right & opt).sum()), (867, 55, 10))
            self.assertTrue(right[246] and opt[246])
        from jepa_open.common import success

        with np.load(ROOT / "data/search.npz") as s:
            v, m = (success(s[k], s["target"]) for k in ("VM", "MV"))
            self.assertEqual(((v & m).sum(), (v & ~m).sum(), (~v & m).sum()), (35, 9, 2))
            self.assertTrue(v[49] and not m[49] and m[33] and not v[33])


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.root = self.base / "code"
        self.root.mkdir()
        self.sources = {name: self.base / name for name in ("data", "weights")}
        self.names = [Path(p) for p in ("data/a.npz", "checkpoints/b.pt", "legacy/compact/P.npz")]
        pins = {}
        for rel in self.names:
            src = self.sources[export.repository(rel)] / rel
            src.parent.mkdir(parents=True)
            src.write_bytes(str(rel).encode())
            pins[rel] = hashlib.sha256(src.read_bytes()).hexdigest()
        mock = patch.object(download, "inventory", return_value=pins)
        mock.start()
        self.addCleanup(mock.stop)

    def test_local_install_checks_and_upgrades(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            for i, profile in enumerate(export.PROFILES, 1):
                download.assemble(self.root, profile, self.sources)
                download.assemble(self.root, profile, {}, verify_only=True)
                self.assertEqual(
                    [n for n in self.names if (self.root / n).exists()], self.names[:i]
                )
            self.assertFalse((self.root / "SHA256SUMS").exists())

    def test_bad_input_never_overwrites_or_installs(self):
        rel = self.names[0]
        with self.assertRaisesRegex(ValueError, "Missing"):
            download.assemble(self.root, "audit", {}, verify_only=True)
        (self.sources["data"] / rel).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download.assemble(self.root, "audit", self.sources)
        self.assertFalse((self.root / rel).exists())
        (self.root / rel).write_text("keep")
        with self.assertRaisesRegex(ValueError, "Changed file"):
            download.assemble(self.root, "audit", self.sources)
        self.assertEqual((self.root / rel).read_text(), "keep")

    def test_link_and_unconfigured_sources(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(ValueError, "--data-dir"):
                download.assemble(self.root, "audit", {"data": None})
            (self.root / "data").symlink_to(self.base, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Refusing link"):
                download.assemble(self.root, "core", self.sources)

    def test_pinned_hub_paths_and_matching_files(self):
        for kind, base, revision in [
            ("data", "datasets/Kaixiangshu/JEPA-Open-Data", "19093b10ecbb0e5c14502ab1ad5e9ba771348e16"),
            ("weights", "Kaixiangshu/JEPA-Open-Weights", "63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8"),
        ]:
            self.assertEqual(
                download.hub_url(kind, download.HUB[kind], Path("a.npz")),
                f"https://huggingface.co/{base}/resolve/{revision}/a.npz",
            )
        sources = {"data": "lab/study@v1", "weights": "lab/fit@v2"}
        responses = [io.BytesIO(str(n).encode()) for n in self.names]
        with patch("urllib.request.urlopen", side_effect=responses) as fetch:
            download.assemble(self.root, "core", sources)
            download.assemble(self.root, "all", sources)
            download.assemble(self.root, "all", sources)
        self.assertEqual(
            [call.args[0] for call in fetch.call_args_list],
            [
                "https://huggingface.co/datasets/lab/study/resolve/v1/data/a.npz",
                "https://huggingface.co/lab/fit/resolve/v2/checkpoints/b.pt",
                "https://huggingface.co/lab/fit/resolve/v2/legacy/compact/P.npz",
            ],
        )
        with self.assertRaises(ValueError):
            download.hub_url("data", "lab/study", self.names[0])
