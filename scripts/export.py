"""Copy an allowlisted local snapshot or check its SHA256SUMS using the standard library."""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "README.md",
    "LICENSE",
    "NOTICE.md",
    "CITATION.cff",
    "reproduce.py",
    "run.py",
    "run_encoder.py",
    "requirements.txt",
    "requirements-lock.txt",
    "requirements-verify.txt",
    "ruff.toml",
    ".gitattributes",
    ".gitignore",
)
DIRECTORIES = (
    "checkpoints",
    "configs",
    "data",
    "demos",
    "docs",
    "examples",
    "experiments",
    "legacy",
    "results",
    "scripts",
    "src",
    "tests",
)
SUFFIXES = {
    ".sha256",
    ".csv",
    ".css",
    ".gif",
    ".html",
    ".js",
    ".json",
    ".md",
    ".npz",
    ".png",
    ".pt",
    ".py",
    ".svg",
    ".txt",
    ".yaml",
}
PROFILES = ("audit", "core", "all")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def component(p):
    """The audit component includes all evidence needed by the CPU verifier."""
    s = p.as_posix()
    if s.startswith("checkpoints/") and p.suffix in (".pt", ".npz"):
        return "core"
    if (
        s.startswith(("legacy/fair/weights/", "legacy/v2/heads/", "legacy/v1/heads/"))
        and p.suffix == ".npz"
    ):
        return "all"
    if s.startswith("legacy/v1/") and p.stem in (
        "constant_3",
        "old_3",
        "real_1",
        "real_2",
        "shuffle_3",
        "zero_3",
    ):
        return "all"
    if s.startswith("legacy/response/") and p.suffix == ".pt":
        return "all"
    if s in ("legacy/compact/X.npz", "legacy/compact/P.npz"):
        return "all"
    return "audit"


def paths(root, profile):
    for file in FILES:
        if (root / file).is_symlink() or not (root / file).is_file():
            raise ValueError("Missing or unsafe " + file)
        yield Path(file)
    for name in DIRECTORIES:
        start = root / name
        if start.is_symlink():
            raise ValueError("Refusing link " + str(start))
        for p in sorted(start.rglob("*")):
            rel = p.relative_to(root)
            if any(k.startswith(".") or k == "__pycache__" for k in rel.parts):
                continue
            if p.is_symlink():
                raise ValueError("Refusing link " + str(p))
            if p.is_dir() or p.suffix in {".pyc", ".pyo"}:
                continue
            if not p.is_file() or (p.suffix not in SUFFIXES and not p.name.startswith("LICENSE-")):
                raise ValueError("Unrecognized export file " + str(rel))
            if component(rel) in PROFILES[: PROFILES.index(profile) + 1]:
                yield rel


VERSION = "0.1.0-rc1"
LOCK = Path("configs/release") / VERSION
LISTS = {name: LOCK / (name + ".sha256") for name in ("github", "data", "weights")}


def repository(path):
    if component(path) != "audit":
        return "weights"
    return "data" if path.suffix == ".npz" else "github"


def read_sums(file):
    result = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        key, name = line.split("  ", 1)
        p = Path(name)
        if (
            not re.fullmatch("[a-f0-9]{64}", key)
            or not p.parts
            or p.is_absolute()
            or ".." in p.parts
            or "\\" in name
            or p.as_posix() != name
            or p in result
        ):
            raise ValueError(f"Invalid member {name} in {file}")
        result[p] = key
    if not result:
        raise ValueError(f"Empty file list {file}")
    return result


def member(root, path):
    """Reject symlinks even when the final file has not been downloaded yet."""
    target = root
    for name in path.parts:
        target /= name
        if target.is_symlink():
            raise ValueError(f"Refusing link {target}")
    return target


def inventory(root):
    """Use the same versioned file sets before assembly, export and verification."""
    if json.loads((root / "experiments/manifest.json").read_text())["version"] != VERSION:
        raise ValueError("Release version differs from the experiment registry")
    github = LISTS["github"]
    result = {github: sha(member(root, github))}  # the Git revision anchors this list
    for repo, path in LISTS.items():
        file = member(root, path)
        if result.get(path) != sha(file):
            raise ValueError(f"Missing or changed list {path}")
        for rel, digest in read_sums(file).items():
            if rel in result or repository(rel) != repo:
                raise ValueError(f"Duplicate or misplaced {rel} in {path}")
            result[rel] = digest
    return result


def selected(index, profile):
    if profile == "code":
        return {p: v for p, v in index.items() if repository(p) == "github"}
    components = PROFILES[: PROFILES.index(profile) + 1]
    return {p: v for p, v in index.items() if component(p) in components}


def verify_files(root, expected):
    for rel, digest in expected.items():
        target = member(root, rel)
        if not target.is_file() or sha(target) != digest:
            raise ValueError(f"Missing or changed file {rel}")


def local_export(root):
    return any(
        (root / name).exists() or (root / name).is_symlink()
        for name in ("DISTRIBUTION.json", "SHA256SUMS")
    )


def compare_names(actual, expected, profile):
    missing = expected.keys() - actual
    if missing:
        names = ", ".join(sorted(map(str, missing))[:5])
        raise ValueError(
            f"Missing {len(missing)} {profile} files including {names}. "
            f"See docs/DISTRIBUTION.md and scripts/download.py --help."
        )
    extra = actual - expected.keys()
    if extra:
        raise ValueError(f"Unexpected release files {sorted(map(str, extra))[:5]}")


def metadata(root, expected, profile):
    totals = Counter()
    for rel in expected:
        totals[component(rel)] += (root / rel).stat().st_size
    return dict(
        version=VERSION,
        profile=profile,
        files=len(expected),
        bytes=sum(totals.values()),
        bytes_by_component=dict(sorted(totals.items())),
    )


def check(root=ROOT):
    root = Path(root)
    index = inventory(root)
    actual = set(paths(root, "all"))
    if local_export(root):
        info = member(root, Path("DISTRIBUTION.json"))
        sums = member(root, Path("SHA256SUMS"))
        if not info.is_file() or not sums.is_file():
            raise ValueError("Incomplete local export. Keep both metadata files with their export.")
        meta = json.loads(info.read_text())
        profile = meta["profile"]
        if profile not in PROFILES:
            raise ValueError(f"Invalid export profile {profile}")
        expected = selected(index, profile)
        compare_names(actual, expected, profile)
        if meta != metadata(root, expected, profile) or read_sums(sums) != {
            **expected,
            Path(info.name): sha(info),
        }:
            raise ValueError("Local inventory differs from the release or its declared profile")
        label = "export"
    else:
        # Infer a checkout's highest installed tier. Never demote a partial tier silently.
        profile = "code"
        for tier in PROFILES:
            if any(component(p) == tier and repository(p) != "github" for p in actual):
                profile = tier
        expected = selected(index, profile)
        compare_names(actual, expected, profile)
        meta = metadata(root, expected, profile)
        label = "checkout"
    verify_files(root, expected)
    print(f"PASS {profile} {label}, {len(expected)} files, {meta['bytes']:,} bytes", flush=True)
    return meta


def export(destination, profile="all"):
    target = Path(destination).expanduser()
    if target.is_symlink() or target.exists():
        raise FileExistsError("Choose a new destination " + str(target))
    target = target.resolve()
    if any(target.is_relative_to(ROOT / name) for name in DIRECTORIES):
        raise ValueError("Destination conflicts with source files")
    if local_export(ROOT) and PROFILES.index(check(ROOT)["profile"]) < PROFILES.index(profile):
        raise ValueError("This copy lacks the requested optional assets")
    expected = selected(inventory(ROOT), profile)
    compare_names(set(paths(ROOT, profile)), expected, profile)
    verify_files(ROOT, expected)
    # Never mint a new list of required files from an incomplete directory.
    target.mkdir(parents=True, exist_ok=False)
    for rel in expected:
        out = target / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, out)
    info = target / "DISTRIBUTION.json"
    info.write_text(json.dumps(metadata(target, expected, profile), indent=2) + "\n")
    expected[Path(info.name)] = sha(info)
    lines = (f"{expected[p]}  {p.as_posix()}\n" for p in sorted(expected, key=str))
    (target / "SHA256SUMS").write_text("".join(lines))
    check(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--destination", type=Path, help="New directory for a snapshot")
    op.add_argument(
        "--check",
        action="store_true",
        help="Verify a code checkout, an assembled checkout or a complete local export",
    )
    p.add_argument(
        "--profile",
        choices=PROFILES,
        help="Profile to export (default all) or minimum tier required by --check",
    )
    a = p.parse_args()
    try:
        if a.check:
            current = check()["profile"]
            levels = ("code", *PROFILES)
            if a.profile and levels.index(current) < levels.index(a.profile):
                raise ValueError(f"Found {current}, need {a.profile}. See docs/DISTRIBUTION.md.")
        else:
            export(a.destination, a.profile or "all")
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
