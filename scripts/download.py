"""Install the selected JEPA Open files into a code checkout. No third-party inputs."""

import argparse
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote

from export import (
    PROFILES,
    ROOT,
    VERSION,
    check,
    inventory,
    local_export,
    member,
    repository,
    selected,
    sha,
    verify_files,
)

# Pin the public snapshots for this release. CLI overrides keep the same checksum checks.
HUB = {
    "data": "Kaixiangshu/JEPA-Open-Data@19093b10ecbb0e5c14502ab1ad5e9ba771348e16",
    "weights": "Kaixiangshu/JEPA-Open-Weights@63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8",
}


def hub_url(kind, spec, path):
    repo, _, revision = spec.partition("@")
    valid = r"[\w.-]+"
    if (
        not re.fullmatch(f"{valid}/{valid}", repo, re.ASCII)
        or not re.fullmatch(valid, revision, re.ASCII)
        or any(s in (".", "..") for s in (*repo.split("/"), revision))
    ):
        raise ValueError(f"Use --{kind}-repo owner/repository@tag or a full commit ID")
    prefix = "datasets/" if kind == "data" else ""
    return f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{quote(path.as_posix())}"


def install(target, source, digest):
    """Stream one file, verify it and publish it without replacing an existing path."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "partial"
        reader = (
            source.open("rb")
            if isinstance(source, Path)
            else urllib.request.urlopen(source, timeout=120)
        )
        with reader as stream, part.open("wb") as out:
            shutil.copyfileobj(stream, out, 1024**2)
        if sha(part) != digest:
            raise ValueError(f"SHA-256 mismatch for {target}. Check the version of the source.")
        os.link(part, target)


def assemble(root, profile, sources, verify_only=False):
    index = inventory(root)
    needed = selected(index, profile)
    if local_export(root):
        installed = check(root)["profile"]
        if PROFILES.index(installed) < PROFILES.index(profile):
            raise ValueError("A local export is fixed. Add more files to a code checkout instead.")
        return
    verify_files(root, selected(index, "code"))
    todo = []
    for rel, digest in needed.items():
        kind = repository(rel)
        if kind == "github":
            continue
        target = member(root, rel)
        if target.exists():
            if not target.is_file() or sha(target) != digest:
                raise ValueError(f"Changed file {rel}. Preserving the existing copy.")
        else:
            todo.append((kind, rel, digest))
    if todo and verify_only:
        raise ValueError(
            f"Missing {len(todo)} files including {todo[0][1]}. "
            f"See docs/DISTRIBUTION.md for the {profile} profile."
        )
    plan = []
    for kind, rel, digest in todo:
        source = sources[kind]
        if source is None:
            raise ValueError(
                f"No public {kind} revision configured for {VERSION}. "
                f"Use --{kind}-dir PATH for a local copy or --{kind}-repo owner/repo@revision. "
                "See docs/DISTRIBUTION.md."
            )
        if isinstance(source, Path):
            src = member(source, rel)
            if not src.is_file():
                raise ValueError(f"Missing source file {src}")
        else:
            src = hub_url(kind, source, rel)
        plan.append((rel, src, digest))
    for i, (rel, src, digest) in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] {rel}", flush=True)
        install(member(root, rel), src, digest)
    print(f"PASS {profile} {VERSION}, {len(needed)} files checked, {len(plan)} installed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="audit",
        choices=PROFILES,
        help="audit downloads data, core adds primary weights, all adds historical weights",
    )
    parser.add_argument("--check", action="store_true", help="Check only. No network or writes.")
    for kind in HUB:
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--{kind}-dir", type=Path, help=f"Root of a local {kind} copy")
        group.add_argument(f"--{kind}-repo", help=f"Override the pinned Hub source {HUB[kind]}")
    args = parser.parse_args()
    sources = {
        kind: getattr(args, kind + "_dir") or getattr(args, kind + "_repo") or default
        for kind, default in HUB.items()
    }
    try:
        assemble(ROOT, args.profile, sources, args.check)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
