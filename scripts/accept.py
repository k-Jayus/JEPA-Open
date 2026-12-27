"""Validate the local distribution. No network calls or changes to the supplied weights."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from export import check

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jepa_open.common import EXTERNAL, NAMES, dump, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="New results directory. Default creates an independent folder in outputs.",
    )
    parser.add_argument("--assets", type=Path, default=EXTERNAL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Add a real matching example, full-budget subset, resume, sharding and custom run",
    )
    parser.add_argument(
        "--all-examples", action="store_true", help="Use all 11 example studies, implies --live"
    )
    parser.add_argument(
        "--reconstruct",
        action="store_true",
        help="Add miniature refitting and reload from raw inputs",
    )
    a = parser.parse_args()
    live = a.live or a.all_examples
    require(__debug__, "Run without Python optimization flags")
    try:
        profile = check(ROOT)["profile"]
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if profile == "code":
        parser.error(
            "The code checkout passed. Add the 42 reproduction arrays before running the audit. "
            "See docs/DISTRIBUTION.md or run python scripts/download.py --profile audit."
        )
    require(
        not live or (ROOT / "checkpoints/grid.pt").is_file(),
        "Live acceptance needs the core weights",
    )
    if a.output is None:
        (ROOT / "outputs").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="accept-", dir=ROOT / "outputs"))
    else:
        out = a.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    print("Acceptance run", out, flush=True)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        JEPA_ASSETS=str(a.assets.resolve()),
        PYGAME_HIDE_SUPPORT_PROMPT="1",
        SDL_VIDEODRIVER="dummy",
    )
    env.pop("PYTHONPATH", None)
    steps = []

    def run(name, *args):
        print("---", name, flush=True)
        start = time.monotonic()
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)
        steps.append(dict(name=name, seconds=time.monotonic() - start))

    def read(file):
        return json.loads((out / file).read_text())

    run("unit tests", "-m", "unittest", "discover", "-s", "tests")
    run("paper and historical rows", "reproduce.py", "--mode", "verify", "--output", out)
    verified = read("verify/all.json")
    require(set(verified) == set(NAMES) | {"historical"}, "Absent experiment")
    j, h, x = [verified[name] for name in ("single", "closed", "matching")]
    require(
        [j["decisions"], h["decisions"], x["decisions"]] == [53504, 190720, 40960],
        "Decision counts changed",
    )
    require(
        [len(z["contrasts"]) for z in (j, h, x, verified["vit"])] == [22, 22, 5, 12],
        "Missing contrast",
    )
    run("diagnostics and S5", "scripts/diagnostics.py", "--output", out / "diagnostics")
    run("3D readout re-fit and replay", "scripts/reach.py", "--output", out / "reach")
    if (ROOT / "checkpoints/basis.npz").exists():
        run("geometry", "scripts/check_weights.py", "--output", out / "geometry.json")
    if live or a.reconstruct:
        run(
            "external assets",
            "scripts/assets.py",
            "--check",
            *(["--data"] if a.reconstruct else []),
        )
    device = ["--device", a.device, "--threads", a.threads]
    if a.memory_fraction is not None:
        device += ["--memory-fraction", a.memory_fraction]
    if live:
        standard = ["--output", out, "--strict", *device]
        label = "all" if a.all_examples else "matching"
        run("examples", "reproduce.py", "--mode", "small", "--experiment", label, *standard)
        for study in NAMES if a.all_examples else ["matching"]:
            example = read(f"small/{study}/summary.json")
            if study == "search":
                require(example["compared"] == 0, "CEM example should be marked reduced")
            else:
                require(
                    example["compared"] == 1 and example["all_compared_passed"], study + " failed"
                )
        command = [
            "reproduce.py",
            "--mode",
            "full",
            "--experiment",
            "matching",
            "--count",
            1,
            *standard,
        ]
        run("full-budget matching subset", *command)
        row = out / "full/matching/rows/00000.json"
        mtime = row.stat().st_mtime_ns
        run("resume", *command, "--resume")
        require(row.stat().st_mtime_ns == mtime, "Resume rewrote a complete row")
        run(
            "YAML custom experiment",
            "run.py",
            "--config",
            "configs/custom_experiment.yaml",
            "--output",
            out / "custom",
            *device,
        )
        test = read("custom/rows/00000.json")
        require(
            len(test["result"]["policies"]) == 4
            and test["result"]["forecast_banks"] == 2
            and not test["comparison"],
            "Incorrect custom-bank reuse",
        )
        for rank in range(2):
            run(
                "single shard " + str(rank),
                "reproduce.py",
                "--mode",
                "full",
                "--experiment",
                "single",
                "--start",
                245,
                "--count",
                2,
                "--shard",
                f"{rank}/2",
                *standard,
            )
        run(
            "merge",
            "reproduce.py",
            "--mode",
            "merge",
            "--experiment",
            "single",
            "--output",
            out,
            "--strict",
        )
        r = read("full/single/summary.json")
        require(
            r["compared"] == 2
            and r["checked_values"] == 38
            and not r["complete_paper_cohort"]
            and "contrasts" not in r,
            "Mislabelled subset",
        )
    if a.reconstruct:
        run(
            "miniature reconstruction",
            "reproduce.py",
            "--mode",
            "reconstruct",
            "--quick",
            "--output",
            out,
            *device,
        )
        test = read("fit-mini/fit.json")
        require(
            len(test["stages"]) == 6
            and len(test["fresh_evaluation"]["policies"]) == 8
            and test["settings"]["profile"] == "miniature",
            "Invalid fit result",
        )
    report = dict(
        status="passed",
        inventory=profile,
        live=live,
        all_examples=a.all_examples,
        miniature_fit=a.reconstruct,
        complete_live_cohorts=False,
        steps=steps,
        matching_interaction_px=x["contrasts"]["I"]["gain"],
        matching_C_minus_Y_px=x["contrasts"]["C-Y"]["gain"],
    )
    dump(out / "acceptance.json", report)
    print("PASS", len(steps), "checks. Receipt at", out / "acceptance.json")


if __name__ == "__main__":
    main()
