"""Refresh the browser examples from live inference, then check each action against the archived run."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
from jepa_open.common import EXTERNAL, require
from jepa_open.compare import compare
from jepa_open.live import run_trial
from jepa_open.model import System, configure

SAMPLES = {"single": [246, 0], "transfer": [0, 17], "retarget": [0, 17], "matching": [0, 1]}


def compress(row):
    def choice(r):
        return dict(action=r["pick"], scores=r["scores"], probe=r["probe"][:, :4])

    result = {k: row[k] for k in ("seed", "start", "goal", "goal2") if k in row}
    policies = {}
    for tag, r in row["policies"].items():
        policies[tag] = dict(
            rounds=[choice(x) for x in r.get("rounds", [r])],
            error=r["error"],
            trajectory=r["trajectory"][:, :5],
        )
    result["policies"] = policies
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=EXTERNAL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "examples.js")
    args = parser.parse_args()
    net = System(configure(args.device, 2, args.memory_fraction), 32, external=args.assets)
    examples = {}
    for study, ids in SAMPLES.items():
        examples[study] = []
        for i in ids:
            result = run_trial(net, study, i, quick=True, detail=True)
            receipt = compare(study, i, result)
            require(receipt["passed"], f"Example {study}/{i} disagrees with archive {receipt}")
            examples[study].append(compress(result))
            print("PASS", study, i, receipt["checks"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        "window.examples = "
        + json.dumps(examples, allow_nan=False, separators=(",", ":"), default=lambda a: a.tolist())
        + ";\n"
    )


if __name__ == "__main__":
    main()
