"""Run a user-defined comparison, always outside the registered paper results."""

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
from jepa_open.common import EXTERNAL, WEIGHTS, require
from jepa_open.protocols import Policy


def parse(path):
    data = yaml.safe_load(Path(path).read_text())
    require(
        isinstance(data, dict) and set(data) == {"scenario", "seeds", "policies"},
        "Expected scenario, seeds, policies",
    )
    scenario = data["scenario"]
    seeds = data["seeds"]
    definitions = data["policies"]
    require(
        scenario in ("fixed", "feedback", "rolling"), "Scenario must be fixed, feedback or rolling"
    )
    require(
        isinstance(seeds, list)
        and seeds
        and all(type(i) is int and 0 <= i < 2**32 for i in seeds)
        and len(seeds) == len(set(seeds)),
        "Use unique integer start seeds",
    )
    require(isinstance(definitions, list) and definitions, "At least one policy is required")
    from dataclasses import fields

    allowed = {x.name for x in fields(Policy)}
    require(
        all(
            isinstance(item, dict) and "name" in item and set(item) <= allowed
            for item in definitions
        ),
        "Unknown or missing policy field",
    )
    policies = [Policy(**params) for params in definitions]
    names = {p.name for p in policies}
    require(len(names) == len(policies), "Policy names must be unique")
    for p in policies:
        require(not p.second or scenario == "fixed", "Goal switching uses a fixed candidate set")
        require(not p.repeat or scenario != "fixed", "Repeat-image requires feedback")
        require(
            scenario != "feedback" or p.readout == "published",
            "The shrinking horizon requires the published score",
        )
    return (
        {"fixed": "single", "feedback": "feedback", "rolling": "closed"}[scenario],
        policies,
        seeds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--assets", type=Path, default=EXTERNAL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detail", action="store_true")
    a = parser.parse_args()
    scenario, policies, seeds = parse(a.config)
    from jepa_open.model import System, configure
    from jepa_open.runs import execute, identity

    device = configure(a.device, a.threads, a.memory_fraction)
    net = System(device, a.batch, a.weights.resolve(), a.assets.resolve())
    output = (a.output or ROOT / "outputs" / "custom" / a.config.stem).resolve()
    execute(
        net,
        scenario,
        list(range(len(seeds))),
        output,
        "custom",
        identity(net),
        a.detail,
        a.resume,
        policies=policies,
        seeds=seeds,
        compare=False,
    )


if __name__ == "__main__":
    main()
