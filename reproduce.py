"""Run the locked paper protocols. The configurable entry point lives in run.py."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from jepa_open.common import EXTERNAL, NAMES, SIZES, WEIGHTS, dump, require


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=(*NAMES, "all", "historical"), default="all")
    p.add_argument(
        "--mode", choices=("verify", "small", "full", "reconstruct", "merge"), default="verify"
    )
    p.add_argument("--output", type=Path, help="Output root. Paper rows live in MODE/EXPERIMENT.")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--memory-fraction", type=float, help="Limit the CUDA allocator to a fraction of one device"
    )
    p.add_argument("--start", type=int)
    p.add_argument(
        "--count", type=int, help="Take a contiguous subset. Never reported as the full study."
    )
    p.add_argument(
        "--shard", default="0/1", help="Zero-based rank/total, e.g. 1/4. Use one process per GPU."
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Validate run identity before reusing complete rows or fit stages",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Miniature reconstruction only. Produces a different coordinate width.",
    )
    p.add_argument(
        "--detail",
        action="store_true",
        help="Save images, trajectories and candidate scores. Automatic for small.",
    )
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--assets", type=Path, default=EXTERNAL)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error on live differences from archived rows",
    )
    return p.parse_args()


def main():
    a = arguments()
    names = NAMES if a.experiment == "all" else [a.experiment]
    root = (a.output or ROOT / "outputs").resolve()
    mode = a.mode
    require(not a.quick or mode == "reconstruct", "--quick is for reconstruction")
    require(
        a.experiment != "historical" or mode == "verify", "Historical comparisons are replay only"
    )
    require(a.batch > 0 and a.threads > 0, "Use positive batch and thread counts")
    if mode not in ("small", "full"):
        require(
            a.start is None and a.count is None and a.shard == "0/1",
            "Row selection applies only to live runs",
        )
    if mode == "reconstruct":
        require(
            a.experiment == "all", "Reconstruction fits a shared set. Omit --experiment or use all."
        )
    require(not a.strict or mode in ("full", "small", "merge"), "--strict compares live rows only")
    if mode == "verify":
        from jepa_open.verify import verify

        result = verify([k for k in names if k != "historical"])
        if a.experiment in ("all", "historical"):
            from jepa_open.historical.extra import historical

            result["historical"] = historical()
            print(
                "PASS historical    54 v1, 13 v2, 34 response comparisons and supplementary cohorts"
            )
        dest = root / "verify" / (a.experiment + ".json")
        dump(dest, result)
        print("Verified results saved in", dest)
        return
    from jepa_open.runs import execute, identity, merge

    if mode == "merge":
        for study in names:
            folder = root / "full" / study
            report = merge(folder)
            print(study, report["n"], "rows merged")
            if a.strict:
                require(report["all_compared_passed"], study + " differs from reference")
        return
    from jepa_open.model import System, configure

    device = configure(a.device, a.threads, a.memory_fraction)
    if mode == "reconstruct":
        from jepa_open.reconstruct import reconstruct

        dest = root / ("fit-mini" if a.quick else "fit")
        print("Building the common checkpoint set. The same fits serve all paper studies.")
        reconstruct(device, dest, a.quick, a.batch, a.assets, a.resume)
        print("Rebuilt and reopened weights at", dest)
        return
    net = System(device, a.batch, a.weights.resolve(), a.assets.resolve())
    signature = identity(net)
    for study in names:
        start = (
            a.start
            if a.start is not None
            else (246 if mode == "small" and study == "single" and a.count is None else 0)
        )
        n = a.count if a.count is not None else (1 if mode == "small" else SIZES[study] - start)
        require(start >= 0 and n >= 1 and start + n <= SIZES[study], f"Invalid range for {study}")
        shard = tuple(map(int, a.shard.split("/")))
        require(len(shard) == 2 and 0 <= shard[0] < shard[1] <= n, "Invalid shard rank/total")
        if study == "search" and mode == "small":
            print("Reduced CEM example. No comparison with full-budget rows.")
        summary = execute(
            net,
            study,
            list(range(start, start + n)),
            root / mode / study,
            mode,
            signature,
            a.detail or mode == "small",
            a.resume,
            shard,
        )
        if a.strict:
            require(
                summary.get("all_compared_passed") is not False and not summary.get("differences"),
                f"{study} differs from reference",
            )


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        path = Path(exc.filename or "")
        if path.suffix != ".npz" or not any(
            path.is_relative_to(ROOT / folder) for folder in ("data", "legacy")
        ):
            raise
        sys.exit(
            f"Missing reproduction data {path.relative_to(ROOT)}. "
            "Run python scripts/download.py --profile audit and see docs/DISTRIBUTION.md. "
            "The offline demo in demos/index.html works without these arrays."
        )
