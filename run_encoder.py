"""Fit and test a trusted local visual encoder with frozen DINO-WM. See docs/ENCODERS.md."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from jepa_open.common import DATA, EXTERNAL, WEIGHTS, dump, require, sha
from jepa_open.encoder_replay import LABELS, export_replay


@dataclass(frozen=True)
class LocalPolicy:
    # Keep the registered Policy and the YAML interface closed to executable plugins.
    name: str
    observation: str
    goal: str
    readout: str
    task: str = "position"
    second: bool = False


def plan(args):
    a, b = args.observation, args.goal
    require("user" in (a, b), "Choose user for the observation, goal or both")
    require(args.start >= 0, "Use a nonnegative start index")
    count = args.count
    if count is None:
        count = 50 - args.start if args.mode == "challenge" else 1
    require(count > 0, "Use a positive count")
    if args.mode == "planning":
        require(0 <= args.seed and args.seed + args.start + count <= 2**32, "Invalid start seeds")
        ids = list(range(args.start, args.start + count))
        routes = [("user", a, b)]
        if args.matrix:
            require(a == b == "user", "Use --matrix with both default inputs")
            routes += [("MU", "M", "user"), ("UM", "user", "M"), ("MM", "M", "M")]
        policies = [
            LocalPolicy(tag + "." + task, obs, goal, "roll", task)
            for tag, obs, goal in routes
            for task in ("position", "angle")
        ]
        return "single", ids, policies, [args.seed + i for i in ids]
    require(not args.matrix, "--matrix is for planning only")
    require(args.start + count <= 50, "Search indices range from 0 through 49")
    ids = list(range(args.start, args.start + count))
    return "search", ids, [LocalPolicy("user", a, b, "published")], None


def from_features(source):
    """Coefficient-only demo in the audit environment. No PyTorch or model import."""
    if source.suffix.lower() == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        pairs, query = np.asarray(data["pairs"]), np.asarray(data["query"])
    else:
        with np.load(source, allow_pickle=False) as data:
            pairs, query = data["pairs"], data["query"]
    require(
        pairs.ndim == 3 and len(pairs) >= 2 and pairs.shape[1] == 2 and pairs.shape[2],
        "Expected pairs [N,2,D] with at least two pairs",
    )
    require(
        query.ndim in (1, 2) and query.size and query.shape[-1] == pairs.shape[2],
        "Expected query [D] or [B,D]",
    )
    require(all(x.dtype.kind in "iuf" for x in (pairs, query)), "Use real numeric features")
    means = pairs.mean(1, dtype=np.float64)
    require(np.any(means != means[0]), "All reference pair means are identical")
    mu = means.mean(0)
    x = means - mu
    q = np.atleast_2d(query) - mu
    c = np.sum(x * x) / len(x)
    require(np.isfinite(c) and c > 0 and np.isfinite(q).all(), "Invalid or constant features")
    # Solve only for the requested queries. Arbitrary pair indices have no predictor attached.
    gram = x @ x.T / c + 0.01 * np.eye(len(x))
    h = np.linalg.solve(gram, x @ q.T / c).T
    h -= h.mean(1, keepdims=True)
    require(np.isfinite(h).all(), "Nonfinite coefficients")
    return h


def quick(net, info, features, folder):
    if features is not None:
        h = from_features(features)
        result = dict(kind="coefficients_only", inputs_sha256=sha(features))
        values = {"h": h}
    else:
        from jepa_open.user_encoder import KEY, coordinates

        with np.load(DATA / "targets.npz", allow_pickle=False) as z:
            images = np.concatenate([z["rgb0"], z["rgbg"]])
        x = net.encoder(KEY)(images)
        mu, weight = net.reference.local(KEY)
        h = coordinates(x.cpu().numpy(), mu.cpu().numpy(), weight.cpu().numpy())
        code, _ = net.reference(KEY, x)
        coords = code.cpu().numpy()
        require(np.isfinite(coords).all(), "Nonfinite reference coordinates")
        result = dict(kind="reference", encoder=info, code_dimension=coords.shape[-1])
        values = {"h": h, "code": coords}
    result.update(
        queries=len(h),
        pairs=h.shape[1],
        max_abs_row_sum=float(np.abs(h.sum(1)).max()),
        simulated=0,
    )
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "coordinates.npz", **values)
    dump(folder / "summary.json", result)
    print(f"Mapped {len(h)} queries using {h.shape[1]} pairs. No action search or simulation.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--encoder", type=Path, help="Trusted local Python file defining MyEncoder")
    source.add_argument(
        "--features", type=Path, help="Quick only. JSON or NPZ with pairs [N,2,D] and query [B,D]"
    )
    p.add_argument("--checkpoint", type=Path, help="Passed as checkpoint=Path to MyEncoder")
    p.add_argument("--mode", choices=("quick", "planning", "preview", "challenge"), default="quick")
    p.add_argument("--map", type=Path, help="Reuse a matching adapter.npz from an earlier fit")
    p.add_argument("--observation", choices=("user", *LABELS), default="user")
    p.add_argument("--goal", choices=("user", *LABELS), default="user")
    p.add_argument("--matrix", action="store_true", help="Planning only. Cross user and MobileNet")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, help="Defaults to one trial, or all remaining in challenge")
    p.add_argument("--seed", type=int, help="Planning only. First seed before --start offset")
    p.add_argument("--assets", type=Path, default=EXTERNAL)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-fraction", type=float)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=24, help="Predictor batch size")
    p.add_argument("--encoder-batch", type=int, default=16)
    p.add_argument("--resume", action="store_true", help="Resume identical planning or search runs")
    args = p.parse_args()
    if args.seed is not None and args.mode != "planning":
        p.error("Only planning takes a custom seed. Search uses the original 50 starts.")
    if args.mode == "quick":
        trials = args.resume or args.matrix or args.start or args.count is not None
        if trials or (args.observation, args.goal) != ("user", "user"):
            p.error("Quick mode performs no action selection. Omit trial and policy arguments.")
    else:
        if args.seed is None:
            args.seed = 99136000
        study, ids, policies, seeds = plan(args)
    if args.features and (args.mode != "quick" or args.checkpoint or args.map):
        p.error("Feature-only input supports quick coefficient calculation only")
    name = (args.encoder or args.features).stem
    out = (args.output or ROOT / "outputs" / "encoders" / name / args.mode).resolve()
    if args.resume:
        require((out / "run.json").is_file(), "Resume needs an existing run.json")
    else:
        require(not out.exists() or not any(out.iterdir()), "Use a fresh output folder")
    if args.features:
        quick(None, None, args.features, out)
        print("Saved in", out)
        return

    from jepa_open.model import System, configure
    from jepa_open.runs import execute, identity
    from jepa_open.user_encoder import attach

    device = configure(args.device, args.threads, args.memory_fraction)
    net = System(device, args.batch, args.weights.resolve(), args.assets.resolve())
    dest = out / "adapter.npz"
    reuse = args.map or (dest if args.resume and dest.exists() else None)
    info = attach(net, args.encoder, args.checkpoint, args.encoder_batch, dest, reuse)
    print(f"{info['name']} · {info['features']} features · 1,024 reference pairs", flush=True)
    if args.mode == "quick":
        quick(net, info, None, out)
    else:
        signature = identity(net)
        signature["custom_encoder"] = dict(
            **info,
            mode=args.mode,
            encoder_batch=args.encoder_batch,
            threads=args.threads,
            driver=sha(__file__),
            targets=sha(DATA / "targets.npz") if study == "search" else None,
        )
        mode = "small" if args.mode == "preview" else "custom"
        summary = execute(
            net,
            study,
            ids,
            out,
            mode,
            signature,
            detail=True,
            resume=args.resume,
            policies=policies,
            seeds=seeds,
            compare=False,
        )
        replay = export_replay(out)
        if args.mode == "planning":
            for tag, result in summary["outcomes"].items():
                metric = "position_px" if tag.endswith(".position") else "angle_deg"
                print(tag, metric, round(result[metric], 3))
        else:
            print(args.mode, f"{replay['runs']['user']['n']}/{len(ids)} joint successes")
            print("Complete 50-case challenge", replay["complete_challenge"])
    print("Saved in", out)


if __name__ == "__main__":
    main()
