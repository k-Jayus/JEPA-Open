"""Paper runs and custom policies share the very same simulator and controller."""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .common import (
    ROOT,
    SIZES,
    WEIGHTS,
    dump,
    require,
    response_rate,
    sha,
)
from .verify import formal_deltas, matching_deltas, paired


def summarise(study, rows, complete):
    """Only a complete paper cohort gets prespecified confidence intervals."""
    measurements = [x["result"] for x in rows]
    checks = [x["comparison"] for x in rows if x.get("comparison", {}).get("compared")]
    result = dict(
        study=study,
        n=len(rows),
        complete_paper_cohort=complete,
        compared=len(checks),
        checked_values=sum(x["checks"] for x in checks),
        rows_with_different_choices=sum(bool(x["different"]) for x in checks),
        max_error_difference=max([x["max_error_difference"] for x in checks], default=None),
        max_probe_difference=max([x["probe_difference"] for x in checks], default=None),
        all_compared_passed=all(x["passed"] for x in checks) if checks else None,
    )
    if study == "physical":
        result["response_percent"] = {}
        for k in measurements[0]["responses"]:
            values = {}
            for part in ("all", "sum", "difference"):
                terms = np.array([x["responses"][k][part] for x in measurements])
                values[part] = response_rate(terms) if terms[:, 1].sum() > 0 else None
            result["response_percent"][k] = values
        return result
    cols = {}
    means = {}
    for name in dict.fromkeys(k for x in measurements for k in x["policies"]):
        col = [x["policies"][name] for x in measurements if name in x["policies"]]
        if "hits" in col[0]:
            hits = np.asarray([r["hits"] for r in col])
            means[name] = dict(hits=int(hits.sum()), questions=hits.size)
        else:
            z = cols["err_" + name] = np.asarray([r["error"] for r in col])
            means[name] = dict(
                n=len(col),
                position_px=z[:, 0].mean(),
                angle_deg=z[:, 1].mean(),
                successes=sum(bool(r["success"]) for r in col),
            )
    result["outcomes"] = means
    if complete and study in ("single", "closed"):
        result["contrasts"] = {
            tag: paired(delta, 44)
            for tag, delta in formal_deltas(cols, "J" if study == "single" else "H")
        }
    if complete and study == "matching":
        e = np.stack([cols["err_" + k + ".pos"][:, 0] for k in "CFXY"], 1)
        result["contrasts"] = {key: paired(delta, 5) for key, delta in matching_deltas(e).items()}
    if complete and study == "vit":
        result["contrasts"] = {}
        for k in ["static", "action", "wrong", "real3", "last", "image"]:
            for i, task in enumerate(("pos", "ang")):
                tag = (
                    "roll." + ("ang", "pos")[i]
                    if k == "wrong"
                    else k + (".shared" if k in ("static", "action") else "." + task)
                )
                delta = cols["err_" + tag][:, i] - cols["err_roll." + task][:, i]
                result["contrasts"][k + "/" + task] = paired(delta, 12)
    return result


def versions(device):
    import scipy
    import torch
    import torchvision

    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )


def fingerprint(paths, root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths) if p.is_file()}


def software(device):
    from importlib.metadata import version

    package = ROOT / "src" / "jepa_open"
    runtime = versions(device)
    for dist in ["pymunk", "gym", "pygame", "shapely", "opencv-python", "einops", "pillow"]:
        runtime[dist] = version(dist)
    return dict(
        runtime=runtime,
        source=fingerprint(
            list(package.rglob("*.py")) + [ROOT / "reproduce.py", ROOT / "run.py"], ROOT
        ),
    )


def identity(net):
    from .model import FILES

    fit = net.weights / "fit.json"
    profile = "distributed" if net.weights.resolve() == WEIGHTS.resolve() else "external"
    if fit.is_file():
        profile = json.loads(fit.read_text())["settings"]["profile"]
    return dict(
        **software(net.device),
        weight_profile=profile,
        weights=fingerprint([*net.weights.glob("*.pt"), *net.weights.glob("*.npz")], net.weights),
        external=fingerprint([net.external / f for f in FILES.values()], net.external),
    )


def row_digest(row):
    body = {k: v for k, v in row.items() if k != "sha256"}
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=lambda v: v.tolist()
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def read_row(f, study, index, token):
    r = json.loads(f.read_text())
    require(
        r["index"] == index and r["study"] == study and r["run"] == token,
        "Incompatible row " + str(f),
    )
    require(r.get("sha256") == row_digest(r), "Corrupt or edited row " + str(f))
    return r


def merge(folder, partial=False):
    folder = Path(folder)
    info = json.loads((folder / "run.json").read_text())
    token = sha(folder / "run.json")
    ids = info["indices"]
    rows = []
    study = info["study"]
    require(len(ids) == len(set(ids)) and ids, "Invalid run index")
    if not partial:
        expected = {f"{i:05d}.json" for i in ids}
        require(
            not ({p.name for p in (folder / "rows").glob("*.json")} - expected),
            "Unexpected output row",
        )
    for i in ids:
        f = folder / f"rows/{i:05d}.json"
        if not f.exists() and partial:
            continue
        require(f.exists(), f"Missing row {i} in {folder}")
        rows.append(read_row(f, study, i, token))
    require(rows, "No completed trials to report")
    complete = (
        info["mode"] == "full" and len(rows) == SIZES[study] and ids == list(range(SIZES[study]))
    )
    summary = summarise(study, rows, complete)
    summary["mode"] = info["mode"]
    summary["runtime"] = info["identity"]["runtime"]
    summary["weight_profile"] = info["identity"]["weight_profile"]
    if info["compare"] and info["mode"] == "full":
        require(summary["compared"] == len(rows), "Unverified full run")
    if not partial:
        dump(folder / "summary.json", summary)
    return summary


def execute(
    net,
    study,
    ids,
    root,
    mode,
    signature,
    detail=False,
    resume=False,
    shard=(0, 1),
    policies=None,
    seeds=None,
    compare=True,
):
    from dataclasses import asdict

    from .compare import compare as compare_result
    from .live import run_trial

    folder = Path(root)
    rank, total = shard
    require(0 <= rank < total and ids and len(ids) == len(set(ids)), "Invalid shard or start list")
    require(
        not (mode == "full" and signature["weight_profile"] == "miniature"),
        "Miniature test weights cannot be used in a full study",
    )
    spec = dict(
        study=study,
        mode=mode,
        indices=list(ids),
        batch=net.batch,
        detail=detail,
        identity=signature,
        policies=[asdict(p) for p in (policies or [])],
        seeds=seeds,
        compare=compare,
    )
    path = folder / "run.json"
    folder.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        require(
            (resume or total > 1) and spec == json.loads(path.read_text()),
            f"Existing run in {folder}. Use --resume with identical settings or a new --output.",
        )
    else:
        require(not any(folder.glob("rows/*.json")), "Rows without a run receipt")
        dump(path, spec)
    token = sha(path)
    require(json.loads(path.read_text()) == spec, "Run identity changed")
    failures = 0
    for i in ids[rank::total]:
        rowfile = folder / f"rows/{i:05d}.json"
        require(sha(path) == token, "Run identity changed")
        if rowfile.exists():
            require(resume, "A shard already contains this row. Use --resume.")
            row = read_row(rowfile, study, i, token)
        else:
            tic = time.monotonic()
            seed = seeds[i] if seeds is not None else None
            result = run_trial(
                net,
                study,
                i,
                quick=mode == "small",
                detail=detail,
                images=folder / f"frames/{i:05d}" if detail else None,
                custom=policies,
                seed=seed,
            )
            comparison = compare_result(study, i, result) if compare else {}
            row = dict(
                study=study,
                index=i,
                run=token,
                result=result,
                seconds=time.monotonic() - tic,
                comparison=comparison,
            )
            row["sha256"] = row_digest(row)
            dump(rowfile, row)
        c = row["comparison"]
        bad = c.get("compared") and not c["passed"]
        failures += int(bool(bad))
        outcome = "CHECK DIFFERENCES" if bad else "MATCH" if c.get("compared") else "COMPLETED"
        print(f"{study} {i:05d}   {row['seconds']:.2f}s   {outcome}", flush=True)
    if total == 1:
        summary = merge(folder)
        print("Results saved in", folder / "summary.json", flush=True)
    else:
        summary = {"shard": shard, "differences": failures}
    return summary
