"""Obtain pinned external inputs, or import them from an offline staging folder."""

import argparse
import collections
import hashlib
import json
import os
import pickletools
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jepa_open.common import DATA, EXTERNAL, require, sha


class Box:
    """Inert container for the pinned upstream state. No upstream Python is imported."""

    def __init__(self, *args, **kw):
        pass

    def __setstate__(self, values):
        if isinstance(values, dict):
            self.__dict__.update(values)


def tensors(mod, prefix=""):
    for name, obj in (mod._parameters | mod._buffers).items():
        if obj is not None:
            yield prefix + name, obj.detach().cpu().contiguous()
    for name, sub in mod._modules.items():
        if sub is not None:
            yield from tensors(sub, prefix + name + ".")


def validate_weights(model, pin):
    values = {tag + "/" + k: v for tag, block in model.items() for k, v in block.items()}
    require(values.keys() == pin["tensors"].keys(), "Unexpected model keys")
    for tag, v in values.items():
        spec = pin["tensors"][tag]
        require(
            str(v.dtype) == spec["dtype"]
            and list(v.shape) == spec["shape"]
            and hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() == spec["sha256"],
            f"Changed model tensor {tag}",
        )


def export(source, pin, output):
    # Restrict conversion to exactly the published, pinned member. Never call pickle.load.
    require(sha(source) == pin["member_sha256"], "Unexpected upstream checkpoint")
    with zipfile.ZipFile(source) as archive:
        pkl = next(k for k in archive.namelist() if k.endswith("data.pkl"))
        names = sorted(
            {a for op, a, _ in pickletools.genops(archive.read(pkl)) if op.name == "GLOBAL"}
        )
    allowed = [dict, set, collections.defaultdict]
    for name in names:
        module, attr = name.split()
        if module.startswith(("accelerate.", "models.", "torch.nn.modules.", "torch.optim.")):
            allowed.append((type(attr, (Box,), {}), module + "." + attr))
    with torch.serialization.safe_globals(allowed):
        model = torch.load(source, map_location="cpu", weights_only=True)
    values = {
        tag: dict(tensors(model[tag])) for tag in ("predictor", "action_encoder", "proprio_encoder")
    }
    validate_weights(values, pin)
    torch.save(values, output)


def obtain(pin, source, temp):
    p = (source or temp) / pin["file"]
    if source is None:
        print("Fetching", pin["url"], flush=True)
        with urllib.request.urlopen(pin["url"], timeout=120) as response, p.open("wb") as out:
            shutil.copyfileobj(response, out, 1024**2)
    require(
        p.is_file() and p.stat().st_size == pin["bytes"] and sha(p) == pin["sha256"],
        f"Missing or different upstream file {p}",
    )
    return p


def prepare(key, pin, root, source, verify):
    root = Path(root)
    path = root / pin.get("tensor_file", pin["file"])
    if key == "data":
        files = {
            split + "/" + k: v
            for split, filename in [("train", "pusht"), ("val", "validation")]
            for k, v in json.loads((DATA / (filename + ".json")).read_text()).items()
        }
        base = root / "pusht_noise"
        missing = []
        for name, digest in files.items():
            target = (base / name).resolve()
            require(target.is_relative_to(base.resolve()), "Invalid data member")
            if target.is_file():
                require(sha(target) == digest, f"Changed file {target}")
            else:
                missing.append(name)
        if not missing:
            return
        require(not verify, f"{len(missing)} missing data files")
    elif path.is_file():
        if key == "world":
            validate_weights(torch.load(path, map_location="cpu", weights_only=True), pin)
        else:
            require(sha(path) == pin["sha256"], f"Changed file {path}")
        return
    require(not verify, f"Missing asset {path}")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tempdir:
        temp = Path(tempdir)
        file = obtain(pin, source, temp)
        if key == "world":
            pth = temp / "source.pth"
            with zipfile.ZipFile(file) as z, z.open(pin["member"]) as src, pth.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            export(pth, pin, temp / "weights.pt")
            os.replace(temp / "weights.pt", path)
        elif key == "data":
            with zipfile.ZipFile(file) as z:
                for name in missing:
                    target = base / name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    work = temp / "part"
                    with z.open("pusht_noise/" + name) as src, work.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    require(sha(work) == files[name], f"Unexpected training input {name}")
                    os.replace(work, target)
        else:
            if source is not None:
                shutil.copyfile(file, temp / pin["file"])
            os.replace(temp / pin["file"], path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=EXTERNAL)
    parser.add_argument(
        "--from-dir",
        type=Path,
        help="Read original named downloads from this directory without using the network",
    )
    parser.add_argument(
        "--data",
        action="store_true",
        help="Also import training and validation videos and control arrays",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check all required installed inputs, never download"
    )
    pins = json.loads((ROOT / "configs/assets.json").read_text())
    parser.add_argument("--only", nargs="+", choices=tuple(pins))
    args = parser.parse_args()
    for k in args.only or ["world", "D", "M", "V"] + (["data"] if args.data else []):
        prepare(k, pins[k], args.destination, args.from_dir, args.check)
        print("Verified", k, flush=True)


if __name__ == "__main__":
    main()
