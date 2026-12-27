"""Export data-only trajectory records for a viewer. The planner never reads this file."""

import json

import numpy as np

from .common import DATA, dump, errors, require, sha, success
from .runs import read_row

SCHEMA = "jepa-open.encoder-replay.v1"
LABELS = {"raw": "DINOv2", "D": "DINOv2 (mapped)", "M": "MobileNet", "V": "ViT-B/16"}


def run_data(rows, policy, starts, goals, labels):
    records = [row["policies"][policy["name"]] for row in rows]
    states = np.asarray([r["trajectory"] for r in records], dtype=float)
    require(states.shape == (len(rows), 25, 7) and np.isfinite(states).all(), "Invalid trajectory")
    final = states[:, -1]
    ok = success(final, goals)
    block = errors(final, goals)
    joint = np.linalg.norm((final - goals)[:, :4], axis=1)
    require(np.array_equal(ok, [r["success"] for r in records]), "Success disagrees with path")
    require(
        np.allclose(block, [r["error"] for r in records], atol=1e-7, rtol=0),
        "Error disagrees with path",
    )
    return dict(
        pair=[labels[policy[k]] for k in ("observation", "goal")],
        task=policy["task"] if policy["readout"] != "published" else "joint",
        n=int(ok.sum()),
        ok=ok.astype(int),
        path=np.concatenate([starts[:, None, :5], states[:, :, :5]], axis=1),
        err=np.stack([joint, block[:, 1]], axis=1),
        block_px=block[:, 0],
    )


def export_replay(folder):
    info = json.loads((folder / "run.json").read_text())
    token = sha(folder / "run.json")
    ids = info["indices"]
    rows = [
        read_row(folder / f"rows/{i:05d}.json", info["study"], i, token)["result"] for i in ids
    ]
    experiment = info["identity"]["custom_encoder"]
    mode = experiment["mode"]
    starts = np.array([x["start"] for x in rows], dtype=float)
    goals = np.array([x["goal"] for x in rows], dtype=float)
    seeds = [x["seed"] for x in rows]
    meta = dict(
        schema=SCHEMA, mode=mode, indices=ids, seeds=seeds, count=len(ids), run_sha256=token
    )
    if mode in ("preview", "challenge"):
        expected = (2, 32, 4) if mode == "preview" else (30, 300, 30)
        for x in rows:
            require((x["rounds"], x["candidates"], x["elite"]) == expected, "Wrong CEM budget")
        with np.load(DATA / "targets.npz", allow_pickle=False) as t:
            require(
                np.array_equal(seeds, t["seed"][ids])
                and np.array_equal(goals, t["goal"][ids])
                and np.array_equal(starts, t["initial"][ids]),
                "Wrong search cases",
            )
            # Reset advances the pusher before the first RGB frame. Match that physical pose.
            starts[:, :2] = t["prop0"][ids, 0, :2]
            meta.update(parent=t["parent"][ids], offset=t["offset"][ids])
        meta.update(panel="search", rounds=expected[0], candidates=expected[1], elite=expected[2])
    else:
        require(mode == "planning" and all(x["simulated"] == 64 for x in rows), "Wrong bank")
        meta.update(panel="fixed", candidates=64)
    labels = dict(LABELS, user=experiment["name"])
    replay = dict(
        **meta,
        complete_challenge=mode == "challenge" and ids == list(range(50)),
        model="NYU DINO-WM",
        dataset="PushT",
        world_sha256=info["identity"]["external"]["DW-P.pt"],
        updates=0,
        goal=goals[:, :5],
        runs={p["name"]: run_data(rows, p, starts, goals, labels) for p in info["policies"]},
    )
    dump(folder / "replay.json", replay)
    return replay
