"""Post-action checks are separate from inference. They never feed back into control."""

from functools import lru_cache

import numpy as np

from .common import SEEDS, errors, load, require, success


@lru_cache(maxsize=2)
def cached(name):
    return load(name)


def compare(study, i, row):
    """Compare one newly evaluated start with its archived row, including task swaps."""
    name = {"single": "J", "closed": "H"}.get(study, study)
    z = cached(name)
    if study != "search":
        require(row["seed"] == SEEDS[study] + i, "Start index mismatch")
    mismatches = []
    count = 0
    maximum = 0.0
    continuous = 0.0
    complete = True

    def check(k, got, ref):
        nonlocal count
        a, b = np.asarray(got), np.asarray(ref)
        require(a.shape == b.shape, k + " shape")
        count += a.size
        if np.any(a != b):
            mismatches.append(k)

    if study == "physical":
        np.testing.assert_array_equal(row["truth"], z["ends"][i])
        for role, r in row["responses"].items():
            target = z["probe"][i, list(z["roles"]).index(role)]
            if "prediction" in r:
                count += target.size
                continuous = max(continuous, float(np.max(np.abs(target - r["prediction"]))))
            else:
                from .common import physical_components

                t = physical_components(
                    z["ends"][i : i + 1, :, :, 1, 2:4], target[None, :, :, 1, :2]
                )
                count += sum(value.size for value in t.values())
                for k, v in t.items():
                    continuous = max(continuous, float(np.max(np.abs(v - r[k]) / (1 + np.abs(v)))))
    for tag, r in row.get("policies", {}).items():
        ref = None
        if study == "search":
            complete = row["rounds"] == 30 and row["candidates"] == 300
            if complete:
                check(tag, r["success"], success(z[tag][i], z["target"][i]))
                ref = errors(z[tag][i], z["target"][i])
        elif study == "matching":
            j = "CFXY".index(tag[0])
            check(tag, r["pick"], z["choice"][i, j])
            ref = errors(z["state"][i, j, -1], z["goal"][i])
        elif study in ("single", "closed"):
            check(tag, r["pick"], z["pick_" + tag][i])
            ref = z["err_" + tag][i]
        elif study == "feedback":
            j = list(z["roles"]).index(tag)
            check(tag, r["pick"], z["choice"][i, j])
            ref = errors(z["states"][i, j, -1], z["goal"][i])
        elif study == "refinement":
            j = list(z["roles"]).index(tag)
            check(tag, r["pick"], z["pick"][i, j])
            check(tag + ".success", r["hits"], z["hits"][i, j])
        else:
            key, task = tag.split(".")
            a = int(task == "ang")
            if study == "transfer":
                route, kind = key.split("_")
                check(tag, r["pick"], z[key][i, a])
                other = cached("response")
                ref = other["errors"][i, r["pick"]]
            elif study == "retarget":
                t = int(key[-1])
                m = int(key.startswith("roll"))
                check(tag, r["pick"], z["pick"][i, t, m, a])
                ref = (z["second"] if t else cached("response")["errors"])[i, r["pick"]]
            else:
                if key == "action":
                    key = "act"
                if study == "response":
                    key = {
                        "roll": "pair_DM_roll",
                        "last": "pair_DM_last",
                        "image": "pair_DM_image",
                        "real3": "pair_real3",
                        "joint": "DM_roll",
                    }.get(key, key)
                check(tag, r["pick"], z[key][i, a])
                ref = z["errors"][i, r["pick"]]
        if ref is not None:
            maximum = max(maximum, float(np.abs(np.asarray(r["error"]) - ref).max()))
    require(
        not complete or (count > 0 and np.isfinite(maximum) and np.isfinite(continuous)),
        "No comparable finite outcomes",
    )
    return dict(
        compared=complete,
        checks=int(count),
        different=mismatches,
        max_error_difference=maximum,
        probe_difference=continuous,
        exact_choices=complete and not mismatches,
        passed=complete and not mismatches and maximum <= 1e-4 and continuous <= 0.005,
    )
