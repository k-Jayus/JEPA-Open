"""Fresh simulations. This module never opens a decision or result file."""

from functools import lru_cache

import numpy as np
import torch

from .common import DATA, SEEDS, errors, physical_components, require, success
from .model import ImageCode, arr
from .protocols import arms
from .simulation import (
    PushTWrapper,
    check_pusher,
    fixed,
    moving,
    physical,
    q_case,
    reset,
    run_commands,
    second_goal,
)


def paper_arms(study, index):
    choices = arms(study)
    if study == "closed" and index >= 256:
        choices = [p for p in choices if p.name[0] not in "GKR"]
    return choices


def image_record(image, folder, name):
    if folder is not None:
        from PIL import Image

        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / (name + ".png"))


def decision(net, p, x, g, u, cache, pg, detail):
    cost, aux = net.score(
        p.readout, p.task, x, g, u, cache, pg if p.readout == "published" else None
    )
    k = int(cost.argmin())
    row = dict(pick=k, cost=float(cost[k]), margin=float(np.partition(cost, 1)[1] - cost[k]))
    if detail:
        row.update(scores=cost, probe=net.describe_prediction(u, k), **aux)
    return row


def add_result(row, path, target):
    row.update(error=errors(path[-1], target), success=bool(success(path[-1], target)))


def fixed_trial(net, seed, policies, detail=False, images=None, all_candidates=True):
    src, d = fixed(seed)
    obs = {}
    goals = {}
    cache = {}
    choices = {}
    g2 = None
    if any(p.second for p in policies):
        g2 = second_goal(seed, src, d)
    image_record(src["rgb0"], images, "start")
    image_record(src["rgbg"], images, "goal")
    if g2:
        image_record(g2[1], images, "goal2")
    before = net.calls
    for p in policies:
        a = p.observation
        b = (p.goal, p.second)
        if a not in obs:
            x = net.encode(src["rgb0"], a)
            obs[a] = (x, net.forecast(x, src["prop0"], src["action"]))
            cache[a] = {}
        if b not in goals:
            goals[b] = net.encode(g2[1] if p.second else src["rgbg"], p.goal)
        x, u = obs[a]
        choices[p.name] = decision(net, p, x, goals[b], u, cache[a], src["propg"], detail)
    require(
        net.calls - before == len(set(p.observation for p in policies)),
        "Repeated forecast on a fixed bank",
    )
    selected = {z["pick"] for z in choices.values()}
    ids = range(len(src["action"])) if all_candidates else sorted(selected)
    paths = {}
    states = []
    for i in ids:
        t, v = run_commands(seed, d, src["action"][i])
        states.append(t[-1])
        if i in selected:
            paths[i] = t
            image_record(v[-1], images, "chosen_" + str(i))
    maxima = check_pusher(states, d["goal"])
    for p in policies:
        r = choices[p.name]
        path = paths[r["pick"]]
        add_result(r, path, g2[0] if p.second else d["goal"])
        if detail:
            r["trajectory"] = path
    out = dict(
        seed=seed,
        forecast_banks=net.calls - before,
        simulated=len(states),
        max_pusher=maxima,
        policies=choices,
    )
    if detail:
        out.update(
            start=d["history"][-1],
            goal=d["goal"],
            commands=src["action"],
            endpoints=states,
            indices=list(ids),
        )
        if g2:
            out["goal2"] = g2[0]
    return out


def loop_trial(net, seed, policies, shorten=False, detail=False, images=None):
    """A separate simulator per policy. Share a bank only on identical histories."""
    src, d = moving("L", seed)
    goal = d["goal"]
    before = net.calls
    worlds = {}
    states = {}
    goals = {}
    paths = {}
    choices = {}
    image_record(src["rgb0"], images, "start")
    image_record(src["rgbg"], images, "goal")
    try:
        for p in policies:
            w = worlds[p.name] = PushTWrapper()
            frames, h, _ = reset(w, seed, d)
            np.testing.assert_array_equal(frames[-1], src["rgb0"])
            states[p.name] = (src["rgb0"], src["prop0"])
            paths[p.name] = []
            if p.goal not in goals:
                goals[p.goal] = net.encode(src["rgbg"], p.goal)
            choices[p.name] = dict(pick=[], series=[errors(h[-1], goal)], rounds=[])
        for j in range(5):
            bank = src["action"][j, :, : 25 - 5 * j if shorten else 25]
            cache = {}
            for p in policies:
                tag = p.name
                rec = choices[tag]
                im, pr = states[tag]
                im = src["rgb0"] if p.repeat else im
                key = (p.observation, tuple(rec["pick"]), im.tobytes(), np.asarray(pr).tobytes())
                if key not in cache:
                    x = net.encode(im, p.observation)
                    cache[key] = (x, net.forecast(x, pr, bank), {})
                x, u, v = cache[key]
                r = decision(net, p, x, goals[p.goal], u, v, src["propg"], detail)
                i = r["pick"]
                rec["pick"].append(i)
                rec["rounds"].append(r)
                obs, _, _, info = worlds[tag].step_multiple(physical(bank[i, :5]))
                states[tag] = (obs["visual"][-1], obs["proprio"][-1])
                paths[tag].append(info["state"])
                rec["series"].append(errors(info["state"][-1], goal))
                image_record(obs["visual"][-1], images, tag + "_" + str(j + 1))
        for p in policies:
            rec = choices[p.name]
            path = np.concatenate(paths[p.name])
            add_result(rec, path, goal)
            if detail:
                rec["trajectory"] = path
    finally:
        for w in worlds.values():
            w.close()
    out = dict(seed=seed, policies=choices, forecast_banks=net.calls - before)
    if detail:
        out.update(start=d["history"][-1], goal=goal)
    return out


def physical_trial(net, seed, detail=False):
    src, d = moving("P", seed)
    out = {}
    with np.load(net.weights / "probe.npz") as z:
        w, b = [net.tensor(z[k]).double() for k in ("coef", "intercept")]
    a = net.tensor(src["action"]).reshape(2, 5, 10).repeat(2, 1, 1)
    pr = net.normalize(src["prop0"][:, -1:]).repeat_interleave(2, 0)
    y = d["ends"][:, :, 1, 2:4]
    for role, source in [
        ("raw", "raw"),
        ("D", "D"),
        ("M", "M"),
        ("V", "V"),
        ("mean", "mean"),
        ("real_3", "M+"),
    ]:
        z = net.encode(src["rgb0"][:, -1], source).patches.repeat_interleave(2, 0)[:, None]
        patches, _ = net.predictor(z, pr, a)
        coords = net.reference.project(patches[:, [1, 5]])
        est = arr((coords.double() / net.reference.tau) @ w + b).reshape(2, 2, 2, 8)
        terms = physical_components(y[None], est[None, :, :, 1, :2])
        out[role] = {k: v[0] for k, v in terms.items()}
        if detail:
            out[role]["prediction"] = est
    return dict(seed=seed, truth=d["ends"], responses=out)


def refinement_trial(net, seed, policies, detail=False):
    src, d = q_case(seed)
    goals = {}
    pred = {}
    result = {}
    for p in policies:
        if p.goal not in goals:
            goals[p.goal] = net.encode(src["rgbg"], p.goal)
        if p.observation not in pred:
            x = net.encode(src["rgb0"], p.observation)
            pred[p.observation] = [
                net.forecast(
                    ImageCode(x.patches[i : i + 1], x.code[i : i + 1]),
                    src["prop0"][i],
                    src["action"],
                )
                for i in range(2)
            ]
        g = goals[p.goal]
        pg = net.predictor.target_body(net.normalize(src["propg"]))
        cost = np.stack(
            [
                [
                    arr(
                        net.scoring.published(
                            u, ImageCode(g.patches[j : j + 1], g.code[j : j + 1]), pg[j : j + 1]
                        )
                    )
                    for j in range(2)
                ]
                for u in pred[p.observation]
            ]
        )
        pick = cost.argmin(-1)
        hit = np.take_along_axis(d["ok"], pick[..., None], -1)[..., 0]
        result[p.name] = dict(pick=pick, hits=hit)
        if detail:
            result[p.name]["scores"] = cost
    return dict(seed=seed, policies=result)


@lru_cache(maxsize=1)
def search_inputs():
    with np.load(DATA / "targets.npz") as f:
        z = {
            k: f[k]
            for k in ("seed", "initial", "goal", "rgb0", "rgbg", "prop0", "propg", "cpu_rng")
        }
    with np.load(DATA / "wrong.npz") as f:
        z.update(dict(f))
    # Draw order is round, start, candidate. Retain the original PyTorch RNG state.
    gen = torch.Generator().set_state(torch.from_numpy(z["cpu_rng"]))
    z["noise"] = (
        torch.stack(
            [
                torch.stack([torch.randn(300, 5, 10, generator=gen) for _ in range(50)])
                for _ in range(30)
            ]
        )
        .transpose(0, 1)
        .contiguous()
    )
    return z


def search_trial(net, index, policies, detail=False, images=None, quick=False):
    z = search_inputs()
    seed = int(z["seed"][index])
    target = z["goal"][index]
    out = {}
    count, rounds, elite = (32, 2, 4) if quick else (300, 30, 30)
    noise = z["noise"][index].to(net.device)
    images_by_key = {}

    def encode(role, bad, side):
        key = (role, bad, side)
        if key not in images_by_key:
            rgb = z[("wrong" if bad else "rgb") + side]
            if side == "g":
                # The reference implementation encoded all 50 goals together.
                if not hasattr(net, "cem_goals"):
                    net.cem_goals = {}
                if key not in net.cem_goals:
                    net.cem_goals[key] = net.encode(rgb, role)
                f = net.cem_goals[key]
                val = ImageCode(f.patches[index : index + 1], f.code[index : index + 1])
            else:
                val = net.encode(rgb[index], role)
            images_by_key[key] = val
        return images_by_key[key]

    image_record(z["rgb0"][index, 0], images, "start")
    image_record(z["rgbg"][index, 0], images, "goal")
    for policy in policies:
        tag = policy.name
        x = encode(policy.observation, tag in ("XV", "obs_swap"), "0")
        g = encode(policy.goal, tag in ("MY", "goal_swap"), "g")
        mean = torch.zeros(5, 10, device=net.device)
        std = torch.ones_like(mean)
        curve = []
        pr = net.normalize(z["prop0"][index]).reshape(1, 1, 4)
        goalbody = net.predictor.target_body(net.normalize(z["propg"][index]))
        for j in range(rounds):
            actions = noise[j, :count] * std + mean
            actions[0] = mean
            last = []
            body = []
            for u in actions.split(min(24, net.batch)):
                n = len(u)
                a, b = net.predictor(
                    x.patches[:, None].expand(n, -1, -1, -1).contiguous(),
                    pr.expand(n, -1, -1).contiguous(),
                    u,
                )
                last.append(a[:, -1:].contiguous())
                body.append(b[:, -1:].contiguous())
            cost = (torch.cat(last) - g.patches).square().mean((1, 2, 3)) + (
                torch.cat(body) - goalbody
            ).square().mean((1, 2))
            require(bool(torch.isfinite(cost).all()), "Nonfinite CEM scores")
            top = actions[cost.argsort()[:elite]]
            mean = top.mean(0)
            std = top.std(0, unbiased=True)
            curve.append(float(cost.min()))
        world = PushTWrapper()
        try:
            frames, states = world.rollout(
                seed, z["initial"][index].copy(), physical(arr(mean).reshape(25, 2))
            )
            np.testing.assert_array_equal(frames["visual"][0], z["rgb0"][index, 0])
            image_record(frames["visual"][-1], images, tag)
        finally:
            world.close()
        r = dict(minimum=curve, command=arr(mean).reshape(25, 2))
        add_result(r, states, target)
        if detail:
            r["trajectory"] = states[1:]
        out[tag] = r
    return dict(
        seed=seed,
        policies=out,
        rounds=rounds,
        candidates=count,
        elite=elite,
        goal=target,
        start=z["initial"][index],
    )


@torch.inference_mode()
def run_trial(net, study, index, quick=False, detail=False, images=None, custom=None, seed=None):
    require(study in SEEDS, "Unknown study")
    if study == "search":
        return search_trial(net, index, custom or arms(study), detail, images, quick)
    seed = int(SEEDS[study] + index if seed is None else seed)
    if study == "physical":
        return physical_trial(net, seed, detail)
    policies = custom or paper_arms(study, index)
    require(len(set(p.name for p in policies)) == len(policies), "Duplicate policy names")
    if study == "refinement":
        return refinement_trial(net, seed, policies, detail)
    if study in ("matching", "closed", "feedback"):
        return loop_trial(net, seed, policies, study == "feedback", detail, images)
    return fixed_trial(net, seed, policies, detail, images, all_candidates=not quick)
