"""Seeded PushT physics and inputs. Truth stays outside the scoring API."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np

from ._vendor.pusht import PushTWrapper
from .bridge import generate
from .kinematics import A25, J, L, path, project

MU = np.asarray([-0.0087, 0.0068], dtype=np.float32)
SD = np.asarray([0.2019, 0.2002], dtype=np.float32)
T = np.arange(25)
GP = np.linalg.cholesky(np.exp(-np.square(T[:, None] - T) / 18) + 1e-9 * np.eye(25))


def rng(seed, stream, step=0, attempt=0):
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, stream, step, attempt]))
    )


def norm(x):
    return (np.asarray(x, dtype=np.float32) - MU) / SD


def physical(z):
    return z * SD + MU


def candidates(seed, step=0):
    g = rng(seed, 3, step)
    seq = 0.18 * (GP @ g.normal(size=(48, 25, 2)))
    seq += g.normal(0, 0.06, (48, 1, 2)) - seq.mean(1, keepdims=True)
    short = np.zeros((16, 25, 2))
    short[:15, :5] = g.normal(0, 0.18, (15, 1, 2))
    x = np.concatenate([seq, short])[g.permutation(64)]
    return norm(x)


def sample(seed, mirror=False):
    for attempt in range(200):
        g = rng(seed, 1, attempt=attempt)
        center = g.uniform(172, 340, 2)
        theta = g.uniform(0, 2 * np.pi)
        u = np.array([np.cos(theta), np.sin(theta)])
        v = np.array([-u[1], u[0]])
        p = center - 45 * v
        face = int(g.integers(4))
        xs = (g.uniform(-48, 48), -15, 15, g.uniform(-12, 12))
        ys = (0, g.uniform(54, 105), g.uniform(54, 105), 120)
        normal = [v, u, -u, -v][face]
        edge = p + xs[face] * u + ys[face] * v
        s = np.r_[edge - g.uniform(62, 88) * normal, p, theta, 0.0, 0.0].astype("f4")
        poses = [s]
        if mirror:
            second = s.astype("d")
            a = second[4]
            tangent = (
                np.array([-np.sin(a), np.cos(a)])
                if face in [1, 2]
                else np.array([np.cos(a), np.sin(a)])
            )
            mid = 79.5 if face in [1, 2] else 0
            second[:2] += 2 * (mid - (second[:2] - second[2:4]) @ tangent) * tangent
            poses.append(second.astype("f4"))
        poses = np.stack(poses)
        if not ((poses[:, :2] > 15) & (poses[:, :2] < 497)).all():
            continue
        action = 0.18 * (GP @ rng(seed, 2).normal(size=(25, 2)))
        action += 0.04 * normal - action.mean(0)
        return poses, face, attempt, norm(np.tile(0.145 * normal, (10, 1))), norm(action)
    raise ValueError("no legal reset")


def q_case(seed):
    g = np.random.default_rng(seed)
    c = g.uniform(205, 307, 2)
    theta = g.uniform(0, 2 * np.pi)
    init, goals, plans = generate(
        c, theta, g.uniform(55, 74), g.uniform(18, 28), *g.uniform([-10, 147], [10, 165], (2, 2))
    )
    order = g.permutation(4)
    z = norm(plans[order])
    env = PushTWrapper()

    def render(states):
        row = [env.prepare(seed, x.copy()) for x in states]
        obs = np.stack([s[0]["visual"] for s in row])
        pr = np.stack([s[0]["proprio"] for s in row])
        st = np.stack([s[1] for s in row])
        np.testing.assert_array_equal(pr[0], pr[1])
        np.testing.assert_allclose(st, states, rtol=0, atol=2.0e-5)
        assert not np.array_equal(*obs)
        return obs, pr, st

    a, b, s = render(init)
    c, d, t = render(goals)
    inputs = dict(rgb0=a, prop0=b, rgbg=c, propg=d, action=z)

    states = []
    for i, q in enumerate(init):
        trials = []
        for x in physical(z):
            obs, st = env.rollout(seed, q.copy(), x.copy())
            np.testing.assert_array_equal(obs["visual"][0], a[i])
            np.testing.assert_array_equal(st[0], s[i])
            trials.append(st)
        states.append(trials)
    env.close()
    states = np.array(states)
    delta = states[:, None, :, -1] - t[None, :, None, :]
    ok = (np.linalg.norm(delta[..., :4], axis=-1) < 20) & (
        abs(np.arctan2(np.sin(delta[..., 4]), np.cos(delta[..., 4]))) < np.pi / 9
    )
    return inputs, dict(states=states, ok=ok, goal=t, initial=s, order=order, actual=physical(z))


def start_reset(env, seed, s, approach):
    initial, state = env.prepare(seed, s.copy())
    np.testing.assert_allclose(state, s, atol=2e-5, rtol=0)
    obs, _, _, info = env.step_multiple(physical(approach))
    return (
        np.stack([initial["visual"], obs["visual"][4], obs["visual"][9]]),
        np.stack([state, info["state"][4], info["state"][9]]),
        info["n_contacts"],
    )


def prop(states):
    return states[..., [0, 1, 5, 6]]


def moving(key, seed):
    poses, face, attempt, before, target_cmd = sample(seed, key == "P")
    env = PushTWrapper()
    src = {}
    truth = dict(initial=poses, face=face, attempt=attempt, approach=before)
    if key == "P":
        pair = np.stack([target_cmd, target_cmd.reshape(5, 5, 2)[::-1].reshape(25, 2)])
        rgb = []
        states = []
        ends = []
        pic = []
        contacts = []
        for s in poses:
            pairpics = []
            pairends = []
            paircontacts = []
            for i, cmd in enumerate(pair):
                imgs, history, hits = start_reset(env, seed, s, before)
                if not i:
                    rgb.append(imgs)
                    states.append(history)
                else:
                    np.testing.assert_array_equal(imgs, rgb[-1])
                    np.testing.assert_array_equal(history, states[-1])
                obs, _, _, info = env.step_multiple(physical(cmd))
                pairpics.append(obs["visual"][[4, 24]])
                pairends.append(info["state"][[4, 24]])
                paircontacts.append(np.r_[hits, info["n_contacts"]])
            pic.append(pairpics)
            ends.append(pairends)
            contacts.append(paircontacts)
        src.update(rgb0=np.stack(rgb), prop0=prop(np.stack(states)), past=before, action=pair)
        truth.update(
            history=np.stack(states),
            ends=np.array(ends),
            rgb_end=np.array(pic),
            contacts=np.array(contacts),
        )
    else:
        s = poses[0]
        imgs, history, hits = start_reset(env, seed, s, before)
        obs, _, _, info = env.step_multiple(physical(target_cmd))
        goal = info["state"][-1]
        src.update(rgb0=imgs[-1], prop0=prop(history[-1]), rgbg=obs["visual"][-1], propg=prop(goal))
        truth.update(
            history=history,
            goal=goal,
            goal_cmd=target_cmd,
            goal_contact=np.r_[hits, info["n_contacts"]],
        )
        arms = np.stack([candidates(seed, i) for i in range(1 if key == "F" else 5)])
        assert not (arms == target_cmd).all((-1, -2)).any()
        src.update(action=arms[0] if key == "F" else arms)
        # Replay the physical prefix at every branch, including a check of target reachability.
        trial_cmds = [target_cmd, *arms[0]] if key == "F" else [target_cmd]
        checks = []
        contacts = []
        for j, cmd in enumerate(trial_cmds):
            ims, st, ct = start_reset(env, seed, s, before)
            np.testing.assert_array_equal(st, history)
            np.testing.assert_array_equal(ims[-1], imgs[-1])
            np.testing.assert_array_equal(ct, hits)
            o, _, _, inf = env.step_multiple(physical(cmd))
            if j == 0:
                np.testing.assert_array_equal(inf["state"][-1], goal)
                np.testing.assert_array_equal(o["visual"][-1], src["rgbg"])
            else:
                checks.append(inf["state"][-1])
                contacts.append(inf["n_contacts"])
        if key == "F":
            truth.update(ends=np.array(checks), contacts=np.array(contacts))
    env.close()
    return src, truth


def draw_stream(seed, k):
    return np.random.default_rng([seed, 702123, k])


def desired(seed, x, normal):
    # A separate latent random path fixes endpoint and terminal velocity only.
    g = draw_stream(seed, 5)
    for _ in range(300):
        latent = 0.18 * L @ g.normal(size=(25, 2))
        latent += 0.04 * normal + g.normal(0, 0.022, size=(1, 2)) - latent.mean(0)
        response = J @ latent
        end = A25 @ x + response
        if (end[0] > 30).all() and (end[0] < 482).all() and np.linalg.norm(end[1]) < 165:
            return response
    raise ArithmeticError((seed, x, normal))


def conditional(seed, x, response, k, n):
    # Separate draws for goal and candidate paths. Reject off-canvas paths before simulation.
    g = draw_stream(seed, k)
    found = []
    count = 0
    while len(found) < n:
        batch = max(n, 8)
        raw = 0.18 * (L @ g.normal(size=(batch, 25, 2)))
        u = project(raw, response)
        z = norm(u)
        cmd = physical(z)
        traj = path(x, cmd)
        ok = (np.linalg.norm(cmd, axis=-1).max(1) < 0.8) & (
            (traj[:, :, 0] > 16) & (traj[:, :, 0] < 496)
        ).all((1, 2))
        for a, good in zip(z, ok):
            count += 1
            if good:
                found.append(a)
                if len(found) == n:
                    break
        assert count < 50000, seed
    return np.array(found), count


def init_env(seed):
    reset, face, retry, approach, _ = sample(seed)
    env = PushTWrapper()
    try:
        pics, h, c = start_reset(env, seed, reset[0], approach)
        x = prop(h[-1]).reshape(2, 2).astype(float)
        response = desired(seed, x, physical(approach)[0] / 0.145)
        u, n = conditional(seed, x, response, 6, 1)
        obs, _, _, info = env.step_multiple(physical(u[0]))
        goal = info["state"][-1]
        assert np.max(np.abs(prop(goal).reshape(2, 2) - (A25 @ x + response))) < 0.0002
        inputs = dict(rgb0=pics[-1], prop0=prop(h[-1]), rgbg=obs["visual"][-1], propg=prop(goal))
        truth = dict(
            seed=seed,
            initial=reset[0],
            face=face,
            retry=retry,
            approach=approach,
            history=h,
            goal=goal,
            response=response,
            goal_cmd=u[0],
            goal_attempt=n,
            goal_contact=info["n_contacts"],
            prior_contact=c,
        )
        return inputs, truth
    finally:
        env.close()


def fixed(seed, n=64):
    src, truth = init_env(seed)
    x = src["prop0"].reshape(2, 2).astype(float)
    bank, _ = conditional(seed, x, truth["response"], 7, n)
    if len(np.unique(np.concatenate([bank, truth["goal_cmd"][None]]), axis=0)) != n + 1:
        raise RuntimeError("Duplicate commands in fixed bank")
    src["action"] = bank
    return src, truth


def reset(world, seed, d):
    initial = np.asarray(d["initial"]).reshape(-1, 7)[0]
    return start_reset(world, seed, initial, d["approach"])


def run_commands(seed, truth, cmd):
    env = PushTWrapper()
    try:
        reset(env, seed, truth)
        obs, _, _, info = env.step_multiple(physical(cmd))
        return info["state"], obs["visual"]
    finally:
        env.close()


def second_goal(seed, src, d):
    x = src["prop0"].reshape(2, 2).astype(float)
    u, _ = conditional(seed, x, d["response"], 8, 1)
    if (u == src["action"]).all((1, 2)).any() or np.array_equal(u[0], d["goal_cmd"]):
        raise RuntimeError("Goal cannot coincide with the bank or the first goal")
    st, rgb = run_commands(seed, d, u[0])
    return st[-1], rgb[-1]


def check_pusher(states, goal):
    diff = (prop(np.asarray(states)).astype(float) - prop(goal)).reshape(-1, 2, 2)
    maxima = np.linalg.norm(diff, axis=-1).max(0)
    if not (maxima < 0.0003).all():
        raise ValueError(f"Pusher constraint failed {maxima}")
    return maxima
