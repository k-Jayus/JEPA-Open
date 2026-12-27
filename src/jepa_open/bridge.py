"""Generate four open-loop plans with identical initial and goal pusher proprioception."""

import numpy as np


def pd(u):
    # Released relative-action PD integrator, for the kinematic pusher only.
    p = np.zeros_like(u[0], dtype=float)
    v = p.copy()
    for a in u:
        target = p + 100 * a
        for _ in range(10):
            v = v + 0.01 * (100 * (target - p) - 20 * v)
            p = p + 0.01 * v
    return p, v


def curve(n):
    # Least squared command length with unit displacement and zero terminal speed.
    A = np.array(pd(np.eye(n)))
    return A.T @ np.linalg.solve(A @ A.T, [1.0, 0.0])


PROFILES = [curve(n) for n in (5, 5, 5, 2, 5, 3)]


def generate(center, theta, start, goal, p0, p1, level=45.2):
    r = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    o = center - [0.0, 45.0] @ r

    def state(x, p):
        return np.r_[p @ r + o, [x, 0] @ r + o, theta % (2 * np.pi), 0, 0]

    before = np.array([state(k * start, p0) for k in (-1, 1)])
    after = np.array([state(k * goal, p1) for k in (-1, 1)])
    cmds = []
    for sign in (-1, 1):
        enter = sign * (start + 39.0)
        for g in (-goal, goal):
            leave = g + sign * 44.0
            path = np.array(
                [
                    p0,
                    [enter, p0[1]],
                    [enter, level],
                    [g + sign * 29.7, level],
                    [leave, level],
                    [leave, p1[1]],
                    p1,
                ]
            )
            delta = np.diff(path, axis=0) @ r
            u = np.concatenate([z[:, None] * v for z, v in zip(PROFILES, delta, strict=True)])
            p, v = pd(u)
            assert max(np.max(abs(p - (p1 - p0) @ r)), np.max(abs(v))) < 1.0e-8
            cmds.append(u)
    return before, after, np.stack(cmds).astype("f")
