"""PushT relative control, per axis. Based on the published step loop and the second review."""

import numpy as np

# State [position, velocity]. Setpoint is fixed for the ten semi-implicit substeps.
D = np.linalg.matrix_power(np.array([[0.99, 0.008], [-1.0, 0.8]]), 10)
A = np.array([[1.0, D[0, 1]], [0.0, D[1, 1]]])
B = 100 * np.array([1 - D[0, 0], -D[1, 0]])
A25 = np.linalg.matrix_power(A, 25)
J = np.column_stack([np.linalg.matrix_power(A, 24 - i) @ B for i in range(25)])
index = np.arange(25)
K = np.exp(-np.square(index[:, None] - index) / 18.0) + np.eye(25) * 1.0e-9
L = np.linalg.cholesky(K)
G = np.linalg.solve(J @ K @ J.T, J @ K).T
assert np.linalg.matrix_rank(J) == 2 and np.allclose(J @ G, np.eye(2))


def project(x, delta):
    u = x + G @ (delta - J @ x)
    assert np.max(abs(J @ u - delta)) < 1e-9
    return u


def path(x, u):
    s = np.empty((*u.shape[:-2], 26, 2, 2))
    s[..., 0, :, :] = x
    for j in range(25):
        s[..., j + 1, :, :] = A @ s[..., j, :, :] + B[:, None] * u[..., j, None, :]
    return s
