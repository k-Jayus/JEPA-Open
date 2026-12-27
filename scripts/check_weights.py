"""Check the geometry, conditioning and channel correspondence of a fitted 1023-D interface."""

import argparse
import os
import sys
from pathlib import Path

for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from jepa_open.common import WEIGHTS, dump, require


def geometry(weights):
    with np.load(weights / "basis.npz") as a:
        L = a["L"].astype("f8")
        U = a["U"]
        eig = a["eigen"]
        require(
            L.shape == (1023, 1024) and U.shape == (196 * 384, 1023),
            "Expected the full reference dictionary",
        )
        np.testing.assert_allclose(a["gain"], eig / (eig + 0.01), rtol=1.0e-6)
        np.testing.assert_allclose(L @ L.T, np.diag(eig), atol=1e-9, rtol=1e-8)
    gram = np.zeros((1023, 1023))
    for i in range(0, len(U), 4096):
        v = U[i : i + 4096].astype("f8")
        gram += v.T @ v
    np.testing.assert_allclose(gram, np.eye(1023), atol=1.0e-6)
    with np.load(weights / "geometry.npz") as a:
        np.testing.assert_array_equal(L.astype("f4"), a["L"])
    with np.load(weights / "refinement.npz") as a:
        q, coef = [a[k].astype("f8") for k in ("Q", "coef")]
    with np.load(weights / "M.npz") as a:
        w = a["weight"].astype("f8")
    w -= w.mean(1, keepdims=True)
    np.testing.assert_allclose(q.T @ q, np.eye(1023), atol=1.0e-6)
    orth = np.linalg.norm(q.T @ coef) / np.linalg.norm(coef)
    span = np.linalg.norm(w - q @ (q.T @ w)) / np.linalg.norm(w)
    require(orth < 1e-5 and span < 1e-5, "Nullspace residual exceeds tolerance")
    # Coordinate check with synthetic queries. No behavior statistic is inferred from this check.
    rng = np.random.default_rng(99130001)
    order = rng.permutation(1024)
    h = rng.standard_normal((16, len(w))) @ w
    same = np.max(np.abs(h @ L.T - h[:, order] @ L[:, order].T))
    wrong = np.linalg.norm(h @ L.T - h[:, order] @ L.T) / np.linalg.norm(h @ L.T)
    require(same < 1.0e-8 and wrong > 0.1, "Reference correspondence test failed")
    return dict(
        max_basis_gram_error=np.max(abs(gram - np.eye(1023))),
        relative_nullspace_leak=orth,
        relative_span_residual=span,
        joint_reindex_max_error=same,
        one_sided_relative_change=wrong,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/geometry.json")
    args = parser.parse_args()
    result = geometry(args.weights)
    dump(args.output, result)
    print("PASS map geometry", result)
