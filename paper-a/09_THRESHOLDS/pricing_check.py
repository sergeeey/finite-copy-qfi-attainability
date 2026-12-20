"""Near-exact pricing check for the converged column-generation runs (answers: is the n=2 gap a pricing failure?).

For fixed lam in S^2 the minimum over u of (lam (x) u)^T W (lam (x) u) is the smallest eigenvalue of
M(lam) = sum_ij lam_i lam_j W_ij  (dB x dB).  So the pricing problem is a 2-parameter minimisation over the sphere
lam in S^2 (lam and -lam are equivalent): a dense grid plus local refinement is almost exact.
Procedure: re-solve the master LP on the saved columns (one HiGHS solve), take the dual W, evaluate
min_lam lambda_min(M(lam)) on a Fibonacci grid of the hemisphere, refine the best points by Nelder-Mead on angles.
If the minimum is >= -1e-9 (scaled), the saved column set is optimal for the whole real product-vector cone, so
eps_U equals the real-SEP threshold up to LP tolerance and the gap to the DPS lower bound is DPS non-tightness.
Light CPU: one LP solve, chunked eigvalsh, single thread.   Usage: python -I-less run from the folder: python pricing_check.py
"""

import numpy as np
from scipy.optimize import linprog, minimize

import thresholds_upper as tu

JOBS = {"n1": (1, 3.0), "n2s": (2, 8.0)}
NGRID = 60000


def fib_hemisphere(n):
    i = np.arange(n) + 0.5
    z = i / n  # z in (0,1): upper hemisphere
    phi = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def lam_min(W4, lam):
    M = np.einsum("...i,iajb,...j->...ab", lam, W4, lam)
    M = (M + np.swapaxes(M, -1, -2)) / 2
    return np.linalg.eigvalsh(M)[..., 0]


def main():
    G = fib_hemisphere(NGRID)
    for job, (n, cas) in JOBS.items():
        z = np.load(f"cg_{job}.npz")
        H, dB = tu.block(n, cas)
        D = H.shape[0]
        V = z["vecs"]
        iu = np.triu_indices(D)
        wgt = np.sqrt(np.where(iu[0] == iu[1], 1.0, 2.0))
        b = H[iu] * wgt
        colI = np.eye(D)[iu] * wgt
        A = np.array([(v[iu[0]] * v[iu[1]]) * wgt for v in V]).T
        nb = len(b)
        N = A.shape[1]
        Aeq = np.hstack([A, -colI[:, None], np.eye(nb), -np.eye(nb)])
        cvec = np.concatenate([np.zeros(N), [1.0], tu.RHO * np.ones(2 * nb)])
        res = linprog(cvec, A_eq=Aeq, b_eq=b, bounds=[(0, None)] * (N + 1 + 2 * nb), method="highs")
        y = res.eqlin.marginals
        W = np.zeros((D, D))
        W[iu] = -y * np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
        W = W + W.T - np.diag(np.diag(W))
        W4 = W.reshape(3, dB, 3, dB)
        vals = np.concatenate([lam_min(W4, G[s : s + 2000]) for s in range(0, NGRID, 2000)])
        order = np.argsort(vals)[:30]

        def f(ang):
            lam = np.array(
                [np.sin(ang[0]) * np.cos(ang[1]), np.sin(ang[0]) * np.sin(ang[1]), np.cos(ang[0])]
            )
            return float(lam_min(W4, lam))

        best = float(vals[order[0]])
        for k in order:
            lam = G[k]
            a0 = np.array([np.arccos(lam[2]), np.arctan2(lam[1], lam[0])])
            r = minimize(
                f,
                a0,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 400},
            )
            best = min(best, float(r.fun))
        print(
            f"{job}: LP t={res.x[N]:.10f} eps_U={res.x[N] / n:.10f} | grid min over lam of lambda_min(M)={vals.min():.3e} "
            f"| after refinement={best:.3e} | max|y|={np.abs(y).max():.3e} | grid points={NGRID} (hemisphere)"
        )


if __name__ == "__main__":
    main()
