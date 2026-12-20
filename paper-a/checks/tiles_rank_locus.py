"""Rank-deficient elements and stationary subfamilies of the Tiles model.

B(mu)^dag B(mu) = M(mu) = sum_ij mu_i mu_j T_ij.  M(mu) is singular iff some v != 0 has mu (x) v in ker G_1.
(1) find all real unit mu with min eig of M(mu) ~ 0 (grid on S^2 + local refinement), report the kernel dimension of M(mu);
(2) for each kernel direction v found, K_v = {mu in R^3: mu (x) v in ker G_1} (the stationary subfamily); report dim K_v.
Hypothesis of Corollary 8(c): all elements have rank >= 2, i.e. kernel dimension 1, and every K_v is a model
that is single-copy attainable (dim K_v = 1 suffices: one parameter, G = mu^2 (x) M is separable).
Usage: python -I tiles_rank_locus.py
"""

import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402

G1, psi = td.tiles_G1()
T = td.blocks_T(G1)


def M(mu):
    return sum(mu[i] * mu[j] * T[i][j] for i in range(3) for j in range(3))


def mineig(x):
    mu = x / np.linalg.norm(x)
    return np.linalg.eigvalsh(M(mu))[0]


rng = np.random.default_rng(0)
found = []
for _ in range(400):
    x0 = rng.normal(size=3)
    r = minimize(
        mineig, x0, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 4000}
    )
    if r.fun < 1e-9:
        mu = r.x / np.linalg.norm(r.x)
        mu = mu * np.sign(mu[np.argmax(abs(mu))])
        if not any(np.linalg.norm(mu - f) < 1e-4 for f in found):
            found.append(mu)
print("distinct singular directions mu found (up to sign):", len(found))
Pker = sum(np.outer(p, p) for p in psi)
for mu in found:
    w, U = np.linalg.eigh(M(mu))
    kdim = int((w < 1e-8).sum())
    v = U[:, 0]
    # K_v: mu' with (I - Pker)(mu' (x) v) = 0
    A = np.stack([(np.eye(9) - Pker) @ np.kron(np.eye(3)[i], v) for i in range(3)], axis=1)
    sv = np.linalg.svd(A, compute_uv=False)
    dimKv = int((sv < 1e-8).sum())
    print(
        f"mu={np.round(mu, 4)} kernel dim of M(mu) = {kdim}, rank = {3 - kdim}; dim K_v = {dimKv}"
    )
