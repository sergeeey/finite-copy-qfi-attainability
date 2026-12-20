"""Numerical check that the five Tiles vectors are unextendible: min over unit product vectors (mu complex in C^3,
phi complex in C^3) of  sum_s |<psi_s | mu (x) phi>|^2 .  A strictly positive minimum means no product vector is
orthogonal to all five, i.e. the range of G_1 = I - sum_s |psi_s><psi_s| contains no product vector (range criterion
of Horodecki 1997 then gives G_1 not in SEP, since SEP elements have a range spanned by product vectors in the range).
Also checks that the five vectors are pairwise orthogonal.  Usage: python -I tiles_upb_check.py
"""

import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402

G1, psi = td.tiles_G1()
P = np.array(psi, dtype=complex)  # rows psi_s (9,)
print(
    "Gram matrix of psi (max offdiag abs):",
    np.max(np.abs(P @ P.conj().T - np.diag(np.diag(P @ P.conj().T)))),
)
print("norms:", np.round(np.linalg.norm(P, axis=1), 12))


def f(x):
    mu = x[:3] + 1j * x[3:6]
    ph = x[6:9] + 1j * x[9:12]
    mu = mu / np.linalg.norm(mu)
    ph = ph / np.linalg.norm(ph)
    z = np.kron(mu, ph)
    return float(np.sum(np.abs(P.conj() @ z) ** 2))


rng = np.random.default_rng(1)
best = 1e9
vals = []
for _ in range(500):
    r = minimize(f, rng.normal(size=12), method="BFGS", options={"gtol": 1e-12, "maxiter": 2000})
    vals.append(r.fun)
    best = min(best, r.fun)
print("min over 500 starts of sum_s |<psi_s|mu(x)phi>|^2 :", best)
print(
    "number of starts within 1e-9 of the min:", int(np.sum(np.array(vals) < best + 1e-9)), "of 500"
)
