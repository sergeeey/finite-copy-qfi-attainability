"""Exact non-membership certificates (DPS with one symmetric extension copy, real case) for the shifted blocks
H(T) = 18*B^T G_n B + T*(I_3 (x) Gamma),  T = 18*n*eps,  B = integer basis of Sym^n (d = 3 for n = 1, d = 6 for n = 2).
Same certificate shape as cert_n2.py / verify_cert_n2.py of package 08: W (3d x 3d), X, Y >= 0 (N x N, N = 3 d^2), Z symmetric with
   Us^T [ W (x) I_d - X - Y^{T_B'} - Z + Z^{T_A} ] Us  >  0 on the swap-symmetric subspace   and   <W, H(T)> < 0.
Usage: python build_cert_lower.py JOB EPS [MARGIN]   (JOB in n1, n2s).  One SDP (CLARABEL, single thread); saved as cert_lower_<job>.json (integers, grid GRID).
The shipped n1 certificate was built with GRID = 2^20 (`n1 0.069`, margin 1e-3); the shipped n2s one with GRID = 2^40 (`n2s 0.0095 0.0001`).
Re-running overwrites the JSON; a rebuild of n1 with the present GRID has not been tried.
"""

import json
import os
import sys
from fractions import Fraction
from math import lcm

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_cert_lower as vl  # noqa: E402
import verify_cert_upper as vc  # noqa: E402

CFG = {"n1": ("sym", 1), "n2s": ("sym", 2)}
GRID = 2**40


def main():
    job, eps = sys.argv[1], Fraction(sys.argv[2])
    margin = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    kind, n = CFG[job]
    T = 18 * n * eps
    H, B, Gam = vc.target_matrix(kind, n, T)
    d = B.shape[1]
    D = 3 * d
    N = 3 * d * d
    den = 1
    for r in H:
        for x in r:
            den = lcm(den, x.denominator)
    Hf = np.array([[float(x) for x in r] for r in H])
    Hn = Hf / np.linalg.norm(Hf)
    perm_B = vl.pt_perm(d, [2])
    perm_A = vl.pt_perm(d, [0])
    S = vl.sym_iso(d)
    Us = sp.csr_matrix(np.kron(np.eye(3), S))
    W = cp.Variable((D, D), symmetric=True)
    X = cp.Variable((N, N), PSD=True)
    Y = cp.Variable((N, N), PSD=True)
    Z = cp.Variable((N, N), symmetric=True)

    def pt(M, perm):
        return cp.reshape(cp.reshape(M, (N * N,), order="C")[perm], (N, N), order="C")

    expr = cp.kron(W, np.eye(d)) - X - pt(Y, perm_B) - Z + pt(Z, perm_A)
    Ms = Us.T @ expr @ Us
    cons = [Ms >> margin * np.eye(3 * d * (d + 1) // 2), cp.trace(W @ Hn) <= -1.0]
    prob = cp.Problem(
        cp.Minimize(
            cp.norm(W, "fro") + 0.1 * (cp.trace(X) + cp.trace(Y)) + 0.01 * cp.norm(Z, "fro")
        ),
        cons,
    )
    prob.solve(solver="CLARABEL")
    print(
        f"{job} eps={eps} ({float(eps):.6f}) margin={margin}: SDP status {prob.status}", flush=True
    )
    if prob.status not in ("optimal", "optimal_inaccurate"):
        print("no certificate at this eps / margin")
        return

    def chol_round(M):
        w, V = np.linalg.eigh((M + M.T) / 2)
        L = V * np.sqrt(np.clip(w, 0, None))
        return np.round(L * GRID).astype(object).tolist()

    cert = {
        "job": job,
        "kind": kind,
        "n": n,
        "T": str(T),
        "eps_lower": str(eps),
        "grid": GRID,
        "den": den,
        "LX": [[int(x) for x in r] for r in chol_round(X.value)],
        "LY": [[int(x) for x in r] for r in chol_round(Y.value)],
        "W": [[int(x) for x in r] for r in np.round(W.value * GRID).astype(object).tolist()],
        "Z": [[int(x) for x in r] for r in np.round(Z.value * GRID).astype(object).tolist()],
    }
    path = os.path.join(HERE, f"cert_lower_{job}.json")
    json.dump(cert, open(path, "w"))
    ok = vl.verify_file(path)
    print(f"{job}: saved {path}; exact verification {'VALID' if ok else 'INVALID'}", flush=True)


if __name__ == "__main__":
    main()
