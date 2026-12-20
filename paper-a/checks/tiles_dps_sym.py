"""Level-1 DPS for the symmetric block (n,0,0) of the Tiles model with the variable rho reduced to R^3 (x) Sym^2(C^d), d = dim Sym^n.

Reductions (all exact for the level-1 relaxation as defined in tiles_dps.py, none is an approximation):
 1. rho is supported on A (x) Sym^2(B B'): variable of size 3*d(d+1)/2 instead of 3*d*d; the swap constraint disappears.
 2. G is real in this basis (checked), and if (rho) is feasible so is conj(rho) (all constraints are real-linear / real-PSD),
    so the average is feasible: a real symmetric variable loses nothing.
 3. The PSD condition on the full partial transpose T_{BB'} rho is dropped: with T_A rho = rho it equals conj(rho) >= 0 (redundant).
Remaining constraints: rho >= 0; Tr_{B'} rho = (1-p) G + p tr(G) I/(3d); T_{B'} rho >= 0; T_A rho = rho. Minimise p.

Usage: python -I tiles_dps_sym.py MODE N      MODE = target | sepctl ; N = copy number (3 reproduces tiles_dps_n3.py)
"""

import os
import sys
import time

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_dps_fast as tf  # noqa: E402
import tiles_sym_series as ss  # noqa: E402

K = 3


def sym2_isometry(d):
    """sparse isometry U: C^{d(d+1)/2} -> C^{d*d} onto the symmetric subspace of B (x) B', index b*d+c."""
    rows, cols, vals = [], [], []
    col = 0
    for i in range(d):
        for j in range(i, d):
            if i == j:
                rows.append(i * d + i)
                cols.append(col)
                vals.append(1.0)
            else:
                rows += [i * d + j, j * d + i]
                cols += [col, col]
                vals += [2**-0.5, 2**-0.5]
            col += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(d * d, col))


def dps_sym(G, d, eps=1e-6):
    assert np.max(np.abs(G.imag)) < 1e-12, "G not real"
    G = G.real
    m = d * (d + 1) // 2
    Ns, N = K * m, K * d * d
    Uf = sp.kron(sp.identity(K), sym2_isometry(d), format="csr")  # N x Ns
    rho_s = cp.Variable((Ns, Ns), symmetric=True)
    p = cp.Variable()
    rho_f = Uf @ rho_s @ Uf.T
    tr = float(np.trace(G))
    target = (1 - p) * G + p * tr / (K * d) * np.eye(K * d)
    vf = cp.reshape(rho_f, (N * N,), order="C")
    vs = cp.reshape(rho_s, (Ns * Ns,), order="C")
    ptB2 = cp.reshape(vf[tf.pt_index([K, d, d], [2])], (N, N), order="C")
    cons = [
        rho_s >> 0,
        p >= 0,
        p <= 1,
        cp.partial_trace(rho_f, [K, d, d], axis=2) == target,
        ptB2 >> 0,
        vs[tf.pt_index([K, m], [0])] == vs,
    ]
    prob = cp.Problem(cp.Minimize(p), cons)
    t0 = time.time()
    if os.environ.get("DPS_SOLVER", "SCS") == "CLARABEL":
        prob.solve(solver="CLARABEL")
    else:
        prob.solve(solver="SCS", eps=eps, max_iters=200000, verbose=False)
    return prob.status, (float(p.value) if p.value is not None else None), time.time() - t0


if __name__ == "__main__":
    mode, n = sys.argv[1], int(sys.argv[2])
    G1, _ = td.tiles_G1()
    Q = ss.sym_basis(n)
    d = Q.shape[1]
    Gb = td.restrict(td.Gn_matrix(G1, n), Q, td.R**n)
    tr = float(np.trace(Gb).real)
    print(
        f"n={n} dim_V={d} N_full={K * d * d} N_reduced={K * d * (d + 1) // 2} trace={tr:.6f} imag={np.max(np.abs(Gb.imag)):.1e}",
        flush=True,
    )
    if mode == "target":
        print("target:", dps_sym(Gb, d), flush=True)
    else:
        rng = np.random.default_rng(7)
        Gs = np.zeros((K * d, K * d))
        for _ in range(6 * d):
            mu = rng.normal(size=K)
            phi = rng.normal(size=d)
            Gs += np.kron(np.outer(mu, mu), np.outer(phi, phi))
        Gs *= tr / np.trace(Gs)
        print("separable control (real phi):", dps_sym(Gs.astype(complex), d), flush=True)
