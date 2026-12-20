"""Column generation for separability of the symmetric block H = G^{(n,0,0)} of the Tiles model.

Master LP (HiGHS):  min |s|_1  s.t.  sum_i c_i vec(v_i v_i^T) + s = vec(H), c >= 0, over a finite set of admissible product vectors
v = m (x) g (m perp nu_k for k in T, g perp z_k^n for k not in T; see sep_lp.py).  The dual W (symmetric) gives the pricing problem
  min_{v admissible} v^T W v,
solved on every stratum T by alternating smallest-eigenvector steps from random starts (a nonconvex problem: a failure to find a negative value is
NOT a proof).  Violating vectors are added and the LP re-solved.  Stop when no violator is found or after ROUNDS rounds.
Outcome: residual -> 0 yields a numerical separable decomposition (saved to sep_cg_n<N>.npz); a residual stalling at a positive value with a dual W
that is >= 0 on all found admissible vectors is an entanglement witness candidate (to be verified exactly by other means).

Usage: python -I sep_cg.py N [ROUNDS] [SEED]
"""

import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_sym_series as ss  # noqa: E402


def null(A, tol=1e-9):
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    u, s, vt = np.linalg.svd(A)
    rank = int((s > tol * max(1.0, s[0])).sum())
    return vt[rank:].T


def tens(w, n):
    out = w
    for _ in range(n - 1):
        out = np.kron(out, w)
    return out


def main():
    n = int(sys.argv[1])
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rng = np.random.default_rng(seed)
    G1, psi = td.tiles_G1()
    G1 = np.real(G1)
    nus = []
    for p in psi:
        u, s, vt = np.linalg.svd(p.reshape(3, 3))
        nus.append(u[:, 0])
    nus.append(np.array([2.0, -1.0, 2.0]) / 3.0)
    zs = []
    for nu in nus:
        Mn = np.kron(nu.reshape(1, 3), np.eye(3))
        w, V = np.linalg.eigh(Mn @ G1 @ Mn.T)
        zs.append(V[:, 0])
    Q = np.real(ss.sym_basis(n))
    dV = Q.shape[1]
    H = np.real(td.restrict(td.Gn_matrix(G1, n), Q, 3**n))
    H = (H + H.T) / 2
    D = H.shape[0]
    zn = [Q.T @ tens(z, n) for z in zs]
    strata = []
    for r in range(0, 7):
        for T in itertools.combinations(range(6), r):
            rest = [k for k in range(6) if k not in T]
            L = null(np.array([nus[k] for k in T]).reshape(len(T), 3)) if T else np.eye(3)
            X = null(np.array([zn[k] for k in rest]).reshape(len(rest), dV)) if rest else np.eye(dV)
            if L.shape[1] == 0 or X.shape[1] == 0:
                continue
            strata.append((T, L, X, np.kron(L, X)))
    iu = np.triu_indices(D)
    wgt = np.sqrt(np.where(iu[0] == iu[1], 1.0, 2.0))
    b = H[iu] * wgt
    bn = np.abs(b).sum()

    def col(v):
        return (v[iu[0]] * v[iu[1]]) * wgt

    cols = []
    vecs = []
    for T, L, X, K in strata:
        for _ in range(15):
            m = L @ rng.normal(size=L.shape[1])
            g = X @ rng.normal(size=X.shape[1])
            v = np.kron(m / np.linalg.norm(m), g / np.linalg.norm(g))
            vecs.append(v)
            cols.append(col(v))
    nb = len(b)
    t0 = time.time()
    last = None
    for it in range(rounds):
        A = np.array(cols).T
        N = A.shape[1]
        cvec = np.concatenate([np.zeros(N), np.ones(nb), np.ones(nb)])
        Aeq = np.hstack([A, np.eye(nb), -np.eye(nb)])
        res = linprog(cvec, A_eq=Aeq, b_eq=b, bounds=[(0, None)] * (N + 2 * nb), method="highs")
        y = res.eqlin.marginals
        resid = res.fun / bn
        # W from y: v^T W v = sum_{i<=j} wgt_ij y_ij v_i v_j
        W = np.zeros((D, D))
        # HiGHS marginals y satisfy A^T y <= 0 on the columns; the witness W is -y (v^T W v >= 0 on columns, <W,H> < 0 if infeasible)
        W[iu] = -y * np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
        W = W + W.T - np.diag(np.diag(W))
        newcols = 0
        worst = 0.0
        for T, L, X, K in strata:
            WT = K.T @ W @ K
            lT, xT = L.shape[1], X.shape[1]
            best = []
            for _ in range(12):
                a = rng.normal(size=lT)
                a /= np.linalg.norm(a)
                for _ in range(40):
                    Bm = np.kron(a.reshape(1, lT), np.eye(xT))
                    Mb = Bm @ WT @ Bm.T
                    wv, Vv = np.linalg.eigh((Mb + Mb.T) / 2)
                    bvec = Vv[:, 0]
                    Am = np.kron(np.eye(lT), bvec.reshape(1, xT))
                    Ma = Am @ WT @ Am.T
                    wa, Va = np.linalg.eigh((Ma + Ma.T) / 2)
                    a_new = Va[:, 0]
                    if np.linalg.norm(a_new - a) < 1e-13 or np.linalg.norm(a_new + a) < 1e-13:
                        a = a_new
                        break
                    a = a_new
                val = wa[0]
                best.append((val, a.copy(), bvec.copy()))
            best.sort(key=lambda t: t[0])
            worst = min(worst, best[0][0])
            taken = 0
            for val, a, bvec in best:
                if val < -1e-9 and taken < 3:
                    v = K @ np.kron(a, bvec)
                    nv = np.linalg.norm(v)
                    if nv > 0:
                        v = v / nv
                        vecs.append(v)
                        cols.append(col(v))
                        newcols += 1
                        taken += 1
        print(
            f"round {it}: cols={N} LP rel residual={resid:.4e} | min pricing value={worst:.3e} | new cols={newcols} | {time.time() - t0:.0f}s",
            flush=True,
        )
        last = (res, vecs.copy())
        if newcols == 0 or resid < 1e-11:
            break
    res = last[0]
    c = res.x[: len(last[1][: res.x.shape[0]])]
    np.savez(
        f"sep_cg_n{n}.npz", vecs=np.array(last[1]), c=res.x[: len(last[1])], H=H, resid=res.fun / bn
    )
    print(
        f"final: n={n} rel L1 residual={res.fun / bn:.4e} nonzero c={int((res.x[: len(last[1])] > 1e-12).sum())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
