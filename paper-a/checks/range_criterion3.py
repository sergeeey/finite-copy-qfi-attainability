"""Exact-structure range criterion for the symmetric block H = G^{(n,0,0)} of the Tiles model, using ALL SIX singular points.

Singular index directions nu_k (rank-2 elements B(nu_k)): the five Tiles directions mu_s and a sixth, (2,-1,2)/3 (tiles_rank_locus.py).
For each, z_k = null vector of the 3 x 3 matrix (nu_k^T (x) I) G_1 (nu_k (x) I) (the kernel direction of B(nu_k)).  Then
   ker H = span{ nu_k (x) z_k^{(x)n} : k = 1..6 }   (checked numerically below),
and a product vector m (x) g (m in R^3, g in Sym^n) lies in range(H) iff  (m . nu_k)(g . z_k^n) = 0 for every k, i.e. for some T subset {1..6}
   m perp nu_k (k in T)  and  g perp z_k^n (k not in T).
Hence span{ product vectors in range(H) } = sum_T  L_T (x) X_T .  Horodecki's range criterion needs this to equal range(H) (dimension rank(H)).
A deficit proves entanglement.  Prints dim of the span, rank(H), and the dimension of the complement inside range(H).

Usage: python -I range_criterion3.py NMAX
"""

import itertools
import os
import sys

import numpy as np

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
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    G1, psi = td.tiles_G1()
    G1 = np.real(G1)
    nus = []
    for p in psi:
        u, s, vt = np.linalg.svd(p.reshape(3, 3))
        nus.append(u[:, 0])
    nus.append(np.array([2.0, -1.0, 2.0]) / 3.0)
    zs = []
    for nu in nus:
        Mn = np.kron(nu.reshape(1, 3), np.eye(3))  # 3 x 9 : maps (index (x) V) -> V
        T = Mn @ G1 @ Mn.T
        w, V = np.linalg.eigh(T)
        print(
            f"nu={np.round(nu, 4)} eig of (nu^T (x) I)G_1(nu (x) I) = {np.round(w, 6)}", flush=True
        )
        zs.append(V[:, 0])
    for n in range(1, nmax + 1):
        Q = np.real(ss.sym_basis(n))
        dV = Q.shape[1]
        H = np.real(td.restrict(td.Gn_matrix(G1, n), Q, 3**n))
        H = (H + H.T) / 2
        ev, EV = np.linalg.eigh(H)
        ker = EV[:, ev < 1e-9]
        rank = H.shape[0] - ker.shape[1]
        ks = np.array([np.kron(nu, Q.T @ tens(z, n)) for nu, z in zip(nus, zs)]).T
        # does span{k} equal ker H ?
        proj = ker @ (ker.T @ ks)
        kres = np.linalg.norm(ks - proj)
        krank = np.linalg.matrix_rank(ks, tol=1e-9)
        zn = [Q.T @ tens(z, n) for z in zs]
        spans = []
        for r in range(0, 7):
            for T in itertools.combinations(range(6), r):
                rest = [k for k in range(6) if k not in T]
                L = null(np.array([nus[k] for k in T]).reshape(len(T), 3)) if T else np.eye(3)
                X = (
                    null(np.array([zn[k] for k in rest]).reshape(len(rest), dV))
                    if rest
                    else np.eye(dV)
                )
                if L.shape[1] == 0 or X.shape[1] == 0:
                    continue
                spans.append(np.kron(L, X))
        if spans:
            S = np.hstack(spans)
            sv = np.linalg.svd(S, compute_uv=False)
            dim_span = int((sv > 1e-9 * sv[0]).sum())
            gap = (sv[dim_span - 1], sv[dim_span] if dim_span < len(sv) else 0.0)
        else:
            dim_span, gap = 0, (0.0, 0.0)
        print(
            f"n={n} dimV={dV} rank(H)={rank} nullity={ker.shape[1]} rank{{k_1..k_6}}={krank} |ks - P_ker ks|={kres:.1e} "
            f"dim span(admissible products)={dim_span} (sv {gap[0]:.2e} | {gap[1]:.2e}) deficit={rank - dim_span} "
            f"rank(z_k^n)={np.linalg.matrix_rank(np.array(zn), tol=1e-9)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
