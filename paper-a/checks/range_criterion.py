"""Horodecki range criterion for the symmetric block G^{(n,0,0)} of the Tiles model, n = 1..NMAX.

Block: H = (I_3 (x) U)^T G_n (I_3 (x) U) on R^3 (x) Sym^n(C^3), U = orthonormal basis of Sym^n inside (C^3)^{(x)n}.
If H is separable, range(H) is spanned by product vectors lying in range(H).  Here ker(H) contains k_s = mu_s (x) w_s^{(x)n} (s = 1..5,
mu_s on the index side, w_s on the V side, from the five Tiles product vectors).  A product vector m (x) g lies in range(H) = ker(H)^perp
(assuming ker(H) = span{k_s}, checked numerically) iff for every s:  <m, mu_s> <g, w_s^n> = 0, i.e. for some T subset of {1..5}
   m perp mu_s (s in T)  and  g perp w_s^n (s not in T).
So span of all such product vectors = sum_T  L_T (x) X_T.  The criterion needs  dim(sum_T L_T (x) X_T) = rank(H).
Prints, per n: dim V, rank H, nullity vs 5, dim of the span of admissible product vectors, and singular-value gaps used for the ranks.
A deficit proves entanglement (rigorous once the ranks are confirmed exactly); equality is NOT a separability proof.

Usage: python -I range_criterion.py NMAX
"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_sym_series as ss  # noqa: E402

K = 3


def nullspace(A, tol=1e-9):
    if A.shape[0] == 0:
        return np.eye(A.shape[1]), np.array([])
    u, s, vt = np.linalg.svd(A)
    rank = int((s > tol * max(1.0, s[0])).sum())
    return vt[rank:].T, s


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    G1, psi = td.tiles_G1()
    # mu_s, w_s: the two factors of each real product vector psi_s (index factor first)
    mus, ws = [], []
    for p in psi:
        M = p.reshape(3, 3)
        u, s, vt = np.linalg.svd(M)
        assert s[1] < 1e-12
        mus.append(u[:, 0] * np.sqrt(s[0]))
        ws.append(vt[0] * np.sqrt(s[0]))
    for n in range(1, nmax + 1):
        Q = ss.sym_basis(n)
        dV = Q.shape[1]
        Gn = td.Gn_matrix(G1, n)
        H = td.restrict(Gn, Q, 3**n)
        H = (H + H.T) / 2
        ev = np.linalg.eigvalsh(H)
        scale = ev[-1]
        nullity = int((ev < 1e-9 * scale).sum())
        rank = H.shape[0] - nullity
        # k_s in block coordinates
        ks = []
        for m, w in zip(mus, ws):
            wn = w
            for _ in range(n - 1):
                wn = np.kron(wn, w)
            ks.append(np.kron(m, Q.T @ wn))
        Kmat = np.array(ks)
        # check ker(H) = span(k_s)
        resid = max(np.linalg.norm(H @ k) for k in ks)
        kr = np.linalg.matrix_rank(Kmat, tol=1e-9)
        wn_blk = [Q.T @ _tens(w, n) for w in ws]
        spans = []
        for r in range(0, 6):
            for T in itertools.combinations(range(5), r):
                rest = [s for s in range(5) if s not in T]
                A_L = np.array([mus[s] for s in T]).reshape(len(T), 3)
                A_X = np.array([wn_blk[s] for s in rest]).reshape(len(rest), dV)
                L, _ = nullspace(A_L) if len(T) else (np.eye(3), None)
                X, _ = nullspace(A_X) if len(rest) else (np.eye(dV), None)
                if L.shape[1] == 0 or X.shape[1] == 0:
                    continue
                spans.append(np.kron(L, X))
        if not spans:
            dim_span, kept, dropped = 0, 0.0, 0.0
        else:
            Sall = np.hstack(spans)
            sv = np.linalg.svd(Sall, compute_uv=False)
            dim_span = int((sv > 1e-9 * sv[0]).sum())
            # smallest kept / largest dropped singular values (gap)
            kept = sv[dim_span - 1]
            dropped = sv[dim_span] if dim_span < len(sv) else 0.0
        gapH = (
            ev[nullity] if nullity < len(ev) else None,
            ev[nullity - 1] if nullity > 0 else None,
        )
        print(
            f"n={n} dimV={dV} rank(H)={rank} nullity={nullity} ker_check |H k_s|max={resid:.1e} rank(k_s)={kr} "
            f"dim span(admissible products)={dim_span} (sv kept {kept:.2e}, dropped {dropped:.2e}) "
            f"eig gap around 0: {gapH[1]:.1e} | {gapH[0]:.1e}  deficit={rank - dim_span}",
            flush=True,
        )


def _tens(w, n):
    out = w
    for _ in range(n - 1):
        out = np.kron(out, w)
    return out


if __name__ == "__main__":
    main()
