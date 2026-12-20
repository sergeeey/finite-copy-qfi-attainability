"""Range criterion for the symmetric block H = G^{(n,0,0)} of the Tiles model with the FULL kernel (not only the five obvious vectors).

H acts on R^3 (x) Sym^n (dim 3*dV).  ker(H) has dimension 6 (n >= 2): the five k_s = mu_s (x) w_s^n and one more, K_a (a = 1..6) as 3 x dV matrices.
A product vector m (x) g lies in range(H) iff m^T K_a g = 0 for all a.  For a given m the admissible g form the null space N(m) of the
6 x dV matrix [m^T K_a].  The product vectors in range(H) span a subspace of dimension  r_prod  <= rank(H).  If H is separable then r_prod = rank(H)
(Horodecki range criterion, real or complex), so a deficit proves entanglement.  Here r_prod is estimated by sampling NS real directions m
(random plus the special directions mu_s, mu_s x mu_t); sampling gives a LOWER bound on r_prod, so
   r_sample = rank(H)  =>  the criterion is satisfied (rigorous up to the numerical rank decision),
   r_sample < rank(H)  =>  only a hint (the true variety may contain more points).
For n = 2 the generic N(m) is empty (6 equations, dV = 6); admissible m are the real roots of det [m^T K_a] = 0 and are sampled along that curve.

Usage: python -I range_criterion2.py NMAX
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


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    rng = np.random.default_rng(11)
    G1, psi = td.tiles_G1()
    mus = []
    for p in psi:
        u, s, vt = np.linalg.svd(p.reshape(3, 3))
        mus.append(u[:, 0])
    for n in range(2, nmax + 1):
        Q = ss.sym_basis(n).real
        dV = Q.shape[1]
        H = np.real(td.restrict(td.Gn_matrix(G1, n), Q, 3**n))
        H = (H + H.T) / 2
        w, V = np.linalg.eigh(H)
        ker = V[:, w < 1e-9]
        rank = H.shape[0] - ker.shape[1]
        Ks = [ker[:, a].reshape(3, dV) for a in range(ker.shape[1])]
        # candidate directions m
        dirs = [rng.normal(size=3) for _ in range(400)]
        dirs += [m for m in mus]
        for a, b in itertools.combinations(range(5), 2):
            c = np.cross(mus[a], mus[b])
            if np.linalg.norm(c) > 1e-9:
                dirs.append(c)
        if n == 2:
            # real points of the curve det[m^T K_a] = 0 : parametrize m = (1, s, t), solve for t
            for s in np.linspace(-6, 6, 600):
                ts = np.linspace(-20, 20, 4001)
                vals = [
                    np.linalg.det(np.array([np.array([1.0, s, t]) @ K for K in Ks])) for t in ts
                ]
                for i in range(len(ts) - 1):
                    if vals[i] * vals[i + 1] < 0:
                        lo, hi = ts[i], ts[i + 1]
                        for _ in range(60):
                            mid = (lo + hi) / 2
                            vm = np.linalg.det(np.array([np.array([1.0, s, mid]) @ K for K in Ks]))
                            if vals[i] * vm <= 0:
                                hi = mid
                            else:
                                lo = mid
                        dirs.append(np.array([1.0, s, (lo + hi) / 2]))
        vecs = []
        for m in dirs:
            m = m / np.linalg.norm(m)
            A = np.array([m @ K for K in Ks])
            sv = np.linalg.svd(A, compute_uv=False)
            # null space with tolerance relative to scale
            N = null(A, tol=1e-8)
            if N.shape[1] == 0:
                continue
            for j in range(N.shape[1]):
                vecs.append(np.kron(m, N[:, j]))
            # a few random combinations too
            for _ in range(3):
                g = N @ rng.normal(size=N.shape[1])
                vecs.append(np.kron(m, g / np.linalg.norm(g)))
        if not vecs:
            print(
                f"n={n} rank(H)={rank} dimV={dV}: no admissible product vectors found; r_sample=0",
                flush=True,
            )
            continue
        M = np.array(vecs)
        sv = np.linalg.svd(M, compute_uv=False)
        rs = int((sv > 1e-8 * sv[0]).sum())
        gap = (sv[rs - 1], sv[rs] if rs < len(sv) else 0.0)
        # check that all sampled vectors are in range(H): residual |H v| is not zero, so check ker components
        kerres = max(np.linalg.norm(ker.T @ v) for v in vecs)
        print(
            f"n={n} dimV={dV} rank(H)={rank} nullity={ker.shape[1]} n_vecs={len(vecs)} r_sample={rs} (sv {gap[0]:.2e} | {gap[1]:.2e}) "
            f"max|ker^T v|={kerres:.1e} deficit={rank - rs}",
            flush=True,
        )


if __name__ == "__main__":
    main()
