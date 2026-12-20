"""Search for an EXACT rational separable decomposition of an irreducible block of G_3 (Tiles model), then solve for exact weights.

BLOCK = 300 : lambda = (3,0,0), Sym^3, d = 10  (boundary block: ker has 6 product vectors nu_k (x) z_k^3)
BLOCK = 210 : lambda = (2,1,0),         d = 8   (full rank)

G_B = (I_3 (x) B)^T (18 G_3) (I_3 (x) B) is an integer matrix (B = integer basis of one copy of V_lambda).  We look for integer vectors
v_i = m_i (x) g_i (m_i in Z^3, g_i in Z^d) and weights w_i >= 0 (rational) with  G_B = sum_i w_i v_i v_i^T  EXACTLY.
Method: column generation in float (orthonormal coordinates) with columns forced to be rational (integer parameters in rational bases of the
admissible strata), LP vertex -> support -> exact rational solve -> exact verification.  Writes cert_pos_<BLOCK>.json for verify_cert_pos.py.

Usage: python -I cert_pos_n3.py BLOCK [ROUNDS] [SEED]
"""

import itertools
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_blocks as eb  # noqa: E402
import exact_tiles as et  # noqa: E402

NUS = [(1, 0, 0), (1, -1, 0), (0, 0, 1), (0, 1, -1), (1, 1, 1), (2, -1, 2)]


def int_nullspace(rows, ncols):
    """integer basis (list of int lists) of {x in Q^ncols : rows x = 0}; rows = list of int lists."""
    if not rows:
        return [[1 if i == j else 0 for j in range(ncols)] for i in range(ncols)]
    ns = sp.Matrix(rows).nullspace()
    out = []
    for v in ns:
        den = 1
        for x in v:
            den = np.lcm(den, int(sp.fraction(x)[1]))
        out.append([int(x * den) for x in v])
    return out


def z_vectors(G1):
    """z_k (integer, direction of the kernel of B(nu_k)): null vector of (nu^T (x) I) G_1 (nu (x) I)."""
    zs = []
    for nu in NUS:
        M = sp.zeros(3, 3)
        for a in range(3):
            for b in range(3):
                M[a, b] = sum(
                    nu[i] * nu[j] * int(G1[3 * i + a, 3 * j + b])
                    for i in range(3)
                    for j in range(3)
                )
        ns = M.nullspace()
        assert len(ns) == 1, (nu, M)
        v = ns[0]
        den = 1
        for x in v:
            den = np.lcm(den, int(sp.fraction(x)[1]))
        zs.append([int(x * den) for x in v])
    return zs


def coords_of_zpower(B, z, n):
    """coordinates c with B c = z^{(x)n} (exact)."""
    t = [1]
    for _ in range(n):
        t = [a * b for a in t for b in z]
    Bm = sp.Matrix(B.tolist())
    sol = Bm.gauss_jordan_solve(sp.Matrix(t))[0]
    den = 1
    for x in sol:
        den = np.lcm(den, int(sp.fraction(x)[1]))
    return [int(x * den) for x in sol]


def orth(M):
    q, r = np.linalg.qr(M)
    return q


def main():
    blk = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rng = np.random.default_rng(seed)
    lam = (3, 0, 0) if blk == "300" else (2, 1, 0)
    n = 3
    G3 = et.Gn_int(n)
    B = eb.block_basis(lam)
    d = B.shape[1]
    GB = eb.compress(G3, B)  # object ints
    D = 3 * d
    print(
        f"block {lam}: d={d}, G_B integer {D}x{D}, symmetric={all(GB[i, j] == GB[j, i] for i in range(D) for j in range(D))}",
        flush=True,
    )
    Bf = B.astype(float)
    Rm = np.linalg.cholesky(Bf.T @ Bf).T
    Rinv = np.linalg.inv(Rm)
    I3 = np.eye(3)
    # u = m (x) (Rm g) with B^T B = Rm^T Rm  =>  Ho = (I (x) Rm) G_B (I (x) Rm)^T = sum w u u^T  iff  G_B = sum w (m (x) g)(m (x) g)^T
    Ho = np.kron(I3, Rm) @ GB.astype(float) @ np.kron(I3, Rm).T
    Ho = (Ho + Ho.T) / 2
    # strata
    strata = []  # (Lq int basis (3 x lT), Xq int basis (d x xT), Lo, Xo)
    if blk == "300":
        G1 = et.G1_int()
        zs = z_vectors(G1)
        cs = [coords_of_zpower(B, z, n) for z in zs]
        # exact check: G_B (nu_k (x) c_k) = 0
        for nu, c in zip(NUS, cs):
            vec = [nu[i] * c[j] for i in range(3) for j in range(d)]
            assert all(sum(GB[r, s] * vec[s] for s in range(D)) == 0 for r in range(D)), (
                "kernel check failed"
            )
        print("exact kernel check passed for the six vectors nu_k (x) c_k", flush=True)
        for r in range(0, 7):
            for T in itertools.combinations(range(6), r):
                rest = [k for k in range(6) if k not in T]
                Lq = int_nullspace([list(NUS[k]) for k in T], 3)
                Xq = int_nullspace([cs[k] for k in rest], d)
                if not Lq or not Xq:
                    continue
                Lm = np.array(Lq, dtype=float).T
                Xm = np.array(Xq, dtype=float).T
                strata.append(
                    (
                        np.array(Lq, dtype=object).T,
                        np.array(Xq, dtype=object).T,
                        orth(Lm),
                        orth(Rm @ Xm),
                        Lm,
                        Xm,
                    )
                )
    else:
        Lq = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        Xq = [[1 if i == j else 0 for j in range(d)] for i in range(d)]
        strata.append(
            (
                np.array(Lq, dtype=object).T,
                np.array(Xq, dtype=object).T,
                np.eye(3),
                np.eye(d),
                np.eye(3),
                np.eye(d),
            )
        )
    print(f"strata: {len(strata)}", flush=True)
    iu = np.triu_indices(D)
    wgt = np.sqrt(np.where(iu[0] == iu[1], 1.0, 2.0))
    b = Ho[iu] * wgt
    bn = np.abs(b).sum()
    nb = len(b)

    def colo(vo):
        return (vo[iu[0]] * vo[iu[1]]) * wgt

    exact_vecs = []  # (m int list, g int list)
    cols = []

    def add_exact(si, alpha, beta):
        Lq, Xq, _, _, _, _ = strata[si]
        m = [int(x) for x in Lq.dot(np.array(alpha, dtype=object))]
        g = [int(x) for x in Xq.dot(np.array(beta, dtype=object))]
        if all(x == 0 for x in m) or all(x == 0 for x in g):
            return None
        vo = np.kron(np.array(m, dtype=float), Rm @ np.array(g, dtype=float))
        nv = np.linalg.norm(vo)
        exact_vecs.append((m, g))
        cols.append(colo(vo / nv))
        return vo / nv

    for si, st in enumerate(strata):
        lT, xT = st[0].shape[1], st[1].shape[1]
        for _ in range(20):
            add_exact(
                si, rng.integers(-3, 4, size=lT).tolist(), rng.integers(-3, 4, size=xT).tolist()
            )
    t0 = time.time()
    final = None
    for it in range(rounds):
        A = np.array(cols).T
        N = A.shape[1]
        cvec = np.concatenate([np.zeros(N), np.ones(nb), np.ones(nb)])
        Aeq = np.hstack([A, np.eye(nb), -np.eye(nb)])
        res = linprog(cvec, A_eq=Aeq, b_eq=b, bounds=[(0, None)] * (N + 2 * nb), method="highs")
        resid = res.fun / bn
        final = (res, N)
        y = res.eqlin.marginals
        W = np.zeros((D, D))
        W[iu] = -y * np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
        W = W + W.T - np.diag(np.diag(W))
        added = 0
        worst = 0.0
        if resid < 1e-11:
            print(
                f"round {it}: cols={N} LP rel residual={resid:.3e} -> done | {time.time() - t0:.0f}s",
                flush=True,
            )
            break
        for si, (Lq, Xq, Lo, Xo, Lm, Xm) in enumerate(strata):
            K = np.kron(Lo, Xo)
            WT = K.T @ W @ K
            lT, xT = Lo.shape[1], Xo.shape[1]
            cand = []
            for _ in range(24 if len(strata) == 1 else 10):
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
                    an = Va[:, 0]
                    if np.linalg.norm(an - a) < 1e-13 or np.linalg.norm(an + a) < 1e-13:
                        a = an
                        break
                    a = an
                cand.append((wa[0], a.copy(), bvec.copy()))
            cand.sort(key=lambda t: t[0])
            worst = min(worst, cand[0][0])
            taken = 0
            maxt = 10 if len(strata) == 1 else 4
            for val, a, bvec in cand:
                if val < -1e-9 and taken < maxt:
                    m = Lo @ a  # in R^3 (rational-basis coordinates differ from Lo basis)
                    go = Xo @ bvec
                    gB = Rinv @ go
                    alpha = np.linalg.lstsq(Lm, m, rcond=None)[0]
                    beta = np.linalg.lstsq(Xm, gB, rcond=None)[0]
                    alpha /= np.max(np.abs(alpha))
                    beta /= np.max(np.abs(beta))
                    for q in (8, 32, 128, 512, 2048):
                        ai = np.round(alpha * q).astype(int)
                        bi = np.round(beta * q).astype(int)
                        if not ai.any() or not bi.any():
                            continue
                        mm = Lq.dot(ai.astype(object))
                        gg = Xq.dot(bi.astype(object))
                        vo = np.kron(np.array(mm, dtype=float), Rm @ np.array(gg, dtype=float))
                        nv = np.linalg.norm(vo)
                        vo = vo / nv
                        if vo @ W @ vo <= 0.5 * val or q == 2048:
                            add_exact(si, ai.tolist(), bi.tolist())
                            added += 1
                            taken += 1
                            break
        print(
            f"round {it}: cols={N} LP rel residual={resid:.4e} | min pricing={worst:.3e} | added={added} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if added == 0:
            break
    res, N = final
    c = res.x[:N]
    resid = res.fun / bn
    print(f"final LP residual {resid:.3e}, nonzero weights {int((c > 1e-14).sum())}", flush=True)
    if resid > 1e-9:
        print(
            "NO DECOMPOSITION FOUND (LP residual positive); not writing a certificate", flush=True
        )
        return
    S = [i for i in range(N) if c[i] > 1e-14 * c.max()]
    print(
        f"support size {len(S)}; min/max c on support {c[S].min():.3e} {c[S].max():.3e}", flush=True
    )
    # exact solve on the support: G_B[p,q] = sum_i w_i v_i[p] v_i[q]
    rows = [(p, q) for p in range(D) for q in range(p, D)]
    Vint = []
    for i in S:
        m, g = exact_vecs[i]
        Vint.append([m[p // d] * g[p % d] for p in range(D)])
    Aint = [[Vint[j][p] * Vint[j][q] for j in range(len(S))] for (p, q) in rows]
    bint = [int(GB[p, q]) for (p, q) in rows]
    Af = np.array(Aint, dtype=float)
    rk = np.linalg.matrix_rank(Af)
    print(f"exact system: {len(rows)} equations, {len(S)} unknowns, float rank {rk}", flush=True)
    # choose independent rows via QR with pivoting
    from scipy.linalg import qr

    _, _, piv = qr(Af.T, pivoting=True)
    sel = sorted(piv[:rk].tolist())
    Msq = sp.Matrix([Aint[r] for r in sel])
    bsq = sp.Matrix([bint[r] for r in sel])
    if rk == len(S):
        w = Msq.LUsolve(bsq)
    else:
        # underdetermined: take the pivot columns only
        _, pc, _ = qr(Af, pivoting=True)
        cols_sel = sorted(pc[:rk].tolist())
        Msq = sp.Matrix([[Aint[r][j] for j in cols_sel] for r in sel])
        wsub = Msq.LUsolve(bsq)
        w = sp.zeros(len(S), 1)
        for k, j in enumerate(cols_sel):
            w[j] = wsub[k]
    # verify the full identity exactly and positivity
    ok = True
    for r, (p, q) in enumerate(rows):
        if sum(Aint[r][j] * w[j] for j in range(len(S))) != bint[r]:
            ok = False
            break
    neg = [j for j in range(len(S)) if w[j] < 0]
    print(
        f"exact identity holds: {ok}; negative weights: {len(neg)}; min weight {float(min(w)):.3e}",
        flush=True,
    )
    if ok and not neg:
        out = {
            "block": list(lam),
            "d": d,
            "vectors": [
                {
                    "m": exact_vecs[S[j]][0],
                    "g": exact_vecs[S[j]][1],
                    "w_num": int(sp.fraction(w[j])[0]),
                    "w_den": int(sp.fraction(w[j])[1]),
                }
                for j in range(len(S))
                if w[j] != 0
            ],
        }
        with open(f"cert_pos_{blk}.json", "w") as f:
            json.dump(out, f)
        print(f"wrote cert_pos_{blk}.json with {len(out['vectors'])} terms", flush=True)
    else:
        print("exact solution not valid / not nonnegative: no certificate written", flush=True)


if __name__ == "__main__":
    main()
