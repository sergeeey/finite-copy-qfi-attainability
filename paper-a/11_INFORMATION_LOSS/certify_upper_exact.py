"""Exact rational certificates for the upper bounds on Phi (PROTOCOL.md, revision R3, written before this ran).

Phi_sector <= c Tr(G_B H^-1) whenever
  c (lam^T N lam)^L (y^T W y) - (lam^T N lam)^(L-1) (lam (x) y)^T H (lam (x) y) = z^T S z with S positive definite.
A float SDP proposes H, c, S; they are rounded and repaired so that the identity holds exactly; positivity is tested
by exact elimination. Output: upper_exact_certificates.json (checked independently by verify_upper_exact.py).
Needs numpy, scipy, cvxpy (Clarabel) and ../08_TILES_SELF_CONTAINED_PACKAGE/tiles_exact.py.
"""

import itertools
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sps

import cvxpy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

K = 3
SCALE = 2**44


def monos(deg):
    return [a for a in itertools.product(range(deg + 1), repeat=K) if sum(a) == deg]


# ---------------- exact data ----------------
def exact_model(n, weight):
    """G = G_n / 3^n and N = Lambda^-1 as Fractions; trace = Tr((N^-1 (x) I) G)."""
    Gi = te.Gn_int(n)
    den = 18 * 3**n
    G = [[Fr(int(x), den) for x in row] for row in Gi]
    G1 = te.G1_int()
    FQ = [
        [Fr(int(sum(G1[3 * i + a][3 * j + a] for a in range(3))), 54) for j in range(K)]
        for i in range(K)
    ]
    N = (
        [[Fr(int(i == j)) for j in range(K)] for i in range(K)]
        if weight == "identity"
        else [[n * x for x in r] for r in FQ]
    )
    return G, N


def mat_mul(A, B):
    Bt = list(zip(*B))
    return [[sum(x * y for x, y in zip(row, col) if x and y) for col in Bt] for row in A]


def transpose(A):
    return [list(r) for r in zip(*A)]


def kron_I(B):
    """I_3 (x) B for an integer matrix B (rows x cols), as Fractions."""
    r, c = len(B), len(B[0])
    out = [[Fr(0)] * (K * c) for _ in range(K * r)]
    for i in range(K):
        for a in range(r):
            for b in range(c):
                out[i * r + a][i * c + b] = Fr(int(B[a][b]))
    return out


def solve_exact(A, B):
    """X with A X = B (A square, invertible), Fractions, Gauss-Jordan."""
    n = len(A)
    M = [list(A[i]) + list(B[i]) for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        M[col] = [x / p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [row[n:] for row in M]


def is_pd_exact(A):
    """Positive definite iff all leading principal minors are positive (fraction-free Bareiss on integers)."""
    n = len(A)
    den = 1
    for row in A:
        for x in row:
            den = den * x.denominator // math.gcd(den, x.denominator)
    M = [[int(x * den) for x in row] for row in A]
    prev = 1
    for k in range(n):
        if M[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return True


# ---------------- polynomial bookkeeping ----------------
def poly_power(N, L):
    """Coefficients of (lam^T N lam)^L."""
    base = {}
    for i in range(K):
        for j in range(K):
            a = tuple((k == i) + (k == j) for k in range(K))
            base[a] = base.get(a, Fr(0)) + N[i][j]
    out = {(0,) * K: Fr(1)}
    for _ in range(L):
        new = {}
        for a, ca in out.items():
            for b, cb in base.items():
                key = tuple(x + y for x, y in zip(a, b))
                new[key] = new.get(key, Fr(0)) + ca * cb
        out = new
    return out


def gram_power(N, L):
    """A positive definite Gram matrix of (lam^T N lam)^L in the monomial basis monos(L): P^T N^(x)L P."""
    small = monos(L)
    idx = {b: i for i, b in enumerate(small)}
    words = list(itertools.product(range(K), repeat=L))
    typ = [idx[tuple(w.count(k) for k in range(K))] for w in words]
    M = [[Fr(0)] * len(small) for _ in small]
    for s, w1 in enumerate(words):
        for t, w2 in enumerate(words):
            v = Fr(1)
            for a, b in zip(w1, w2):
                v *= N[a][b]
            M[typ[s]][typ[t]] += v
    return M


def groups(d, L, N, W):
    """One entry per monomial lam^alpha y_a y_b (a <= b): S entries, coefficient of c, and H entries with weights."""
    small = monos(L)
    sidx = {b: i for i, b in enumerate(small)}
    CL, CL1 = poly_power(N, L), poly_power(N, L - 1)
    out = []
    for al in monos(2 * L):
        for a in range(d):
            for b in range(a, d):
                ent = []
                for beta in small:
                    gam = tuple(x - y for x, y in zip(al, beta))
                    if min(gam) < 0:
                        continue
                    ent.append((sidx[beta] * d + a, sidx[gam] * d + b))
                    if a != b:
                        ent.append((sidx[beta] * d + b, sidx[gam] * d + a))
                u = CL.get(al, Fr(0)) * (W[a][a] if a == b else 2 * W[a][b])
                hterms = []
                for i in range(K):
                    for j in range(K):
                        g = tuple(al[k] - (k == i) - (k == j) for k in range(K))
                        if min(g) < 0:
                            continue
                        cg = CL1.get(g, Fr(0))
                        if cg == 0:
                            continue
                        hterms.append((cg, i * d + a, j * d + b))
                        if a != b:
                            hterms.append((cg, i * d + b, j * d + a))
                out.append((ent, u, hterms))
    return out


# ---------------- float SDPs ----------------
def sparse_maps(grp, nS, nH):
    rs, cs, vs, rh, ch, vh = [], [], [], [], [], []
    for g, (ent, _u, hterms) in enumerate(grp):
        for p, q in ent:
            rs.append(g)
            cs.append(p + q * nS)
            vs.append(1.0)
        for cg, r, c in hterms:
            rh.append(g)
            ch.append(r + c * nH)
            vh.append(float(cg))
    AS = sps.csr_matrix((vs, (rs, cs)), shape=(len(grp), nS * nS))
    AH = sps.csr_matrix((vh, (rh, ch)), shape=(len(grp), nH * nH))
    u = np.array([float(g[1]) for g in grp])
    return AS, AH, u


SOLVER = dict(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)


def joint_sdp(GBf, AS, AH, u, nS, nH):
    w, V = np.linalg.eigh(GBf)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    S = cp.Variable((nS, nS), PSD=True)
    H = cp.Variable((nH, nH), symmetric=True)
    T = cp.Variable((r, r), symmetric=True)
    c = cp.Variable()
    cons = [
        AS @ cp.vec(S, order="F") + AH @ cp.vec(H, order="F") == c * u,
        cp.bmat([[H, R], [R.T, T]]) >> 0,
        cp.trace(T) <= 1,
    ]
    prob = cp.Problem(cp.Minimize(c), cons)
    prob.solve(**SOLVER)
    Hv = (H.value + H.value.T) / 2
    return Hv, float(c.value), prob.status


def fixed_h_sdp(Hf, AS, AH, u, nS):
    S = cp.Variable((nS, nS), PSD=True)
    c = cp.Variable()
    rhs = AH @ Hf.reshape(-1, order="F")
    prob = cp.Problem(cp.Minimize(c), [AS @ cp.vec(S, order="F") + rhs == c * u])
    prob.solve(**SOLVER)
    Sv = (S.value + S.value.T) / 2
    return Sv, float(c.value), prob.status


# ---------------- one sector ----------------
def certify_sector(GB, N, W, d, L, label):
    nS, nH = len(monos(L)) * d, K * d
    grp = groups(d, L, N, W)
    covered = {}
    for ent, _u, _h in grp:
        for pq in ent:
            covered[pq] = covered.get(pq, 0) + 1
    assert len(covered) == nS * nS and all(v == 1 for v in covered.values())
    AS, AH, u = sparse_maps(grp, nS, nH)
    GBf = np.array([[float(x) for x in row] for row in GB])
    H0, c0, st0 = joint_sdp(GBf, AS, AH, u, nS, nH)
    H1 = H0 + 1e-8 * np.linalg.norm(H0, 2) * np.eye(nH)
    Hq = [
        [Fr(round(float((H1[i, j] + H1[j, i]) / 2) * SCALE), SCALE) for j in range(nH)]
        for i in range(nH)
    ]
    assert is_pd_exact(Hq), "H not positive definite after rounding"
    Hf = np.array([[float(x) for x in row] for row in Hq])
    Sf, cf, st1 = fixed_h_sdp(Hf, AS, AH, u, nS)
    NL = gram_power(N, L)
    S0 = [[NL[p // d][q // d] * W[p % d][q % d] for q in range(nS)] for p in range(nS)]
    S0f = np.array([[float(x) for x in row] for row in S0])
    targets_h = [sum(cg * Hq[r][c] for cg, r, c in hterms) for _e, _u, hterms in grp]
    chosen = None
    for k in range(-10, -3):
        rel = 10.0**k
        cq = Fr(math.ceil(cf * (1 + rel) * SCALE), SCALE)
        shift = float(cq) - cf
        base = Sf + shift * S0f
        Sq = [
            [Fr(round(float((base[p, q] + base[q, p]) / 2) * SCALE), SCALE) for q in range(nS)]
            for p in range(nS)
        ]
        for (ent, uu, _h), th in zip(grp, targets_h):
            res = sum(Sq[p][q] for p, q in ent) - (cq * uu - th)
            if res != 0:
                corr = res / len(ent)
                for p, q in ent:
                    Sq[p][q] -= corr
        assert all(Sq[p][q] == Sq[q][p] for p in range(nS) for q in range(p))
        if is_pd_exact(Sq):
            chosen = (cq, Sq, rel)
            break
    assert chosen is not None, "no exactly positive S found"
    cq, Sq, rel = chosen
    X = solve_exact(Hq, GB)
    tr = sum(X[i][i] for i in range(nH))
    bound = cq * tr
    print(
        f"  {label}: status {st0}/{st1}, c0 {c0:.12f}, c {cf:.12f}, delta_rel {rel:g}, "
        f"Tr(G H^-1) {float(tr):.12f}, bound {float(bound):.12f}",
        flush=True,
    )
    den_s = 1
    for row in Sq:
        for x in row:
            den_s = den_s * x.denominator // math.gcd(den_s, x.denominator)
    return {
        "label": label,
        "d": d,
        "L": L,
        "c": [cq.numerator, cq.denominator],
        "H_den": SCALE,
        "H_num": [[int(x * SCALE) for x in row] for row in Hq],
        "S_den": den_s,
        "S_num": [[int(x * den_s) for x in row] for row in Sq],
        "delta_rel": rel,
        "bound": [bound.numerator, bound.denominator],
        "bound_float": float(bound),
    }


def frac_matrix(B):
    return [[Fr(int(x)) for x in row] for row in B]


def case(n, weight):
    G, N = exact_model(n, weight)
    Ninv = solve_exact(N, [[Fr(int(i == j)) for j in range(K)] for i in range(K)])
    d_all = 3**n
    trace = sum(
        Ninv[i][j] * G[j * d_all + a][i * d_all + a]
        for i in range(K)
        for j in range(K)
        for a in range(d_all)
    )
    out = {"n": n, "weight": weight, "trace": [trace.numerator, trace.denominator], "sectors": []}
    if n == 1:
        B = np.eye(3, dtype=np.int64)
        W = frac_matrix(B.T @ B)
        out["sectors"].append(
            {
                "basis": "identity",
                "basis_columns": B.T.tolist(),
                **certify_sector(G, N, W, 3, 2, f"{weight} n=1"),
            }
        )
        total = Fr(*out["sectors"][0]["bound"])
        out["anti_trace"] = [0, 1]
    else:
        B = te.sym_basis_int(2)
        IB = kron_I(B.tolist())
        GB = mat_mul(mat_mul(transpose(IB), G), IB)
        W = frac_matrix(B.T @ B)
        out["sectors"].append(
            {
                "basis": "sym2",
                "basis_columns": B.T.tolist(),
                **certify_sector(GB, N, W, 6, 3, f"{weight} n=2 sym"),
            }
        )
        # antisymmetric sector: Phi <= Tr((N^-1 (x) P_anti) G), P_anti = (1 - SWAP) / 2
        P = [[Fr(0)] * 9 for _ in range(9)]
        for a in range(3):
            for b in range(3):
                P[3 * a + b][3 * a + b] += Fr(1, 2)
                P[3 * a + b][3 * b + a] -= Fr(1, 2)
        anti = sum(
            Ninv[i][j] * P[x][y] * G[j * 9 + y][i * 9 + x]
            for i in range(K)
            for j in range(K)
            for x in range(9)
            for y in range(9)
            if P[x][y] != 0
        )
        out["anti_trace"] = [anti.numerator, anti.denominator]
        total = Fr(*out["sectors"][0]["bound"]) + anti
    out["phi_up_exact"] = [total.numerator, total.denominator]
    out["phi_up_float"] = float(total)
    out["loss_low_float"] = float(1 - total / trace)
    print(
        f"{weight} n={n}: trace {float(trace):.12f}  Phi_up {float(total):.12f}  loss >= {float(1 - total / trace):.9f}",
        flush=True,
    )
    return out


def control_c9():
    rng = np.random.default_rng(20261215)
    G = [[Fr(0)] * 9 for _ in range(9)]
    terms = []
    for _ in range(6):
        lam = [int(x) for x in rng.integers(-3, 4, size=3)]
        x = [int(v) for v in rng.integers(-3, 4, size=3)]
        if not any(lam) or not any(x):
            continue
        terms.append((lam, x))
        vec = [lam[i] * x[a] for i in range(3) for a in range(3)]
        for p in range(9):
            for q in range(9):
                G[p][q] += Fr(vec[p] * vec[q])
    N = [[Fr(int(i == j)) for j in range(K)] for i in range(K)]
    W = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]
    sec = certify_sector(G, N, W, 3, 2, "C9 separable control")
    truth = sum(G[i][i] for i in range(9))
    bound = Fr(*sec["bound"])
    row = {
        "terms": terms,
        "G_num": [[int(x) for x in r] for r in G],
        "truth": [truth.numerator, truth.denominator],
        "sector": sec,
        "valid": bool(bound >= truth),
        "relative_excess": float((bound - truth) / truth),
    }
    print(
        f"C9: truth {float(truth)}  bound {float(bound):.9f}  valid {row['valid']}  excess {row['relative_excess']:.2e}",
        flush=True,
    )
    return row


def main():
    out = {
        "protocol": "PROTOCOL.md revision R3",
        "scale": SCALE,
        "control_C9": control_c9(),
        "cases": [],
    }
    for weight in ("identity", "qfi_inverse"):
        for n in (1, 2):
            out["cases"].append(case(n, weight))
    with open(os.path.join(HERE, "upper_exact_certificates.json"), "w") as f:
        json.dump(out, f)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
