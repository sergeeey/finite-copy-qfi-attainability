"""Independent exact verifier for upper_exact_certificates.json (PROTOCOL.md, revision R3).

Uses only the Python standard library and ../08_TILES_SELF_CONTAINED_PACKAGE/tiles_exact.py (for the integer model).
For every sector it checks, in exact rational arithmetic:
  1. H symmetric and positive definite (LDL^T elimination with Fractions, all pivots > 0);
  2. S symmetric and positive definite (same test);
  3. the polynomial identity
       c (lam^T N lam)^L (y^T W y) - (lam^T N lam)^(L-1) (lam (x) y)^T H (lam (x) y) = z^T S z
     by expanding both sides into monomials and comparing all coefficients, and again by evaluation at random
     rational points;
  4. the bound c Tr(G_B H^-1), recomputed from the integer model.
Then E1-E3 and control C9 of the protocol. G and N are rebuilt here from the integer model. The sector basis B is
read from the certificate and checked (integer vectors of the right sector, the right number, W = B^T B positive
definite); G_B and W are then computed here from G and that basis.
"""

import itertools
import json
import os
import random
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

K = 3


def monos(deg):
    return [a for a in itertools.product(range(deg + 1), repeat=K) if sum(a) == deg]


def ldl_positive(A):
    """True iff the symmetric rational matrix A is positive definite (pivots of exact Gaussian elimination)."""
    n = len(A)
    M = [list(r) for r in A]
    for k in range(n):
        if M[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            if M[i][k] != 0:
                f = M[i][k] / M[k][k]
                for j in range(k, n):
                    M[i][j] -= f * M[k][j]
    return True


def symmetric(A):
    return all(A[i][j] == A[j][i] for i in range(len(A)) for j in range(i))


def inverse_times(A, B):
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


def quad_power(N, L):
    """(lam^T N lam)^L as {exponent: coefficient}."""
    out = {(0,) * K: Fr(1)}
    for _ in range(L):
        new = {}
        for e, c in out.items():
            for i in range(K):
                for j in range(K):
                    if N[i][j] == 0:
                        continue
                    f = list(e)
                    f[i] += 1
                    f[j] += 1
                    new[tuple(f)] = new.get(tuple(f), Fr(0)) + c * N[i][j]
        out = new
    return out


def model(n, weight):
    Gi = te.Gn_int(n)
    den = 18 * 3**n
    G = [[Fr(int(x), den) for x in row] for row in Gi]
    G1 = te.G1_int()
    FQ = [
        [Fr(int(sum(G1[3 * i + a][3 * j + a] for a in range(3))), 54) for j in range(K)]
        for i in range(K)
    ]
    if weight == "identity":
        N = [[Fr(int(i == j)) for j in range(K)] for i in range(K)]
    else:
        N = [[n * FQ[i][j] for j in range(K)] for i in range(K)]
    return G, N


def compress(G, B):
    """(I (x) B)^T G (I (x) B), B given as a list of columns (integer vectors of the copy space)."""
    dim = len(B[0])
    d = len(B)
    out = [[Fr(0)] * (K * d) for _ in range(K * d)]
    for i in range(K):
        for j in range(K):
            for a in range(d):
                for b in range(d):
                    s = Fr(0)
                    for x in range(dim):
                        if B[a][x] == 0:
                            continue
                        for y in range(dim):
                            if B[b][y] != 0:
                                s += B[a][x] * B[b][y] * G[i * dim + x][j * dim + y]
                    out[i * d + a][j * d + b] = s
    return out


def check_sector(sec, GB, N, W, rng):
    d, L = sec["d"], sec["L"]
    c = Fr(*sec["c"])
    H = [[Fr(x, sec["H_den"]) for x in row] for row in sec["H_num"]]
    S = [[Fr(x, sec["S_den"]) for x in row] for row in sec["S_num"]]
    small = monos(L)
    nS, nH = len(small) * d, K * d
    ok = {"shape": len(S) == nS and len(H) == nH and len(GB) == nH}
    ok["H_symmetric"] = symmetric(H)
    ok["S_symmetric"] = symmetric(S)
    ok["H_positive_definite"] = ldl_positive(H)
    ok["S_positive_definite"] = ldl_positive(S)
    # identity, coefficient by coefficient: key = (exponent of lam, a, b) with a <= b
    lhs = {}
    for p in range(nS):
        bp, a = small[p // d], p % d
        for q in range(nS):
            if S[p][q] == 0:
                continue
            bq, b = small[q // d], q % d
            key = (tuple(x + y for x, y in zip(bp, bq)), min(a, b), max(a, b))
            lhs[key] = lhs.get(key, Fr(0)) + S[p][q]
    rhs = {}
    PL, PL1 = quad_power(N, L), quad_power(N, L - 1)
    for e, coef in PL.items():
        for a in range(d):
            for b in range(d):
                if W[a][b] != 0:
                    key = (e, min(a, b), max(a, b))
                    rhs[key] = rhs.get(key, Fr(0)) + c * coef * W[a][b]
    for e, coef in PL1.items():
        for i in range(K):
            for j in range(K):
                f = list(e)
                f[i] += 1
                f[j] += 1
                f = tuple(f)
                for a in range(d):
                    for b in range(d):
                        h = H[i * d + a][j * d + b]
                        if h != 0:
                            key = (f, min(a, b), max(a, b))
                            rhs[key] = rhs.get(key, Fr(0)) - coef * h
    keys = set(lhs) | set(rhs)
    ok["identity_coefficients"] = all(lhs.get(k, Fr(0)) == rhs.get(k, Fr(0)) for k in keys)
    # identity at random rational points
    pts_ok = True
    for _ in range(5):
        lam = [Fr(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(K)]
        y = [Fr(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(d)]
        q = sum(N[i][j] * lam[i] * lam[j] for i in range(K) for j in range(K))
        yw = sum(W[a][b] * y[a] * y[b] for a in range(d) for b in range(d))
        v = [lam[i] * y[a] for i in range(K) for a in range(d)]
        hv = sum(H[r][s] * v[r] * v[s] for r in range(nH) for s in range(nH))
        z = []
        for beta in small:
            m = Fr(1)
            for k in range(K):
                m *= lam[k] ** beta[k]
            z.extend(m * y[a] for a in range(d))
        zs = sum(S[p][t] * z[p] * z[t] for p in range(nS) for t in range(nS))
        pts_ok = pts_ok and (c * q**L * yw - q ** (L - 1) * hv == zs)
    ok["identity_points"] = pts_ok
    X = inverse_times(H, GB)
    bound = c * sum(X[i][i] for i in range(nH))
    ok["bound_matches_certificate"] = bound == Fr(*sec["bound"])
    return all(ok.values()), ok, bound


def anti_trace(G, Ninv):
    """Tr((N^-1 (x) P_anti) G) for two copies, P_anti = (1 - SWAP) / 2: the bound used on the antisymmetric sector."""
    anti = Fr(0)
    for i in range(K):
        for j in range(K):
            for a in range(3):
                for b in range(3):
                    x, y = 3 * a + b, 3 * b + a
                    anti += Ninv[i][j] * (G[j * 9 + x][i * 9 + x] - G[j * 9 + y][i * 9 + x]) / 2
    return anti


def sym2_basis_ok(B):
    """Six integer vectors of length 9, each symmetric under exchange of the two copies."""
    return (
        len(B) == 6
        and all(len(col) == 9 for col in B)
        and all(col[3 * a + b] == col[3 * b + a] for col in B for a in range(3) for b in range(3))
    )


def gram(B):
    return [
        [Fr(sum(B[a][x] * B[b][x] for x in range(len(B[0])))) for b in range(len(B))]
        for a in range(len(B))
    ]


def main():
    rng = random.Random(20261215)
    with open(os.path.join(HERE, "upper_exact_certificates.json")) as f:
        cert = json.load(f)
    with open(os.path.join(HERE, "results_certified.json")) as f:
        floats = json.load(f)
    all_ok = True
    I3 = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]

    # control C9
    c9 = cert["control_C9"]
    G9 = [[Fr(x) for x in row] for row in c9["G_num"]]
    rebuilt = [[Fr(0)] * 9 for _ in range(9)]
    for lam, x in c9["terms"]:
        vec = [lam[i] * x[a] for i in range(3) for a in range(3)]
        for p in range(9):
            for q in range(9):
                rebuilt[p][q] += vec[p] * vec[q]
    valid, detail, bound = check_sector(c9["sector"], G9, I3, I3, rng)
    truth = sum(G9[i][i] for i in range(9))
    c9_ok = valid and rebuilt == G9 and bound >= truth and (bound - truth) / truth <= Fr(1, 10**5)
    print(
        f"C9 separable control: certificate valid {valid}; G rebuilt from its product terms {rebuilt == G9}; "
        f"truth {float(truth)}; bound {float(bound):.10f}; relative excess {float((bound - truth) / truth):.2e}; "
        f"PASS {c9_ok}"
    )
    if not valid:
        print("   detail:", detail)
    all_ok = all_ok and c9_ok

    for case in cert["cases"]:
        n, weight = case["n"], case["weight"]
        G, N = model(n, weight)
        Ninv = inverse_times(N, I3)
        dim = 3**n
        trace = sum(
            Ninv[i][j] * G[j * dim + a][i * dim + a]
            for i in range(K)
            for j in range(K)
            for a in range(dim)
        )
        sec = case["sectors"][0]
        # the basis is read from the certificate and checked here: integer vectors of the right sector,
        # the right number of them, linearly independent (W = B^T B positive definite, tested below)
        B = [[int(v) for v in col] for col in sec["basis_columns"]]
        if n == 1:
            basis_ok = len(B) == 3 and all(len(col) == 3 for col in B)
            anti = Fr(0)
        else:
            basis_ok = sym2_basis_ok(B)
            anti = anti_trace(G, Ninv)
        W = gram(B)
        basis_ok = basis_ok and ldl_positive(W)
        GB = compress(G, B)
        valid, detail, bound = check_sector(sec, GB, N, W, rng)
        valid = valid and basis_ok
        detail["basis"] = basis_ok
        total = bound + anti
        key = f"{weight}_n{n}"
        low = floats[key]["phi_low"]
        e1 = (
            valid
            and trace == Fr(*case["trace"])
            and anti == Fr(*case["anti_trace"])
            and total == Fr(*case["phi_up_exact"])
        )
        e2 = float(total) >= low
        width = (float(total) - low) / float(trace)
        e3 = width <= 1e-4
        all_ok = all_ok and e1 and e2
        print(
            f"{key}: E1 certificate VALID {e1}; trace {trace} ; Phi_up_exact {float(total):.12f}; "
            f"phi_low (float POVM) {low:.12f}; E2 up >= low {e2}; width {width:.3e}; E3 {e3}; "
            f"loss >= {float(1 - total / trace) * 100:.6f} %, loss <= {(1 - low / float(trace)) * 100:.6f} % (float)"
        )
        if not valid:
            print("   detail:", detail)
    print("ALL VALID" if all_ok else "INVALID")


if __name__ == "__main__":
    main()
