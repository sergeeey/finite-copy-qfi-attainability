"""Exact (rational) verifier for the upper-bound certificates cert_upper_<job>.json.

Claim checked, in exact arithmetic (Fractions / Python ints), for a block B of G_n (n = 1, 2):
    18*(B^T G_n B) + T*(I_3 (x) B^T B)  =  sum_i w_i (lam_i (x) x_i)(lam_i (x) x_i)^T,   w_i >= 0, lam_i in Z^3, x_i in Z^d,
with T = 18*n*eps rational.  Every term is a product vector in R^3 (x) R^d, so the left side is in SEP_R: G_n + n*eps*I restricted to the
block is separable for this eps.  Block validity (B spans the isotypic component and is invariant under G_n) is checked exactly too.
Uses only the package-08 module tiles_exact.py (numpy, sympy).  Usage: python verify_cert_upper.py [job ...]   (default: all certificates present)
"""

import json
import os
import sys
from fractions import Fraction
from math import lcm

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

K = 3


def basis_int(kind, n):
    if kind == "sym":
        return te.sym_basis_int(n)
    if kind == "antisym2":
        cols = []
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            v = np.zeros(9, dtype=np.int64)
            v[3 * a + b] = 1
            v[3 * b + a] = -1
            cols.append(v)
        return np.array(cols).T
    raise ValueError(kind)


def casimir_target(kind, n):
    return {("sym", 1): 3, ("sym", 2): 8, ("antisym2", 2): 4}[(kind, n)]


def target_matrix(kind, n, T):
    """H18 + T * (I_3 (x) Gamma) as a list of lists of Fractions; also returns B, Gamma."""
    B = basis_int(kind, n)
    Gn = te.Gn_int(n)
    H18 = te.restrict_int(Gn, B)
    Gam = B.T @ B
    dB = B.shape[1]
    D = K * dB
    M = [[Fraction(int(H18[r, c])) for c in range(D)] for r in range(D)]
    for i in range(K):
        for a in range(dB):
            for b in range(dB):
                M[i * dB + a][i * dB + b] += T * int(Gam[a, b])
    return M, B, Gam


def check_block(kind, n, B):
    C = te.casimir_int(n)
    c = casimir_target(kind, n)
    ok_cas = bool((C @ B == c * B).all())
    Gn = te.Gn_int(n)
    # invariance of span(B) under G_n acting on the V-side only for each fixed index block: (G_n)_{ij} = sum_p T_ij^{(p)}
    d = te.R**n
    ok_inv = True
    for i in range(K):
        for j in range(K):
            blk = Gn[i * d : (i + 1) * d, j * d : (j + 1) * d]
            m = sp.Matrix(np.hstack([B, blk @ B]).tolist())
            if m.rank() != B.shape[1]:
                ok_inv = False
    return ok_cas, ok_inv


def exact_residual(cert, target):
    """returns (max |target - sum w v v^T| as Fraction, min weight)."""
    vecs = cert["vectors"]
    D = len(target)
    iu = [(r, c) for r in range(D) for c in range(r, D)]
    # common denominator
    DEN = 1
    for v in vecs:
        DEN = lcm(DEN, Fraction(v["w"]).denominator)
    acc = [0] * len(iu)
    minw = None
    for v in vecs:
        w = Fraction(v["w"])
        minw = w if minw is None or w < minw else minw
        n_i = int(w * DEN)
        vec = [l * x for l in v["lam"] for x in v["x"]]
        for k, (r, c) in enumerate(iu):
            acc[k] += n_i * vec[r] * vec[c]
    worst = Fraction(0)
    for k, (r, c) in enumerate(iu):
        diff = abs(target[r][c] - Fraction(acc[k], DEN))
        if diff > worst:
            worst = diff
    return worst, minw


def verify(job):
    cert = json.load(open(os.path.join(HERE, f"cert_upper_{job}.json")))
    kind, n = cert["kind"], cert["n"]
    T = Fraction(cert["T"])
    target, B, Gam = target_matrix(kind, n, T)
    dB = B.shape[1]
    ok_cas, ok_inv = check_block(kind, n, B)
    shape_ok = all(len(v["lam"]) == 3 and len(v["x"]) == dB for v in cert["vectors"])
    worst, minw = exact_residual(cert, target)
    eps = T / (18 * n)
    print(
        f"{job}: kind={kind} n={n} dB={dB} vectors={len(cert['vectors'])} Casimir ok={ok_cas} invariance ok={ok_inv} "
        f"shapes ok={shape_ok} min weight >= 0: {minw >= 0} | exact max |target - sum| = {float(worst):.3e} "
        f"(exact zero: {worst == 0}) | eps certified = {eps} = {float(eps):.8f}"
    )
    valid = ok_cas and ok_inv and shape_ok and minw >= 0 and worst == 0
    print(f"{job}: CERTIFICATE {'VALID' if valid else 'INVALID'}", flush=True)
    return valid


if __name__ == "__main__":
    jobs = sys.argv[1:] or [
        j
        for j in ("n1", "n2s", "n2a")
        if os.path.exists(os.path.join(HERE, f"cert_upper_{j}.json"))
    ]
    allok = all([verify(j) for j in jobs])
    print("ALL VALID" if allok else "SOME INVALID")
