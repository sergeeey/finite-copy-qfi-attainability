"""Exact verification of a positive (separability) certificate for an irreducible block of G_3 (Tiles model).

Recomputes with the shared tiles_exact.py model construction in exact integer/rational arithmetic (independent of certificate generation, not of the model construction),
  G_B = (I_3 (x) B)^T (18 G_3) (I_3 (x) B),  B = integer basis of one copy of V_lambda  (tiles_exact.block_basis, tiles_exact.Gn_int),
reads cert_pos_<BLOCK>.json (terms: integer vectors m in Z^3, g in Z^d, weight w = w_num / w_den) and checks
  (a) every weight is >= 0,
  (b) G_B == sum_i w_i (m_i (x) g_i)(m_i (x) g_i)^T entrywise, exactly (Fractions).
For BLOCK = 111 (lambda = (1,1,1), d = 1) it checks exactly that the 3 x 3 integer matrix G_B is positive semidefinite (all principal minors >= 0).
Then G^{(lambda)} (congruent to G_B by I (x) M, M invertible) lies in SEP_R.

Usage: python -I verify_cert_pos.py BLOCK     (BLOCK in 300, 210, 111)
"""

import itertools
import json
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_exact as eb  # noqa: E402
import tiles_exact as et  # noqa: E402


def principal_minors_nonneg(M):
    n = len(M)
    import sympy as sp

    A = sp.Matrix(M)
    ok = True
    for r in range(1, n + 1):
        for idx in itertools.combinations(range(n), r):
            sub = A.extract(list(idx), list(idx))
            if sub.det() < 0:
                ok = False
    return ok


def main():
    blk = sys.argv[1]
    lam = {"300": (3, 0, 0), "210": (2, 1, 0), "111": (1, 1, 1)}[blk]
    G3 = et.Gn_int(3)
    B = eb.block_basis(lam)
    d = B.shape[1]
    GB = eb.compress(G3, B)
    D = 3 * d
    print(
        f"block {lam}: dimension d={d} (Weyl dim {eb.weyl_dim(lam)}), G_B is {D}x{D} integer; symmetric: "
        f"{all(GB[i, j] == GB[j, i] for i in range(D) for j in range(D))}"
    )
    # exact invariance check: span(B) is closed under all nine one-body operators E_ab on (C^3)^{(x)3}, and the Casimir acts on it as a scalar
    import sympy as sp

    Bs = sp.Matrix(B.tolist())
    inv_ok = True
    for a in range(3):
        for b in range(3):
            Eab = np.zeros((3, 3), dtype=np.int64)
            Eab[a, b] = 1
            Etot = sum(et.one_body_int(Eab, 3, p) for p in range(3))
            M = sp.Matrix(np.array(Etot, dtype=object).dot(B).tolist())
            if sp.Matrix.hstack(Bs, M).rank() != d:
                inv_ok = False
    C = eb.casimir_int(3)
    cas_ok = sp.Matrix(np.array(C, dtype=object).dot(B).tolist()) == eb.casimir_value(lam) * Bs
    print(
        f"span(B) invariant under all E_ab (rank [B | E_ab B] = {d}): {inv_ok}; Casimir C B = {eb.casimir_value(lam)} B exactly: {cas_ok}"
    )
    if not (inv_ok and cas_ok):
        print("NOT VALID: B is not one invariant irreducible copy")
        return
    if blk == "111":
        ok = principal_minors_nonneg(GB.tolist())
        print("G_B =", GB.tolist())
        print("all principal minors >= 0 (exact):", ok)
        print("VALID" if ok else "NOT VALID")
        return
    with open(f"cert_pos_{blk}.json") as f:
        cert = json.load(f)
    assert tuple(cert["block"]) == lam and cert["d"] == d
    acc = [[Fraction(0)] * D for _ in range(D)]
    nneg = 0
    for t in cert["vectors"]:
        w = Fraction(t["w_num"], t["w_den"])
        if w < 0:
            nneg += 1
        m, g = t["m"], t["g"]
        assert len(m) == 3 and len(g) == d
        v = [m[p // d] * g[p % d] for p in range(D)]
        for p in range(D):
            if v[p] == 0:
                continue
            for q in range(D):
                acc[p][q] += w * v[p] * v[q]
    exact = all(acc[p][q] == GB[p, q] for p in range(D) for q in range(D))
    print(
        f"terms: {len(cert['vectors'])}; negative weights: {nneg}; exact identity G_B == sum w v v^T: {exact}"
    )
    print("VALID" if (exact and nneg == 0) else "NOT VALID")


if __name__ == "__main__":
    main()
