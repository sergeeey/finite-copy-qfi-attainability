"""Exact (rational) check that the full 81 x 81 operator G_3 of the Tiles model is in SEP_R, with no Schur-Weyl step.

G_3 = sum_k c_k u_k u_k^T, c_k >= 0 rational, u_k = lambda_k (x) x_k with rational lambda_k in R^3 and x_k in R^27.
The terms are assembled from the block certificates (cert_pos_300.json, cert_pos_210.json, rational LDL^T of the 3 x 3 block)
and averaged over the six copy permutations; only the final identity is relied upon, and it is compared entry by entry.
Needs numpy, sympy and ../08_TILES_SELF_CONTAINED_PACKAGE.  Usage: python verify_exact_g3.py
"""

import itertools
import json
import os
import sys
from fractions import Fraction
from math import lcm

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE")
sys.path.insert(0, PKG)
import tiles_exact as te  # noqa: E402


def ldl_terms(G):
    """Rational rank-one terms (vector, weight) of a PSD integer matrix."""
    n = len(G)
    A = [[Fraction(int(G[i][j])) for j in range(n)] for i in range(n)]
    out = []
    for k in range(n):
        piv = A[k][k]
        assert piv >= 0, "not positive semidefinite"
        if piv == 0:
            assert all(A[k][j] == 0 for j in range(n)), "not positive semidefinite"
            continue
        col = [A[i][k] / piv for i in range(n)]
        out.append((col, piv))
        for i in range(n):
            for j in range(n):
                A[i][j] -= piv * col[i] * col[j]
    assert all(x == 0 for row in A for x in row)
    return out


def block_terms(name, block, G3int):
    """(list of (m, h, weight) with rational entries) for one sector; h = B (B^T B)^{-1} g in R^27."""
    B = te.block_basis(block)
    BtB = sp.Matrix((B.T.dot(B)).tolist())
    inv = BtB.inv()
    dual = sp.Matrix(B.tolist()) * inv
    dual = [
        [Fraction(int(sp.fraction(v)[0]), int(sp.fraction(v)[1])) for v in dual.row(i)]
        for i in range(dual.rows)
    ]
    if name == "111":
        GB = te.compress(G3int, B)
        raw = [(v, [Fraction(1)], w) for v, w in ldl_terms(GB.tolist())]
    else:
        with open(os.path.join(PKG, f"cert_pos_{name}.json")) as f:
            cert = json.load(f)
        raw = [
            (
                [Fraction(a) for a in t["m"]],
                [Fraction(b) for b in t["g"]],
                Fraction(t["w_num"], t["w_den"]),
            )
            for t in cert["vectors"]
        ]
    assert all(w >= 0 for _, _, w in raw)
    return [
        (m, [sum(row[j] * g[j] for j in range(len(g))) for row in dual], w)
        for m, g, w in raw
        if w > 0
    ]


def main():
    G3int = te.Gn_int(3)
    idx = np.arange(27).reshape(3, 3, 3)
    perms = []
    for p in itertools.permutations(range(3)):
        src = idx.transpose(p).ravel()
        perms.append(np.concatenate([i * 27 + src for i in range(3)]))
    total = np.zeros((81, 81), dtype=object)
    total[:] = Fraction(0)
    count = 0
    for name, block, mult in (("300", (3, 0, 0), 1), ("210", (2, 1, 0), 2), ("111", (1, 1, 1), 1)):
        terms = block_terms(name, block, G3int)
        count += len(terms)
        acc = np.zeros((81, 81), dtype=object)
        dens = []
        vecs = []
        for m, h, w in terms:
            u = [a * b for a in m for b in h]
            d = lcm(*[x.denominator for x in u])
            ui = np.array([int(x * d) for x in u], dtype=object)
            vecs.append((ui, w / (d * d)))
            dens.append((w / (d * d)).denominator)
        common = lcm(*dens)
        for ui, c in vecs:
            nz = np.nonzero(ui)[0]
            acc[np.ix_(nz, nz)] += int(c * common) * np.outer(ui[nz], ui[nz])
        sector = sum(acc[np.ix_(p, p)] for p in perms)
        total += sector * Fraction(mult, 6 * common)
        print(f"sector {block}: {len(terms)} terms with positive weight")
    # sum_k c_k u_k u_k^T = 18 G_3 / 18 ; compare with the integer operator 18 G_3
    exact = all(total[i, j] == int(G3int[i, j]) for i in range(81) for j in range(81))
    print(
        f"block terms: {count}; after the six permutations: {6 * count}; 81 x 81 identity exact: {exact}"
    )

    # negative control: the same sum without the permutation average must NOT reproduce G_3
    wrong = np.zeros((81, 81), dtype=object)
    wrong[:] = Fraction(0)
    for name, block, mult in (("300", (3, 0, 0), 1), ("210", (2, 1, 0), 2), ("111", (1, 1, 1), 1)):
        for m, h, w in block_terms(name, block, G3int):
            u = np.array([a * b for a in m for b in h], dtype=object)
            nz = np.nonzero(u)[0]
            wrong[np.ix_(nz, nz)] += w * mult * np.outer(u[nz], u[nz])
    control = all(wrong[i, j] == int(G3int[i, j]) for i in range(81) for j in range(81))
    print(f"negative control (no permutation average) reproduces G_3: {control}")
    print("VALID" if exact and not control else "NOT VALID")


if __name__ == "__main__":
    main()
