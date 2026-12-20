"""Exact checks of the basic facts about the Tiles operator G_1 (Python Fractions / sympy, no floating point).

(a) G_1 is symmetric, its 3x3 blocks T_ij satisfy T_ij = T_ji (hence G_1^{T_index} = G_1, so G_1 is PPT whenever PSD);
(b) G_1 is PSD with rank 4 (kernel = span of the 5 UPB vectors, dimension 5);
(c) J = (1/3) * [tr T_ij]_{ij}  (the QFI matrix for Q = I_3/3) equals (1/54) [[21,3,-6],[3,30,3],[-6,3,21]];
(d) 18*G_1 is an integer matrix.
Run:  python -I verify_basics.py
"""

import os
import sys
from fractions import Fraction

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_exact as te  # noqa: E402

G = te.G1_fraction()
M = sp.Matrix(9, 9, lambda i, j: sp.Rational(G[i][j].numerator, G[i][j].denominator))

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


check("(a1) G_1 symmetric", M == M.T)
blocks = {(i, j): M[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] for i in range(3) for j in range(3)}
check(
    "(a2) blocks T_ij = T_ji",
    all(blocks[(i, j)] == blocks[(j, i)] for i in range(3) for j in range(3)),
)
check(
    "(a3) blocks T_ij are symmetric matrices",
    all(blocks[(i, j)] == blocks[(i, j)].T for i in range(3) for j in range(3)),
)
check("(d) 18*G_1 integer", all((18 * x).q == 1 for x in M))

rank = M.rank()
check(f"(b1) rank G_1 = 4 (got {rank})", rank == 4)
# PSD: all eigenvalues exactly in {0, 1} because G_1 is a projector (I - sum of orthogonal projectors)
check("(b2) G_1^2 = G_1 (orthogonal projector of rank 4, hence PSD)", M * M == M)
check("(b3) trace G_1 = 4", M.trace() == 4)

J = sp.Matrix(3, 3, lambda i, j: blocks[(i, j)].trace() / 3)
J_claimed = sp.Matrix([[21, 3, -6], [3, 30, 3], [-6, 3, 21]]) / 54
check("(c) J = (1/3)[tr T_ij] equals (1/54)[[21,3,-6],[3,30,3],[-6,3,21]]", J == J_claimed)
print("J =", J.tolist())
print("J eigenvalues:", [sp.nsimplify(e) for e in J.eigenvals()])
check(
    "(c2) J positive definite (all leading minors > 0)", all(J[:k, :k].det() > 0 for k in (1, 2, 3))
)

print("ALL BASIC CHECKS PASS" if ok else "SOME CHECK FAILED")
