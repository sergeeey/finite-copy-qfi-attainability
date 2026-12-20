"""Stability of the threshold n_min = 3 under G_eps = G + eps * I  (exact rational arithmetic).

Setting.  G_{1,eps} = G_1 + eps I_9, i.e. every block T_ij gets + eps delta_ij I_3.  Then (one-body sum, n copies)
    G_{n,eps} = G_n + n * eps * I      (I = identity on R^3 (x) (C^3)^{(x)n}),
and the compression to a block basis B gives  G_B^eps = G_B + n eps (I_3 (x) B^T B).
Scaling: 18 * G_{n,eps} is integer when 18 eps = eps_num is an integer.

(1) n = 3 is stable for EVERY eps >= 0:  I (x) B^T B = sum_{i,a} e_i e_i^T (x) (B^T e_a)(B^T e_a)^T lies in SEP_R (real index vector, real V-vector),
    SEP_R is a convex cone, G_B in SEP_R  =>  G_B + eps(...) in SEP_R.   [proof, no computation needed]
(2) n = 2 stays NOT attainable for 0 <= eps < eps*, with eps* computed here from the exact witness W of cert_n2.npz:
    the witness certificate shows <W, X> >= 0 for every X that passes the level-1 DPS-type relaxation (hence for every X in SEP_R); it does not depend on G.
    So <W, G_B^eps> < 0 implies G_B^eps not in SEP_R.  <W, G_B^eps> is affine in eps:  ip0 + n * eps_num * q,  q = <W, I_3 (x) B^T B>.
(3) The inequality is re-checked directly (exact integers) at the integer eps_num values 0 and floor(threshold) (when >= 1).
Usage: python -I stability_eps.py       (needs cert_n2.npz in the same folder; run verify_cert_n2.py first to validate the witness)
"""

import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_exact as te  # noqa: E402

d = np.load("cert_n2.npz", allow_pickle=False)
Wi = np.array(d["Wi"], dtype=object)  # integer, scaled by grid
grid = int(d["grid"])
B = te.sym_basis_int(2)
n = 2

G18 = np.array(te.restrict_int(te.Gn_int(n), B), dtype=object)
IB = np.array(np.kron(np.eye(3, dtype=np.int64), B.T @ B), dtype=object)

ip0 = int(np.sum(Wi * G18))
q = int(np.sum(Wi * IB))
print("grid =", grid)
print("<W, 18 G_B>  (scaled by grid) =", ip0, " negative:", ip0 < 0)
print("q = <W, I (x) B^T B> (scaled by grid) =", q)

if q <= 0:
    print("q <= 0: <W, G_B^eps> stays negative for every eps >= 0")
    thr_num = None
else:
    thr_num = Fraction(
        -ip0, n * q
    )  # eps_num threshold: ip0 + n*eps_num*q < 0  <=>  eps_num < -ip0/(n q)
    print("eps_num* = -ip0 / (n q) =", thr_num, "=", float(thr_num))
    print("eps*     = eps_num*/18  =", thr_num / 18, "=", float(thr_num / 18))
    print(
        "(<W, G_B^eps> < 0 exactly for 0 <= eps < eps*; W is a valid witness independently of eps.)"
    )

# direct integer re-check at eps_num = 0 and eps_num = floor(threshold)
tests = [0]
if thr_num is not None and thr_num >= 1:
    tests.append(
        int(thr_num)
    )  # floor, strictly below the threshold unless the threshold is an integer
for en in tests:
    Gen = np.array(te.restrict_int(te.Gn_int(n, eps_num=en), B), dtype=object)
    val = int(np.sum(Wi * Gen))
    strict = thr_num is None or Fraction(en) < thr_num
    print(
        f"eps_num = {en} (eps = {Fraction(en, 18)}): <W, G_B^eps> * grid = {val}; negative = {val < 0}; below threshold = {strict}"
    )
    assert (val < 0) == strict or thr_num is None

# interpretation in terms of eps
print(
    "Summary: n_min(eps) = 3 for 0 <= eps < eps*  (n=3 positive for all eps >= 0 by (1); n=2 negative for eps < eps* by (2); n=1 is excluded because"
)
print(
    "         attainability is an up-set in n (Lemma 10), so non-attainability at n=2 implies non-attainability at n=1)."
)
