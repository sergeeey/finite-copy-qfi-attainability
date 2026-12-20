"""Part B of STEP3_AND_THETA_2026-12-16.md applied to the E.5 model (blocks copied from checks/dd_check.py, Eq. (249)).

Exact: common real zeros of the entries of [T_i(th), T_j(th)]. Numeric: P_S [L_i, L_j] P_S of the orbit
U = exp(i sum th_k K_k), K_KS = A/(2i), Q = I/3, against (1/12)[T_i(th), T_j(th)].
"""

import itertools

import numpy as np
import sympy as sp
from scipy.linalg import expm

s2, s23 = sp.sqrt(2), sp.sqrt(sp.Rational(2, 3))
h = 1 / s2
B = [
    sp.Matrix([[1, 0, 0, 0, 0, 0, 0], [0, h, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, s2, s23]]),
    sp.Matrix([[0, s2, s23, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, h, 0, 0, 0]]),
    sp.Matrix([[0, 0, 0, 0, 0, h, 0], [0, 0, 0, s2, s23, 0, 0], [1, 0, 0, 0, 0, 0, 0]]),
]
T = [[sp.simplify(B[i] * B[j].T) for j in range(3)] for i in range(3)]
print("blocks symmetric:", all(T[i][j] == T[j][i] for i in range(3) for j in range(3)))
th = sp.symbols("a b c", real=True)
Tt = [sum((th[k] * T[i][k] for k in range(3)), sp.zeros(3)) for i in range(3)]
eqs = []
for i, j in ((0, 1), (0, 2), (1, 2)):
    C = (Tt[i] * Tt[j] - Tt[j] * Tt[i]).applyfunc(sp.expand)
    ent = [sp.factor(C[r, s]) for r, s in ((0, 1), (0, 2), (1, 2))]
    print("[T_%d,T_%d]:" % (i, j), ent)
    eqs += [e for e in ent if e != 0]
gb = sp.groebner(eqs, *th)
print("Groebner basis:", gb.exprs)
print("zero-dimensional (only th=0, since homogeneous):", gb.is_zero_dimensional)

An = [np.array(b.T.evalf(), float) for b in B]
Tn = [[np.array(T[i][j].evalf(), float) for j in range(3)] for i in range(3)]


def gen(A):
    X = np.zeros((10, 10))
    X[3:, :3] = A / 2
    X[:3, 3:] = -A.T / 2
    return X


X = [gen(a) for a in An]


def commutators(t):
    Xt = sum(v * x for v, x in zip(t, X))
    U = expm(Xt)
    W = []
    for x in X:  # exact derivative from the block-triangular exponential
        big = np.block([[Xt, x], [np.zeros((10, 10)), Xt]])
        W.append(U.T @ expm(big)[:10, 10:])
    L = [2 * w[3:, :3] for w in W]  # Q = I/3: L_SS = 0
    return {(i, j): L[i].T @ L[j] - L[j].T @ L[i] for i, j in itertools.combinations(range(3), 2)}


v = np.random.default_rng(3).normal(size=3)
v /= np.linalg.norm(v)
for eps in (0.2, 0.1, 0.05):
    t = eps * v
    Ti = [sum(t[k] * Tn[i][k] for k in range(3)) for i in range(3)]
    C = commutators(t)
    P = {(i, j): (Ti[i] @ Ti[j] - Ti[j] @ Ti[i]) / 12 for i, j in C}
    num = sum(np.linalg.norm(C[k] - P[k]) ** 2 for k in C) ** 0.5
    den = sum(np.linalg.norm(P[k]) ** 2 for k in C) ** 0.5
    print("|th|=%.2f |predicted|=%.3e rel.err=%.2e" % (eps, den, num / den))
print("DONE")
