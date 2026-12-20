"""Exact (integer) construction of the Tiles-model Gram operators, shared by the certificate scripts.

18 * G_1 is an integer matrix.  Everything below returns integer numpy arrays (dtype=object when large) equal to 18 * (operator).
Scaling an operator by a positive constant does not change separability.
"""

import itertools
from fractions import Fraction

import numpy as np

K = 3
R = 3

# direction vectors (a, b) of the five real product vectors psi_s = a (x) b (unnormalised)
UPB = [
    ((1, 0, 0), (1, -1, 0)),
    ((1, -1, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, -1)),
    ((0, 1, -1), (1, 0, 0)),
    ((1, 1, 1), (1, 1, 1)),
]


def projector(v):
    n2 = sum(x * x for x in v)
    return [[Fraction(v[i] * v[j], n2) for j in range(3)] for i in range(3)]


def G1_int():
    """18 * G_1 = 18 * (I_9 - sum_s |psi_s><psi_s|), index ordering (i, a) -> 3 i + a, i = index factor, a = V factor."""
    G = [[Fraction(0)] * 9 for _ in range(9)]
    for i in range(9):
        G[i][i] += 1
    for a, b in UPB:
        Pa, Pb = projector(a), projector(b)
        for i1 in range(3):
            for a1 in range(3):
                for i2 in range(3):
                    for a2 in range(3):
                        G[3 * i1 + a1][3 * i2 + a2] -= Pa[i1][i2] * Pb[a1][a2]
    out = np.zeros((9, 9), dtype=np.int64)
    for i in range(9):
        for j in range(9):
            v = 18 * G[i][j]
            assert v.denominator == 1
            out[i, j] = int(v)
    return out


def one_body_int(T, n, p):
    ops = [np.eye(R, dtype=np.int64)] * n
    ops = list(ops)
    ops[p] = T
    out = np.array([[1]], dtype=np.int64)
    for x in ops:
        out = np.kron(out, x)
    return out


def Gn_int(n):
    """18 * G_n on A (x) V^{(x) n} (integer, int64)."""
    G1 = G1_int()
    d = R**n
    G = np.zeros((K * d, K * d), dtype=np.int64)
    for i in range(K):
        for j in range(K):
            T = G1[i * R : (i + 1) * R, j * R : (j + 1) * R]
            S = sum(one_body_int(T, n, p) for p in range(n))
            G[i * d : (i + 1) * d, j * d : (j + 1) * d] = S
    return G


def sym_basis_int(n):
    """integer (unnormalised) basis of Sym^n(C^3) inside (C^3)^{(x)n}: columns = orbit sums of occupation patterns."""
    d = R**n
    cols = []
    for occ in itertools.product(range(n + 1), repeat=3):
        if sum(occ) != n:
            continue
        pattern = [0] * occ[0] + [1] * occ[1] + [2] * occ[2]
        v = np.zeros(d, dtype=np.int64)
        for t in set(itertools.permutations(pattern)):
            k = 0
            for x in t:
                k = k * 3 + x
            v[k] = 1
        cols.append(v)
    return np.array(cols).T  # d x dim_sym


def restrict_int(G, B):
    """(I_K (x) B)^T G (I_K (x) B), integer."""
    M = np.kron(np.eye(K, dtype=np.int64), B)
    return M.T @ G @ M
