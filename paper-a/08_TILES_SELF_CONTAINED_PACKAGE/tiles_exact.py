"""Exact construction of the Tiles-model Gram operators and of one copy of each irreducible block of G_3.  Self-contained: needs only numpy and sympy.

Conventions.  Index (i, a) -> 3*i + a, i = parameter ("index") factor, a = first copy of V = C^3.  G_n acts on R^3 (x) (C^3)^{(x)n}.
G_1 = I_9 - sum_s |psi_s><psi_s|, psi_s = (unit) product of the two directions listed in UPB; 18*G_1 is an integer matrix.
G_n = sum_{i,j} |i><j| (x) sum_{p=1..n} T_ij^{(p)},  T_ij = 3 x 3 block (i, j) of G_1  (T^{(p)} acts on copy p).
Scaling by a positive constant does not change membership in SEP_R, so everything below is 18 * (operator), exact integers.
"""

import itertools
from fractions import Fraction
from math import lcm

import numpy as np
import sympy as sp

K = 3
R = 3

# the five real product vectors of the Tiles unextendible product basis (Bennett et al., PRL 82, 5385), as (index-side, V-side) directions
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


def G1_fraction():
    """G_1 as a 9 x 9 matrix of Fractions."""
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
    return G


def G1_int():
    G = G1_fraction()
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


def Gn_int(n, G1=None, eps_num=0):
    """18 * G_n (+ eps_num * n * I when eps_num != 0; this is 18 * (G_n + n*eps*I) with 18*eps = eps_num)."""
    if G1 is None:
        G1 = G1_int()
    d = R**n
    G = np.zeros((K * d, K * d), dtype=np.int64)
    for i in range(K):
        for j in range(K):
            T = G1[i * R : (i + 1) * R, j * R : (j + 1) * R]
            S = sum(one_body_int(T, n, p) for p in range(n))
            G[i * d : (i + 1) * d, j * d : (j + 1) * d] = S
    if eps_num:
        G = G + n * eps_num * np.eye(K * d, dtype=np.int64)
    return G


def sym_basis_int(n):
    """integer (unnormalised) basis of Sym^n(C^3) inside (C^3)^{(x)n}: orbit sums of occupation patterns."""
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
    return np.array(cols).T


def restrict_int(G, B):
    """(I_3 (x) B)^T G (I_3 (x) B), integer."""
    M = np.kron(np.eye(K, dtype=np.int64), B)
    return M.T @ G @ M


# ---------------- irreducible blocks of G_3 (Schur-Weyl) ----------------


def weyl_dim(lam):
    return (lam[0] - lam[1] + 1) * (lam[1] - lam[2] + 1) * (lam[0] - lam[2] + 2) // 2


def casimir_value(lam):
    return sum(lam[i] * (lam[i] + 4 - 2 * (i + 1)) for i in range(3))


def casimir_int(n):
    D = R**n
    Etot = {}
    for a in range(R):
        for b in range(R):
            Eab = np.zeros((R, R), dtype=np.int64)
            Eab[a, b] = 1
            Etot[(a, b)] = sum(one_body_int(Eab, n, p) for p in range(n))
    return sum(Etot[(a, b)] @ Etot[(b, a)] for a in range(R) for b in range(R))


def row_sym_sum(n, lam):
    D = R**n
    groups, s = [], 0
    for li in lam:
        groups.append(list(range(s, s + li)))
        s += li
    Id = np.eye(D, dtype=np.int64).reshape([R] * n + [D])
    perms = [list(itertools.permutations(g)) for g in groups]
    acc = np.zeros((D, D), dtype=np.int64)
    cnt = 0
    for choice in itertools.product(*perms):
        order = list(range(n))
        for g, pg in zip(groups, choice):
            for slot, src in zip(g, pg):
                order[slot] = src
        acc += np.transpose(Id, order + [n]).reshape(D, D)
        cnt += 1
    return acc, cnt


def block_basis(lam):
    """integer basis (3^n x d, Python ints) of W_lam = range(row symmetriser of lam) cap {Casimir = c(lam)}: one copy of the gl_3-irrep V_lam."""
    n = sum(lam)
    D = R**n
    Ssum, cnt = row_sym_sum(n, lam)
    C = casimir_int(n)
    c = casimir_value(lam)
    A = np.vstack([cnt * np.eye(D, dtype=np.int64) - Ssum, C - c * np.eye(D, dtype=np.int64)])
    ns = sp.Matrix(A.tolist()).nullspace()
    assert len(ns) == weyl_dim(lam), (len(ns), weyl_dim(lam))
    cols = []
    for v in ns:
        den = 1
        for x in v:
            den = lcm(den, int(sp.fraction(x)[1]))
        cols.append([int(x * den) for x in v])
    return np.array(cols, dtype=object).T


def compress(Gn, B):
    K_ = Gn.shape[0] // B.shape[0]
    M = np.kron(np.eye(K_, dtype=np.int64).astype(object), B)
    return M.T.dot(np.array(Gn, dtype=object)).dot(M)


def bareiss_positive_definite(M):
    """True iff all leading principal minors of the integer matrix M are > 0 (fraction-free Bareiss elimination)."""
    n = len(M)
    A = [[int(M[i][j]) for j in range(n)] for i in range(n)]
    prev = 1
    for k in range(n):
        if A[k][k] <= 0:
            return False, k
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return True, n
