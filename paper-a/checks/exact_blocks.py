"""Exact (integer / rational) one-copy irreducible blocks of the n-copy Gram operator G_n of the Tiles model, n = 3.

block_basis(lam): integer basis (columns, 3^n x d) of W_lam = range(S_lam) cap Casimir-eigenspace(lam) inside (Q^3)^{(x)n}, computed by exact rational
nullspace (sympy).  W_lam is one copy of the gl_3-irrep V_lam (dimension checked against the Weyl formula).
compress(Gn, B): (I_3 (x) B)^T Gn (I_3 (x) B) as an integer matrix (Python ints).  Since W_lam is invariant under d rho(T_ij), this block is
congruent (by I (x) M, M invertible) to G^{(lam)}, hence separable in SEP_R iff G^{(lam)} is.
"""

import itertools
from math import lcm

import numpy as np
import sympy as sp

import exact_tiles as et

R = 3


def weyl_dim(l):
    return (l[0] - l[1] + 1) * (l[1] - l[2] + 1) * (l[0] - l[2] + 2) // 2


def casimir_value(l):
    return sum(l[i] * (l[i] + 4 - 2 * (i + 1)) for i in range(3))


def casimir_int(n):
    D = R**n
    Etot = {}
    for a in range(R):
        for b in range(R):
            Eab = np.zeros((R, R), dtype=np.int64)
            Eab[a, b] = 1
            Etot[(a, b)] = sum(et.one_body_int(Eab, n, p) for p in range(n))
    return sum(Etot[(a, b)] @ Etot[(b, a)] for a in range(R) for b in range(R))


def row_sym_sum(n, l):
    """integer matrix  sum over row-group permutations (cnt = number of terms returned separately)."""
    D = R**n
    groups, s = [], 0
    for li in l:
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
    return np.array(cols, dtype=object).T  # D x d, Python ints


def compress(Gn, B):
    d = B.shape[1]
    K = Gn.shape[0] // B.shape[0]
    M = np.kron(np.eye(K, dtype=np.int64).astype(object), B)
    Go = np.array(Gn, dtype=object)
    return M.T.dot(Go).dot(M)
