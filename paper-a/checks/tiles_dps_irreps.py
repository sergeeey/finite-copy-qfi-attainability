"""Level-1 DPS for the multiplicity-free blocks G^{(lambda)} (one copy of the irrep V_lambda, dim d_lambda) of G_n, every lambda |- n with <= 3 parts.

Why one copy suffices.  By Schur-Weyl, (C^3)^{(x)n} = sum_lambda V_lambda (x) S_lambda and G_n acts as G^{(lambda)} (x) I_{S_lambda} on the
lambda-isotypic part.  If G^{(lambda)} (x) I is in SEP_R then so is G^{(lambda)} (apply the local compression <s|.|s>); conversely a separable
decomposition of G^{(lambda)} gives one of G^{(lambda)} (x) I.  So G_n in SEP_R iff every G^{(lambda)} is, and G^{(lambda)} is tested on
the d_lambda-dimensional space W_lambda = range(S_lambda) cap E_lambda, with S_lambda the orthogonal projector onto
Sym^{l1} (x) Sym^{l2} (x) Sym^{l3} (slots in consecutive groups) and E_lambda the Casimir eigenspace.  W_lambda is gl_3-invariant, and its
dimension is checked against the Weyl dimension formula, which makes it exactly one copy V_lambda (x) s.

Usage: python -I tiles_dps_irreps.py N [CONTROL_DIM]
"""

import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_dps_sym as tds  # noqa: E402

R = td.R


def partitions(n):
    return [
        (a, b, c)
        for a in range(n, -1, -1)
        for b in range(a + 1)
        for c in range(b + 1)
        if a + b + c == n
    ]


def weyl_dim(l):
    return (l[0] - l[1] + 1) * (l[1] - l[2] + 1) * (l[0] - l[2] + 2) // 2


def casimir_value(l):
    return sum(l[i] * (l[i] + 4 - 2 * (i + 1)) for i in range(3))


def casimir_operator(n):
    Etot = {}
    for a in range(R):
        for b in range(R):
            Eab = np.zeros((R, R))
            Eab[a, b] = 1
            Etot[(a, b)] = sum(td.one_body(Eab, n, p) for p in range(n))
    return sum(Etot[(a, b)] @ Etot[(b, a)] for a in range(R) for b in range(R))


def row_symmetrizer(n, l):
    D = R**n
    groups, s = [], 0
    for li in l:
        groups.append(list(range(s, s + li)))
        s += li
    Id = np.eye(D).reshape([R] * n + [D])
    perms = [list(itertools.permutations(g)) for g in groups]
    acc = np.zeros((D, D))
    cnt = 0
    for choice in itertools.product(*perms):
        order = list(range(n))
        for g, pg in zip(groups, choice):
            for slot, src in zip(g, pg):
                order[slot] = src
        acc += np.transpose(Id, order + [n]).reshape(D, D)
        cnt += 1
    return acc / cnt


def irrep_space(n, l, C):
    D = R**n
    S = row_symmetrizer(n, l)
    c = casimir_value(l)
    A = np.vstack([np.eye(D) - S, C - c * np.eye(D)])
    u, sv, vt = np.linalg.svd(A, full_matrices=True)
    null = vt[(sv > 1e-9).sum() :].T if len(sv) == D else vt[np.sum(sv > 1e-9) :].T
    return null


if __name__ == "__main__":
    n = int(sys.argv[1])
    G1, _ = td.tiles_G1()
    Gn = td.Gn_matrix(G1, n)
    C = casimir_operator(n)
    for l in partitions(n):
        d = weyl_dim(l)
        W = irrep_space(n, l, C)
        ok = W.shape[1] == d
        print(f"n={n} lambda={l}: dim W = {W.shape[1]}, Weyl dim = {d}, match = {ok}", flush=True)
        if not ok:
            continue
        Gb = td.restrict(Gn, W, R**n)
        print(
            f"   imag={np.max(np.abs(Gb.imag)):.1e} trace={np.trace(Gb).real:.4f} minEig={np.linalg.eigvalsh((Gb + Gb.conj().T) / 2)[0]:.2e}",
            flush=True,
        )
        if d == 1:
            print(
                "   d = 1: G^{(lambda)} is a 3x3 PSD matrix on R^3 (x) C^1, always separable (a real PSD matrix is a sum of real rank-ones)",
                flush=True,
            )
            continue
        os.environ["DPS_SOLVER"] = "CLARABEL" if d <= 8 else "SCS"
        print("   DPS:", tds.dps_sym(Gb, d), flush=True)
