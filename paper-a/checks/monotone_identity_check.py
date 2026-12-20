"""Numerical check of n * G_{n+1} = sum_k embed_{except k}(G_n) (identity on the omitted copy) for the Tiles model, n = 1, 2 (and a random
symmetric-block family), which gives: G_n in SEP_R  =>  G_{n+1} in SEP_R  (embedding with the identity keeps separability).
Usage: python -I monotone_identity_check.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402

K, R = td.K, td.R


def embed_except(Gn, n, k):
    """Gn acts on A (x) V^n (index dim 3 first, then n copies); return operator on A (x) V^{n+1} acting as Gn on copies != k, identity on copy k."""
    d = R ** (n + 1)
    dn = R**n
    # reshape Gn into tensor with indices (a, v1..vn ; a', v1'..vn')
    T = Gn.reshape([K] + [R] * n + [K] + [R] * n)
    I = np.eye(R)
    # build via einsum: insert identity on copy k
    # permutation: place identity on axis k (0-based among copies) of both row and column groups
    # explicit construction through kron of identity then permutation of copy axes
    X = np.kron(Gn, I)  # copies: original n copies, then new copy last (identity)
    X = X.reshape([K] + [R] * (n + 1) + [K] + [R] * (n + 1))
    # move last copy axis to position k on both sides
    order_row = [0] + [1 + i for i in range(n + 1)]
    perm_copies = list(range(n))
    perm_copies.insert(k, n)  # new copy sits at slot k
    # axes of X: row: 0 (A), 1..n+1 (copies), col: n+2 (A), n+3..2n+3
    row_axes = [0] + [1 + c for c in perm_copies]
    col_axes = [n + 2] + [n + 3 + c for c in perm_copies]
    # we want result[a, s_0..s_n ; a', t_0..t_n] with slot j holding original copy perm_copies[j]
    # np.transpose uses new axis i <- old axis order[i]
    Y = np.transpose(X, row_axes + col_axes)
    return Y.reshape(K * d, K * d)


def check(G1, n):
    Gn = td.Gn_matrix(G1, n)
    Gn1 = td.Gn_matrix(G1, n + 1)
    S = sum(embed_except(Gn, n, k) for k in range(n + 1))
    return float(np.max(np.abs(n * Gn1 - S)))


if __name__ == "__main__":
    G1, _ = td.tiles_G1()
    for n in (1, 2):
        print(f"Tiles n={n}: max|n G_(n+1) - sum_k embed_k(G_n)| = {check(G1, n):.3e}")
    rng = np.random.default_rng(0)
    M = rng.normal(size=(5, 9))
    Gr = M.T @ M
    print("random PSD 9x9 family n=2:", check(Gr, 2))
