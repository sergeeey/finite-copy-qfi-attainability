"""Exact verification (Python integers only, no floating point) of the certificate in cert_n2.npz for G_B = (1 (x) B)^T G_2 (1 (x) B), B = Sym^2 basis.
Prints OK if (i) <W,G_B> < 0 and (ii) the 63 x 63 integer matrix M = Us^T [W (x) I - X - Y^{T_B'} - Z + Z^{T_A}] Us is positive definite (Sylvester: all leading
principal minors > 0, fraction-free Bareiss elimination), with X = L_X L_X^T, Y = L_Y L_Y^T (hence PSD by construction), all scaled by powers of 2.
Usage (from the folder containing cert_n2.npz): python -I verify_cert_n2.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_exact as et  # noqa: E402

DB = 6
N = 3 * DB * DB


def pt_perm(axes):
    """flat index permutation implementing the partial transpose of an N x N matrix on dims [3, DB, DB]."""
    dims = [3, DB, DB]
    perm = np.zeros(N * N, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            si, sj = [], []
            x, y = i, j
            for d in reversed(dims):
                si.append(x % d)
                x //= d
                sj.append(y % d)
                y //= d
            si, sj = si[::-1], sj[::-1]
            for ax in axes:
                si[ax], sj[ax] = sj[ax], si[ax]
            i2 = (si[0] * DB + si[1]) * DB + si[2]
            j2 = (sj[0] * DB + sj[1]) * DB + sj[2]
            perm[i * N + j] = i2 * N + j2
    return perm


def bareiss_positive_definite(M):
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


if __name__ == "__main__":
    d = np.load("cert_n2.npz", allow_pickle=False)
    LX, LY, Wi, Zi, grid = d["LX"], d["LY"], d["Wi"], d["Zi"], int(d["grid"])
    obj = lambda a: np.array(a, dtype=object)  # noqa: E731
    B = et.sym_basis_int(2)
    GB = obj(et.restrict_int(et.Gn_int(2), B))
    Wo = obj(Wi)
    # (i) <W, G_B> (scaled positive constants 18 * grid)
    ip = int(np.sum(Wo * GB))
    print("<W,G_B> * 18 * grid =", ip, "negative:", ip < 0)
    # (ii) M * grid^2
    LXo, LYo, Zo = obj(LX), obj(LY), obj(Zi)
    Xo = LXo.dot(LXo.T)  # grid^2 scale
    Yo = LYo.dot(LYo.T)
    Yt = Yo.reshape(-1)[pt_perm([2])].reshape(N, N)
    Zt = Zo.reshape(-1)[pt_perm([0])].reshape(N, N)
    WI = np.kron(Wo, obj(np.eye(DB, dtype=np.int64)))
    full = WI * grid - Xo - Yt - Zo * grid + Zt * grid
    Sy = []
    for i in range(DB):
        for j in range(i, DB):
            v = np.zeros(DB * DB, dtype=np.int64)
            if i == j:
                v[i * DB + i] = 1
            else:
                v[i * DB + j] = 1
                v[j * DB + i] = 1
            Sy.append(v)
    S = np.array(Sy).T
    Us = obj(np.kron(np.eye(3, dtype=np.int64), S))
    Ms = Us.T.dot(full).dot(Us)
    assert all(Ms[i, j] == Ms[j, i] for i in range(Ms.shape[0]) for j in range(Ms.shape[1])), (
        "M not symmetric"
    )
    ok, k = bareiss_positive_definite(Ms.tolist())
    print("M positive definite (exact):", ok, "(checked up to order", k, ")")
    print("CERTIFICATE VALID" if (ip < 0 and ok) else "CERTIFICATE NOT VALID")
