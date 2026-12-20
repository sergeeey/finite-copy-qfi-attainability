"""Search for an exact rational non-separability certificate (entanglement witness of level-1 DPS type) for G_B = (1 (x) B)^T G_2 (1 (x) B),
B = integer basis of Sym^2(C^3) (6 columns), and save it to cert_n2.npz.  verify_cert_n2.py checks the saved certificate in exact integer arithmetic.

Certificate (all matrices real symmetric, dims: A = 3, B = 6, B' = 6, N = 108):
  W (18x18), X >= 0, Y >= 0 (N x N), Z (N x N) with
      P_sym [ W (x) I_B' - X - Y^{T_B'} - Z + Z^{T_A} ] P_sym  >  0   on the swap-symmetric subspace  (exactly verified),
      <W, G_B> < 0                                                          (exactly verified).
If G_B were in SEP_R (= cone{lambda lambda^T (x) phi phi^dag}), averaging a decomposition gives a real symmetric rho >= 0 supported on the swap-symmetric
subspace with T_B' rho >= 0, T_A rho = rho and Tr_B' rho = G_B, whence 0 <= <X,rho> + <Y,T_B' rho> + 0 + <the symmetric compression>  =  <W, G_B> < 0, contradiction.
Usage: python -I cert_n2.py
"""

import os
import sys

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_tiles as et  # noqa: E402
import tiles_dps_fast as tf  # noqa: E402

DB = 6
N = 3 * DB * DB
GRID = 2**20


def sym_isometry_int(d):
    cols = []
    for i in range(d):
        for j in range(i, d):
            v = np.zeros(d * d)
            if i == j:
                v[i * d + i] = 1
            else:
                v[i * d + j] = 1
                v[j * d + i] = 1
            cols.append(v)
    return np.array(cols).T


if __name__ == "__main__":
    B = et.sym_basis_int(2)
    GB = et.restrict_int(et.Gn_int(2), B).astype(float)
    GB = GB / np.linalg.norm(GB)
    Us = sp.csr_matrix(np.kron(np.eye(3), sym_isometry_int(DB)))  # N x 63

    W = cp.Variable((3 * DB, 3 * DB), symmetric=True)
    X = cp.Variable((N, N), PSD=True)
    Y = cp.Variable((N, N), PSD=True)
    Z = cp.Variable((N, N), symmetric=True)

    def pt(M, axes):
        idx = tf.pt_index([3, DB, DB], axes)
        return cp.reshape(cp.reshape(M, (N * N,), order="C")[idx], (N, N), order="C")

    Wfull = cp.kron(W, np.eye(DB))
    expr = Wfull - X - pt(Y, [2]) - Z + pt(Z, [0])
    Ms = Us.T @ expr @ Us
    margin = 0.01
    cons = [Ms >> margin * np.eye(3 * DB * (DB + 1) // 2), cp.trace(W @ GB) <= -0.5]
    obj = cp.Minimize(
        cp.norm(W, "fro") + 0.1 * (cp.trace(X) + cp.trace(Y)) + 0.01 * cp.norm(Z, "fro")
    )
    prob = cp.Problem(obj, cons)
    prob.solve(solver="CLARABEL")
    print("status", prob.status, "value", prob.value, flush=True)

    def chol_round(M):
        w, V = np.linalg.eigh((M + M.T) / 2)
        w = np.clip(w, 0, None)
        L = V * np.sqrt(w)
        return np.round(L * GRID).astype(np.int64)

    LX = chol_round(X.value)
    LY = chol_round(Y.value)
    Wi = np.round(W.value * GRID).astype(np.int64)
    Wi = (Wi + Wi.T) // 2 if False else Wi
    Zi = np.round(Z.value * GRID).astype(np.int64)
    np.savez("cert_n2.npz", LX=LX, LY=LY, Wi=Wi, Zi=Zi, grid=GRID)
    print("saved cert_n2.npz", flush=True)
