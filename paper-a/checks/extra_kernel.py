"""Identify the sixth kernel vector of the symmetric block H = G^{(n,0,0)} of the Tiles model (n >= 2), beyond k_s = mu_s (x) w_s^n.

Prints, for n = 2, 3: the kernel dimension, the component of the kernel orthogonal to span{k_s} as a 3 x dimV matrix K6
(rows = index coordinate, columns = Sym^n occupation basis), its singular values, and the same vector written in the full tensor space
as a 3 x 3 x ... array summary (index x slot-1 x ... ) via its slot-contraction ranks.

Usage: python -I extra_kernel.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_sym_series as ss  # noqa: E402


def main():
    np.set_printoptions(precision=5, suppress=True, linewidth=160)
    G1, psi = td.tiles_G1()
    mus, ws = [], []
    for p in psi:
        u, s, vt = np.linalg.svd(p.reshape(3, 3))
        mus.append(u[:, 0] * np.sqrt(s[0]))
        ws.append(vt[0] * np.sqrt(s[0]))
    for n in (2, 3):
        Q = ss.sym_basis(n)
        dV = Q.shape[1]
        H = td.restrict(td.Gn_matrix(G1, n), Q, 3**n)
        H = (H + H.T) / 2
        w, V = np.linalg.eigh(H)
        ker = V[:, w < 1e-9]
        ks = []
        for m, wv in zip(mus, ws):
            t = wv
            for _ in range(n - 1):
                t = np.kron(t, wv)
            ks.append(np.kron(m, Q.T @ t))
        Km = np.array(ks).T
        # remove the span of the k_s from the kernel
        q, _ = np.linalg.qr(Km)
        rest = ker - q @ (q.T @ ker)
        u, s, vt = np.linalg.svd(rest, full_matrices=False)
        print(
            f"n={n}: kernel dim {ker.shape[1]}, singular values of kernel part orthogonal to span k_s: {s}"
        )
        k6 = u[:, 0]
        K6 = k6.reshape(3, dV)
        print("K6 (3 x dimV) =")
        print(K6)
        print("singular values of K6:", np.linalg.svd(K6, compute_uv=False))
        # full-tensor version: embed into (C^3)^{(x) n} via Q
        full = (
            np.einsum("ia,ja->ij", K6, Q.T.reshape(dV, 3**n) if False else np.zeros((3, 1)))
            if False
            else None
        )
        F = (K6 @ Q.T).reshape([3] + [3] * n)
        # unfold ranks: index vs rest, slot1 vs rest, ...
        for ax in range(n + 1):
            M = np.moveaxis(F, ax, 0).reshape(3, -1)
            print(f"   axis {ax} unfolding singular values:", np.linalg.svd(M, compute_uv=False))
        # is it of the form sum_c a_c (x) b_c^{(x) n}? print the first nonzero entries
        idx = np.argwhere(np.abs(F) > 1e-9)
        print("   nonzero entries (index; slots):", len(idx))
        for t in idx[:30]:
            print("    ", tuple(t), round(F[tuple(t)], 5))


if __name__ == "__main__":
    main()
