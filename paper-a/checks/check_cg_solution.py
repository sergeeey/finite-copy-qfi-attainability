"""Direct check of the column-generation solution saved by sep_cg.py (sep_cg_n<N>.npz): residual ||H - sum_i c_i v_i v_i^T||,
the smallest weight, and how many admissible vectors violate the range condition (|ker^T v|).

Usage: python -I check_cg_solution.py N
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    n = int(sys.argv[1])
    d = np.load(f"sep_cg_n{n}.npz")
    vecs, c, H = d["vecs"], d["c"], d["H"]
    c = c[: len(vecs)]
    S = (vecs.T * c) @ vecs
    res = np.linalg.norm(S - H)
    print(
        f"n={n}: vectors {len(vecs)}, nonzero weights {(c > 1e-14).sum()}, ||H - sum c v v^T||_F = {res:.3e}, ||H||_F = {np.linalg.norm(H):.3e}"
    )
    w, V = np.linalg.eigh(H)
    ker = V[:, w < 1e-9]
    sel = c > 1e-14
    print(
        f"max |ker^T v| over used vectors: {np.max(np.linalg.norm(ker.T @ vecs[sel].T, axis=0)):.2e}; min weight {c[sel].min():.3e}; max {c.max():.3e}"
    )
    # which strata (rank of the used vectors reshaped as m (x) g)
    d_v = vecs.shape[1] // 3
    ranks = []
    for v in vecs[sel]:
        M = v.reshape(3, d_v)
        sv = np.linalg.svd(M, compute_uv=False)
        ranks.append(sv[1] / sv[0])
    print(
        f"max second/first singular value of used vectors reshaped 3 x dV (0 means exact product): {max(ranks):.2e}"
    )


if __name__ == "__main__":
    main()
