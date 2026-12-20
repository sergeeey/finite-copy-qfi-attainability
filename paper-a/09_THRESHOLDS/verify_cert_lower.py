"""Exact verifier (Python integers, no floating point) for cert_lower_<job>.json: shifted block H(T) = 18*B^T G_n B + T*(I_3 (x) Gamma) is not in SEP_R.
Checks (i) <W, H(T)> < 0 and (ii) Us^T [W (x) I - X - Y^{T_B'} - Z + Z^{T_A}] Us positive definite (Bareiss, all leading minors > 0), X = L_X L_X^T, Y = L_Y L_Y^T.
Proof of the implication: package 08 (verify_cert_n2.py docstring, cert_n2.py).  Usage: python verify_cert_lower.py [job ...]"""

import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_cert_upper as vc  # noqa: E402

te = vc.te


def pt_perm(d, axes):
    N = 3 * d * d
    dims = [3, d, d]
    perm = np.zeros(N * N, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            si, sj = [], []
            x, y = i, j
            for dm in reversed(dims):
                si.append(x % dm)
                x //= dm
                sj.append(y % dm)
                y //= dm
            si, sj = si[::-1], sj[::-1]
            for ax in axes:
                si[ax], sj[ax] = sj[ax], si[ax]
            perm[i * N + j] = ((si[0] * d + si[1]) * d + si[2]) * N + (
                (sj[0] * d + sj[1]) * d + sj[2]
            )
    return perm


def sym_iso(d):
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


def verify_file(path):
    c = json.load(open(path))
    kind, n = c["kind"], c["n"]
    T = Fraction(c["T"])
    H, B, Gam = vc.target_matrix(kind, n, T)
    d = B.shape[1]
    D = 3 * d
    N = 3 * d * d
    grid, den = c["grid"], c["den"]
    obj = lambda a: np.array(a, dtype=object)  # noqa: E731
    Hint = obj([[int(x * den) for x in r] for r in H])
    assert all(Fraction(int(Hint[i, j]), den) == H[i][j] for i in range(D) for j in range(D))
    Wo, LX, LY, Zo = obj(c["W"]), obj(c["LX"]), obj(c["LY"]), obj(c["Z"])
    ip = int(np.sum(Wo * Hint))
    Xo = LX.dot(LX.T)
    Yo = LY.dot(LY.T)
    Yt = Yo.reshape(-1)[pt_perm(d, [2])].reshape(N, N)
    Zt = Zo.reshape(-1)[pt_perm(d, [0])].reshape(N, N)
    WI = np.kron(Wo, obj(np.eye(d, dtype=np.int64)))
    full = WI * grid - Xo - Yt - Zo * grid + Zt * grid
    Us = obj(np.kron(np.eye(3, dtype=np.int64), sym_iso(d).astype(np.int64)))
    Ms = Us.T.dot(full).dot(Us)
    sym = all(Ms[i, j] == Ms[j, i] for i in range(Ms.shape[0]) for j in range(Ms.shape[1]))
    pd, k = te.bareiss_positive_definite(Ms.tolist())
    eps = Fraction(c["eps_lower"])
    # M does not depend on H and <W,H(T)> = f0 + T*slope is affine, so the same witness certifies every T below the exact root
    H0 = vc.target_matrix(kind, n, Fraction(0))[0]
    H1 = vc.target_matrix(kind, n, Fraction(1))[0]
    f0 = sum((c["W"][i][j] * H0[i][j] for i in range(D) for j in range(D)), Fraction(0))
    slope = sum(
        (c["W"][i][j] * (H1[i][j] - H0[i][j]) for i in range(D) for j in range(D)), Fraction(0)
    )
    eps0 = -f0 / slope / (18 * n) if slope > 0 else Fraction(0)
    ok = sym and pd and ip < 0 and slope > 0 and eps < eps0
    print(
        f"{c['job']}: <W,H(T)>*den*grid = {float(ip):.4e} (negative: {ip < 0}), M symmetric={sym}, M positive definite (exact)={pd}, order {k}/{Ms.shape[0]} | "
        f"slope>0: {slope > 0} | {'certified nonseparable for every 0 <= eps < eps0' if ok else 'UNCERTIFIED: affine root eps0'} = {eps0} (approx. {float(eps0):.15f})"
    )
    print(f"{c['job']}: LOWER CERTIFICATE {'VALID' if ok else 'INVALID'}", flush=True)
    return ok


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["n1", "n2s"]
    for j in jobs:
        p = os.path.join(HERE, f"cert_lower_{j}.json")
        if os.path.exists(p):
            verify_file(p)
