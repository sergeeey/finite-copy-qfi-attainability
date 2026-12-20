"""Faster version of tiles_dps.py: partial transposes are built by integer indexing of vec(rho) instead of
cp.partial_transpose (which is very slow to compile for dimension >= 100).  Same model, same level-1 DPS test.

Usage: python -I tiles_dps_fast.py NMAX [MAXDIM_V]
"""

import os
import sys
import time

import cvxpy as cp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402

K = td.K


def pt_index(dims, axes):
    N = int(np.prod(dims))
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    def split(x):
        out = []
        for d in reversed(dims):
            out.append(x % d)
            x = x // d
        return list(reversed(out))

    si, sj = split(ii), split(jj)
    for ax in axes:
        si[ax], sj[ax] = sj[ax], si[ax]
    i2 = np.zeros_like(ii)
    j2 = np.zeros_like(jj)
    for k, d in enumerate(dims):
        i2 = i2 * d + si[k]
        j2 = j2 * d + sj[k]
    return (i2 * N + j2).reshape(-1)


def dps_pmin_fast(G, dB, solver="CLARABEL", eps=1e-6):
    N = K * dB * dB
    dims = [K, dB, dB]
    rho = cp.Variable((N, N), hermitian=True)
    p = cp.Variable()
    # swap B <-> B' as an index permutation sigma on basis labels; rho == rho[sigma, sigma]
    sigma = np.zeros(N, dtype=int)
    for a in range(K):
        for b in range(dB):
            for c in range(dB):
                sigma[(a * dB + b) * dB + c] = (a * dB + c) * dB + b
    swap_idx = (sigma[:, None] * N + sigma[None, :]).reshape(-1)
    tr = float(np.trace(G).real)
    target = (1 - p) * G + p * tr / (K * dB) * np.eye(K * dB)
    v = cp.reshape(rho, (N * N,), order="C")

    def PT(axes):
        return cp.reshape(v[pt_index(dims, axes)], (N, N), order="C")

    cons = [
        rho >> 0,
        p >= 0,
        p <= 1,
        v == v[swap_idx],
        cp.partial_trace(rho, dims, axis=2) == target,
        PT([2]) >> 0,
        PT([1, 2]) >> 0,
        PT([0]) == rho,
    ]
    prob = cp.Problem(cp.Minimize(p), cons)
    t0 = time.time()
    if solver == "SCS":
        prob.solve(solver="SCS", eps=eps, max_iters=200000)
    else:
        prob.solve(solver=solver)
    return prob.status, (float(p.value) if p.value is not None else None), time.time() - t0


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    maxdim = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    G1, psi = td.tiles_G1()
    for n in range(1, nmax + 1):
        d = td.R**n
        Gn = td.Gn_matrix(G1, n)
        print(f"-- n = {n} --", flush=True)
        for val, Q in td.casimir_blocks(n).items():
            dB = Q.shape[1]
            if dB > maxdim:
                print(f"  n={n} Casimir={val}: dim_V={dB} skipped (> {maxdim})", flush=True)
                continue
            Gb = td.restrict(Gn, Q, d)
            ev = np.linalg.eigvalsh((Gb + Gb.conj().T) / 2)
            st, p, t = dps_pmin_fast(Gb, dB, solver="CLARABEL" if dB <= 3 else "SCS")
            print(
                f"  n={n} Casimir={val}: dim_V={dB} minEig={ev[0]:.2e} rank~{int((ev > 1e-9).sum())} status={st} p_min={p} time={t:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
