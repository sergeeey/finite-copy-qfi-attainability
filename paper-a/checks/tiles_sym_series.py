"""Separable-decomposition residual of the symmetric block lambda = (n,0,0) of G_n for the Tiles model, n = 1..NMAX.

For this block V_lambda = Sym^n(C^3) (dim (n+1)(n+2)/2), G^{(lambda)} = sum_ij |i><j| (x) d rho_lambda(T_ij) on R^3 (x) Sym^n.
Prints the relative Frobenius residual of the best separable decomposition found (see tiles_sepdecomp.py for the method and
its caveat: a positive plateau is evidence, not proof, of entanglement; a tiny residual with a decomposition returned is a
numerical separability certificate up to that residual).

Usage: python -I tiles_sym_series.py NMAX
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_sepdecomp as sd  # noqa: E402

K = 3


def sym_basis(n):
    """orthonormal basis (columns) of Sym^n(C^3) inside (C^3)^{(x)n}: occupation-number states."""
    import itertools

    d = 3**n
    cols = []
    for occ in itertools.product(range(n + 1), repeat=2):
        a, b = occ
        c = n - a - b
        if c < 0:
            continue
        idx = set(itertools.permutations([0] * a + [1] * b + [2] * c))
        v = np.zeros(d)
        for t in idx:
            k = 0
            for x in t:
                k = k * 3 + x
            v[k] = 1.0
        cols.append(v / np.linalg.norm(v))
    return np.array(cols).T


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(5)
    G1, _ = td.tiles_G1()
    for n in range(1, nmax + 1):
        Q = sym_basis(n)
        dB = Q.shape[1]
        # build G_n restricted to Sym^n without forming the full 3^n matrices when n is large
        d = 3**n
        Gn = td.Gn_matrix(G1, n)
        Gb = td.restrict(Gn, Q, d)
        ev = np.linalg.eigvalsh((Gb + Gb.conj().T) / 2)
        S = min(5 * K * dB, 400)
        t0 = time.time()
        res = sd.fit(Gb, S, rng, iters=8000)
        print(
            f"n={n} Sym^n dim_V={dB} minEig={ev[0]:.1e} S={S}: rel residual {res:.3e} ({time.time() - t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
