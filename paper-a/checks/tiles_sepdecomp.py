"""Inner approximation (separable-decomposition search) for the isotypic blocks of G_n of the Tiles model.

For a block G on R^3 (x) C^d we minimise || G - sum_s z_s z_s^dag ||_F^2 over z_s = mu_s (x) phi_s, mu_s in R^3, phi_s in C^d
(L-BFGS-B, analytic gradient, several random restarts).  Relative residual ~ 1e-8 (down to solver precision) supports
'G in SEP_R' (a numerical certificate of the decomposition itself: the printed residual is the actual Frobenius error of
the returned decomposition); a plateau at a clearly positive value is only NON-conclusive evidence of entanglement
(non-convex search); the DPS test in tiles_dps*.py is the outer bound.

Usage: python -I tiles_sepdecomp.py NMAX
"""

import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402

K = 3


def fit(G, S, rng, iters=4000):
    d = G.shape[0] // K
    nG = np.linalg.norm(G)
    Gn = G / nG

    def unpack(x):
        mu = x[: S * K].reshape(S, K)
        ph = (x[S * K : S * K + S * d] + 1j * x[S * K + S * d :]).reshape(S, d)
        return mu, ph

    def f(x):
        mu, ph = unpack(x)
        Z = (mu[:, :, None] * ph[:, None, :]).reshape(S, K * d)  # row s = mu_s (x) phi_s
        R = Gn - Z.T @ Z.conj()
        L = np.sum(np.abs(R) ** 2)
        W = (R @ Z.T).T.reshape(S, K, d)  # row s: R z_s as 3 x d
        gmu = -4 * np.real(np.einsum("sia,sa->si", W.conj(), ph))
        u = np.einsum("si,sia->sa", mu, W.conj())
        gx = -4 * np.real(u)
        gy = 4 * np.imag(u)
        return L, np.concatenate([gmu.ravel(), gx.ravel(), gy.ravel()])

    best = None
    for _ in range(3):
        x0 = np.concatenate(
            [rng.normal(size=S * K), 0.3 * rng.normal(size=S * d), 0.3 * rng.normal(size=S * d)]
        )
        r = minimize(
            f,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": iters, "maxfun": 3 * iters, "ftol": 1e-30, "gtol": 1e-14},
        )
        if best is None or r.fun < best.fun:
            best = r
    return float(np.sqrt(best.fun))  # relative Frobenius residual


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(11)
    # controls
    Gs = np.zeros((9, 9), complex)
    for _ in range(4):
        mu = rng.normal(size=3)
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        Gs += np.kron(np.outer(mu, mu), a @ a.conj().T)
    print("control separable (d=3): rel residual", fit(Gs, 27, rng), flush=True)
    phi = np.zeros(9)
    phi[0] = phi[4] = phi[8] = 1 / np.sqrt(3)
    print(
        "control max-entangled (d=3): rel residual",
        fit(np.outer(phi, phi).astype(complex), 27, rng),
        flush=True,
    )
    G1, _ = td.tiles_G1()
    for n in range(1, nmax + 1):
        d = td.R**n
        Gn = td.Gn_matrix(G1, n)
        for val, Q in td.casimir_blocks(n).items():
            dB = Q.shape[1]
            Gb = td.restrict(Gn, Q, d)
            S = min(4 * K * dB, 200)
            t0 = time.time()
            res = fit(Gb, S, rng)
            print(
                f"n={n} Casimir={val} dim_V={dB} S={S}: rel residual {res:.3e} ({time.time() - t0:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
