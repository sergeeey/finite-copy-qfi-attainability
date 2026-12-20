"""Search symmetric-block qubit-support G_1 = tau(x)I + sum theta^a (x) sigma_a with realignment excess > 0.
Run on 2026-12-12 with an 8-minute budget: best normalised excess stayed negative for k = 4..8
(-0.032, -0.060, -0.081, -0.091, -0.119). A null result about the realignment criterion only."""

import time
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(20261212)
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]], complex)
sz = np.array([[1, 0], [0, -1]], complex)
PAULI = [sx, sy, sz]
T0 = time.time()
BUDGET = 8 * 60


def build(x, k):
    m = k * (k + 1) // 2
    iu = np.triu_indices(k)
    mats = []
    for t in range(4):
        S = np.zeros((k, k))
        S[iu] = x[t * m : (t + 1) * m]
        S = S + S.T - np.diag(np.diag(S))
        mats.append(S)
    G = np.kron(mats[0], np.eye(2))
    for a in range(3):
        G = G + np.kron(mats[a + 1], PAULI[a])
    return G


def realign(G, k):
    R = np.zeros((k * k, 4), complex)
    G4 = G.reshape(k, 2, k, 2)
    for i in range(k):
        for j in range(k):
            R[i * k + j, :] = G4[i, :, j, :].reshape(4)
    return R


def excess(G, k):
    return np.linalg.svd(realign(G, k), compute_uv=False).sum() - np.trace(G).real


def obj(x, k):
    G = build(x, k)
    G = (G + G.conj().T) / 2
    w = np.linalg.eigvalsh(G)
    tr = np.trace(G).real
    if tr <= 1e-9:
        return 10.0
    pen = 50 * np.sum(np.minimum(w, 0) ** 2) / tr**2
    return -excess(G, k) / tr + pen


best = {}
for k in range(4, 9):
    m = k * (k + 1) // 2
    bk = (-1e9, None)
    starts = 0
    while time.time() - T0 < BUDGET * (k - 3) / 5 and starts < 40:
        x0 = rng.normal(size=4 * m)
        res = minimize(obj, x0, args=(k,), method="L-BFGS-B", options={"maxiter": 3000})
        G = build(res.x, k)
        G = (G + G.conj().T) / 2
        lm = np.linalg.eigvalsh(G).min()
        if lm < 0:  # repair: add |lambda_min| (I (x) I), stays in the symmetric-block class
            G = G - lm * np.eye(2 * k)
        ex = excess(G, k) / np.trace(G).real
        if ex > bk[0]:
            bk = (ex, res.x)
        starts += 1
    best[k] = bk
    print(f"k={k}: starts={starts} best normalised excess={bk[0]:.3e}", flush=True)
print("elapsed s:", round(time.time() - T0))
