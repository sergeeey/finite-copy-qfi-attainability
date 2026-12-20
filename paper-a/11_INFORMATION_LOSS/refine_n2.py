"""Tighten the n = 2 symmetric-sector bracket (PROTOCOL.md: level 3 only if level 2 is wider than allowed).

Upper bound: the same fidelity SDP with the level-3 moment relaxation.
Lower bound: see-saw with more terms and iterations, then perturb-and-reoptimise from the best point.
Usage: python refine_n2.py
"""

import json
import os
import time

import numpy as np

import compute_loss as cl


def ascend(R, Q, d, itmax=30000):
    N = Q.shape[0]
    prev = -1.0
    for _ in range(itmax):
        Y = (R @ Q.T).T.reshape(N, cl.K, d)
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        val = float(np.sum(s[:, 0] ** 2))
        if val - prev < 1e-14:
            break
        prev = val
        Z = (U[:, :, 0][:, :, None] * Vt[:, 0, :][:, None, :]).reshape(N, cl.K * d)
        C = (s[:, 0][:, None] * Z) @ R
        Uc, _, Vct = np.linalg.svd(C, full_matrices=False)
        Q = Uc @ Vct
    return val, Q


def lower(G, N=48, starts=40, hops=120, seed=7, budget=900.0):
    d = G.shape[0] // cl.K
    w, V = np.linalg.eigh(G)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    rng = np.random.default_rng(seed)
    t0 = time.time()
    best, bestQ = -1.0, None
    for k in range(starts):
        val, Q = ascend(R, np.linalg.qr(rng.normal(size=(N, r)))[0], d)
        if val > best:
            best, bestQ = val, Q
        if time.time() - t0 > budget / 2:
            break
    print(f"  after {k + 1} starts: {best:.10f} ({time.time() - t0:.0f}s)", flush=True)
    for k in range(hops):
        size = [0.3, 0.1, 0.03][k % 3]
        Q = np.linalg.qr(bestQ + size * rng.normal(size=(N, r)) / np.sqrt(N))[0]
        val, Q = ascend(R, Q, d)
        if val > best + 1e-12:
            best, bestQ = val, Q
            print(f"  hop {k}: {best:.10f}", flush=True)
        if time.time() - t0 > budget:
            break
    return best, R @ bestQ.T


def main():
    G1, L, Kg, FQ = cl.model()
    res = {}
    for name in ("qfi_inverse", "identity"):
        Lam = cl.weight(name, 2, FQ)
        Gt = cl.gtilde(2, Lam)
        Ms = [np.kron(np.eye(3), B) for _, B in cl.sectors(2)]
        blocks = [(M.T @ Gt @ M + (M.T @ Gt @ M).T) / 2 for M in Ms]
        Gs, Ga = blocks
        t0 = time.time()
        up3, info = cl.upper_bound(Gs, 3)
        print(f"{name} sym level-3 upper {up3:.10f} {info} ({time.time() - t0:.0f}s)", flush=True)
        low, Ys = lower(Gs)
        anti_low, Ya, _ = cl.seesaw(Ga, starts=5)
        tr = float(np.trace(Gt))
        phi_low, phi_up = low + anti_low, up3 + float(np.trace(Ga))
        Um, minR = cl.povm_from_decomposition(2, L, Lam, np.hstack([Ms[0] @ Ys, Ms[1] @ Ya]))
        direct = float(np.sum(Lam * cl.fisher(Kg, np.zeros(3), 2, Um)))
        compl = float(np.abs(Um @ Um.conj().T - np.eye(cl.DH**2)).max())
        out = {
            "trace": tr,
            "phi_low": phi_low,
            "phi_up": phi_up,
            "loss_low": 1 - phi_up / tr,
            "loss_up": 1 - phi_low / tr,
            "width": (phi_up - phi_low) / tr,
            "solver": info,
            "povm": {
                "outcomes": int(Um.shape[1]),
                "direct": direct,
                "diff": direct - phi_low,
                "completeness": compl,
            },
        }
        out["A1"] = bool(out["width"] <= 1e-4)
        out["A2"] = bool(out["loss_low"] > 100 * info["residual"])
        out["A3"] = bool(compl < 1e-10 and abs(direct - phi_low) < 1e-7)
        res[name] = out
        print(f"REFINED {name} n=2: {json.dumps(out)}", flush=True)
        with open(os.path.join(cl.HERE, "results_n2_refined.json"), "w") as f:
            json.dump(res, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
