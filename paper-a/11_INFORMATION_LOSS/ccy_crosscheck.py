"""Control C8 (PROTOCOL.md, revision R2, written before this script was run).

Cross-check with the analytical bounds of Chen, Chen, Yuan (arXiv:2109.05807, eqs. (11), (13)) on
Gamma_p = max Tr[F_Qp^-1 F_Cp].

Part 1: Tiles, exact integers: every 3 x 3 block of G1 is symmetric, hence P [L_j, L_k] P = 0 and the bounds are 3.
Part 2: random complex models of the same shape, one copy: POVM value from the model <= their bounds.
Needs numpy and ../08_TILES_SELF_CONTAINED_PACKAGE/tiles_exact.py.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

K, DS, DK = 3, 3, 4  # parameters, support dimension, kernel dimension
SEED = 20261215


def psd_power(M, power):
    w, V = np.linalg.eigh(M)
    return (V * w**power) @ V.T


def trace_norm(M):
    return float(np.sum(np.linalg.svd(M, compute_uv=False)))


# ---------------- part 1: Tiles, exact ----------------
def tiles_part():
    G = te.G1_int()
    n = len(G)
    assert n == K * DS
    worst = 0
    for j in range(K):
        for k in range(K):
            for a in range(DS):
                for b in range(DS):
                    worst = max(worst, abs(G[DS * j + a][DS * k + b] - G[DS * j + b][DS * k + a]))
    return {
        "max_abs_block_antisymmetry_integer": int(worst),
        "commutator_support_block_zero": worst == 0,
        "bound13_every_p": 3.0 if worst == 0 else None,
        "bound11_every_p": 3.0 if worst == 0 else None,
        "gill_massar_d_minus_1": DS + DK - 1,
        "zhu_hayashi_p2": 1.5 * (DS + DK - 1),
    }


# ---------------- part 2: random complex models ----------------
def ccy_bounds(A, FQ):
    T = psd_power(FQ, -0.5)
    At = [sum(T[j, q] * A[q] for q in range(K)) for j in range(K)]
    C = np.zeros((K, K))
    Fim = np.zeros((K, K))
    for j in range(K):
        for k in range(K):
            comm = (
                At[j].conj().T @ At[k] - At[k].conj().T @ At[j]
            )  # P [Lt_j, Lt_k] P, support block
            C[j, k] = 0.5 * trace_norm(comm / 3.0)
            Fim[j, k] = float((np.trace(comm) / 3.0 / 2j).real)
    b13 = K - np.sum(C**2) / (4 * (K - 1))
    b11 = K - 0.25 * np.sum(Fim**2)
    return float(b11), float(b13)


def seesaw_complex(G, rng, starts=40, itmax=5000):
    w, V = np.linalg.eigh(G)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    N = max(2 * r, 24)
    best, bestY = -1.0, None
    for _ in range(starts):
        Q = np.linalg.qr(rng.normal(size=(N, r)) + 1j * rng.normal(size=(N, r)))[0]
        prev = -1.0
        for _it in range(itmax):
            Y = (R @ Q.T).T.reshape(N, K, DS)
            B = np.einsum("aik,ajk->aij", Y, Y.conj()).real
            ev, evec = np.linalg.eigh(B)
            lam = evec[:, :, -1]
            val = float(np.sum(ev[:, -1]))
            if val - prev < 1e-14 * max(1.0, val):
                break
            prev = val
            row = np.einsum("ai,aik->ak", lam, Y)
            c = np.linalg.norm(row, axis=1)
            x = row / np.where(c > 0, c, 1.0)[:, None]
            Z = (lam[:, :, None] * x[:, None, :]).reshape(N, K * DS)
            Cm = (c[:, None] * Z.conj()) @ R
            U, _, Vh = np.linalg.svd(Cm.conj(), full_matrices=False)
            Q = U @ Vh
        if val > best:
            best, bestY = val, (R @ Q.T).T.reshape(N, K, DS).copy()
    return best, bestY


def povm_value(A, Lam, Y):
    """Fisher matrix of the POVM built from the decomposition Y (convention D1), computed from p and dp."""
    sq = psd_power(Lam, 0.5)
    Lop = np.vstack([Ai.conj().T for Ai in A])  # (K*DS) x DK, (L y)_i = A_i^dagger y
    M = np.kron(sq, np.eye(DS)) @ Lop / np.sqrt(3.0)
    Mp = np.linalg.pinv(M)
    N = Y.shape[0]
    effects, resid = [], 0.0
    xs = []
    for a in range(N):
        Ya = Y[a]
        B = (Ya @ Ya.conj().T).real
        lam = np.linalg.eigh(B)[1][:, -1]
        row = lam @ Ya
        nr = np.linalg.norm(row)
        if nr < 1e-13:
            continue
        x = row / nr
        y = Mp @ Ya.reshape(-1)
        resid = max(resid, float(np.linalg.norm(M @ y - Ya.reshape(-1))))
        xs.append((x, y))
    kappa2 = 1.01 * np.linalg.eigvalsh(sum(np.outer(x, x.conj()) for x, _ in xs))[-1]
    kappa = np.sqrt(kappa2)
    for x, y in xs:
        for s in (1.0, -1.0):
            effects.append(np.concatenate([s * x, kappa * y]) / (np.sqrt(2.0) * kappa))
    D = DS + DK
    tot = sum(np.outer(u, u.conj()) for u in effects)
    rest = np.eye(D) - tot
    rest_ss = rest[:DS, :DS]
    rest_kk = rest[DS:, DS:]
    cross = float(np.linalg.norm(rest[:DS, DS:]))
    min_ss = float(np.linalg.eigvalsh(rest_ss)[0])
    min_kk = float(np.linalg.eigvalsh(rest_kk)[0])
    F = np.zeros((K, K))
    for u in effects:
        u0, u1 = u[:DS], u[DS:]
        p = float(np.vdot(u0, u0).real) / 3.0
        dp = np.array([float(np.vdot(u1, Ai @ u0).real) / 3.0 for Ai in A])
        if p > 1e-22:
            F += np.outer(dp, dp) / p
    # the remaining effects (rest_ss on the support, rest_kk on the kernel) have dp = 0
    return float(np.trace(Lam @ F)), {
        "preimage_residual": resid,
        "completeness_cross_block": cross,
        "rest_support_min_eig": min_ss,
        "rest_kernel_min_eig": min_kk,
    }


def random_part(count=20):
    rng = np.random.default_rng(SEED)
    rows, ok = [], True
    for m in range(count):
        A = [rng.normal(size=(DK, DS)) + 1j * rng.normal(size=(DK, DS)) for _ in range(K)]
        FQ = np.array(
            [[np.trace(A[i].conj().T @ A[j]).real / 3.0 for j in range(K)] for i in range(K)]
        )
        Lam = np.linalg.inv(FQ)
        Lop = np.vstack([Ai.conj().T for Ai in A])
        M = np.kron(psd_power(Lam, 0.5), np.eye(DS)) @ Lop / np.sqrt(3.0)
        G = M @ M.conj().T
        phi_low, Y = seesaw_complex(G, rng)
        val, diag = povm_value(A, Lam, Y)
        b11, b13 = ccy_bounds(A, FQ)
        bound = min(b11, b13)
        complete = (
            diag["completeness_cross_block"] < 1e-10
            and diag["rest_support_min_eig"] > -1e-10
            and diag["rest_kernel_min_eig"] > -1e-10
            and diag["preimage_residual"] < 1e-10
        )
        agree = abs(val - phi_low) < 1e-8
        within = val <= bound + 1e-8
        ok = ok and complete and agree and within
        rows.append(
            {
                "model": m,
                "trace_Gtilde": float(np.trace(G).real),
                "seesaw_value": phi_low,
                "povm_value": val,
                "bound11": b11,
                "bound13": b13,
                "margin_to_bound": bound - val,
                "povm_complete": bool(complete),
                "povm_equals_seesaw": bool(agree),
                "within_bound": bool(within),
                **diag,
            }
        )
        print(
            f"model {m:2d}: POVM {val:.9f}  seesaw {phi_low:.9f}  b11 {b11:.6f}  b13 {b13:.6f}"
            f"  margin {bound - val:+.6f}  complete {complete}  agree {agree}  within {within}",
            flush=True,
        )
    return rows, ok


def main():
    t = tiles_part()
    print("Tiles:", t, flush=True)
    rows, ok = random_part()
    out = {
        "protocol": "PROTOCOL.md revision R2, control C8",
        "seed": SEED,
        "tiles": t,
        "random_models": rows,
        "C8_part1_pass": bool(t["commutator_support_block_zero"]),
        "C8_part2_pass": bool(ok),
        "smallest_margin": min(r["margin_to_bound"] for r in rows),
        "largest_margin": max(r["margin_to_bound"] for r in rows),
    }
    with open(os.path.join(HERE, "ccy_crosscheck.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("C8 part 1 pass:", out["C8_part1_pass"], " part 2 pass:", out["C8_part2_pass"])
    print("margins: smallest", out["smallest_margin"], "largest", out["largest_margin"])


if __name__ == "__main__":
    main()
