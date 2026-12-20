"""Certified upper bounds on Phi and control C6 (PROTOCOL.md, revision R1).

Phi <= Tr(G H^-1) h(H) for any H > 0; h(H) <= c + delta comes from a sum-of-squares Gram matrix S projected onto
its linear constraints, delta = max(0, -min eig S). The bound does not depend on the solver's tolerance.
Run after compute_loss.py and refine_n2.py (reads their JSON files). Needs numpy, cvxpy, mpmath.
Usage: python certify_upper.py
"""

import json
import os
from math import factorial

import mpmath as mp
import numpy as np

import compute_loss as cl
import cvxpy as cp

K = cl.K


def multinomial(g):
    m = factorial(sum(g))
    for x in g:
        m //= factorial(x)
    return m


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def unit(i):
    return tuple(1 if k == i else 0 for k in range(K))


def solver_dual_h(G, level):
    """Top-left block of the dual variable of the fidelity block constraint: a candidate H (any H > 0 is valid)."""
    d = G.shape[0] // K
    w, V = np.linalg.eigh(G)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    big, small = cl.monos(2 * level), cl.monos(level)
    idx = {a: i for i, a in enumerate(big)}
    pairs = [(a, b) for a in range(d) for b in range(a, d)]
    pidx = {p: i for i, p in enumerate(pairs)}
    y = cp.Variable((len(big), len(pairs)))

    def blockvar(al):
        return cp.bmat(
            [[y[idx[al], pidx[tuple(sorted((a, b)))]] for b in range(d)] for a in range(d)]
        )

    M = cp.bmat([[blockvar(add(b, c)) for c in small] for b in small])
    fill = [(tuple(2 * g for g in gam), multinomial(gam)) for gam in cl.monos(level - 1)]
    sig = cp.bmat(
        [
            [sum(m * blockvar(add(add(unit(i), unit(j)), g)) for g, m in fill) for j in range(K)]
            for i in range(K)
        ]
    )
    sig_var = cp.Variable((K * d, K * d), symmetric=True)
    Z = cp.Variable((K * d, r))
    block = cp.bmat([[sig_var, Z], [Z.T, np.eye(r)]])
    cons = [(M + M.T) / 2 >> 0, sig_var == sig, cp.trace(sig_var) == 1, (block + block.T) / 2 >> 0]
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(R, Z))), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    Q = cons[3].dual_value
    H = Q[: K * d, : K * d]
    return (H + H.T) / 2


def constraint_groups(H, d, level):
    """For every monomial lambda^alpha x_a x_b: the entries of S that contribute, and the required coefficient."""
    small = cl.monos(level)
    sidx = {b: i for i, b in enumerate(small)}
    fill = [(tuple(2 * g for g in gam), multinomial(gam)) for gam in cl.monos(level - 1)]
    norm = {tuple(2 * g for g in gam): multinomial(gam) for gam in cl.monos(level)}
    groups = []
    for al in cl.monos(2 * level):
        for a in range(d):
            for b in range(a, d):
                ent = []
                for beta in small:
                    gam = tuple(x - y for x, y in zip(al, beta))
                    if min(gam) < 0:
                        continue
                    p, q = sidx[beta] * d + a, sidx[gam] * d + b
                    ent.append((p, q))
                    if a != b:
                        ent.append((sidx[beta] * d + b, sidx[gam] * d + a))
                cn = norm.get(al, 0) if a == b else 0  # coefficient in (lambda.lambda)^L x.x
                ch = 0.0  # coefficient in (lambda.lambda)^(L-1) (lambda x x)^T H (lambda x x)
                for i in range(K):
                    for j in range(K):
                        for g, m in fill:
                            if add(add(unit(i), unit(j)), g) != al:
                                continue
                            ch += m * H[i * d + a, j * d + b]
                            if a != b:
                                ch += m * H[i * d + b, j * d + a]
                groups.append((ent, cn, ch))
    return len(small) * d, groups


def certify_h(H, d, level):
    n, groups = constraint_groups(H, d, level)
    S = cp.Variable((n, n), symmetric=True)
    c = cp.Variable()
    cons = [S >> 0] + [
        cp.sum(cp.hstack([S[p, q] for p, q in ent])) == cn * c - ch for ent, cn, ch in groups
    ]
    prob = cp.Problem(cp.Minimize(c), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    Sv, cv = (S.value + S.value.T) / 2, float(c.value)
    covered = np.zeros((n, n), int)
    for ent, cn, ch in groups:  # exact projection: every entry of S belongs to exactly one monomial
        for p, q in ent:
            covered[p, q] += 1
    assert np.all(covered == 1)
    for ent, cn, ch in groups:
        res = sum(Sv[p, q] for p, q in ent) - (cn * cv - ch)
        for p, q in ent:
            Sv[p, q] -= res / len(ent)
    assert np.abs(Sv - Sv.T).max() < 1e-12
    worst = max(abs(sum(Sv[p, q] for p, q in ent) - (cn * cv - ch)) for ent, cn, ch in groups)
    delta = max(0.0, -float(np.linalg.eigvalsh((Sv + Sv.T) / 2)[0]))
    return cv + delta + n * worst + 1e-12, {"c": cv, "delta": delta, "residual": float(worst)}


def certified_phi_up(G, level, reg=1e-8):
    d = G.shape[0] // K
    H = solver_dual_h(G, level)
    H = H + reg * np.linalg.norm(H, 2) * np.eye(K * d)
    hmin = float(np.linalg.eigvalsh(H)[0])
    assert hmin > 0
    h, info = certify_h(H, d, level)
    with mp.workdps(40):
        X = mp.inverse(mp.matrix(H.tolist())) * mp.matrix(G.tolist())
        tr = sum(X[i, i] for i in range(K * d))
    info["min_eig_H"] = hmin
    return float(tr) * h, info


def blocks(name, n, FQ):
    Gt = cl.gtilde(n, cl.weight(name, n, FQ))
    out = []
    for sname, B in cl.sectors(n):
        M = np.kron(np.eye(3), B)
        G = M.T @ Gt @ M
        out.append((sname, (G + G.T) / 2))
    return out


def main():
    with open(os.path.join(cl.HERE, "results.json")) as f:
        res = json.load(f)
    with open(os.path.join(cl.HERE, "results_n2_refined.json")) as f:
        ref = json.load(f)
    G1, L, Kg, FQ = cl.model()
    out = {}
    for name in ("qfi_inverse", "identity"):
        for n in (1, 2):
            up, infos = 0.0, {}
            for sname, G in blocks(name, n, FQ):
                if sname == "anti":
                    up += float(np.trace(G))
                    continue
                val, info = certified_phi_up(G, 2 if n == 1 else 3)
                up += val
                infos[sname] = info
            low = res[f"{name}_n1"]["phi_low"] if n == 1 else ref[name]["phi_low"]
            tr = res[f"{name}_n{n}"]["trace"]
            row = {
                "trace": tr,
                "phi_low": low,
                "phi_up_certified": up,
                "loss_low": 1 - up / tr,
                "loss_up": 1 - low / tr,
                "width": (up - low) / tr,
                "certificate": infos,
            }
            row["A1"] = bool(0 <= row["width"] <= 1e-4)
            row["A2"] = bool(row["loss_low"] > 1e-6)
            out[f"{name}_n{n}"] = row
            print(f"{name} n={n}: {json.dumps(row)}", flush=True)
        up1 = out[f"{name}_n1"]["phi_up_certified"]
        c4 = res[f"C4_{name}"]["best"]
        c5 = max(
            max(v["optimal_povm_range"][1], v["random_max"], v["optimised_max"])
            for v in res[f"C5_{name}"].values()
        )
        out[f"C4_{name}"] = {"best": c4, "phi_up": up1, "pass": bool(c4 <= up1)}
        out[f"C5_{name}"] = {"largest_value": c5, "phi_up": up1, "none_above": bool(c5 <= up1)}
        print(f"C4 {name}: {out[f'C4_{name}']}\nC5 {name}: {out[f'C5_{name}']}", flush=True)

    # C6: generators with non-zero support-support and kernel-kernel blocks
    rng = np.random.default_rng(41)

    def herm(k):
        A = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
        return (A + A.conj().T) / 4

    Kg2 = []
    for Ki in Kg:
        K2 = Ki.copy()
        K2[:3, :3] += herm(3)
        K2[3:, 3:] += herm(4)
        Kg2.append(K2)
    dirs = rng.normal(size=(8, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    for name in ("qfi_inverse", "identity"):
        Lam = cl.weight(name, 1, FQ)
        up1 = out[f"{name}_n1"]["phi_up_certified"]
        for eps in (1e-3, 1e-4):
            best = max(cl.optimise(Kg2, eps * d, Lam, starts=4, seed=43) for d in dirs)
            row = {"best": best, "best_minus_up": best - up1, "pass": bool(best <= up1 + 10 * eps)}
            out[f"C6_{name}_{eps}"] = row
            print(f"C6 {name} eps={eps}: {row}", flush=True)
    with open(os.path.join(cl.HERE, "results_certified.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
