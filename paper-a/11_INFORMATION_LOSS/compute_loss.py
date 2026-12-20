"""Information loss of the Tiles model at 1 and 2 copies (see PROTOCOL.md, written before this script was run).

Phi(G) = max fidelity of G with the real-index separable cone = max_M Tr(Lambda F_M) (THEOREM_DRAFT.md).
Lower bound: see-saw over decompositions + explicit POVM. Upper bound: fidelity SDP over the level-2 moment
relaxation. Needs numpy, scipy, cvxpy (Clarabel) and ../08_TILES_SELF_CONTAINED_PACKAGE/tiles_exact.py.
Usage: python compute_loss.py
"""

import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

import cvxpy as cp  # noqa: E402

DH, DS = 7, 3  # one copy: 3 support + 4 kernel dimensions
K = 3


def mkron(mats):
    out = np.eye(1)
    for m in mats:
        out = np.kron(out, m)
    return out


# ---------------- model ----------------
def model():
    G1 = np.array(te.G1_int(), float) / 18.0
    w, U = np.linalg.eigh(G1)
    assert np.sum(w > 1e-9) == 4
    W = (U[:, -4:] * np.sqrt(w[-4:])).T
    A = [W[:, 3 * i : 3 * i + 3] for i in range(3)]
    L, Kg = [], []
    for Ai in A:
        Li = np.zeros((DH, DH), complex)
        Li[3:, :3] = Ai
        Li[:3, 3:] = Ai.conj().T
        L.append(Li)
        Ki = np.zeros((DH, DH), complex)
        Ki[3:, :3] = Ai / 2j
        Ki[:3, 3:] = (Ai / 2j).conj().T
        Kg.append(Ki)
    FQ = np.array(
        [
            [np.trace(G1[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]) / 3 for j in range(3)]
            for i in range(3)
        ]
    )
    return G1, L, Kg, FQ


def sqrtm_psd(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def weight(name, n, FQ):
    return np.eye(3) if name == "identity" else np.linalg.inv(n * FQ)


def gtilde(n, Lam):
    G = np.array(te.Gn_int(n), float) / 18.0
    S = np.kron(sqrtm_psd(Lam), np.eye(DS**n))
    return S @ G @ S / DS**n


def sectors(n):
    if n == 1:
        return [("all", np.eye(3))]
    sym, anti = [], []
    e = np.eye(3)
    for a in range(3):
        for b in range(a, 3):
            v = np.kron(e[a], e[b]) + np.kron(e[b], e[a])
            sym.append(v / np.linalg.norm(v))
            if a < b:
                u = np.kron(e[a], e[b]) - np.kron(e[b], e[a])
                anti.append(u / np.linalg.norm(u))
    return [("sym", np.array(sym).T), ("anti", np.array(anti).T)]


# ---------------- lower bound: see-saw ----------------
def seesaw(G, starts=30, nterms=None, itmax=4000, seed=1):
    d = G.shape[0] // K
    w, V = np.linalg.eigh(G)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    N = nterms or max(2 * r, 24)
    rng = np.random.default_rng(seed)
    best, bestY, values = -1.0, None, []
    for _ in range(starts):
        Q = np.linalg.qr(rng.normal(size=(N, r)))[0]
        prev = -1.0
        for it in range(itmax):
            Y = (R @ Q.T).T.reshape(N, K, d)
            U, s, Vt = np.linalg.svd(Y, full_matrices=False)
            val = float(np.sum(s[:, 0] ** 2))
            if val - prev < 1e-13 * max(1.0, val):
                break
            prev = val
            Z = (U[:, :, 0][:, :, None] * Vt[:, 0, :][:, None, :]).reshape(N, K * d)
            C = (s[:, 0][:, None] * Z) @ R
            Uc, _, Vct = np.linalg.svd(C, full_matrices=False)
            Q = Uc @ Vct
        values.append(val)
        if val > best:
            best, bestY = val, (R @ Q.T)
    return best, bestY, values


# ---------------- upper bound: moment relaxation + fidelity SDP ----------------
def monos(deg):
    return [a for a in itertools.product(range(deg + 1), repeat=K) if sum(a) == deg]


def upper_bound(G, level=2):
    d = G.shape[0] // K
    w, V = np.linalg.eigh(G)
    keep = w > 1e-11 * w[-1]
    R = V[:, keep] * np.sqrt(w[keep])
    r = R.shape[1]
    big, small = monos(2 * level), monos(level)
    idx = {a: i for i, a in enumerate(big)}
    pairs = [(a, b) for a in range(d) for b in range(a, d)]
    pidx = {p: i for i, p in enumerate(pairs)}
    y = cp.Variable((len(big), len(pairs)))

    def add(a, b):
        return tuple(x + z for x, z in zip(a, b))

    def unit(i, c=1):
        return tuple(c if k == i else 0 for k in range(K))

    def blockvar(al):
        return cp.bmat(
            [[y[idx[al], pidx[tuple(sorted((a, b)))]] for b in range(d)] for a in range(d)]
        )

    M = cp.bmat([[blockvar(add(b, c)) for c in small] for b in small])
    # sigma_{ij,ab} = y[e_i + e_j + 2 * gamma], summed over |gamma| = level - 1 with multinomial weight (sum lambda^2 = 1)
    from math import factorial

    fill = []
    for gam in monos(level - 1):
        mult = factorial(level - 1)
        for g in gam:
            mult //= factorial(g)
        fill.append((tuple(2 * g for g in gam), mult))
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
    sval = sig_var.value
    Mv = M.value
    resid = max(
        abs(np.trace(sval) - 1),
        max(0.0, -np.linalg.eigvalsh((Mv + Mv.T) / 2)[0]),
        max(0.0, -np.linalg.eigvalsh(np.block([[sval, Z.value], [Z.value.T, np.eye(r)]]))[0]),
        float(np.abs(sval - sig.value).max()),
    )
    ex = prob.solver_stats.extra_stats
    if ex is not None and hasattr(ex, "obj_val"):
        resid = max(resid, abs(ex.obj_val - ex.obj_val_dual))
    return float(prob.value) ** 2, {"status": prob.status, "residual": float(resid)}


# ---------------- Fisher information from the model ----------------
def unitary_and_derivs(Kg, theta):
    H = sum(t * k for t, k in zip(theta, Kg))
    w, V = np.linalg.eigh(H)
    e = np.exp(1j * w)
    U = (V * e) @ V.conj().T
    diff = w[:, None] - w[None, :]
    close = np.abs(diff) < 1e-10
    Phi = np.where(close, e[:, None], (e[:, None] - e[None, :]) / (1j * np.where(close, 1.0, diff)))
    dU = [V @ (Phi * (V.conj().T @ (1j * k) @ V)) @ V.conj().T for k in Kg]
    return U, dU


def s_index(n):
    return [i for i, t in enumerate(itertools.product(range(DH), repeat=n)) if max(t) < DS]


def copies(Kg, theta, n):
    U, dU = unitary_and_derivs(Kg, theta)
    Un = mkron([U] * n)
    dUn = [
        sum(mkron([dU[j] if q == p else U for q in range(n)]) for p in range(n)) for j in range(3)
    ]
    return Un, dUn


def fisher(Kg, theta, n, Umat, cache=None, tiny=1e-22):
    """F for effects u_a u_a^dagger, u_a = columns of Umat, state rho(theta)^{(x)n} with rho = P_S / 3."""
    Un, dUn = cache or copies(Kg, theta, n)
    S = s_index(n)
    c = 3.0 ** (-n / 2)
    a = c * (Un.conj().T @ Umat)[S, :]
    p = np.sum(np.abs(a) ** 2, axis=0)
    dp = np.array(
        [2 * np.sum((a.conj() * (c * (d.conj().T @ Umat)[S, :])).real, axis=0) for d in dUn]
    )
    keep = p > tiny
    return (dp[:, keep] / p[keep]) @ dp[:, keep].T


def povm_from_decomposition(n, L, Lam, Yfull):
    """The explicit POVM of the theorem. Yfull: columns Y_a in C^3 (x) S_n."""
    D = DH**n
    S = s_index(n)
    K1 = [
        i
        for i, t in enumerate(itertools.product(range(DH), repeat=n))
        if sum(x >= DS for x in t) == 1
    ]
    Ln = [
        sum(mkron([Li if q == p else np.eye(DH) for q in range(n)]) for p in range(n)) for Li in L
    ]
    LL = np.vstack([Li[np.ix_(S, K1)] for Li in Ln])
    M = np.kron(sqrtm_psd(Lam), np.eye(len(S))) @ LL * 3.0 ** (-n / 2)
    Mp = np.linalg.pinv(M, rcond=1e-10)
    Uu, sv, Vh = np.linalg.svd(M)
    rank = int(np.sum(sv > 1e-10 * sv[0]))
    nullM = Vh[rank:].conj().T
    ys, xs = [], []
    for a in range(Yfull.shape[1]):
        Y = Yfull[:, a]
        if np.linalg.norm(Y) < 1e-13:
            continue
        U, s, Vt = np.linalg.svd(Y.reshape(K, len(S)), full_matrices=False)
        ys.append(Mp @ Y)
        xs.append(Vt[0])
    X = np.array(xs).T
    Q = 3.0**n * (X @ X.T)
    t = np.sqrt(0.5 / np.linalg.eigvalsh(Q)[-1])
    cols = []
    for y, x in zip(ys, xs):
        for sgn in (1, -1):
            u = np.zeros(D, complex)
            u[K1] = y / np.sqrt(2)
            u[S] += sgn * t * 3.0 ** (n / 2) * x / np.sqrt(2)
            cols.append(u)
    w, V = np.linalg.eigh(np.eye(len(S)) - t**2 * Q)
    for k in range(len(S)):
        u = np.zeros(D, complex)
        u[S] = V[:, k] * np.sqrt(max(w[k], 0))
        cols.append(u)
    for k in range(nullM.shape[1]):
        u = np.zeros(D, complex)
        u[K1] = nullM[:, k]
        cols.append(u)
    used = set(S) | set(K1)
    for i in range(D):
        if i not in used:
            u = np.zeros(D, complex)
            u[i] = 1
            cols.append(u)
    return np.array(cols).T, float(w[0])


# ---------------- direct optimisation over POVMs (does not use the theorem) ----------------
def isometry(z, N, D):
    W = (z[: N * D] + 1j * z[N * D :]).reshape(N, D)
    w, V = np.linalg.eigh(W.conj().T @ W)
    Vm = W @ (V / np.sqrt(w)) @ V.conj().T  # N x D, Vm^+ Vm = I
    return Vm.conj().T  # D x N, columns u_a, sum u u^+ = I


def optimise(Kg, theta, Lam, starts, N=14, seed=3, maxiter=600):
    rng = np.random.default_rng(seed)
    cache = copies(Kg, theta, 1)

    def neg(z):
        return -float(np.sum(Lam * fisher(Kg, theta, 1, isometry(z, N, DH), cache=cache)))

    best = 0.0
    for _ in range(starts):
        z0 = rng.normal(size=2 * N * DH)
        res = minimize(
            neg, z0, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8}
        )
        best = max(best, -res.fun)
    return best


def random_povms(rng, count):
    out = []
    for k in range(count):
        if (
            k % 2 == 0
        ):  # projective basis adapted to support / kernel: the kernel outcomes have zero probability at theta0
            U = np.zeros((DH, DH), complex)
            U[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
            U[3:, 3:] = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
        else:
            z = rng.normal(size=2 * 12 * DH)
            U = isometry(z, 12, DH)
        out.append(U)
    return out


# ---------------- support value (control C3) ----------------
def support_value(P, complex_, starts=300, seed=5):
    rng = np.random.default_rng(seed)
    best = 0.0
    for _ in range(starts):
        x = rng.normal(size=3) + (1j * rng.normal(size=3) if complex_ else 0)
        x = x / np.linalg.norm(x)
        for _ in range(500):
            A = np.kron(np.eye(3), x[:, None])
            w, V = np.linalg.eigh(A.conj().T @ P @ A)
            lam = V[:, -1]
            B = np.kron(lam[:, None], np.eye(3))
            w2, V2 = np.linalg.eigh(B.conj().T @ P @ B)
            done = abs(abs(np.vdot(V2[:, -1], x)) - 1) < 1e-14
            x = V2[:, -1]
            if done:
                break
        best = max(best, float(w2[-1]))
    return best


def separable(d, nterms, seed):
    rng = np.random.default_rng(seed)
    G = 0
    for _ in range(nterms):
        v = np.kron(rng.normal(size=K), rng.normal(size=d))
        G = G + np.outer(v, v)
    return G / np.trace(G) * 3.0


def bracket(G, starts=30, label=""):
    t0 = time.time()
    low, Y, values = seesaw(G, starts=starts)
    up, info = upper_bound(G, 2)
    tr = float(np.trace(G))
    out = {
        "trace": tr,
        "phi_low": low,
        "phi_up": up,
        "loss_low": 1 - up / tr,
        "loss_up": 1 - low / tr,
        "width": (up - low) / tr,
        "solver": info,
        "seesaw_spread": [float(min(values)), float(max(values))],
    }
    print(f"{label}: {json.dumps(out)}  ({time.time() - t0:.0f}s)", flush=True)
    return out, Y


def main():
    res = {}
    G1, L, Kg, FQ = model()
    print("F^Q eigenvalues", np.linalg.eigvalsh(FQ), "trace", np.trace(FQ), flush=True)

    # C2
    psi = sum(np.kron(np.eye(3)[i], np.eye(3)[i]) for i in range(3)) / np.sqrt(3)
    res["C2"], _ = bracket(np.outer(psi, psi), starts=3, label="C2 (expect phi=1/3)")
    # C1
    for d, nt in ((3, 12), (6, 30)):
        res[f"C1_d{d}"], _ = bracket(
            separable(d, nt, 11 + d), starts=10, label=f"C1 separable d={d}"
        )
    # C3
    sv_real = support_value(G1, False)
    sv_cplx = support_value(G1, True)
    res["C3_support"] = {"loss_real": 1 - sv_real, "loss_complex": 1 - sv_cplx}
    print("C3 support geometric measure", res["C3_support"], flush=True)

    # main brackets
    povms = {}
    for name in ("qfi_inverse", "identity"):
        for n in (1, 2):
            Lam = weight(name, n, FQ)
            Gt = gtilde(n, Lam)
            secs = sectors(n)
            total = {
                "trace": float(np.trace(Gt)),
                "phi_low": 0.0,
                "phi_up": 0.0,
                "residual": 0.0,
                "sectors": {},
            }
            if n == 2:
                M = [np.kron(np.eye(3), B) for _, B in secs]
                print("off-block norm", float(np.abs(M[0].T @ Gt @ M[1]).max()), flush=True)
            Yfull = []
            for sname, B in secs:
                Mi = np.kron(np.eye(3), B)
                Gs = Mi.T @ Gt @ Mi
                out, Y = bracket((Gs + Gs.T) / 2, starts=30, label=f"{name} n={n} {sname}")
                total["phi_low"] += out["phi_low"]
                total["phi_up"] += out["phi_up"]
                total["residual"] = max(total["residual"], out["solver"]["residual"])
                total["sectors"][sname] = out
                Yfull.append(Mi @ Y)
            tr = total["trace"]
            total["loss_low"] = 1 - total["phi_up"] / tr
            total["loss_up"] = 1 - total["phi_low"] / tr
            total["width"] = (total["phi_up"] - total["phi_low"]) / tr
            total["A1"] = bool(total["width"] <= 1e-4)
            total["A2"] = bool(total["loss_low"] > 100 * total["residual"])
            # A3: explicit POVM, evaluated from the model
            Um, minR = povm_from_decomposition(n, L, Lam, np.hstack(Yfull))
            F = fisher(Kg, np.zeros(3), n, Um)
            direct = float(np.sum(Lam * F))
            compl = float(np.abs(Um @ Um.conj().T - np.eye(DH**n)).max())
            total["povm"] = {
                "outcomes": int(Um.shape[1]),
                "direct": direct,
                "diff": direct - total["phi_low"],
                "completeness": compl,
                "min_R": minR,
            }
            total["A3"] = bool(compl < 1e-10 and abs(direct - total["phi_low"]) < 1e-7)
            povms[(name, n)] = (Um, Lam)
            res[f"{name}_n{n}"] = total
            print(
                f"TOTAL {name} n={n}: phi in [{total['phi_low']:.10f}, {total['phi_up']:.10f}] of trace {tr:.10f}; "
                f"loss in [{total['loss_low']:.3e}, {total['loss_up']:.10f}] A1={total['A1']} A2={total['A2']} A3={total['A3']} povm={total['povm']}",
                flush=True,
            )
            with open(os.path.join(HERE, "results.json"), "w") as f:
                json.dump(res, f, indent=1)

    # C4: direct optimisation at theta0, n = 1
    for name in ("qfi_inverse", "identity"):
        t0 = time.time()
        best = optimise(Kg, np.zeros(3), weight(name, 1, FQ), starts=20)
        up = res[f"{name}_n1"]["phi_up"]
        res[f"C4_{name}"] = {
            "best": best,
            "phi_low": res[f"{name}_n1"]["phi_low"],
            "phi_up": up,
            "pass": bool(best <= up + 1e-7),
        }
        print(f"C4 {name}: {res[f'C4_{name}']}  ({time.time() - t0:.0f}s)", flush=True)

    # C5: limit test
    rng = np.random.default_rng(17)
    dirs = rng.normal(size=(20, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    for name in ("qfi_inverse", "identity"):
        Um, Lam = povms[(name, 1)]
        up = res[f"{name}_n1"]["phi_up"]
        rand = random_povms(np.random.default_rng(23), 200)
        out = {}
        for eps in (1e-2, 1e-3, 1e-4):
            t0 = time.time()
            own, others = [], 0.0
            for d in dirs:
                cache = copies(Kg, eps * d, 1)
                own.append(float(np.sum(Lam * fisher(Kg, eps * d, 1, Um, cache=cache))))
                others = max(
                    others,
                    max(float(np.sum(Lam * fisher(Kg, eps * d, 1, U, cache=cache))) for U in rand),
                )
            opt = 0.0
            if eps > 5e-4:
                for d in dirs[:3]:
                    opt = max(opt, optimise(Kg, eps * d, Lam, starts=5, seed=31))
            out[str(eps)] = {
                "optimal_povm_range": [min(own), max(own)],
                "random_max": others,
                "optimised_max": opt,
                "pass": bool(max(max(own), others, opt) <= up + 10 * eps),
            }
            print(f"C5 {name} eps={eps}: {out[str(eps)]}  ({time.time() - t0:.0f}s)", flush=True)
        res[f"C5_{name}"] = out

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
