"""Upper bounds for eps_c(n) of the Tiles model + eps*I (protocol: PROTOCOL.md, written before the run).

Master LP (HiGHS):  min t + RHO*|s|_1  s.t.  sum_i c_i vec(v_i v_i^T) - t*vec(I) + s = vec(H),  c >= 0, t >= 0,
over real product vectors v = lam (x) u  (lam in R^3, u in R^dB), H = block of G_n (orthonormal block basis).
t = n*eps.  Feasible with s = 0  =>  H + t I is a numerical sum of real product rank-ones  =>  eps_U = t/n is an UPPER bound
of the threshold (numerical, solver tolerance; not a rational certificate).
Pricing: min v^T W v by alternating smallest-eigenvector steps from many random starts (a failure to find a violator
is NOT a proof of optimality, but does not affect the validity of an upper bound).

Usage: python -I thresholds_upper.py JOB [ROUNDS] [SEED]    JOB in ctrl, n1, n2a, n2s, all
Needs numpy, scipy.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

R = 3
K = 3
RHO = 1.0e3
NEWMAX = 20  # new columns per round
MAXCOLS = 4000  # prune zero-weight columns above this size (keeps the LP small)
THROTTLE = 1.0  # sleep THROTTLE x (round time), at most 3 s: about 50% duty cycle


def kron(*a):
    out = np.array([[1.0]])
    for x in a:
        out = np.kron(out, x)
    return out


def tiles_G1():
    e = np.eye(3)
    s2 = np.sqrt(2.0)
    v01 = (e[0] - e[1]) / s2
    v12 = (e[1] - e[2]) / s2
    one = (e[0] + e[1] + e[2]) / 3.0
    psi = [
        np.kron(e[0], v01),
        np.kron(v01, e[2]),
        np.kron(e[2], v12),
        np.kron(v12, e[0]),
        np.kron(one, one),
    ]
    psi[4] = psi[4] / np.linalg.norm(psi[4])
    return np.eye(9) - sum(np.outer(p, p) for p in psi)


def one_body(T, n, p):
    ops = [np.eye(R)] * n
    ops = list(ops)
    ops[p] = T
    return kron(*ops)


def gn_matrix(G1, n):
    d = R**n
    G = np.zeros((K * d, K * d))
    for i in range(K):
        for j in range(K):
            T = G1[i * R : (i + 1) * R, j * R : (j + 1) * R]
            G[i * d : (i + 1) * d, j * d : (j + 1) * d] = sum(one_body(T, n, p) for p in range(n))
    return G


def casimir_blocks(n):
    d = R**n
    Etot = {}
    for a in range(R):
        for b in range(R):
            Eab = np.zeros((R, R))
            Eab[a, b] = 1
            Etot[(a, b)] = sum(one_body(Eab, n, p) for p in range(n))
    C = sum(Etot[(a, b)] @ Etot[(b, a)] for a in range(R) for b in range(R))
    w, U = np.linalg.eigh((C + C.T) / 2)
    out = {}
    for val in sorted(set(np.round(w, 6))):
        idx = np.where(abs(w - val) < 1e-5)[0]
        out[float(val)] = U[:, idx]
    return out


def block(n, cas):
    G1 = tiles_G1()
    Q = casimir_blocks(n)[cas]
    M = np.kron(np.eye(K), Q)
    H = M.T @ gn_matrix(G1, n) @ M
    return (H + H.T) / 2, Q.shape[1]


def run_cg(H, rounds, seed, label, nstart=60, tol_stop=1e-9):
    D = H.shape[0]
    dB = D // K
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(D)
    wgt = np.sqrt(np.where(iu[0] == iu[1], 1.0, 2.0))
    b = H[iu] * wgt
    bn = np.abs(b).sum()
    colI = (np.eye(D)[iu]) * wgt
    nb = len(b)

    def col(v):
        return (v[iu[0]] * v[iu[1]]) * wgt

    vecs = []
    cols = []
    for _ in range(12 * D):
        lam = rng.normal(size=K)
        u = rng.normal(size=dB)
        v = np.kron(lam / np.linalg.norm(lam), u / np.linalg.norm(u))
        vecs.append(v)
        cols.append(col(v))
    ck = f"ckpt_{label.replace(' ', '_').replace('=', '')}.npy"
    if os.path.exists(ck):  # resume: reuse the product vectors of an interrupted run
        old = np.load(ck)
        vecs = [v for v in old]
        cols = [col(v) for v in vecs]
        print(f"{label}: resumed {len(vecs)} columns from {ck}", flush=True)
    t0 = time.time()
    hist = []
    res = None
    lastN = lastx = lastobj = None
    for it in range(rounds):
        t_round = time.time()
        if it > 0 and it % 20 == 0:
            if len(vecs) > MAXCOLS:  # prune columns with zero weight (keep the 300 newest)
                cc = lastx[:lastN]
                keep = [i for i in range(len(vecs)) if i >= lastN - 300 or cc[i] > 1e-12]
                vecs = [vecs[i] for i in keep]
                cols = [cols[i] for i in keep]
            np.save(ck, np.array(vecs))
        A = np.array(cols).T
        N = A.shape[1]
        Aeq = np.hstack([A, -colI[:, None], np.eye(nb), -np.eye(nb)])
        cvec = np.concatenate([np.zeros(N), [1.0], RHO * np.ones(2 * nb)])
        res = linprog(cvec, A_eq=Aeq, b_eq=b, bounds=[(0, None)] * (N + 1 + 2 * nb), method="highs")
        if res.status != 0:
            print(f"{label}: LP status {res.status} {res.message}", flush=True)
            break
        t = float(res.x[N])
        slack = float(res.x[N + 1 :].sum())
        lastN = N
        lastx = res.x.copy()
        lastobj = float(res.fun)
        y = res.eqlin.marginals
        W = np.zeros((D, D))
        W[iu] = -y * np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
        W = W + W.T - np.diag(np.diag(W))
        W4 = W.reshape(K, dB, K, dB)
        cand = []
        for _ in range(nstart):
            lam = rng.normal(size=K)
            lam /= np.linalg.norm(lam)
            for _ in range(40):
                Mu = np.einsum("i,iajb,j->ab", lam, W4, lam)
                wu, Vu = np.linalg.eigh((Mu + Mu.T) / 2)
                u = Vu[:, 0]
                Ml = np.einsum("a,iajb,b->ij", u, W4, u)
                wl, Vl = np.linalg.eigh((Ml + Ml.T) / 2)
                ln = Vl[:, 0]
                done = np.linalg.norm(ln - lam) < 1e-12 or np.linalg.norm(ln + lam) < 1e-12
                lam = ln
                if done:
                    break
            cand.append((wl[0], lam.copy(), u.copy()))
        cand.sort(key=lambda z: z[0])
        worst = cand[0][0]
        new = 0
        for val, lam, u in cand:
            if val < -1e-9 and new < NEWMAX:
                v = np.kron(lam, u)
                v = v / np.linalg.norm(v)
                vecs.append(v)
                cols.append(col(v))
                new += 1
        hist.append(res.fun)
        if it % 10 == 0 or new == 0:
            print(
                f"{label} round {it}: cols={N} t={t:.8f} eps=t/n later; rel slack={slack / bn:.3e} min pricing={worst:.2e} new={new} {time.time() - t0:.0f}s",
                flush=True,
            )
        if new == 0:
            break
        time.sleep(
            min(3.0, THROTTLE * (time.time() - t_round))
        )  # duty cycle: keep the CPU from running flat out
        if len(hist) > 30 and abs(hist[-30] - hist[-1]) < tol_stop * max(1.0, abs(hist[-1])):
            print(f"{label}: stalled objective, stop at round {it}", flush=True)
            break
    N = lastN
    t = float(lastx[N])
    slack = float(lastx[N + 1 :].sum())
    c = lastx[:N]
    Vm = np.array(vecs[:N])
    # independent matrix-level check of the primal certificate: H + t I - sum c v v^T
    recon = (Vm.T * c) @ Vm
    resid_mat = float(np.abs(H + t * np.eye(D) - recon).max())
    return (
        {
            "t": t,
            "rel_slack": slack / bn,
            "cols": N,
            "obj": lastobj,
            "rounds": len(hist),
            "max_abs_matrix_residual": resid_mat,
            "min_c": float(c.min()),
        },
        vecs[:N],
        c,
    )


def separable_control(D, trace, nterms, seed):
    rng = np.random.default_rng(seed)
    dB = D // K
    H = np.zeros((D, D))
    for _ in range(nterms):
        lam = rng.normal(size=K)
        u = rng.normal(size=dB)
        v = np.kron(lam, u)
        H += np.outer(v, v)
    return H * (trace / np.trace(H))


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else "all"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = {}
    jobs = ["ctrl", "n1", "n2a", "n2s"] if job == "all" else [job]
    for j in jobs:
        t0 = time.time()
        if j == "ctrl":
            for D, tr, nt in [(9, 4.0, 20), (18, 16.0, 60)]:
                H = separable_control(D, tr, nt, seed + D)
                r, _, _ = run_cg(H, rounds, seed, f"ctrl D={D}")
                r["trace"] = tr
                out[f"ctrl_D{D}"] = r
                print(f"RESULT ctrl D={D}: {r}", flush=True)
        else:
            n, cas = {"n1": (1, 3.0), "n2a": (2, 4.0), "n2s": (2, 8.0)}[j]
            H, dB = block(n, cas)
            print(
                f"{j}: n={n} Casimir={cas} dB={dB} D={H.shape[0]} trace={np.trace(H):.6f} minEig={np.linalg.eigvalsh(H)[0]:.3e}",
                flush=True,
            )
            r, vecs, c = run_cg(H, rounds, seed, j)
            r["eps_U"] = r["t"] / n
            r["n"] = n
            r["trace"] = float(np.trace(H))
            out[j] = r
            np.savez(f"cg_{j}.npz", vecs=np.array(vecs), c=c, H=H)
            print(f"RESULT {j}: {r}  ({time.time() - t0:.0f}s)", flush=True)
        with open(f"results_upper_{job}.json", "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
