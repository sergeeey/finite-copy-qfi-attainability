"""Checks for STEP3_AND_THETA_2026-12-16.md. Light: numpy, sympy, four n=1 SDPs.

T1  chain  Tr(Lam F_C) <= sum_a mu(Y_a) <= (Tr|sqrt(G) sqrt(sigma)|)^2 <= Tr(Lam F_Q) on random models with
    L_SS != 0, random rank-one POVMs, sigma built from the POVM with weights q_a = mu_a / sum mu.
    Negative control: uniform weights q_a = 1/N must break the middle inequality somewhere.
T2  exact: [T_i(th), T_j(th)] for the Tiles blocks, T_i(th) = sum_k th_k T_ik (integers, symbolic th).
T3  P_S [L_i, L_j] P_S at finite theta from the model against the predicted order-theta^2 term (1/12)[T_i(th), T_j(th)].
T4  n=1: upper bound Phi(G_theta) by the moment SDP of compute_loss.py, against the POVM values found earlier.
"""

import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "11_INFORMATION_LOSS"))
import compute_loss as cl  # noqa: E402

te = cl.te


def hsqrt(M):
    w, V = np.linalg.eigh((M + M.conj().T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def full_gram(Q, Lrows, Lam):
    """G = M M^+, M u = (sqrt(Lam) x sqrt(Q)) (P_S L_i u)_i ; Lrows[i] = P_S L_i (d x D)."""
    M = np.kron(hsqrt(Lam), hsqrt(Q)) @ np.vstack(Lrows)
    return M @ M.conj().T, M


# ---------- T1 ----------
def t1(rng, trials=300):
    worst = [np.inf] * 3
    control_broken = 0
    for _ in range(trials):
        m, d, k = 3, 3, 4
        D = d + k
        q = rng.random(d) + 0.05
        Q = np.diag(q / q.sum())
        rows = []
        for _i in range(m):
            X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            B = rng.normal(size=(d, k)) + 1j * rng.normal(size=(d, k))
            rows.append(np.hstack([(X + X.conj().T) / 2, B]))
        R = rng.normal(size=(m, m))
        Lam = R @ R.T
        G, M = full_gram(Q, rows, Lam)
        N = 20
        Z = rng.normal(size=(D, N)) + 1j * rng.normal(size=(D, N))
        u = np.linalg.inv(hsqrt(Z @ Z.conj().T)) @ Z
        F = np.zeros((m, m))
        mus, es = [], []
        for a in range(N):
            x = u[:d, a]
            p = float(np.real(x.conj() @ Q @ x))
            dp = np.array([np.real(x.conj() @ Q @ (r @ u[:, a])) for r in rows])
            F += np.outer(dp, dp) / p
            Y = (M @ u[:, a]).reshape(m, d)
            w, V = np.linalg.eigh(np.real(Y.conj() @ Y.T))
            s = V[:, -1] @ Y
            mus.append(w[-1])
            es.append(np.kron(V[:, -1], s / np.linalg.norm(s)))
        mus, E = np.array(mus), np.array(es).T
        c = mus.sum()

        def fid(qq):
            return (
                np.linalg.svd(hsqrt(G) @ hsqrt((E * qq) @ E.conj().T), compute_uv=False).sum() ** 2
            )

        f = fid(mus / c)
        tq = float(np.real(np.trace(G)))
        for j, v in enumerate([c - np.sum(Lam * F), f - c, tq - f]):
            worst[j] = min(worst[j], v / tq)
        control_broken += fid(np.full(N, 1 / N)) < c - 1e-9
    print("T1 smallest relative slack of the three inequalities:", ["%.3e" % v for v in worst])
    print("T1 negative control (uniform weights) violates c <= F in", control_broken, "of", trials)


# ---------- T2 ----------
def t2():
    G = sp.Matrix(np.array(te.G1_int()).astype(int).tolist())
    T = [[G[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] for j in range(3)] for i in range(3)]
    print("T2 blocks symmetric:", all(T[i][j] == T[i][j].T for i in range(3) for j in range(3)))
    th = sp.symbols("a b c", real=True)
    Tt = [sum((th[k] * T[i][k] for k in range(3)), sp.zeros(3)) for i in range(3)]
    eqs = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        C = (Tt[i] * Tt[j] - Tt[j] * Tt[i]).applyfunc(sp.expand)
        ent = [sp.factor(C[r, s]) for r, s in ((0, 1), (0, 2), (1, 2))]
        eqs += [e for e in ent if e != 0]
        print("T2 [T_%d, T_%d] entries (01,02,12):" % (i + 1, j + 1), ent)
    print(
        "T2 Groebner basis of the vanishing ideal:",
        sp.groebner(eqs, *th).exprs if eqs else "all zero",
    )
    sos = sp.expand(sum(e**2 for e in eqs))
    print("T2 sum of squares of the entries:", sos)
    return [[np.array(T[i][j], float) / 18 for j in range(3)] for i in range(3)]


# ---------- model at theta, moving frame ----------
def rows_at(Kg, th, q):
    U, dU = cl.unitary_and_derivs(Kg, th)
    rows = []
    for d in dU:
        W = U.conj().T @ d
        A = W[:3, :3]
        LSS = 2 * (A * q[None, :] - q[:, None] * A) / (q[:, None] + q[None, :])
        LKS = 2 * W[3:, :3]
        rows.append(np.hstack([LSS, LKS.conj().T]))
    return rows


def sld_check(Kg, th, q):
    U, dU = cl.unitary_and_derivs(Kg, th)
    r0 = np.diag(np.concatenate([q, np.zeros(4)]))
    err = 0
    for d, row in zip(dU, rows_at(Kg, th, q)):
        dr = U.conj().T @ (d @ r0 @ U.conj().T + U @ r0 @ d.conj().T) @ U
        L = np.zeros((7, 7), complex)
        L[:3] = row
        L[:, :3] = row.conj().T
        err = max(err, np.abs((L @ r0 + r0 @ L) / 2 - dr).max())
    return err


def t3(Kg, T):
    rng = np.random.default_rng(5)
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    for name, q in (("I/3", np.ones(3) / 3), ("(.5,.3,.2)", np.array([0.5, 0.3, 0.2]))):
        for eps in (0.4, 0.2, 0.1, 0.05):
            th = eps * v
            R = rows_at(Kg, th, q)
            Tt = [sum(th[k] * T[i][k] for k in range(3)) for i in range(3)]
            num = den = 0.0
            for i in range(3):
                for j in range(i):
                    C = R[i] @ R[j].conj().T - R[j] @ R[i].conj().T
                    P = (Tt[i] @ Tt[j] - Tt[j] @ Tt[i]) / 12
                    num += np.linalg.norm(C - P) ** 2
                    den += np.linalg.norm(P) ** 2
            print(
                "T3 Q=%s |th|=%.2f |predicted|=%.3e rel.err=%.2e SLD residual=%.1e"
                % (name, eps, den**0.5, (num / den) ** 0.5, sld_check(Kg, th, q))
            )


def t4(Kg):
    found = {
        ("u", (0, 0, 0)): 2.8585286935,
        ("A", (0, 0, 0)): 2.8705067223,
        ("u", (1, 0.5, 0.2)): 2.8567402793,
        ("A", (1, 0.5, 0.2)): 2.8681737458,
    }
    qs = {"u": np.ones(3) / 3, "A": np.array([0.5, 0.3, 0.2])}
    for (qn, th), low in found.items():
        q = qs[qn]
        R = rows_at(Kg, np.array(th, float), q)
        FQ = np.array([[np.real(np.trace(np.diag(q) @ a @ b.conj().T)) for b in R] for a in R])
        Lam = np.linalg.inv((FQ + FQ.T) / 2)
        G, _ = full_gram(np.diag(q), R, Lam)
        im = np.abs(G.imag).max()
        G = (G.real + G.real.T) / 2
        ss = cl.seesaw(G, starts=20)[0]
        up, info = cl.upper_bound(G, level=2)
        print(
            "T4 Q=%s th=%s Im=%.0e POVM found=%.7f Phi see-saw=%.7f Phi upper=%.7f loss>=%.4f%% %s %.1e"
            % (qn, th, im, low, ss, up, 100 * (1 - up / 3), info["status"], info["residual"]),
            flush=True,
        )


if __name__ == "__main__":
    t1(np.random.default_rng(0))
    T = t2()
    _, _, Kg, _ = cl.model()
    t3(Kg, T)
    t4(Kg)
    print("DONE")
