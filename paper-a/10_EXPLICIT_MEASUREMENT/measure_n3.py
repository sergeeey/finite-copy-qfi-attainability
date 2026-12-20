"""Explicit 3-copy measurement for the Tiles model, checked from the definition of Fisher information (see PROTOCOL.md).

Needs numpy, sympy and ../08_TILES_SELF_CONTAINED_PACKAGE (tiles_exact.py, cert_pos_300.json, cert_pos_210.json).
Usage: python measure_n3.py
"""

import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE")
sys.path.insert(0, PKG)
import tiles_exact as te  # noqa: E402

N = 3
DH = 7  # 3 support + 4 kernel dimensions


def kron3(a):
    return np.kron(np.kron(a, a), a)


def decomposition():
    """Vectors lam (M x 3), x (M x 27) with sum_k lam lam^T (x) x x^T = G_3."""
    perms = []
    idx = np.arange(27).reshape(3, 3, 3)
    for p in itertools.permutations(range(3)):
        P = np.zeros((27, 27))
        P[idx.transpose(p).ravel(), np.arange(27)] = 1.0
        perms.append(P)
    G3int = te.Gn_int(3)
    lams, xs = [], []
    for name, block, mult in (("300", (3, 0, 0), 1), ("210", (2, 1, 0), 2), ("111", (1, 1, 1), 1)):
        Bobj = te.block_basis(block)
        B = np.array(Bobj, dtype=float)
        dual = B @ np.linalg.inv(B.T @ B)
        terms = []
        if name == "111":
            GB = np.array(te.compress(G3int, Bobj), dtype=float)
            w, U = np.linalg.eigh(GB)
            terms = [(U[:, i], np.array([1.0]), w[i]) for i in range(3) if w[i] > 1e-9]
        else:
            with open(os.path.join(PKG, f"cert_pos_{name}.json")) as f:
                cert = json.load(f)
            terms = [
                (np.array(t["m"], float), np.array(t["g"], float), t["w_num"] / t["w_den"])
                for t in cert["vectors"]
                if t["w_num"] > 0
            ]
        for m, g, w in terms:
            h = dual @ g
            for P in perms:
                lams.append(m)
                xs.append(np.sqrt(w * mult / (6 * 18)) * (P @ h))
    return np.array(lams), np.array(xs), np.array(G3int, float) / 18.0


def model():
    G1 = np.array(te.G1_int(), float) / 18.0
    w, U = np.linalg.eigh(G1)
    assert np.sum(w > 1e-9) == 4
    W = (U[:, -4:] * np.sqrt(w[-4:])).T
    A = [W[:, 3 * i : 3 * i + 3] for i in range(3)]
    L, K = [], []
    for Ai in A:
        Li = np.zeros((DH, DH), complex)
        Li[3:, :3] = Ai
        Li[:3, 3:] = Ai.conj().T
        L.append(Li)
        Ki = np.zeros((DH, DH), complex)
        Ki[3:, :3] = Ai / 2j
        Ki[:3, 3:] = (Ai / 2j).conj().T
        K.append(Ki)
    return L, K


def unitary(K, theta):
    H = sum(t * k for t, k in zip(theta, K))
    w, V = np.linalg.eigh(H)
    return (V * np.exp(1j * w)) @ V.conj().T


def qfi(K, rho0, theta, h=1e-6):
    def rho(th):
        U = unitary(K, th)
        return U @ rho0 @ U.conj().T

    r = rho(theta)
    d = [(rho(theta + h * e) - rho(theta - h * e)) / (2 * h) for e in np.eye(3)]
    p, V = np.linalg.eigh(r)
    M = [V.conj().T @ di @ V for di in d]
    S = p[:, None] + p[None, :]
    inv = np.where(S > 1e-9, 1.0 / np.where(S > 1e-9, S, 1.0), 0.0)
    return np.array([[2 * np.sum(inv * M[i] * M[j].T).real for j in range(3)] for i in range(3)])


def cfi(K, sq3, outcomes, theta, h=1e-6):
    """Classical Fisher matrix of rho(theta)^{(x)3} for effects E_a = V_a V_a^+ (V = stacked columns, outcomes = column groups)."""
    V, groups = outcomes

    def amp(th):
        U3 = kron3(unitary(K, th))
        return sq3 @ (U3.conj().T @ V)

    a = amp(theta)
    da = [(amp(theta + h * e) - amp(theta - h * e)) / (2 * h) for e in np.eye(3)]
    F = np.zeros((3, 3))
    starts = groups
    norm2 = np.add.reduceat(np.sum(np.abs(a) ** 2, axis=0), starts)
    dp = np.array([np.add.reduceat(2 * np.sum((a.conj() * di).real, axis=0), starts) for di in da])
    keep = norm2 > 1e-24
    F = (dp[:, keep] / norm2[keep]) @ dp[:, keep].T
    return F, float(norm2.sum())


def main():
    lam, x, G3 = decomposition()
    M = len(lam)
    Ghat = np.einsum("ki,kj,ka,kb->iajb", lam, lam, x, x, optimize=True).reshape(81, 81)
    res1 = np.abs(Ghat - G3).max()
    print(f"terms: {M}; reconstruction residual max|sum - G_3| = {res1:.3e}")

    L, K = model()
    digits = np.array(list(itertools.product(range(DH), repeat=3)))
    nk = (digits >= 3).sum(axis=1)
    S, K1, K2 = np.where(nk == 0)[0], np.where(nk == 1)[0], np.where(nk >= 2)[0]
    I = np.eye(DH)
    L3 = [
        np.kron(np.kron(Li, I), I) + np.kron(np.kron(I, Li), I) + np.kron(np.kron(I, I), Li)
        for Li in L
    ]
    Lmap = np.vstack([Li[np.ix_(S, K1)] for Li in L3])
    print(f"max|L L^+ - G_3| = {np.abs(Lmap @ Lmap.conj().T - G3).max():.3e}")

    U, s, Vh = np.linalg.svd(Lmap, full_matrices=True)
    r = int(np.sum(s > 1e-9))
    pinv = (Vh[:r].conj().T / s[:r]) @ U[:, :r].conj().T
    ker = Vh[r:].conj().T
    target = np.einsum("ki,ka->kia", lam, x).reshape(M, 81).T
    y = pinv @ target
    res2 = np.abs(Lmap @ y - target).max()
    print(f"rank L = {r}, dim ker L = {ker.shape[1]}; range residual = {res2:.3e}")

    X = x.T  # 27 x M
    top = np.linalg.eigvalsh(X @ X.T).max()
    kappa = np.sqrt(2 * top)
    R = np.eye(27) - (X @ X.T) / kappa**2
    rw, rv = np.linalg.eigh(R)
    print(f"kappa = {kappa:.6f}; min eig R = {rw.min():.3e}")

    plus = np.zeros((343, M), complex)
    minus = np.zeros((343, M), complex)
    plus[S], minus[S] = X, -X
    plus[K1] = minus[K1] = kappa * y
    pm = np.zeros((343, 2 * M), complex)
    pm[:, 0::2], pm[:, 1::2] = plus / (np.sqrt(2) * kappa), minus / (np.sqrt(2) * kappa)
    zz = np.zeros((343, ker.shape[1]), complex)
    zz[K1] = ker
    RR = np.zeros((343, 27), complex)
    RR[S] = rv * np.sqrt(np.clip(rw, 0, None))
    PP = np.zeros((343, len(K2)), complex)
    PP[K2, np.arange(len(K2))] = 1
    V = np.hstack([pm, zz, RR, PP])
    res3 = np.abs(V @ V.conj().T - np.eye(343)).max()
    nz = ker.shape[1]
    groups = list(range(2 * M)) + list(range(2 * M, 2 * M + nz)) + [2 * M + nz, 2 * M + nz + 27]
    merged = list(range(0, 2 * M, 2)) + groups[2 * M :]
    print(f"outcomes: {len(groups)}; completeness residual max|sum E - I| = {res3:.3e}")

    rng = np.random.default_rng(1)
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Qrand = B @ B.conj().T
    Qrand /= np.trace(Qrand).real
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    Z = rng.normal(size=(343, 343)) + 1j * rng.normal(size=(343, 343))
    Haar = np.linalg.qr(Z)[0]

    for label, Q in (("Q = I/3", np.eye(3) / 3), ("Q random", Qrand)):
        rho0 = np.zeros((DH, DH), complex)
        rho0[:3, :3] = Q
        w, v = np.linalg.eigh(Q)
        sqQ = np.zeros((3, DH), complex)
        sqQ[:, :3] = (v * np.sqrt(w)) @ v.conj().T
        sq3 = kron3(sqQ)  # 27 x 343, sq3^+ sq3 = rho0^{(x)3}
        analytic = np.array(
            [
                [
                    np.trace(Q @ (Lmap_block(L, i).conj().T @ Lmap_block(L, j))).real
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )
        F0 = qfi(K, rho0, np.zeros(3))
        print(
            f"\n{label}: F^Q eigenvalues {np.round(np.linalg.eigvalsh(F0), 6)}; max|F^Q - Re Tr(Q T)| = {np.abs(F0 - analytic).max():.2e}"
        )
        for t in (0.0, 1e-2, 1e-3, 1e-4):
            th = t * direction
            target_F = 3 * qfi(K, rho0, th)
            F, total = cfi(K, sq3, (V, groups), th)
            err = np.linalg.norm(F - target_F) / np.linalg.norm(target_F)
            low = np.linalg.eigvalsh(target_F - F).min()
            print(
                f"  t = {t:g}: total probability {total:.12f}; rel. error |F^C - 3F^Q| = {err:.3e}; min eig(3F^Q - F^C) = {low:.2e}"
            )
        target_F = 3 * F0
        for name, outs in (
            ("random projective", (Haar, list(range(343)))),
            ("merged +x/-x", (V, merged)),
        ):
            F, _ = cfi(K, sq3, outs, np.zeros(3))
            err = np.linalg.norm(F - target_F) / np.linalg.norm(target_F)
            print(f"  control {name}: rel. gap = {err:.3e}")

    print(
        f"\nsummary: reconstruction {res1:.1e}, range {res2:.1e}, completeness {res3:.1e}, min eig R {rw.min():.1e}"
    )


def Lmap_block(L, i):
    """A_i, the kernel-support block of L_i."""
    return L[i][3:, :3]


if __name__ == "__main__":
    main()
