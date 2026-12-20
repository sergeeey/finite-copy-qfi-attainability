"""T1: test the upper-symbol formula for one-body operators on U(3) irreps inside (C^3)^{(x)n}.
T2: t* for the Conlon E.5 family."""

import itertools
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(20261212)
r = 3


def onebody(X, n):
    dim = r**n
    out = np.zeros((dim, dim), complex)
    for p in range(n):
        f = [np.eye(r)] * n
        f[p] = X
        M = f[0]
        for m in f[1:]:
            M = np.kron(M, m)
        out += M
    return out


def E(a, b):
    m = np.zeros((r, r), complex)
    m[a, b] = 1
    return m


def irrep_copy(lam, n):
    """orthonormal basis of one copy of V_lambda, and its highest-weight vector."""
    H = [onebody(E(a, a), n) for a in range(r)]
    raise_ops = [onebody(E(a, a + 1), n) for a in range(r - 1)]
    lower_ops = [onebody(E(a + 1, a), n) for a in range(r - 1)]
    dim = r**n
    # weight space lam: product basis vectors with counts lam
    idx = [
        i
        for i, t in enumerate(itertools.product(range(r), repeat=n))
        if tuple(t.count(a) for a in range(r)) == tuple(lam)
    ]
    Bw = np.zeros((dim, len(idx)), complex)
    for c, i in enumerate(idx):
        Bw[i, c] = 1
    # hw vectors: kernel of raising ops restricted to weight space
    M = np.vstack([R @ Bw for R in raise_ops])
    _, s, vh = np.linalg.svd(M)
    null = vh[np.sum(s > 1e-9) :].conj().T
    assert null.shape[1] >= 1, lam
    hw = Bw @ null[:, 0]
    hw /= np.linalg.norm(hw)
    for a in range(r):
        assert np.allclose(H[a] @ hw, lam[a] * hw)
    # orbit span under lowering operators
    basis = [hw]
    frontier = [hw]
    while frontier:
        new = []
        for v in frontier:
            for L in lower_ops:
                w = L @ v
                Q = np.array(basis).T
                w = w - Q @ (Q.conj().T @ w)
                if np.linalg.norm(w) > 1e-8:
                    w /= np.linalg.norm(w)
                    basis.append(w)
                    new.append(w)
        frontier = new
    return hw, np.array(basis).T


def haar(k):
    z = (rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))) / np.sqrt(2)
    q, rr = np.linalg.qr(z)
    return q * (np.diag(rr) / np.abs(np.diag(rr)))


def kpow(g, n):
    M = g
    for _ in range(n - 1):
        M = np.kron(M, g)
    return M


def partitions(n, k):
    if k == 1:
        yield (n,)
        return
    for first in range(n, -1, -1):
        for rest in partitions(n - first, k - 1):
            if not rest or first >= rest[0]:
                yield (first,) + rest


NS = 200000
delta2 = np.array([r + 1 - 2 * (k + 1) for k in range(r)], float)
print("T1: upper symbol test, r=3")
for n in (3, 4):
    for lam in partitions(n, r):
        hw, Bas = irrep_copy(lam, n)
        d = Bas.shape[1]
        Xs = []
        for _ in range(4):
            Z = rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r))
            Xs.append((Z + Z.conj().T) / 2)
        targets = [Bas.conj().T @ onebody(X, n) @ Bas for X in Xs]
        # accumulate d * E[ <g e_k|X|g e_k> psi psi^dag ] in the copy basis, per k and per X
        acc = np.zeros((len(Xs), r, d, d), complex)
        acc2 = np.zeros((len(Xs), r, d, d))
        for s_ in range(NS // 10 if n == 4 else NS // 4):
            g = haar(r)
            psi = Bas.conj().T @ (kpow(g, n) @ hw)
            P = np.outer(psi, psi.conj())
            for xi, X in enumerate(Xs):
                gxg = g.conj().T @ X @ g
                for k in range(r):
                    term = gxg[k, k].real * P
                    acc[xi, k] += term
                    acc2[xi, k] += np.abs(term) ** 2
        ns = NS // 10 if n == 4 else NS // 4
        mean = d * acc / ns
        se = d * np.sqrt(np.maximum(acc2 / ns - np.abs(acc / ns) ** 2, 0) / ns)
        # least squares for L: sum_k L_k mean[x,k] = target[x]
        Amat = np.concatenate(
            [np.stack([mean[xi, k].ravel() for k in range(r)], axis=1) for xi in range(len(Xs))]
        )
        bvec = np.concatenate([t.ravel() for t in targets])
        Ar = np.vstack([Amat.real, Amat.imag])
        br = np.concatenate([bvec.real, bvec.imag])
        Lfit, *_ = np.linalg.lstsq(Ar, br, rcond=None)
        Lpred = np.array(lam, float) + delta2

        def resid(L):
            return np.linalg.norm(Ar @ L - br) / np.linalg.norm(br)

        print(
            f"n={n} lam={lam} dim={d} samples={ns}: L_fit={np.round(Lfit, 3)} L_pred(lam+2delta)={Lpred} "
            f"resid(pred)={resid(Lpred):.4f} resid(no shift)={resid(np.array(lam, float)):.4f} typical_se={se.mean():.4f}"
        )

print("T2: t* for Conlon E.5")
s2, s23, h = np.sqrt(2), np.sqrt(2 / 3), 1 / np.sqrt(2)
B0 = np.array([[1, 0, 0, 0, 0, 0, 0], [0, h, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, s2, s23]])
B1 = np.array([[0, s2, s23, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, h, 0, 0, 0]])
B2 = np.array([[0, 0, 0, 0, 0, h, 0], [0, 0, 0, s2, s23, 0, 0], [1, 0, 0, 0, 0, 0, 0]])


def ratio(mu):
    mu = mu / np.linalg.norm(mu)
    B = mu[0] * B0 + mu[1] * B1 + mu[2] * B2
    ev = np.linalg.eigvalsh(B @ B.T)
    return ev[0] / ev[-1]


best = 1.0
for _ in range(400):
    res = minimize(
        ratio, rng.normal(size=3), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12}
    )
    best = min(best, res.fun)
print(
    "t* (E.5) =",
    best,
    " threshold N_3(1/t*-1) =",
    2 * (1 / best - 1),
    " T2 requires t* <= 2/3:",
    best <= 2 / 3,
)
