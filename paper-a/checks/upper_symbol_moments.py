"""Deterministic check of the upper-symbol lemma via moments (protocol rev3, T3).

Omega = sum_ab E_ab (x) d rho(E_ba) on C^r (x) V_lambda. The lemma  d rho(X) = d * Int Tr(X g L g^dag) P_g dg,
L_k = lambda_k + r + 1 - 2k, is equivalent to Phi = Omega, where Phi is the twirl of d * (L (x) P).
Phi lies in the commutant = span of the Pieri projectors, which are polynomials in Omega with distinct
eigenvalues omega_l = lambda_l + 1 - l. Hence Phi = Omega iff, for m = 0..K-1 (K = number of distinct
eigenvalues of Omega),  d * sum_k L_k <w_k|Omega^m|w_k> = Tr Omega^{m+1},  w_k = e_k (x) hw.
This script evaluates both sides for every lambda with r = 3 (n <= 5) and r = 4 (n <= 3),
checks the eigenvalues of Omega, and checks all m up to r (more than needed).
"""

import itertools
import numpy as np


def onebody(X, n, r):
    out = np.zeros((r**n, r**n), complex)
    for p in range(n):
        f = [np.eye(r)] * n
        f[p] = X
        M = f[0]
        for m in f[1:]:
            M = np.kron(M, m)
        out += M
    return out


def E(a, b, r):
    m = np.zeros((r, r), complex)
    m[a, b] = 1
    return m


def partitions(n, k):
    if k == 1:
        yield (n,)
        return
    for first in range(n, -1, -1):
        for rest in partitions(n - first, k - 1):
            if first >= rest[0]:
                yield (first,) + rest


def irrep_copy(lam, n, r):
    raise_ops = [onebody(E(a, a + 1, r), n, r) for a in range(r - 1)]
    lower_ops = [onebody(E(a + 1, a, r), n, r) for a in range(r - 1)]
    idx = [
        i
        for i, t in enumerate(itertools.product(range(r), repeat=n))
        if tuple(t.count(a) for a in range(r)) == tuple(lam)
    ]
    Bw = np.zeros((r**n, len(idx)), complex)
    for c, i in enumerate(idx):
        Bw[i, c] = 1
    M = np.vstack([R @ Bw for R in raise_ops])
    _, s, vh = np.linalg.svd(M)
    null = vh[np.sum(s > 1e-9) :].conj().T
    hw = Bw @ null[:, 0]
    hw /= np.linalg.norm(hw)
    basis, frontier = [hw], [hw]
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


worst = 0.0
for r, nmax in ((3, 5), (4, 3)):
    for n in range(1, nmax + 1):
        for lam in partitions(n, r):
            hw, Bas = irrep_copy(lam, n, r)
            d = Bas.shape[1]
            hwc = Bas.conj().T @ hw
            Om = sum(
                np.kron(E(a, b, r), Bas.conj().T @ onebody(E(b, a, r), n, r) @ Bas)
                for a in range(r)
                for b in range(r)
            )
            ev = np.round(np.linalg.eigvalsh((Om + Om.conj().T) / 2), 8)
            distinct = sorted(set(ev.tolist()))
            allowed = [l for l in range(r) if l == 0 or lam[l - 1] > lam[l]]
            omega = sorted(lam[l] + 1 - (l + 1) for l in allowed)
            assert np.allclose(distinct, omega), (lam, distinct, omega)
            Lv = [lam[k] + r + 1 - 2 * (k + 1) for k in range(r)]
            w = [np.kron(np.eye(r)[k], hwc) for k in range(r)]
            for m in range(0, r + 1):
                Om_m = np.linalg.matrix_power(Om, m)
                lhs = d * sum(Lv[k] * (w[k].conj() @ Om_m @ w[k]).real for k in range(r))
                rhs = np.trace(np.linalg.matrix_power(Om, m + 1)).real
                err = abs(lhs - rhs) / max(1.0, abs(rhs))
                worst = max(worst, err)
                assert err < 1e-8, (r, lam, m, lhs, rhs)
            print(
                f"r={r} n={n} lam={lam} dim={d}: Omega eigenvalues {omega} OK; moments m=0..{r} match"
            )
print("worst relative error:", worst)
print("DONE")
