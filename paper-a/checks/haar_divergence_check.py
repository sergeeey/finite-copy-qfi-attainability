"""Numerical check of two ingredients of the Haar-integration proof of Lemma 6 (Remark 6b).

(1) div F = -2 sum_k (r+1-2k) Y_kk for F(g) = g K(g), K = Y_lower - Y_upper, Y = g^dag X g,
    computed as sum_a xi_a(c_a) by central finite differences along g exp(t K_a)
    for the real basis K_a of u(r), c_a(g) = real coordinates of K(g).
(2) Pointwise identity for the fundamental representation of U(r) (lambda = (1,0,..,0), R(X) = X, v = e_1):
        d/dt P(g exp(tK(g))) |_{t=0} = {X, P(g)} - 2 h(g) P(g),   h = sum_i lambda_i Y_ii.
Run: python -I haar_divergence_check.py   (numpy, scipy)
"""

import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(7)


def haar(r):
    z = rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r))
    q, rr = np.linalg.qr(z)
    return q * (np.diag(rr) / abs(np.diag(rr)))


def herm(r):
    a = rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r))
    return (a + a.conj().T) / 2


def Kof(g, X):
    Y = g.conj().T @ X @ g
    return np.tril(Y, -1) - np.triu(Y, 1)


def basis(r):
    out = []
    for i in range(r):
        for j in range(i + 1, r):
            A = np.zeros((r, r), complex)
            A[j, i] = 1
            A[i, j] = -1
            B = np.zeros((r, r), complex)
            B[j, i] = 1j
            B[i, j] = 1j
            out += [A, B]
    return out


def coords(K, bas):
    # K = sum c_a K_a ; read off from entries (j,i) i<j: K_ji = a + i b
    r = K.shape[0]
    c = []
    for i in range(r):
        for j in range(i + 1, r):
            c += [K[j, i].real, K[j, i].imag]
    return np.array(c)


worst1 = 0.0
for r in (2, 3, 4, 5):
    bas = basis(r)
    for _ in range(5):
        g = haar(r)
        X = herm(r)
        eps = 1e-5
        div = 0.0
        for a, Ka in enumerate(bas):

            def c_a(t):
                gt = g @ expm(t * Ka)
                return coords(Kof(gt, X), bas)[a]

            div += (c_a(eps) - c_a(-eps)) / (2 * eps)
        Y = g.conj().T @ X @ g
        pred = -2 * sum((r + 1 - 2 * (k + 1)) * Y[k, k].real for k in range(r))
        worst1 = max(worst1, abs(div - pred))
print("max |div F - predicted| over r=2..5:", worst1)

worst2 = 0.0
for r in (2, 3, 4):
    for _ in range(5):
        g = haar(r)
        X = herm(r)
        K = Kof(g, X)
        e1 = np.zeros(r)
        e1[0] = 1

        def P(gg):
            u = gg @ e1
            return np.outer(u, u.conj())

        eps = 1e-6
        dP = (P(g @ expm(eps * K)) - P(g @ expm(-eps * K))) / (2 * eps)
        Y = g.conj().T @ X @ g
        h = Y[0, 0].real
        rhs = X @ P(g) + P(g) @ X - 2 * h * P(g)
        worst2 = max(worst2, np.abs(dP - rhs).max())
print("max |F(P) - ({X,P} - 2hP)| fundamental rep:", worst2)
assert worst1 < 1e-6 and worst2 < 1e-6
print("OK")
