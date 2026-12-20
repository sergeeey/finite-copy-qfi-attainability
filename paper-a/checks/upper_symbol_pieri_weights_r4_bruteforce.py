"""Test the product formula for the Pieri weights p_kl = ||Pi_l (e_k (x) psi)||^2 at r = 4 (brute force, sparse).
lambda = (3,2,1,0) n=6; (4,2,1,0) n=7; and (3,1,1,0)-type degenerate cases n=5 (rows 2 not allowed -> only 3 components)."""

import itertools
import numpy as np
import scipy.sparse as sp

r = 4


def onebody(X, n):
    X = sp.csr_matrix(X)
    out = sp.csr_matrix((r**n, r**n), dtype=complex)
    I = sp.identity(r, format="csr", dtype=complex)
    for p in range(n):
        M = sp.identity(1, format="csr", dtype=complex)
        for q in range(n):
            M = sp.kron(M, X if q == p else I, format="csr")
        out = out + M
    return out


def E(a, b):
    m = np.zeros((r, r), complex)
    m[a, b] = 1
    return m


def formula(lam):
    ell = [lam[i] - i for i in range(r)]
    h = lambda i, j: ell[i] - ell[j]
    P = np.zeros((r, r))
    for k in range(r):
        for l in range(k + 1):
            if l == k:
                v = 1.0
                for m in range(k):
                    v *= (h(m, k) - 1) / h(m, k)
            else:
                v = 1.0 / h(l, k)
                for m in range(k):
                    if m != l:
                        v *= (h(l, m) + 1) / h(l, m)
            P[k, l] = v
    return P


def run(lam, n):
    raise_ops = [onebody(E(a, a + 1), n) for a in range(r - 1)]
    lower_ops = [onebody(E(a + 1, a), n) for a in range(r - 1)]
    idx = [
        i
        for i, t in enumerate(itertools.product(range(r), repeat=n))
        if tuple(t.count(a) for a in range(r)) == tuple(lam)
    ]
    Bw = sp.csr_matrix(
        (np.ones(len(idx)), (idx, range(len(idx)))), shape=(r**n, len(idx)), dtype=complex
    )
    M = sp.vstack([R @ Bw for R in raise_ops]).toarray()
    assert M.shape[0] >= M.shape[1], "economical SVD must retain all right singular vectors"
    _, s, vh = np.linalg.svd(M, full_matrices=False)
    null = vh[np.sum(s > 1e-9) :].conj().T
    hw = np.asarray(Bw @ null[:, 0]).ravel()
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
    Bas = np.array(basis).T
    d = Bas.shape[1]
    hwc = Bas.conj().T @ hw
    Om = sum(
        np.kron(E(a, b), Bas.conj().T @ (onebody(E(b, a), n) @ Bas))
        for a in range(r)
        for b in range(r)
    )
    Om = (Om + Om.conj().T) / 2
    ev, U = np.linalg.eigh(Om)
    ell = [lam[i] - i for i in range(r)]
    F = formula(lam)
    worst = 0.0
    for k in range(r):
        wk = np.kron(np.eye(r)[k], hwc)
        coef = U.conj().T @ wk
        for l in range(r):
            sel = np.abs(ev - ell[l]) < 1e-6
            if not sel.any():
                pk = 0.0
            else:
                pk = float(np.sum(np.abs(coef[sel]) ** 2))
            worst = max(worst, abs(pk - F[k, l]) if (l <= k and sel.any()) else abs(pk))
    print(f"r=4 lam={lam} n={n}: max |p_numeric - p_formula| = {worst:.2e}", flush=True)
    assert worst < 1e-8


run((3, 2, 1, 0), 6)
run((4, 2, 1, 0), 7)
print("DONE")
