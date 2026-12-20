"""Lemma 6 moment check for r=4 with four Pieri components (strictly decreasing lambda), sparse.
lambda = (3,2,1,0) n=6 and (4,2,1,0) n=7. Same identities as moment_check.py (m = 0..4)."""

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


def run(lam, n):
    raise_ops = [onebody(E(a, a + 1), n) for a in range(r - 1)]
    lower_ops = [onebody(E(a + 1, a), n) for a in range(r - 1)]
    # highest weight vector: symmetrise-free construction via null space of raising ops on weight space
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
    # null space has dim = multiplicity m_lambda; take one vector
    hw = Bw @ null[:, 0]
    hw = np.asarray(hw).ravel()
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
    ev = sorted(set(np.round(np.linalg.eigvalsh((Om + Om.conj().T) / 2), 6).tolist()))
    omega = sorted(lam[l] + 1 - (l + 1) for l in range(r) if l == 0 or lam[l - 1] > lam[l])
    assert np.allclose(ev, omega), (ev, omega)
    Lv = [lam[k] + r + 1 - 2 * (k + 1) for k in range(r)]
    w = [np.kron(np.eye(r)[k], hwc) for k in range(r)]
    worst = 0.0
    for m in range(0, 5):
        Om_m = np.linalg.matrix_power(Om, m)
        lhs = d * sum(Lv[k] * (w[k].conj() @ Om_m @ w[k]).real for k in range(r))
        rhs = np.trace(np.linalg.matrix_power(Om, m + 1)).real
        err = abs(lhs - rhs) / max(1.0, abs(rhs))
        worst = max(worst, err)
        assert err < 1e-7, (lam, m, lhs, rhs)
    print(
        f"r=4 n={n} lam={lam} dim={d} multiplicity-null-dim={null.shape[1]}: Omega eigenvalues {omega}; moments m=0..4 match, worst rel err {worst:.2e}",
        flush=True,
    )


run((3, 2, 1, 0), 6)
run((4, 2, 1, 0), 7)
print("DONE")
