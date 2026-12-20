"""DPS (symmetric-extension + PPT) separability test of the n-copy Gram matrix G_n for a symmetric-block model
built from the 'Tiles' unextendible product basis (Bennett et al. 1999), r = 3, k = 3.

Model: G_1 = I - sum_i |psi_i><psi_i| on R^3 (index factor, i) (x) C^3 (V factor), psi_i the five Tiles product vectors
(all REAL).  G_1 is PSD (rank 4), has symmetric blocks T_ij = T_ji (real product projectors are invariant under partial
transposition), so it defines a P0-class model with A_i^dag A_j = T_ij.  Its kernel contains the real product vectors
psi_i = mu_i (x) v_i, hence rank-deficient elements B(mu_i).

G_n = sum_p G_1^{(p)} on R^3 (x) (C^3)^{(x)n}; it splits by the gl_3 Casimir of V into isotypic blocks.
G_n is in SEP_R iff every block is separable across index | V.  A block that FAILS the DPS test certifies
non-attainability at that n (up to solver accuracy); a pass is only a relaxation.

For each block we report p_min: the smallest white-noise weight p such that (1-p)G + p tr(G) I/dim has a
level-1 DPS certificate (swap-symmetric extension on V, PPT across A|B, A|B', AB|B', B|B' via T_B', real index: T_A rho = rho).
p_min = 0 (within tolerance) means DPS-feasible.  Controls are run first (separable state; maximally entangled state).

Run: python -I tiles_dps.py   (numpy, cvxpy, clarabel)
"""

import itertools
import sys
import time

import cvxpy as cp
import numpy as np

K = 3  # index dimension (real factor)
R = 3  # support dimension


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
        np.kron(one, one) * 1.0,
    ]
    psi[4] = psi[4] / np.linalg.norm(psi[4])
    G = np.eye(9) - sum(np.outer(p, p) for p in psi)
    return G, psi


def blocks_T(G1):
    """T[i][j] = 3x3 block (a,b) of G1 with row (i,a), col (j,b)."""
    T = [[G1[i * R : (i + 1) * R, j * R : (j + 1) * R] for j in range(K)] for i in range(K)]
    return T


def one_body(T, n, p):
    """T acting on tensor factor p of (C^3)^{(x)n}."""
    ops = [np.eye(R)] * n
    ops = list(ops)
    ops[p] = T
    return kron(*ops)


def Gn_matrix(G1, n):
    T = blocks_T(G1)
    d = R**n
    G = np.zeros((K * d, K * d), complex)
    for i in range(K):
        for j in range(K):
            S = sum(one_body(T[i][j], n, p) for p in range(n))
            G[i * d : (i + 1) * d, j * d : (j + 1) * d] = S
    return G


def casimir_blocks(n):
    """orthonormal bases of the gl_3 isotypic subspaces of (C^3)^{(x)n}, keyed by Casimir eigenvalue."""
    d = R**n
    Etot = {}
    for a in range(R):
        for b in range(R):
            Eab = np.zeros((R, R))
            Eab[a, b] = 1
            Etot[(a, b)] = sum(one_body(Eab, n, p) for p in range(n))
    C = sum(Etot[(a, b)] @ Etot[(b, a)] for a in range(R) for b in range(R))
    w, U = np.linalg.eigh((C + C.conj().T) / 2)
    out = {}
    for val in sorted(set(np.round(w, 6))):
        idx = np.where(abs(w - val) < 1e-5)[0]
        out[val] = U[:, idx]
    return out


def restrict(G, Q, d):
    I = np.eye(K)
    M = np.kron(I, Q)
    return M.conj().T @ G @ M


def dps_pmin(G, dB, solver="CLARABEL", level_real_index=True):
    """minimise p: rho_AB = (1-p) G + p tr(G) I/(K dB), rho on A(K) B(dB) B'(dB), swap-symmetric in B,B', PPT."""
    N = K * dB * dB
    dims = [K, dB, dB]
    rho = cp.Variable((N, N), hermitian=True)
    p = cp.Variable()
    # swap B <-> B'
    S = np.zeros((N, N))
    for a in range(K):
        for b in range(dB):
            for c in range(dB):
                S[(a * dB + c) * dB + b, (a * dB + b) * dB + c] = 1
    tr = float(np.trace(G).real)
    target = (1 - p) * G + p * tr / (K * dB) * np.eye(K * dB)
    cons = [
        rho >> 0,
        p >= 0,
        p <= 1,
        rho == S @ rho @ S.T,
        cp.partial_trace(rho, dims, axis=2) == target,
        cp.partial_transpose(rho, dims, axis=2) >> 0,
        cp.partial_transpose(cp.partial_transpose(rho, dims, axis=1), dims, axis=2) >> 0,
    ]
    if level_real_index:
        cons.append(cp.partial_transpose(rho, dims, axis=0) == rho)
    prob = cp.Problem(cp.Minimize(p), cons)
    t0 = time.time()
    prob.solve(solver=solver)
    return prob.status, (float(p.value) if p.value is not None else None), time.time() - t0


def run_block(name, G, dB, solver="CLARABEL"):
    ev = np.linalg.eigvalsh((G + G.conj().T) / 2)
    st, p, t = dps_pmin(G, dB, solver)
    print(
        f"{name}: dim_V={dB} minEig(G)={ev[0]:.2e} rank~{int((ev > 1e-9).sum())} status={st} p_min={p} time={t:.1f}s",
        flush=True,
    )
    return p


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rng = np.random.default_rng(3)
    print("== controls ==", flush=True)
    # control 1: separable (real index) state  sum mu mu^T (x) M, V dim 3
    Gs = np.zeros((9, 9), complex)
    for _ in range(4):
        mu = rng.normal(size=3)
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        Gs += np.kron(np.outer(mu, mu), a @ a.conj().T)
    run_block("control separable", Gs, 3)
    # control 2: maximally entangled projector
    phi = np.zeros(9)
    phi[0] = phi[4] = phi[8] = 1 / np.sqrt(3)
    run_block("control max-entangled", np.outer(phi, phi), 3)
    print("== Tiles model ==", flush=True)
    G1, psi = tiles_G1()
    T = blocks_T(G1)
    print(
        "G1 minEig",
        np.linalg.eigvalsh(G1)[0],
        "| symmetric blocks max|T_ij-T_ji|",
        max(abs(T[i][j] - T[j][i]).max() for i in range(K) for j in range(K)),
    )
    # rank of B(mu)^dag B(mu) = sum mu_i mu_j T_ij at the kernel directions mu_i
    for k, ps in enumerate(psi):
        P = ps.reshape(3, 3)  # P[i,a]
        # mu is the index-factor vector of the product psi = mu (x) v: take dominant left singular vector
        U, s, Vh = np.linalg.svd(P)
        mu = U[:, 0]
        M = sum(mu[i] * mu[j] * T[i][j] for i in range(K) for j in range(K))
        print(
            f"  psi_{k + 1}: product check sv2={s[1]:.1e}; rank M(mu)={int((np.linalg.eigvalsh(M) > 1e-9).sum())}"
        )
    for n in range(1, nmax + 1):
        d = R**n
        Gn = Gn_matrix(G1, n)
        print(f"-- n = {n}: G_n size {Gn.shape} --", flush=True)
        for val, Q in casimir_blocks(n).items():
            Gb = restrict(Gn, Q, d)
            if Q.shape[1] > 12:
                print(f"  Casimir {val}: dim_V={Q.shape[1]} skipped (size)")
                continue
            run_block(f"  n={n} Casimir={val}", Gb, Q.shape[1])


if __name__ == "__main__":
    main()
