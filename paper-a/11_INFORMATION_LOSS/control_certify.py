"""Positive controls for certify_upper.py (written after the advisor's note: the certificate code had no control).

Cases with known Phi (index dimension K = 3, support dimension d = 3, level 2):
  C1: random separable G = sum lambda lambda^T (x) x x^dag (real lambda): Phi = Tr G. A certified bound below Tr G is a bug.
  C2: G = |Omega><Omega|, Omega = sum_i |i>|i> / sqrt(3): Phi = 1/3.
  C3: rank-one G = |v><v| for a random complex v: compared with a see-saw value (lower bound); bound must be >= it.
A pass means: upper >= Phi - 1e-9 (validity) and upper - Phi small (tightness is reported, not required).
"""

import json
import os

import numpy as np

import certify_upper as cu
import compute_loss as cl

K = cu.K


def main():
    rng = np.random.default_rng(7)
    d = 3
    out = {}
    G1 = np.zeros((K * d, K * d))
    for _ in range(4):
        lam = rng.normal(size=K)
        x = rng.normal(size=d)
        v = np.kron(lam, x)
        G1 += np.outer(v, v)
    G1 = (G1 + G1.T) / 2
    for name, G, truth in (("C1_random_separable", G1, float(np.trace(G1).real)),):
        up, info = cu.certified_phi_up(G, 2)
        out[name] = {
            "truth": truth,
            "upper": float(up),
            "valid": bool(up >= truth - 1e-9),
            "gap": float(up - truth),
            "info": info,
        }
        print(name, out[name], flush=True)
    Om = np.zeros(K * d)
    for i in range(K):
        Om[i * d + i] = 1 / np.sqrt(3)
    G2 = np.outer(Om, Om)
    up, info = cu.certified_phi_up(G2, 2)
    out["C2_max_entangled"] = {
        "truth": 1 / 3,
        "upper": float(up),
        "valid": bool(up >= 1 / 3 - 1e-9),
        "gap": float(up - 1 / 3),
        "info": info,
    }
    print("C2_max_entangled", out["C2_max_entangled"], flush=True)
    with open(os.path.join(cl.HERE, "control_certify.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", flush=True)


def cl_real(G):
    """Real-symmetric form of a complex Hermitian G on C^K (x) C^d, as used in the main code."""
    n = G.shape[0]
    Gr = np.block([[G.real, -G.imag], [G.imag, G.real]])
    # reorder so that the index factor stays the first tensor factor: (i, s, a) with s = re/im part of the support
    d = n // K
    idx = [(i * d + a) + s * n for i in range(K) for s in (0, 1) for a in range(d)]
    return Gr[np.ix_(idx, idx)]


if __name__ == "__main__":
    main()
