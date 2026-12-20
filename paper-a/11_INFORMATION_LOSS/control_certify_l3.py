"""Level-3 positive control of certify_upper.py (the level used for the n = 2 symmetric sector, support dimension 6).

C1: random real separable G, K = 3, d = 6: Phi = Tr G. C2: rank-3 maximally entangled vector, Phi = 1/3.
A certified bound below the known value is a bug. Written after the n = 2 run (post-hoc control; see RESULTS.md C7).
"""

import json
import os

import numpy as np

import certify_upper as cu
import compute_loss as cl

K = cu.K


def main():
    rng = np.random.default_rng(11)
    d = 6
    out = {}
    G1 = np.zeros((K * d, K * d))
    for _ in range(5):
        v = np.kron(rng.normal(size=K), rng.normal(size=d))
        G1 += np.outer(v, v)
    G1 = (G1 + G1.T) / 2
    tr = float(np.trace(G1))
    up, info = cu.certified_phi_up(G1, 3)
    out["C1_l3"] = {
        "truth": tr,
        "upper": float(up),
        "valid": bool(up >= tr - 1e-9),
        "gap": float(up - tr),
        "info": info,
    }
    print("C1_l3", out["C1_l3"], flush=True)
    Om = np.zeros(K * d)
    for i in range(K):
        Om[i * d + i] = 1 / np.sqrt(3)
    up, info = cu.certified_phi_up(np.outer(Om, Om), 3)
    out["C2_l3"] = {
        "truth": 1 / 3,
        "upper": float(up),
        "valid": bool(up >= 1 / 3 - 1e-9),
        "gap": float(up - 1 / 3),
        "info": info,
    }
    print("C2_l3", out["C2_l3"], flush=True)
    with open(os.path.join(cl.HERE, "control_certify_l3.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
