"""Level-1 DPS (SCS, eps 1e-6) for the n = 3 symmetric block lambda = (3,0,0) (dim_V = 10, N = 300) of the Tiles model,
plus the positive control (random real-separable operator on R^3 (x) C^10 with the same trace).
Usage: python -I tiles_dps_n3.py target|sepctl
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_dps_fast as tf  # noqa: E402

mode = sys.argv[1]
G1, _ = td.tiles_G1()
Gn = td.Gn_matrix(G1, 3)
target = None
for val, Q in td.casimir_blocks(3).items():
    if Q.shape[1] == 10:
        target = td.restrict(Gn, Q, td.R**3)
assert target is not None
tr = float(np.trace(target).real)
if mode == "target":
    print(
        "n=3 Sym3 (dim_V=10) SCS eps1e-6:",
        tf.dps_pmin_fast(target, 10, solver="SCS", eps=1e-6),
        flush=True,
    )
else:
    rng = np.random.default_rng(4)
    Gs = np.zeros((30, 30), complex)
    for _ in range(60):
        mu = rng.normal(size=3)
        phi = rng.normal(size=10) + 1j * rng.normal(size=10)
        Gs += np.kron(np.outer(mu, mu), np.outer(phi, phi.conj()))
    Gs *= tr / np.trace(Gs).real
    print(
        "sep control 3x10 (trace",
        tr,
        ") SCS eps1e-6:",
        tf.dps_pmin_fast(Gs, 10, solver="SCS", eps=1e-6),
        flush=True,
    )
