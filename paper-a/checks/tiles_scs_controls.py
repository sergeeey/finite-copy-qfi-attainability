"""Calibration of the SCS solver used for the n = 2 symmetric block of the Tiles model (reviewer request).

Usage: python -I tiles_scs_controls.py MODE
  MODE = n1      : the n = 1 block (dim_V = 3) with SCS eps 1e-6; known CLARABEL value 0.135188
  MODE = sepctl  : a random real-separable G on R^3 (x) C^6 with the trace of the n = 2 symmetric block,
                   SCS eps 1e-6; expected p_min ~ 0 (this is the positive control at the target size N = 108)
  MODE = target8 : the target n = 2 symmetric block with SCS eps 1e-8 (stability of the reported 0.0195)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiles_dps as td  # noqa: E402
import tiles_dps_fast as tf  # noqa: E402

mode = sys.argv[1]
G1, _ = td.tiles_G1()
if mode == "n1":
    Gn = td.Gn_matrix(G1, 1)
    for val, Q in td.casimir_blocks(1).items():
        Gb = td.restrict(Gn, Q, td.R)
        print(
            "n=1 SCS eps1e-6:", tf.dps_pmin_fast(Gb, Q.shape[1], solver="SCS", eps=1e-6), flush=True
        )
else:
    Gn = td.Gn_matrix(G1, 2)
    target = None
    for val, Q in td.casimir_blocks(2).items():
        if Q.shape[1] == 6:
            target = td.restrict(Gn, Q, td.R**2)
    assert target is not None
    tr = float(np.trace(target).real)
    if mode == "sepctl":
        rng = np.random.default_rng(3)
        Gs = np.zeros((18, 18), complex)
        for _ in range(30):
            mu = rng.normal(size=3)
            phi = rng.normal(size=6) + 1j * rng.normal(size=6)
            Gs += np.kron(np.outer(mu, mu), np.outer(phi, phi.conj()))
        Gs *= tr / np.trace(Gs).real
        print(
            "sep control (3x6, trace",
            tr,
            ") SCS eps1e-6:",
            tf.dps_pmin_fast(Gs, 6, solver="SCS", eps=1e-6),
            flush=True,
        )
    elif mode == "target8":
        print(
            "target n=2 Sym2 SCS eps1e-8:",
            tf.dps_pmin_fast(target, 6, solver="SCS", eps=1e-8),
            flush=True,
        )
