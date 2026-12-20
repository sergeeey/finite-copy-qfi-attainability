"""Cross-check: the exact integer model 18*G_n (exact_tiles.py) against the independent float construction tiles_dps.Gn_matrix, n = 1, 2, 3.

The float construction builds G_1 from normalised unextendible-product-basis projectors; the exact one from the integer UPB directions.
They must agree to rounding: max |18 * G_float - G_int|.  Run: python -I check_exact_vs_float.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_tiles as et  # noqa: E402
import tiles_dps as td  # noqa: E402


def main():
    G1, _ = td.tiles_G1()
    for n in (1, 2, 3):
        Gf = td.Gn_matrix(G1, n)
        Gi = np.array(et.Gn_int(n), dtype=float)
        print(
            f"n={n}: shapes {Gf.shape} {Gi.shape}; max|18*G_float - G_int| = {np.max(np.abs(18 * Gf - Gi)):.3e}; imag part {np.max(np.abs(Gf.imag)):.1e}"
        )


if __name__ == "__main__":
    main()
