"""Independent re-check of the saved upper-bound decompositions (cg_n1.npz, cg_n2s.npz, cg_n2a.npz).

For each file: rebuild the block H from the model (not from the npz), then check
  (1) the saved H equals the rebuilt H,
  (2) every weight c_i >= 0,
  (3) max |H + t I - sum_i c_i v_i v_i^T| is small, where t is read from results_upper_<job>.json,
  (4) every v_i is a product vector lam (x) u (rank-1 reshape, 2nd singular value ~ 0).
Light CPU: single thread, no solver.  numpy only.   Usage: python -I verify_upper.py
"""

import json

import numpy as np

import thresholds_upper as tu

JOBS = {"n1": (1, 3.0), "n2a": (2, 4.0), "n2s": (2, 8.0)}


def main():
    for job, (n, cas) in JOBS.items():
        try:
            z = np.load(f"cg_{job}.npz")
            res = json.load(open(f"results_upper_{job}.json"))[job]
        except FileNotFoundError:
            print(f"{job}: files missing, skipped")
            continue
        H, dB = tu.block(n, cas)
        D = H.shape[0]
        V = z["vecs"]
        c = z["c"]
        t = res["t"]
        recon = (V.T * c) @ V
        resid = np.abs(H + t * np.eye(D) - recon)
        sv2 = max(np.linalg.svd(v.reshape(3, dB), compute_uv=False)[1] for v in V)
        print(
            f"{job}: n={n} D={D} columns={len(c)} |H_saved-H_rebuilt|max={np.abs(z['H'] - H).max():.2e} "
            f"min c={c.min():.2e} t={t:.10f} eps_U={t / n:.10f} max residual={resid.max():.2e} "
            f"fro residual={np.linalg.norm(resid):.2e} max 2nd singular value of lam(x)u reshapes={sv2:.2e}"
        )


if __name__ == "__main__":
    main()
