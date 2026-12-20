"""Control C11 (PROTOCOL.md, revision R5, written before this file): known-answer test of the n = 2 code path.

A real-separable integer G with parts in the symmetric and the antisymmetric sector, weight N = 2 F^Q (not the
identity). Truth: Phi_N(G) = Tr((N^-1 (x) I) G). The bound goes through the same functions as the n = 2 cases.
"""

import json
import os
import random
import sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certify_upper_exact as cu  # noqa: E402
import verify_upper_exact as vu  # noqa: E402

K = 3


def main():
    _, N = vu.model(2, "qfi_inverse")
    I3 = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]
    Ninv = vu.inverse_times(N, I3)
    rng = np.random.default_rng(20261216)
    G = [[Fr(0)] * 27 for _ in range(27)]
    truth = {"sym": Fr(0), "anti": Fr(0)}
    terms = []
    for sector, count, sign in (("sym", 8, 1), ("anti", 3, -1)):
        made = 0
        while made < count:
            lam = [int(v) for v in rng.integers(-2, 3, size=3)]
            a = [int(v) for v in rng.integers(-2, 3, size=3)]
            b = [int(v) for v in rng.integers(-2, 3, size=3)]
            x = [a[p] * b[q] + sign * b[p] * a[q] for p in range(3) for q in range(3)]
            if not any(lam) or not any(x):
                continue
            made += 1
            terms.append((sector, lam, a, b))
            vec = [lam[i] * x[t] for i in range(3) for t in range(9)]
            for p in range(27):
                if vec[p]:
                    for q in range(27):
                        G[p][q] += vec[p] * vec[q]
            truth[sector] += sum(
                Ninv[i][j] * lam[i] * lam[j] for i in range(3) for j in range(3)
            ) * sum(t * t for t in x)
    total_truth = sum(
        Ninv[i][j] * G[j * 9 + t][i * 9 + t] for i in range(3) for j in range(3) for t in range(9)
    )
    assert total_truth == truth["sym"] + truth["anti"]

    B = cu.te.sym_basis_int(2)
    IB = cu.kron_I(B.tolist())
    GB_builder = cu.mat_mul(cu.mat_mul(cu.transpose(IB), G), IB)
    W_builder = cu.frac_matrix(B.T @ B)
    sec = cu.certify_sector(GB_builder, N, W_builder, 6, 3, "C11 sector path")

    Bcols = [[int(v) for v in col] for col in B.T.tolist()]
    GB = vu.compress(G, Bcols)
    W = vu.gram(Bcols)
    valid, detail, bound = vu.check_sector(sec, GB, N, W, random.Random(7))
    anti = vu.anti_trace(G, Ninv)
    total = bound + anti
    res = {
        "certificate_valid": bool(valid),
        "basis_ok": bool(vu.sym2_basis_ok(Bcols) and vu.ldl_positive(W)),
        "builder_and_verifier_compression_agree": GB == GB_builder and W == W_builder,
        "anti_trace_equals_truth": anti == truth["anti"],
        "sym_bound_not_below_truth": bound >= truth["sym"],
        "sym_relative_excess": float((bound - truth["sym"]) / truth["sym"]),
        "total_relative_excess": float((total - total_truth) / total_truth),
        "truth_sym": float(truth["sym"]),
        "truth_anti": float(truth["anti"]),
        "bound_sym": float(bound),
        "anti_trace": float(anti),
    }
    res["pass"] = bool(
        res["certificate_valid"]
        and res["basis_ok"]
        and res["builder_and_verifier_compression_agree"]
        and res["anti_trace_equals_truth"]
        and res["sym_bound_not_below_truth"]
        and res["sym_relative_excess"] <= 1e-5
        and abs(res["total_relative_excess"]) <= 1e-5
    )
    for k, v in res.items():
        print(k, v)
    if not valid:
        print("detail", detail)
    with open(os.path.join(HERE, "control_c11_sector_path.json"), "w") as f:
        json.dump({"terms": terms, **res}, f, indent=1)
    print("C11 PASS" if res["pass"] else "C11 FAIL")


if __name__ == "__main__":
    main()
