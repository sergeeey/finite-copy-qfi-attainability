"""Independent exact verifier for lower_exact_certificates.json (PROTOCOL.md, revision R4).

Standard library and the integer model only. For every certificate, in exact rational arithmetic:
  1. Rb = the listed columns of G; K is computed from G = Rb K Rb^T and that equality is checked entry by entry
     (so Rb spans range(G) and has full column rank);
  2. D = K - (1 - eps) sum_a c_a c_a^T is positive definite (exact elimination), 0 < eps < 1,
     which gives G - (1 - eps) sum_a z_a z_a^T >= 0 for z_a = Rb c_a;
  3. the bound (1 - eps) sum_a lambda_a^T Gram(z_a) lambda_a / (lambda_a^T N lambda_a) is recomputed.
Then F1-F3 and control C10 of the protocol, and a tampering control. G and N are rebuilt here.
"""

import copy
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_upper_exact as vu  # noqa: E402  (verifier-side exact helpers and the exact model)

K = 3


def matmul(A, B):
    Bt = list(zip(*B))
    return [[sum(x * y for x, y in zip(row, col) if x and y) for col in Bt] for row in A]


def check(cert, G, N):
    dim = len(G)
    d = dim // K
    piv = cert["pivots"]
    r = len(piv)
    ok = {"pivots_valid": len(set(piv)) == r and all(0 <= p < dim for p in piv)}
    Rb = [[G[x][p] for p in piv] for x in range(dim)]
    Rt = [list(col) for col in zip(*Rb)]
    A = matmul(Rt, Rb)
    ok["basis_independent"] = vu.ldl_positive(A)
    if not ok["basis_independent"]:
        return False, ok, None
    B = matmul(Rt, matmul(G, Rb))
    X = vu.inverse_times(A, B)  # A^-1 B
    Kc = [
        list(col) for col in zip(*vu.inverse_times(A, [list(col) for col in zip(*X)]))
    ]  # A^-1 B A^-1
    ok["G_equals_Rb_K_RbT"] = matmul(matmul(Rb, Kc), Rt) == G
    eps = Fr(*cert["eps"])
    ok["eps_in_range"] = 0 < eps < 1
    cden = cert["c_den"]
    c = [[Fr(v, cden) for v in row] for row in cert["c_num"]]
    ok["shapes"] = (
        all(len(row) == r for row in c)
        and all(len(row) == K for row in cert["lam_num"])
        and len(c) == len(cert["lam_num"])
    )
    S = [[sum(ca[i] * ca[j] for ca in c) for j in range(r)] for i in range(r)]
    D = [[(Kc[i][j] + Kc[j][i]) / 2 - (1 - eps) * S[i][j] for j in range(r)] for i in range(r)]
    ok["K_symmetric"] = all(Kc[i][j] == Kc[j][i] for i in range(r) for j in range(i))
    ok["difference_positive_definite"] = vu.ldl_positive(D)
    total = Fr(0)
    lam_ok = True
    for ca, la in zip(c, cert["lam_num"]):
        z = [sum(Rb[x][k] * ca[k] for k in range(r)) for x in range(dim)]
        gram = [
            [sum(z[i * d + x] * z[j * d + x] for x in range(d)) for j in range(K)] for i in range(K)
        ]
        num = sum(la[i] * la[j] * gram[i][j] for i in range(K) for j in range(K))
        den = sum(la[i] * la[j] * N[i][j] for i in range(K) for j in range(K))
        if den <= 0:
            lam_ok = False
            break
        total += num / den
    ok["lambda_valid"] = lam_ok
    bound = (1 - eps) * total
    ok["bound_matches_certificate"] = lam_ok and bound == Fr(*cert["bound"])
    return all(ok.values()), ok, bound


def main():
    with open(os.path.join(HERE, "lower_exact_certificates.json")) as f:
        cert = json.load(f)
    with open(os.path.join(HERE, "upper_exact_certificates.json")) as f:
        upper = {(c["weight"], c["n"]): c for c in json.load(f)["cases"]}
    with open(os.path.join(HERE, "results_certified.json")) as f:
        floats = json.load(f)
    I3 = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]
    all_ok = True

    # control C10
    v = [int(i == a) for i in range(3) for a in range(3)]
    Ga = [[Fr(v[p] * v[q]) for q in range(9)] for p in range(9)]
    Gb = [[Fr(0)] * 9 for _ in range(9)]
    for lam, x in cert["controls"]["C10b"]["terms"]:
        vec = [lam[i] * x[a] for i in range(3) for a in range(3)]
        for p in range(9):
            for q in range(9):
                Gb[p][q] += vec[p] * vec[q]
    for key, Gc, truth in (("C10a", Ga, Fr(1)), ("C10b", Gb, sum(Gb[i][i] for i in range(9)))):
        valid, detail, bound = check(cert["controls"][key], Gc, I3)
        passed = valid and bound <= truth and (truth - bound) / truth <= Fr(1, 10**6)
        gap = float((truth - bound) / truth) if valid else float("nan")
        print(
            f"{key}: certificate valid {valid}; truth {float(truth)}; lower bound "
            f"{float(bound) if valid else float('nan'):.10f}; relative gap {gap:.2e}; PASS {passed}"
        )
        if not valid:
            print("   detail:", detail)
        all_ok = all_ok and passed

    first = None
    for case in cert["cases"]:
        n, weight = case["n"], case["weight"]
        G, N = vu.model(n, weight)
        if first is None:
            first = (case, G, N)
        valid, detail, low = check(case, G, N)
        up_case = upper[(weight, n)]
        up, trace = Fr(*up_case["phi_up_exact"]), Fr(*up_case["trace"])
        key = f"{weight}_n{n}"
        if not valid:
            print(f"{key}: F1 certificate VALID False; detail {detail}")
            all_ok = False
            continue
        f2 = low <= up
        width = (up - low) / trace
        f3 = width <= Fr(1, 10**4)
        all_ok = all_ok and f2
        print(
            f"{key}: F1 certificate VALID True; Phi_low_exact {float(low):.12f}; Phi_up_exact {float(up):.12f}; "
            f"F2 low <= up {f2}; width {float(width):.3e}; F3 {f3}; float POVM value {floats[key]['phi_low']:.12f}; "
            f"loss in [{float(1 - up / trace) * 100:.6f} %, {float(1 - low / trace) * 100:.6f} %] (both ends exact, given the identity)"
        )

    # tampering control on the first case
    case, G, N = first
    t = copy.deepcopy(case)
    t["c_num"] = [[2 * x for x in row] for row in t["c_num"]]
    rej1 = not check(t, G, N)[0]
    t = copy.deepcopy(case)
    t["bound"][0] += 1
    rej2 = not check(t, G, N)[0]
    t = copy.deepcopy(case)
    t["eps"] = [-1, 10]
    rej3 = not check(t, G, N)[0]
    print(
        f"tampering control: doubled vectors rejected {rej1}; changed bound rejected {rej2}; negative eps rejected {rej3}"
    )
    all_ok = all_ok and rej1 and rej2 and rej3
    print("ALL VALID" if all_ok else "INVALID")


if __name__ == "__main__":
    main()
