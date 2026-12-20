"""Negative control for verify_upper_exact.py: tampered certificates must be rejected.

Takes the n = 1 identity-weight sector of upper_exact_certificates.json and checks that the verifier's
check_sector() returns False when (a) c is lowered by one unit of its numerator, (b) one diagonal entry of S is
lowered, (c) S is replaced by S minus a multiple of the identity large enough to lose positivity while the identity
is repaired by raising nothing else, (d) H is multiplied by 2 with S unchanged. The untampered sector must pass.
"""

import copy
import json
import os
import random
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # needed under "python -I", which leaves the script folder out of sys.path
import verify_upper_exact as v  # noqa: E402


def main():
    with open(os.path.join(HERE, "upper_exact_certificates.json")) as f:
        cert = json.load(f)
    case = next(c for c in cert["cases"] if c["n"] == 1 and c["weight"] == "identity")
    sec = case["sectors"][0]
    G, N = v.model(1, "identity")
    I3 = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]
    rng = random.Random(1)
    base, _, _ = v.check_sector(sec, G, N, I3, rng)
    results = {"untampered_passes": base}

    t = copy.deepcopy(sec)
    t["c"][0] -= 1
    results["lower_c_rejected"] = not v.check_sector(t, G, N, I3, rng)[0]

    t = copy.deepcopy(sec)
    t["S_num"][0][0] -= 1
    results["changed_S_entry_rejected"] = not v.check_sector(t, G, N, I3, rng)[0]

    t = copy.deepcopy(sec)
    n = len(t["S_num"])
    for i in range(n):
        t["S_num"][i][i] -= 10 * t["S_den"]
    ok, detail, _ = v.check_sector(t, G, N, I3, rng)
    results["non_positive_S_rejected"] = (not ok) and (not detail["S_positive_definite"])

    t = copy.deepcopy(sec)
    t["H_num"] = [[2 * x for x in row] for row in t["H_num"]]
    results["doubled_H_rejected"] = not v.check_sector(t, G, N, I3, rng)[0]

    for k, val in results.items():
        print(k, val)
    print("NEGATIVE CONTROL PASS" if all(results.values()) else "NEGATIVE CONTROL FAIL")


if __name__ == "__main__":
    main()
