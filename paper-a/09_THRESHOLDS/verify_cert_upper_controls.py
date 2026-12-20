"""Negative controls for verify_cert_upper.py: the verifier must REJECT (a) a certificate with one weight perturbed, (b) the same certificate against a
smaller shift T (the claimed eps lowered by 1%), and (c) a certificate with one weight made negative.  Usage: python verify_cert_upper_controls.py"""

import copy
import json
import os
from fractions import Fraction

import verify_cert_upper as vc

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    for job in ("n1", "n2s", "n2a"):
        cert = json.load(open(os.path.join(HERE, f"cert_upper_{job}.json")))
        kind, n = cert["kind"], cert["n"]
        T = Fraction(cert["T"])
        target, B, _ = vc.target_matrix(kind, n, T)
        w0, _ = vc.exact_residual(cert, target)
        bad = copy.deepcopy(cert)
        bad["vectors"][0]["w"] = str(Fraction(bad["vectors"][0]["w"]) + Fraction(1, 10**20))
        wa, _ = vc.exact_residual(bad, target)
        target_low, _, _ = vc.target_matrix(kind, n, T * Fraction(99, 100))
        wb, _ = vc.exact_residual(cert, target_low)
        neg = copy.deepcopy(cert)
        neg["vectors"][0]["w"] = str(-Fraction(neg["vectors"][0]["w"]))
        _, minw = vc.exact_residual(neg, target)
        print(
            f"{job}: genuine residual zero: {w0 == 0} | (a) perturbed weight rejected: {wa != 0} | "
            f"(b) 1% smaller T rejected: {wb != 0} (residual {float(wb):.2e}) | (c) negative weight detected: {minw < 0}"
        )


if __name__ == "__main__":
    main()
