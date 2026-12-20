"""Consistency control for the lower certificates: <W,H(T)> is affine in T, so the witness of cert_lower_<job> stops certifying at an exact eps0 (root of the affine function).
A valid lower witness must satisfy  eps_lower < eps0  and, because the upper certificate proves membership in SEP_R, eps0 <= eps_upper (else a contradiction).
Also: the witness must not certify at the exactly certified upper eps (affine value >= 0).  Usage: python verify_cert_lower_controls.py"""

import json
import os
import tempfile
from fractions import Fraction
from math import lcm

import verify_cert_lower as vl
import verify_cert_upper as vc

HERE = os.path.dirname(os.path.abspath(__file__))


def ip_of(c, T):
    H, B, Gam = vc.target_matrix(c["kind"], c["n"], T)
    # exact: T differs between calls, so the denominator stored in the certificate must not be reused here
    # (revision 2: the first version truncated x*den with int() and reported a false contradiction for n1)
    W = c["W"]
    return sum((W[i][j] * H[i][j] for i in range(len(H)) for j in range(len(H))), Fraction(0))


def main():
    for job in ("n1", "n2s"):
        c = json.load(open(os.path.join(HERE, f"cert_lower_{job}.json")))
        up = json.load(open(os.path.join(HERE, f"cert_upper_{job}.json")))
        n = c["n"]
        T_lo, T_up = Fraction(c["T"]), Fraction(up["T"])
        f_lo, f_up = ip_of(c, T_lo), ip_of(c, T_up)
        eps_lo, eps_up = T_lo / (18 * n), T_up / (18 * n)
        # affine root
        T0 = T_lo - f_lo * (T_up - T_lo) / (f_up - f_lo)
        eps0 = T0 / (18 * n)
        print(
            f"{job}: lower certified eps={float(eps_lo):.6f}, upper certified eps={float(eps_up):.6f}; <W,H(T)> at lower={float(f_lo):.3e} (<0: {f_lo < 0}), "
            f"at upper={float(f_up):.3e} (>=0 required: {f_up >= 0}); witness stops certifying at eps0={eps0} (approx. {float(eps0):.15f}) (in ({float(eps_lo):.6f}, {float(eps_up):.6f}] : {eps_lo < eps0 <= eps_up})"
        )


def negative_controls():
    """the exact verifier must REJECT (a) L_X + grid*I (X grows by about I, so M loses positive definiteness), (b) the witness claimed at the certified-separable
    upper eps.  Revision 2 of control (a): doubling L_X was NOT rejected, because X is so small at the optimum that 3*X stays below the PD margin (max |L_X|/grid is printed below)."""
    for job in ("n1", "n2s"):
        c = json.load(open(os.path.join(HERE, f"cert_lower_{job}.json")))
        up = json.load(open(os.path.join(HERE, f"cert_upper_{job}.json")))
        G = c["grid"]
        print(f"{job}: max |L_X|/grid = {max(abs(x) for r in c['LX'] for x in r) / G:.3e}")
        a = dict(
            c,
            LX=[[x + (G if i == j else 0) for j, x in enumerate(r)] for i, r in enumerate(c["LX"])],
        )
        den = c["den"]
        for x in (
            r for row in vc.target_matrix(c["kind"], c["n"], Fraction(up["T"]))[0] for r in row
        ):
            den = lcm(den, x.denominator)
        b = dict(c, T=up["T"], eps_lower=str(Fraction(up["T"]) / (18 * c["n"])), den=den)
        for name, bad in (("a", a), ("b", b)):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(bad, f)
            ok = vl.verify_file(f.name)
            os.unlink(f.name)
            print(f"{job}: negative control ({name}) rejected: {not ok}", flush=True)


if __name__ == "__main__":
    main()
    negative_controls()
