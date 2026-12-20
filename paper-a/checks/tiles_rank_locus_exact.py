"""Exact count of the product vectors in ker G_1 of the Tiles model (replaces the Bezout step of Section 6A').

PROTOCOL (written 2026-12-15 before the first run).
Question (descriptive): how many points (mu, v) of P^2 x P^2 over C satisfy G_1 (mu (x) v) = 0?
Section 6A' answers "six" from a numerical search plus a refined Bezout inequality quoted from memory.
Method here, exact over Q: P^2 x P^2 is covered by the nine affine charts mu_p = 1, v_q = 1. In each chart the nine
bilinear equations generate an ideal in Q[4 variables]; a Groebner basis (grevlex) is computed with sympy.
 - the ideal must be zero-dimensional (finitely many standard monomials);
 - the number of standard monomials D is the number of solutions over C counted with multiplicity;
 - the rational solutions of the chart are found by an exact solve and substituted back (exact zero).
Expected: every chart zero-dimensional; in every chart D equals the number of distinct rational solutions found
(so there are no other solutions, none is multiple and none is non-rational); the union over charts is exactly six
points: the five UPB directions and one more with mu proportional to (2, -1, 2).
Falsified if a chart has a positive-dimensional ideal, if D exceeds the number of rational solutions in some chart,
or if the union is not six points. Any of these is reported as found; the manuscript text is then corrected.
What a pass does NOT show: anything about attainability; it only fixes the singular locus of this one model.
"""

import itertools
import os
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "08_TILES_SELF_CONTAINED_PACKAGE"))
import tiles_exact as te  # noqa: E402

G = sp.Matrix(9, 9, lambda i, j: int(te.G1_int()[i][j]))
m = sp.symbols("m0:3")
v = sp.symbols("v0:3")


def equations(mu, vv):
    vec = sp.Matrix([mu[i] * vv[a] for i in range(3) for a in range(3)])
    return [sp.expand(e) for e in (G * vec) if sp.expand(e) != 0]


def standard_monomials(gb, gens, maxdeg=12):
    lead = [sp.Poly(g, *gens).monoms(order="grevlex")[0] for g in gb.exprs]
    count = 0
    for deg in range(maxdeg + 1):
        found = 0
        for mon in itertools.product(range(deg + 1), repeat=len(gens)):
            if sum(mon) != deg:
                continue
            if not any(all(mon[t] >= lm[t] for t in range(len(gens))) for lm in lead):
                found += 1
        count += found
        if found == 0:
            return count, True
    return count, False


def normalise(mu, vv):
    def norm(x):
        x = [sp.nsimplify(c) for c in x]
        lead = next(c for c in x if c != 0)
        return tuple(sp.nsimplify(c / lead) for c in x)

    return norm(mu), norm(vv)


def main():
    points = set()
    ok = True
    for p in range(3):
        for q in range(3):
            mu = [sp.Integer(1) if i == p else m[i] for i in range(3)]
            vv = [sp.Integer(1) if a == q else v[a] for a in range(3)]
            gens = [m[i] for i in range(3) if i != p] + [v[a] for a in range(3) if a != q]
            eqs = equations(mu, vv)
            gb = sp.groebner(eqs, *gens, order="grevlex", domain="QQ")
            if gb.exprs == [1]:
                print(f"chart mu{p}=1, v{q}=1: no solutions")
                continue
            zero_dim = gb.is_zero_dimensional
            D, finite = standard_monomials(gb, gens)
            sols = sp.solve(eqs, gens, dict=True)
            rational = []
            for s in sols:
                if len(s) != len(gens) or not all(val.is_Rational for val in s.values()):
                    continue
                mu_s = [c.subs(s) for c in mu]
                v_s = [c.subs(s) for c in vv]
                resid = [sp.simplify(e.subs(s)) for e in eqs]
                assert all(r == 0 for r in resid)
                rational.append(normalise(mu_s, v_s))
            rational = set(rational)
            chart_ok = bool(zero_dim) and finite and D == len(rational)
            ok = ok and chart_ok
            points |= rational
            print(
                f"chart mu{p}=1, v{q}=1: zero-dimensional {zero_dim}, standard monomials {D}, "
                f"rational solutions {len(rational)}, all sympy solutions {len(sols)}, chart ok {chart_ok}"
            )
    print("distinct points over all charts:", len(points))
    for mu_s, v_s in sorted(points, key=str):
        print("  mu =", mu_s, " v =", v_s)
    print(
        "RESULT:",
        "EXACTLY SIX, ALL RATIONAL, MULTIPLICITY ONE"
        if ok and len(points) == 6
        else "NOT AS EXPECTED",
    )


if __name__ == "__main__":
    main()
