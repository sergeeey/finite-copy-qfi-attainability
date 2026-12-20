"""Exact certificate: a single-copy obstruction with 4 parameters and support dimension 2.

The range is spanned by the columns of an 8 x 5 matrix V with Gaussian integer entries
(index = 2 * parameter + support coordinate).  The script solves, over Q, for all Hermitian M
such that G = V M V^dagger has symmetric 2 x 2 blocks (T_ij = T_ji).  Claim checked:
the solution space is one dimensional and its generator is positive definite.  Then G is an
extreme ray of rank 5 of the cone {PSD, symmetric blocks}, hence not in SEP_R.
"""

import sympy as sp

I = sp.I

V = sp.Matrix(
    [
        [2, 0, 0, 0, 0],
        [0, 2, 0, 0, 0],
        [-1 - I, 1 - I, I, 1, -I],
        [0, 0, 2, 0, 0],
        [0, 0, 0, 2, 0],
        [0, 0, 0, 0, 2],
        [1 - I, 0, I, 1, 1],
        [-1 - I, -1, 1, -I, -2],
    ]
)


def hermitian_basis(n: int) -> list[sp.Matrix]:
    out = []
    for s in range(n):
        for t in range(s, n):
            m = sp.zeros(n, n)
            m[s, t] = m[t, s] = 1
            out.append(m)
            if s != t:
                m = sp.zeros(n, n)
                m[s, t], m[t, s] = I, -I
                out.append(m)
    return out


def block_defect(x: sp.Matrix, k: int, r: int) -> list:
    """Real and imaginary parts of all X_ij - X_ji."""
    out = []
    for i in range(k):
        for j in range(i + 1, k):
            d = x[r * i : r * i + r, r * j : r * j + r] - x[r * j : r * j + r, r * i : r * i + r]
            for e in d:
                re, im = sp.expand(e).as_real_imag()
                out += [re, im]
    return out


def solve_face(v: sp.Matrix, k: int, r: int) -> list[sp.Matrix]:
    basis = hermitian_basis(v.cols)
    cols = [block_defect(v * m * v.H, k, r) for m in basis]
    system = sp.Matrix(cols).T
    return [
        sum((c * m for c, m in zip(vec, basis)), sp.zeros(v.cols)) for vec in system.nullspace()
    ]


def main() -> None:
    assert V.rank() == 5
    sols = solve_face(V, 4, 2)
    print(f"dimension of the space of symmetric-block operators with range in span(V): {len(sols)}")
    assert len(sols) == 1
    m = sols[0]
    if sp.re(m[0, 0]) < 0:
        m = -m
    m = m * sp.ilcm(1, *[sp.fraction(sp.together(e))[1] for e in m if e != 0])
    minors = [sp.expand(m[:s, :s].det()) for s in range(1, 6)]
    print("leading principal minors of M:", minors)
    assert m == m.H and all(x.is_positive for x in minors)
    g = (V * m * V.H).applyfunc(sp.expand)
    assert g == g.H and all(x == 0 for x in block_defect(g, 4, 2))
    print(f"rank of G: {g.rank()} (> 1), G has symmetric blocks, G = V M V^dagger with M > 0")
    print("hence every summand of a SEP_R decomposition of G is a multiple of G: G is not in SEP_R")

    # negative control: a separable operator with 5 generic atoms has a face that is NOT one ray
    atoms = [
        ((1, 0, 0, 0), (1, I)),
        ((0, 1, 0, 0), (1, 2)),
        ((0, 0, 1, 0), (2, 1 - I)),
        ((0, 0, 0, 1), (1, -1)),
        ((1, 1, 1, 1), (1, 1 + I)),
    ]
    w = sp.Matrix.hstack(*[sp.Matrix([a * b for a in u for b in y]) for u, y in atoms])
    control = solve_face(w, 4, 2)
    print(
        f"control (range spanned by 5 real product vectors): solution space dimension {len(control)}"
    )
    assert len(control) == 5


if __name__ == "__main__":
    main()
