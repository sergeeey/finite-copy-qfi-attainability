"""Exact certificates for the two models of section 8 of the manuscript.

Model N ("never"):   attainable at no number of copies (Theorem 5).
Model F ("finite"):  one copy fails, but some finite number of copies suffices.

Both models have r = p = 4. All conclusions are derived from the matrices A_i:
T_ij = A_i^+ A_j are computed, not assumed. The completeness of the list of six
product vectors is obtained from a Groebner basis (no appeal to degrees of varieties).
"""

import sys

import sympy as sp

K = sp.kronecker_product
FAIL = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def vec(v):
    return sp.Matrix(v)


U = [vec(v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 2, 3], [1, -5, 10])]
G = [vec(v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 3, 2], [1, 10, -5])]
ALPHA = [21, -105, -105, -35, 15]
NULL6 = vec(ALPHA + [-1])  # sum_s NULL6_s u_s x g_s = 0


def unit(n, i):
    v = sp.zeros(n, 1)
    v[i] = 1
    return v


def on_support3(rows):
    """Append the zero column for the fourth support vector z."""
    return rows.row_join(sp.zeros(rows.rows, 1))


def model_n():
    """e1..e5, f1..f3, h in C^9."""
    out = []
    for i in range(3):
        M = sp.zeros(9, 3)
        for s in range(5):
            M += U[s][i] * unit(9, s) * G[s].T
        out.append(on_support3(M))
    W = sp.zeros(9, 3)
    for s in range(5):
        W += ALPHA[s] * unit(9, s) * G[5].T
    for k in range(3):
        W += unit(9, 5 + k) * unit(3, k).T
    W = on_support3(W)
    W[8, 3] = 1
    out.append(W)
    return out


GAMMA = [10, 0, 0, 0, 0, 0]


def model_f():
    """e1..e6, f1..f3, h in C^10; the e-part of A_w is projected on the range of the others."""
    out = []
    for i in range(3):
        M = sp.zeros(10, 3)
        for s in range(6):
            M += U[s][i] * unit(10, s) * G[s].T
        out.append(on_support3(M))
    raw = sp.zeros(6, 3)
    for s in range(6):
        raw += GAMMA[s] * unit(6, s) * G[s].T
    raw = (sp.eye(6) - NULL6 * NULL6.T / (NULL6.T * NULL6)[0]) * raw
    W = sp.zeros(10, 3)
    W[:6, :] = raw
    for k in range(3):
        W[6 + k, k] = 1
    W = on_support3(W)
    W[9, 3] = 1
    out.append(W)
    return out


def blocks(A):
    return {(i, j): A[i].T * A[j] for i in range(4) for j in range(4)}


def gram(T, params_i, params_j, supp):
    return sp.Matrix.vstack(
        *[sp.Matrix.hstack(*[T[i, j].extract(supp, supp) for j in params_j]) for i in params_i]
    )


def product_vectors(G_UU):
    """All lambda in P^2 and x in P^2 with lambda x x in range(G_UU); returns (count, degree)."""
    ann = sp.Matrix.hstack(*G_UU.T.nullspace()).T  # rows n with n . v = 0 on the range
    check("annihilator of range(G_UU) has dimension 4", ann.rows == 4)
    a, b, t = sp.symbols("a b t")
    charts = [((1, a, b), (a, b)), ((0, 1, b), (b,)), ((0, 0, 1), ())]
    total_degree, points = 0, []
    for lam, gens in charts:
        C = sp.Matrix(4, 3, lambda k, j: sum(ann[k, 3 * i + j] * lam[i] for i in range(3)))
        minors = [
            sp.expand(C.extract(list(rows), [0, 1, 2]).det())
            for rows in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        ]
        if not gens:
            if all(m == 0 for m in minors):
                points.append(sp.Matrix(lam))
                total_degree += 1
            continue
        basis = sp.groebner([m for m in minors if m != 0], *gens, order="lex")
        polys = list(basis.exprs)
        if polys == [1]:
            continue
        check(f"chart {lam}: the solution set is finite", basis.is_zero_dimensional)
        leading = [sp.Poly(q, *gens).monoms()[0] for q in polys]
        standard, frontier = set(), [(0,) * len(gens)]
        while frontier:
            m = frontier.pop()
            if m in standard or any(all(x >= y for x, y in zip(m, lead)) for lead in leading):
                continue
            standard.add(m)
            check_size = len(standard) <= 50
            if not check_size:
                raise RuntimeError("quotient unexpectedly large")
            frontier += [tuple(x + (k == i) for k, x in enumerate(m)) for i in range(len(gens))]
        total_degree += len(standard)
        for sol in sp.solve_poly_system(polys, *gens, strict=True):
            points.append(sp.Matrix([sp.sympify(c).subs(dict(zip(gens, sol))) for c in lam]))
    kernels_one = all(
        len(
            sp.Matrix(
                4, 3, lambda k, j: sum(ann[k, 3 * i + j] * lam[i] for i in range(3))
            ).nullspace()
        )
        == 1
        for lam in points
    )
    check("each lambda carries exactly one x", kernels_one)
    return points, total_degree


def analyse(name, A):
    print(f"--- model {name}")
    T = blocks(A)
    check(
        "(S): T_ij = T_ji for all i, j", all(T[i, j] == T[j, i] for i in range(4) for j in range(4))
    )
    supp3, U3 = [0, 1, 2], [0, 1, 2]
    check(
        "z = e4 is stationary for parameters 1-3 and not for w",
        all(A[i][:, 3] == sp.zeros(A[i].rows, 1) for i in U3) and any(A[3][:, 3]),
    )
    check(
        "T couples z only to itself in the (w,w) block",
        all(T[i, j].extract(supp3, [3]) == sp.zeros(3, 1) for i in range(4) for j in range(4)),
    )
    G_UU = gram(T, U3, U3, supp3)
    check("rank G_UU = 5", G_UU.rank() == 5)
    points, degree = product_vectors(G_UU)
    wanted = {tuple(u / u[next(k for k in range(3) if u[k] != 0)]) for u in U}
    got = {tuple(p / p[next(k for k in range(3) if p[k] != 0)]) for p in points}
    check("length of the solution scheme = 6 (with multiplicity)", degree == 6)
    check(
        "six distinct solutions, hence all simple, and they are u_1..u_6",
        got == wanted and len(got) == 6,
    )
    atoms = [K(U[s], G[s]) for s in range(6)]
    check(
        "all six u_s x g_s lie in range(G_UU)",
        all(sp.Matrix.hstack(G_UU, a).rank() == G_UU.rank() for a in atoms),
    )
    proj = sp.Matrix.hstack(*[sp.Matrix(list(a * a.T)) for a in atoms])
    check("the six rank-one projectors are linearly independent", proj.rank() == 6)
    weights = proj.gauss_jordan_solve(sp.Matrix(list(G_UU)))[0]
    support = [s for s in range(6) if weights[s] != 0]
    check("unique weights of G_UU are non-negative", all(w >= 0 for w in weights))
    cross = gram(T, U3, [3], supp3)  # 9 x 3, parameter block (U, w)
    face_cols = [sp.Matrix(list(K(U[s], G[s]) * G[s].T)) for s in support]
    basis = sp.Matrix.hstack(*face_cols)
    in_cr = basis.row_join(sp.Matrix(list(cross))).rank() == basis.rank()
    in_range = sp.Matrix.hstack(G_UU, cross).rank() == G_UU.rank()
    print(f"     face atoms: {[s + 1 for s in support]}")
    return T, support, in_cr, in_range, (basis, cross)


Tn, sup_n, cr_n, range_n, _ = analyse("N", model_n())
check("N: face is generated by atoms 1..5", sup_n == [0, 1, 2, 3, 4])
check("N: cross block is in range(G_UU) (the ordinary PSD test sees nothing)", range_n)
check("N: cross block is NOT in Cr(F): attainable at no n", not cr_n)

Tf, sup_f, cr_f, range_f, (basis, cross) = analyse("F", model_f())
check("F: face is generated by atoms 1..6", sup_f == [0, 1, 2, 3, 4, 5])
check("F: cross block IS in Cr(F)", cr_f and range_f)
beta = basis.gauss_jordan_solve(sp.Matrix(list(cross)))[0]
check("F: cross coefficients are unique", basis.rank() == 6)
check("F: cross coefficients equal gamma", list(beta) == GAMMA)

# one copy: G_1 in SEP_R iff T_ww >= sum beta_s^2 g_s g_s^T on the first three support vectors
need = sum((beta[s] ** 2 * G[s] * G[s].T for s in range(6)), sp.zeros(3, 3))
T_ww = Tf[3, 3].extract([0, 1, 2], [0, 1, 2])
gap = T_ww - need
check(
    "F: one copy FAILS (T_ww - sum beta^2 g g^T has a negative direction)",
    any(sp.N(ev, 30) < 0 for ev in gap.eigenvals(multiple=True)),
)

# explicit SEP_R decomposition of G_1 + t M(z) x I with t = 1
t = 1
full = sp.Matrix.vstack(*[sp.Matrix.hstack(*[Tf[i, j] for j in range(4)]) for i in range(4)])
e_w = unit(4, 3)
lhs = full + t * K(e_w * e_w.T, sp.eye(4))
atoms_sum = sp.zeros(16, 16)
for s in range(6):
    lam = sp.Matrix.vstack(U[s], sp.Matrix([beta[s]]))
    x = sp.Matrix.vstack(G[s], sp.Matrix([0]))
    atoms_sum += K(lam * lam.T, x * x.T)
rest3 = gap + t * sp.eye(3)
rest = sp.diag(rest3, Tf[3, 3][3, 3] + t)
check(
    "F: remainder on the (w,w) block is positive definite",
    all(rest[:k, :k].det() > 0 for k in range(1, 5)),
)
check(
    "F: G_1 + M(z) x I = atoms + e_w e_w^T x remainder (exact identity)",
    lhs == atoms_sum + K(e_w * e_w.T, rest),
)

# explicit number of copies for model F (crude), independent of Theorem 2
import itertools  # noqa: E402

triples = list(itertools.combinations(range(5), 3))
check(
    "any three of u_1..u_5 are independent",
    all(sp.Matrix.hstack(*[U[s] for s in c]).det() != 0 for c in triples),
)
check(
    "any three of g_1..g_5 are independent, with |det| >= 1",
    all(abs(sp.Matrix.hstack(*[G[s] for s in c]).det()) >= 1 for c in triples),
)
inv_norm2 = max(sum(x**2 for x in sp.Matrix.hstack(*[U[s] for s in c]).T.inv()) for c in triples)
delta2 = sp.Rational(1, 3) / inv_norm2  # third largest (l.u_s)^2 >= delta2 for |l| = 1
tr_bound = sum((U[s].T * U[s])[0] * (G[s].T * G[s])[0] for s in range(6))
kappa = 4 * delta2**3 / tr_bound**2  # lambda_min(sum (l.u_s)^2 g g^T) >= kappa |l|^2
w_norm2 = sum((beta[s] ** 2 * (G[s].T * G[s])[0] for s in range(6)), sp.Integer(0))
s_min = kappa / (1 + w_norm2 + kappa)  # smallest eigenvalue of S_lambda on the first three vectors
tr_max = sum(Tf[i, i].extract([0, 1, 2], [0, 1, 2]).trace() for i in range(4))
N = sp.ceiling(3 * tr_max / s_min)
n0 = N * (1 + t)
print(
    f"     sufficient number of copies for model F: n >= {n0}  (about {sp.N(n0, 3)}; far from optimal)"
)
check("explicit bound is a positive integer", n0.is_integer and n0 > 0)

print("FAILED:", FAIL if FAIL else "none")
sys.exit(1 if FAIL else 0)
