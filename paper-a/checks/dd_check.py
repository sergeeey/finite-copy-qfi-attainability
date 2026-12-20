"""Exact checks for the dead-direction obstruction (OQP_DISCOVERY_2026-12-12, protocol rev0+rev1).

Part A: compression identity  W_u^dag G_n W_u = |u|^{2(n-1)} G_1 + (n-1)|u|^{2(n-2)} H(u) (x) I_r,
        for random Gaussian-integer families, r=2,3, n=2,3, every slot q. Negative control included.
Part B: Conlon et al. 2208.07386v4 App. E.5 data; check H against Eq. (249); flag it (r=4) and check
        that compressing G_2, G_3 by W_{e4} returns H exactly; realignment numbers.
Part C: proper-subfamily example: an extra parameter C with C e4 != 0 coupled to the E.5 parameters.
Every check is an assert: the script stops with AssertionError on any failure and prints DONE otherwise.
"""

import itertools
import random
import sympy as sp
import numpy as np

random.seed(20261212)
I = sp.I


def kron(*ms):
    out = ms[0]
    for m in ms[1:]:
        out = sp.kronecker_product(out, m)
    return out


def G_n(T, k, r, n):
    """G_n = sum_ij |i><j| (x) sum_p T_ij^(p) on C^k (x) (C^r)^{(x)n}."""
    Ir = sp.eye(r)
    dim = r**n
    G = sp.zeros(k * dim, k * dim)
    for i in range(k):
        for j in range(k):
            S = sp.zeros(dim, dim)
            for p in range(n):
                fac = [Ir] * n
                fac[p] = T[i][j]
                S += kron(*fac)
            G[i * dim : (i + 1) * dim, j * dim : (j + 1) * dim] = S
    return G


def W_embed(u, r, n, q):
    """columns: e_a in slot q, u elsewhere; map C^r -> (C^r)^{(x)n}."""
    cols = []
    for a in range(r):
        e = sp.zeros(r, 1)
        e[a] = 1
        fac = [u] * n
        fac[q] = e
        cols.append(kron(*fac))
    return sp.Matrix.hstack(*cols)


def gram_blocks(A):
    k = len(A)
    return [[sp.simplify(A[i].H * A[j]) for j in range(k)] for i in range(k)]


def G1(T, k, r):
    return G_n(T, k, r, 1)


def randgi(lo=-2, hi=2):
    return random.randint(lo, hi) + I * random.randint(lo, hi)


print("=== Part A: compression identity (exact) ===")
for r in (2, 3):
    for n in (2, 3):
        k, d = 3, 3
        A = [sp.Matrix(d, r, lambda a, b: randgi()) for _ in range(k)]
        T = gram_blocks(A)
        Gn = G_n(T, k, r, n)
        u = sp.Matrix(r, 1, lambda a, b: randgi())
        nu = (u.H * u)[0]
        Hu = sp.Matrix(k, k, lambda i, j: (u.H * T[i][j] * u)[0])
        rhs = nu ** (n - 1) * G1(T, k, r) + (n - 1) * nu ** (n - 2) * kron(Hu, sp.eye(r))
        for q in range(n):
            W = kron(sp.eye(k), W_embed(u, r, n, q))
            lhs = W.H * Gn * W
            assert sp.simplify(lhs - rhs) == sp.zeros(*lhs.shape), (r, n, q)
        # negative control: the extra term is really there for a generic u
        assert Hu != sp.zeros(k, k)
        print(f"r={r} n={n}: identity holds for all {n} slots; H(u) nonzero (negative control) OK")

print("=== Part B: Conlon E.5, flagged ===")
s2, s23 = sp.sqrt(2), sp.sqrt(sp.Rational(2, 3))
h = 1 / s2
B0 = sp.Matrix([[1, 0, 0, 0, 0, 0, 0], [0, h, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, s2, s23]])
B1 = sp.Matrix([[0, s2, s23, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, h, 0, 0, 0]])
B2 = sp.Matrix([[0, 0, 0, 0, 0, h, 0], [0, 0, 0, s2, s23, 0, 0], [1, 0, 0, 0, 0, 0, 0]])
Bs = [B0, B1, B2]
A = [b.T for b in Bs]  # our convention: A_i = B_i^dag (real), T_ij = A_i^dag A_j = B_i B_j^T
T = gram_blocks(A)
H = G1(T, 3, 3)
R83 = sp.Rational(8, 3)
H249 = sp.Matrix(
    [
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, sp.Rational(1, 2), 0, 1, 0, 0, 0, 0, 0],
        [0, 0, R83, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, R83, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, sp.Rational(1, 2), 0, 1, 0],
        [0, 0, 1, 0, 0, 0, sp.Rational(1, 2), 0, 0],
        [0, 0, 0, 0, 0, 1, 0, R83, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
    ]
)
assert sp.simplify(H - H249) == sp.zeros(9, 9)
print("H from B_i equals Eq. (249) exactly")
sym = all(sp.simplify(T[i][j] - T[j][i]) == sp.zeros(3, 3) for i in range(3) for j in range(3))
assert sym
print("symmetric blocks T_ij = T_ji:", sym)

# rank of every nonzero B(mu): det(B(mu)B(mu)^T) as a polynomial
m0, m1, m2 = sp.symbols("m0 m1 m2", real=True)
Bmu = m0 * B0 + m1 * B1 + m2 * B2
detp = sp.factor(sp.expand((Bmu * Bmu.T).det()))
print("det(B(mu)B(mu)^T) =", detp)

# realignment of H: R_{ij,ab} = H_{ia,jb}  (parameter indices i,j; support a,b)
Hn = np.array(H.evalf(), dtype=float)
R = np.zeros((9, 9))
for i, j, a, b in itertools.product(range(3), repeat=4):
    R[3 * i + j, 3 * a + b] = Hn[3 * i + a, 3 * j + b]
sv = np.linalg.svd(R, compute_uv=False)
print("float cross-check, realignment singular values:", np.round(sv, 6))
# exact: singular values = sqrt of eigenvalues of R^T R
Rex = sp.zeros(9, 9)
for i, j, a, b in itertools.product(range(3), repeat=4):
    Rex[3 * i + j, 3 * a + b] = H[3 * i + a, 3 * j + b]
ev = (Rex.T * Rex).eigenvals()
svx = []
for val, mult in ev.items():
    svx += [sp.sqrt(sp.nsimplify(sp.simplify(val)))] * mult
expected = [sp.Rational(25, 6), 2, 2, 2, sp.sqrt(139) / 6, sp.sqrt(139) / 6, 0, 0, 0]
assert sorted(svx, key=lambda z: float(z)) == sorted(expected, key=lambda z: float(z)), svx
gap = sp.simplify(sum(svx) - H.trace())
assert sp.simplify(gap - (sp.sqrt(139) - 7) / 3) == 0
print("exact realignment singular values:", sorted(svx, key=lambda z: -float(z)))
print("exact ||R||_1 - tr H =", gap, "> 0:", bool(gap > 0))

# flag: support C^4, e4 annihilated by all A_i
Af = [sp.Matrix.hstack(a, sp.zeros(7, 1)) for a in A]
Tf = gram_blocks(Af)
e4 = sp.Matrix([0, 0, 0, 1])
for n in (2, 3):
    Gf = G_n(Tf, 3, 4, n)
    for q in range(n):
        W = kron(sp.eye(3), W_embed(e4, 4, n, q))
        comp = W.H * Gf * W
        # comp acts on C^3 (x) C^4; restrict support factor to span(e1,e2,e3)
        idx = [4 * i + a for i in range(3) for a in range(3)]
        comp3 = comp.extract(idx, idx)
        assert sp.simplify(comp3 - H) == sp.zeros(9, 9), (n, q)
        # the e4 rows/cols of the compression are zero
        rest = [4 * i + 3 for i in range(3)]
        assert comp.extract(rest, list(range(12))) == sp.zeros(3, 12)
    print(f"flagged E.5, n={n}: W_e4^dag G_n W_e4 = H (+ zero on e4) for every slot")

print("=== Part C: proper-subfamily example ===")
# unknown real D (7x3) acting on e4-perp, with D^T A_j symmetric for j=0,1,2
Dsym = sp.Matrix(7, 3, lambda a, b: sp.Symbol(f"d{a}{b}", real=True))
eqs = []
for a_ in A:
    M = Dsym.T * a_
    for x in range(3):
        for y in range(x + 1, 3):
            eqs.append(sp.expand(M[x, y] - M[y, x]))
vars_ = list(Dsym)
Amat, _ = sp.linear_eq_to_matrix(eqs, vars_)
ns = Amat.nullspace()
assert len(ns) == 12
for a_ in A:  # each A_j itself satisfies A_j^T A_k symmetric (symmetric blocks)
    assert Amat * sp.Matrix(list(a_)) == sp.zeros(Amat.rows, 1)
print("dimension of {D : D^T A_j symmetric} =", len(ns), "; contains A_0, A_1, A_2")
# pick a null vector not in span of the A_j
span = [sp.Matrix(list(a_)) for a_ in A]
cand = None
for v in ns:
    M = sp.Matrix.hstack(*span, v)
    if M.rank(simplify=True) == 4:
        cand = v
        break
assert cand is not None
D = sp.Matrix(7, 3, list(cand))
print("chosen D (rows of R^{7x3}):", D.tolist())
# full model: support C^4, kernel C^8 (7 old + new k = e8)
Ap = [sp.Matrix.vstack(sp.Matrix.hstack(a_, sp.zeros(7, 1)), sp.zeros(1, 4)) for a_ in A]
C = sp.Matrix.vstack(sp.Matrix.hstack(D, sp.zeros(7, 1)), sp.Matrix([[0, 0, 0, 1]]))
fam = Ap + [C]
Tp = gram_blocks(fam)
sym = all(sp.simplify(Tp[i][j] - Tp[j][i]) == sp.zeros(4, 4) for i in range(4) for j in range(4))
herm = all(sp.simplify(Tp[i][j] - Tp[i][j].H) == sp.zeros(4, 4) for i in range(4) for j in range(4))
assert sym and herm
print("symmetric blocks:", sym, " Hermitian blocks:", herm)
stack = sp.Matrix.vstack(*fam)
assert len(stack.nullspace()) == 0
print("common annihilated support vectors (nullspace dim):", len(stack.nullspace()))
assert list(C * e4) == [0, 0, 0, 0, 0, 0, 0, 1]
print("C e4 =", list(C * e4))
cross = [sp.simplify(C.T * a_) for a_ in Ap]
assert [c != sp.zeros(4, 4) for c in cross] == [False, True, False]
print("cross Gram C^T A_j nonzero:", [c != sp.zeros(4, 4) for c in cross])
# can C + sum c_j A_j be made cross-orthogonal to all A_i ?  (then the family would split)
cs = sp.symbols("c0:3", real=True)
Cc = C + sum((cs[j] * Ap[j] for j in range(3)), sp.zeros(8, 4))
eq2 = []
for a_ in Ap:
    eq2 += [sp.expand(x) for x in list(Cc.T * a_)]
sol = sp.solve(eq2, cs, dict=True)
assert sol == []
print("solutions for a splitting combination:", sol)
assert all(a_ * e4 == sp.zeros(8, 1) for a_ in Ap)
print("A_j e4 = 0 for j<3:", True)
print("DONE")
