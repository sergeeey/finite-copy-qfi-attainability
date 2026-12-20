"""Exact tests of every displayed identity used in the manuscript, on small instances.

Each test compares two independently built exact objects. Exit code 1 on any failure.
The last test is a negative control: a basis-change identity that is FALSE for
non-unitary matrices (it was used in an earlier draft) must be reported as false.
"""

import itertools
import random
import sys
from math import factorial

import sympy as sp

random.seed(7)
I = sp.I
K = sp.kronecker_product
FAIL = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def rnd(m, n):
    return sp.Matrix(m, n, lambda *_: random.randint(-2, 2) + I * random.randint(-2, 2))


def zero(M):
    return all(sp.expand(x) == 0 for x in M)


def eye(n):
    return sp.eye(n)


def unit(n, i, j):
    M = sp.zeros(n, n)
    M[i, j] = 1
    return M


def on_factor(T, q, n, d):
    return K(eye(d**q), T, eye(d ** (n - 1 - q)))


def dgamma(T, n):
    d = T.rows
    return sum((on_factor(T, q, n, d) for q in range(n)), sp.zeros(d**n, d**n))


def perm_matrix(perm, d):
    n = len(perm)
    words = list(itertools.product(range(d), repeat=n))
    index = {w: k for k, w in enumerate(words)}
    P = sp.zeros(d**n, d**n)
    for w in words:
        P[index[tuple(w[perm[q]] for q in range(n))], index[w]] = 1
    return P


def symmetriser(n, d):
    perms = list(itertools.permutations(range(n)))
    return sum((perm_matrix(s, d) for s in perms), sp.zeros(d**n, d**n)) / len(perms)


# --- Lemma 1: L L^+ = G_n, built from the n-copy SLDs ------------------------------
def lemma1(r=2, d=2, p=2, n=2):
    A = [rnd(d, r) for _ in range(p)]
    D = r + d
    L = []
    for Ai in A:
        M = sp.zeros(D, D)
        M[r:, :r] = Ai
        M[:r, r:] = Ai.H
        L.append(dgamma(M, n))
    words = list(itertools.product(range(D), repeat=n))
    sup = [k for k, w in enumerate(words) if all(x < r for x in w)]
    k1 = [k for k, w in enumerate(words) if sum(x >= r for x in w) == 1]
    Lmat = sp.Matrix.vstack(*[Li.extract(sup, k1) for Li in L])
    G = sp.zeros(p * r**n, p * r**n)
    for i in range(p):
        for j in range(p):
            G += K(unit(p, i, j), dgamma(A[i].H * A[j], n))
    check("Lemma 1: L L^+ = G_n (r=2,d=2,p=2,n=2)", zero(Lmat * Lmat.H - G))
    # the SLDs change the number of excited factors by exactly one
    same = [k for k, w in enumerate(words) if sum(x >= r for x in w) == 0]
    check("Lemma 1: P L_i P = 0", all(zero(Li.extract(same, same)) for Li in L))


# --- Chiribella identity: C = tr_anc Pi_n ------------------------------------------------------
def lemma2(r=2, n=2):
    N = r * r
    Pi = symmetriser(n, N)
    words = list(itertools.product(range(N), repeat=n))
    sysw = list(itertools.product(range(r), repeat=n))
    index = {w: k for k, w in enumerate(words)}

    def join(s, a):
        return index[tuple(si * r + ai for si, ai in zip(s, a))]

    C = sp.Matrix(
        r**n, r**n, lambda x, y: sum(Pi[join(sysw[x], a), join(sysw[y], a)] for a in sysw)
    )
    cyc = sp.zeros(r**n, r**n)
    for s in itertools.permutations(range(n)):
        seen, c = set(), 0
        for start in range(n):
            if start not in seen:
                c += 1
                q = start
                while q not in seen:
                    seen.add(q)
                    q = s[q]
        cyc += r**c * perm_matrix(s, r)
    check("Chiribella identity: C = (1/n!) sum r^cyc(pi) pi", zero(C - cyc / factorial(n)))
    check("Chiribella identity: C positive definite", all(v > 0 for v in C.eigenvals()))
    T = rnd(r, r)
    T = T + T.H
    check("Chiribella identity: C commutes with symmetric sums", zero(C * dgamma(T, n) - dgamma(T, n) * C))
    # partial trace of dGamma(T x I) Pi_n over the ancillas
    big = dgamma(K(T, eye(r)), n) * Pi
    tr = sp.Matrix(
        r**n, r**n, lambda x, y: sum(big[join(sysw[x], a), join(sysw[y], a)] for a in sysw)
    )
    check("Chiribella identity: tr_anc[dGamma(T x I) Pi_n] = dGamma(T) C", zero(tr - dgamma(T, n) * C))


# --- symmetric-subspace identity of section 6.5 -------------------------------------
def moment(a, b, D):
    """E[prod phi_k^a_k conj(phi_k)^b_k] over unit vectors of C^D."""
    if a != b:
        return sp.Integer(0)
    num = factorial(D - 1)
    for k in a:
        num *= factorial(k)
    return sp.Rational(num, factorial(sum(a) + D - 1))


def haar_integral(weight, n, D):
    """E[w(phi) (|phi><phi|)^{x n}] with w = sum coeff * phi^a conj(phi)^b."""
    words = list(itertools.product(range(D), repeat=n))

    def count(w):
        return [w.count(k) for k in range(D)]

    def entry(x, y):
        total = 0
        for (a, b), c in weight.items():
            ea = tuple(u + v for u, v in zip(count(words[x]), a))
            eb = tuple(u + v for u, v in zip(count(words[y]), b))
            total += c * moment(ea, eb, D)
        return total

    return sp.Matrix(D**n, D**n, entry)


def expval_weight(X):
    """phi^+ X phi as a polynomial {(a, b): coeff}."""
    D = X.rows
    w = {}
    for i in range(D):
        for j in range(D):
            a = tuple(int(k == j) for k in range(D))
            b = tuple(int(k == i) for k in range(D))
            w[(a, b)] = w.get((a, b), 0) + X[i, j]
    return w


def symmetric_identity(D, n):
    X = rnd(D, D)
    X = X + X.H
    zero_exp = (0,) * D
    w = {k: (n + D) * v for k, v in expval_weight(X).items()}
    w[(zero_exp, zero_exp)] = -X.trace()
    Pi = symmetriser(n, D)
    dim = sp.binomial(n + D - 1, n)
    rhs = dim * haar_integral(w, n, D)
    check(f"section 6.5 identity (D={D}, n={n})", zero(dgamma(X, n) * Pi - rhs))


# --- Lemma 6: rank-one splitting ----------------------------------------------------
def lemma4():
    u = sp.Matrix([1, I, 2])
    v = sp.Matrix([1, 1 - I])
    norm = (u.H * u)[0]
    mats = []
    for a in (3, -2):
        C = rnd(3, 2)
        Cperp = C - u * (u.H * C) / norm
        mats.append((a, Cperp, a * u * v.H + Cperp))
    ok = True
    for a, Cp, C in mats:
        ok &= zero(u.H * Cp)
        for b, Dp, Dm in mats:
            ok &= zero(C.H * Dm - (a * b * norm * v * v.H + Cp.H * Dp))
    check("Lemma 6: C^+ D = a(C)a(D)|u|^2 v v^+ + Cperp^+ Dperp", ok)


# --- Appendix C: coherent-state representations of I and S_a -------------------------
def spin(two_j):
    n = two_j
    paulis = [
        sp.Matrix([[0, 1], [1, 0]]),
        sp.Matrix([[0, -I], [I, 0]]),
        sp.Matrix([[1, 0], [0, -1]]),
    ]
    words = list(itertools.product(range(2), repeat=n))
    # isometry from the Dicke basis of Sym^n(C^2)
    V = sp.Matrix(
        2**n, n + 1, lambda x, k: 1 / sp.sqrt(sp.binomial(n, k)) if sum(words[x]) == k else 0
    )
    ok = True
    zero_exp = (0, 0)
    base = haar_integral({(zero_exp, zero_exp): 1}, n, 2)
    ok &= zero(sp.simplify((n + 1) * V.T * base * V - eye(n + 1)))
    j = sp.Rational(n, 2)
    for sig in paulis:
        Sa = sp.simplify(V.T * dgamma(sig / 2, n) * V)
        moment_m = haar_integral(expval_weight(sig), n, 2)  # m_a = <phi|sigma_a|phi>
        rhs = sp.simplify((j + 1) * (2 * j + 1) * V.T * moment_m * V)
        ok &= zero(sp.simplify(Sa - rhs))
    check(f"Appendix C: coherent-state formulas for spin {j}", ok)


# --- negative control: basis change of the support space ------------------------------
def basis_change():
    T = sp.Matrix([[2, 0], [0, 1]])
    R = sp.Matrix([[1, 1], [0, 1]])
    U = sp.Matrix([[0, -1], [1, 0]])

    def holds(M):
        return zero(dgamma(M.H * T * M, 2) - K(M, M).H * dgamma(T, 2) * K(M, M))

    check(
        "negative control: G_2(AR) = R^{x2+} G_2(A) R^{x2} is FALSE for non-unitary R", not holds(R)
    )
    check("positive control: the same identity is TRUE for unitary R", holds(U))


lemma1()
lemma2(2, 2)
lemma2(2, 3)
symmetric_identity(2, 2)
symmetric_identity(2, 3)
symmetric_identity(3, 2)
lemma4()
spin(1)
spin(2)
spin(3)
basis_change()
print("FAILED:", FAIL if FAIL else "none")
sys.exit(1 if FAIL else 0)
