"""Re-check the (3,4) and (4,3) examples from the numbers typed in MANUSCRIPT.tex (exact arithmetic)."""

import pathlib
import sys

import sympy as sp

default = pathlib.Path(__file__).resolve().parents[1] / "MANUSCRIPT.tex"
text = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else default).read_text(encoding="utf-8")
FAIL = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def matrix(tag):
    body = text[text.index(f"% BEGIN-{tag}") : text.index(f"% END-{tag}")]
    body = body[
        body.index(r"\begin{pmatrix}") + len(r"\begin{pmatrix}") : body.index(r"\end{pmatrix}")
    ]
    rows = [r.split("&") for r in body.split(r"\\") if r.strip()]
    return sp.Matrix(
        [
            [
                sp.sympify(c.strip().replace("i", "*I").replace("-*I", "-I").replace("+*I", "+I"))
                if c.strip() not in ("i", "-i")
                else (sp.I if c.strip() == "i" else -sp.I)
                for c in r
            ]
            for r in rows
        ]
    )


def block(mat, i, j, s):
    return mat[s * i : s * i + s, s * j : s * j + s]


V, M = matrix("V"), matrix("M")
check("V is 8 x 5 of rank 5", V.shape == (8, 5) and V.rank() == 5)
check("M is Hermitian", M == M.H)
check(
    "leading principal minors of M are 4, 12, 32, 16, 8",
    [sp.expand(M[:k, :k].det()) for k in range(1, 6)] == [4, 12, 32, 16, 8],
)
G = (V * M * V.H).expand()
check(
    "G = V M V^+ has symmetric blocks",
    all(block(G, i, j, 2) == block(G, j, i, 2) for i in range(4) for j in range(4)),
)

params, H = [], sp.zeros(5, 5)
for a in range(5):
    x = sp.Symbol(f"d{a}", real=True)
    H[a, a] = x
    params.append(x)
    for b in range(a + 1, 5):
        re_, im_ = sp.symbols(f"r{a}{b} s{a}{b}", real=True)
        H[a, b], H[b, a] = re_ + sp.I * im_, re_ - sp.I * im_
        params += [re_, im_]
K = (V * H * V.H).expand()
eqs = []
for i in range(4):
    for j in range(i + 1, 4):
        for e in (block(K, i, j, 2) - block(K, j, i, 2)).expand():
            eqs += [f for f in e.as_real_imag() if f != 0]
A, _ = sp.linear_eq_to_matrix(eqs, params)
check("the Hermitian solutions form a one-dimensional space", len(params) - A.rank() == 1)

e0, e1, e2 = (sp.Matrix(x) for x in ([1, 0, 0], [0, 1, 0], [0, 0, 1]))
tiles = [(e0, e0 - e1), (e2, e1 - e2), (e0 - e1, e2), (e1 - e2, e0), (e0 + e1 + e2, e0 + e1 + e2)]
vec = [sp.Matrix([a[i] * b[k] for i in range(3) for k in range(3)]) for a, b in tiles]
check(
    "Tiles vectors are orthogonal", all(vec[a].dot(vec[b]) == 0 for a in range(5) for b in range(a))
)
P = sp.zeros(9, 9)
for x in vec:
    P += x * x.T / x.dot(x)
Gt = sp.eye(9) - P
check(
    "I - projector has rank 4 and symmetric blocks",
    Gt * Gt == Gt
    and Gt.rank() == 4
    and all(block(Gt, i, j, 3) == block(Gt, j, i, 3) for i in range(3) for j in range(3)),
)
print("FAILED:", FAIL if FAIL else "none")
sys.exit(1 if FAIL else 0)
