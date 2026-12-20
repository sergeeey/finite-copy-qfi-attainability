"""Exact rational lower bounds on Phi (PROTOCOL.md, revision R4, written before this file).

If G - (1 - eps) sum_a z_a z_a^T >= 0 with z_a in range(G), then
  Phi >= (1 - eps) sum_a lambda_a^T Gram(z_a) lambda_a / (lambda_a^T N lambda_a).
The see-saw of compute_loss.py (unchanged) proposes the decomposition; coordinates and lambda are rounded to
rationals; positivity is tested exactly. Output: lower_exact_certificates.json (checked by verify_lower_exact.py).
"""

import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certify_upper_exact as cu  # noqa: E402  (exact model, exact solve, exact positivity test)
import compute_loss as cl  # noqa: E402  (see-saw, sectors, float model)

K = 3
C_DEN = 2**40
L_DEN = 2**30


def pivot_columns(G):
    """Indices of columns of G that form a basis of its column space (exact elimination)."""
    n = len(G)
    M = [list(r) for r in G]
    piv, row = [], 0
    for col in range(n):
        p = next((r for r in range(row, n) if M[r][col] != 0), None)
        if p is None:
            continue
        M[row], M[p] = M[p], M[row]
        for r in range(row + 1, n):
            if M[r][col] != 0:
                f = M[r][col] / M[row][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[row])]
        piv.append(col)
        row += 1
    return piv


def certify(G, N, Zf, label):
    """G exact (dim x dim), N exact (3 x 3), Zf float (dim x T): proposed real decomposition of G."""
    dim = len(G)
    d = dim // K
    piv = pivot_columns(G)
    r = len(piv)
    Rb = [[G[x][p] for p in piv] for x in range(dim)]
    Rbf = np.array([[float(v) for v in row] for row in Rb])
    Gf = np.array([[float(v) for v in row] for row in G])
    print(
        f"  {label}: dim {dim}, rank {r}, terms {Zf.shape[1]}, |Z Z^T - G| {np.abs(Zf @ Zf.T - Gf).max():.2e}",
        flush=True,
    )
    cf = np.linalg.lstsq(Rbf, Zf, rcond=None)[0]  # r x T
    T = cf.shape[1]
    c = [[int(round(float(cf[k, a]) * C_DEN)) for k in range(r)] for a in range(T)]
    # K with G = Rb K Rb^T
    A = [[sum(Rb[x][i] * Rb[x][j] for x in range(dim)) for j in range(r)] for i in range(r)]
    GR = cu.mat_mul(G, Rb)
    B = cu.mat_mul(cu.transpose(Rb), GR)
    X = cu.solve_exact(A, B)
    Kc = cu.transpose(cu.solve_exact(A, cu.transpose(X)))
    S = [
        [Fr(sum(c[a][i] * c[a][j] for a in range(T)), C_DEN * C_DEN) for j in range(r)]
        for i in range(r)
    ]
    eps = None
    for k in range(10, 3, -1):
        e = Fr(1, 10**k)
        D = [[Kc[i][j] - (1 - e) * S[i][j] for j in range(r)] for i in range(r)]
        D = [[(D[i][j] + D[j][i]) / 2 for j in range(r)] for i in range(r)]
        if cu.is_pd_exact(D):
            eps = e
            break
    assert eps is not None, "no eps makes G - G' positive"
    Nf = np.array([[float(v) for v in row] for row in N])
    lam, total = [], Fr(0)
    for a in range(T):
        z = [sum(Rb[x][k] * c[a][k] for k in range(r)) / C_DEN for x in range(dim)]
        gram = [
            [sum(z[i * d + x] * z[j * d + x] for x in range(d)) for j in range(K)] for i in range(K)
        ]
        gf = np.array([[float(v) for v in row] for row in gram])
        v = sla.eigh(gf, Nf)[1][:, -1]
        v = v / np.abs(v).max()
        la = [int(round(float(t) * L_DEN)) for t in v]
        if not any(la):
            la = [L_DEN, 0, 0]
        num = sum(la[i] * la[j] * gram[i][j] for i in range(K) for j in range(K))
        den = sum(la[i] * la[j] * N[i][j] for i in range(K) for j in range(K))
        total += num / den
        lam.append(la)
    bound = (1 - eps) * total
    print(f"  {label}: eps {float(eps):g}, exact lower bound {float(bound):.12f}", flush=True)
    return {
        "label": label,
        "pivots": piv,
        "c_den": C_DEN,
        "c_num": c,
        "lam_den": L_DEN,
        "lam_num": lam,
        "eps": [eps.numerator, eps.denominator],
        "bound": [bound.numerator, bound.denominator],
        "bound_float": float(bound),
    }


def case(n, weight, FQf):
    G, N = cu.exact_model(n, weight)
    Lam = cl.weight(weight, n, FQf)
    Gt = cl.gtilde(n, Lam)
    Y = []
    for sname, B in cl.sectors(n):
        Mi = np.kron(np.eye(3), B)
        Gs = Mi.T @ Gt @ Mi
        best, Ys, values = cl.seesaw((Gs + Gs.T) / 2, starts=30)
        print(
            f"  see-saw {weight} n={n} {sname}: best {best:.12f}, spread {max(values) - min(values):.2e}",
            flush=True,
        )
        Y.append(Mi @ Ys)
    Sinv = np.kron(np.linalg.inv(cl.sqrtm_psd(Lam)), np.eye(3**n))
    Zf = Sinv @ np.hstack(Y)
    out = certify(G, N, Zf, f"{weight} n={n}")
    out.update({"n": n, "weight": weight})
    return out


def controls():
    I3 = [[Fr(int(i == j)) for j in range(3)] for i in range(3)]
    out = {}
    # C10a: G = 3 |psi><psi|, psi maximally entangled; Phi = 1
    v = [int(i == a) for i in range(3) for a in range(3)]
    G = [[Fr(v[p] * v[q]) for q in range(9)] for p in range(9)]
    Gf = np.array([[float(x) for x in row] for row in G])
    _, Y, _ = cl.seesaw(Gf, starts=3)
    out["C10a"] = {"truth": [1, 1], **certify(G, I3, Y, "C10a entangled control")}
    # C10b: the separable integer matrix of C9; Phi = Tr G
    rng = np.random.default_rng(20261215)
    terms = []
    G = [[Fr(0)] * 9 for _ in range(9)]
    for _ in range(6):
        lam = [int(x) for x in rng.integers(-3, 4, size=3)]
        x = [int(t) for t in rng.integers(-3, 4, size=3)]
        if not any(lam) or not any(x):
            continue
        terms.append((lam, x))
        vec = [lam[i] * x[a] for i in range(3) for a in range(3)]
        for p in range(9):
            for q in range(9):
                G[p][q] += Fr(vec[p] * vec[q])
    Gf = np.array([[float(x) for x in row] for row in G])
    _, Y, _ = cl.seesaw(Gf, starts=30)
    truth = sum(G[i][i] for i in range(9))
    out["C10b"] = {
        "truth": [truth.numerator, truth.denominator],
        "terms": terms,
        **certify(G, I3, Y, "C10b separable control"),
    }
    for key, row in out.items():
        t, b = Fr(*row["truth"]), Fr(*row["bound"])
        print(
            f"{key}: truth {float(t)}  lower bound {float(b):.10f}  below truth {b <= t}  relative gap {float((t - b) / t):.2e}",
            flush=True,
        )
    return out


def main():
    _, _, _, FQf = cl.model()
    out = {"protocol": "PROTOCOL.md revision R4", "controls": controls(), "cases": []}
    for weight in ("identity", "qfi_inverse"):
        for n in (1, 2):
            out["cases"].append(case(n, weight, FQf))
    with open(os.path.join(HERE, "lower_exact_certificates.json"), "w") as f:
        json.dump(out, f)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
