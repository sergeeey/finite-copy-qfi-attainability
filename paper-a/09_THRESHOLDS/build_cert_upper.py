"""Build an exact rational certificate cert_upper_<job>.json from the numerical column-generation solution cg_<job>.npz.

Method (all exact steps in Fractions / sympy):
 1. numeric product vectors lam (x) u in the orthonormal Casimir basis Q are mapped to the integer basis B of the block: x = B^T Q u,
    rounded to integers (relative 1e-10); weights 18*c*mx^2 rounded to 1e-12 absolute on a common denominator 10^52;
 2. target = 18 B^T G_n B + T (I_3 (x) B^T B)  with T = 18*n*eps_rat, a rational chosen slightly above the numerical optimum;
 3. the exact residual R0 = target - sum_i w_i v_i v_i^T - delta*(I_3 (x) Gamma),  delta = T - T_num (>0), is tiny; it is absorbed by an
    explicit rational frame {mu_p (x) nu_q} whose weights f_pq satisfy sum f_pq (mu_p nu_q)(mu_p nu_q)^T = I_3 (x) Gamma exactly (Gamma diagonal):
    weights delta*f + Delta, Delta = (float least squares) + exact correction on 126 well-conditioned columns; all weights checked >= 0 exactly.
Usage: python build_cert_upper.py JOB   (JOB in n1, n2s, n2a).  Light CPU: one process, no solver beyond lstsq/QR.
"""

import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import scipy.linalg as sla
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thresholds_upper as tu  # noqa: E402
import verify_cert_upper as vc  # noqa: E402

K = 3
JOBS = {
    "n1": dict(n=1, cas=3.0, kind="sym", t_rat=Fraction("0.06948")),
    "n2s": dict(n=2, cas=8.0, kind="sym", t_rat=Fraction("0.02152")),
    "n2a": dict(n=2, cas=4.0, kind="antisym2", t_rat=Fraction("0.02152")),
}
SCALE = 10**10
WDEN = 10**52


def lam_frame():
    vecs, ws = [], []
    for i in range(3):
        e = [0, 0, 0]
        e[i] = 1
        vecs.append(e)
        ws.append(Fraction(1, 5))
    for i in range(3):
        for j in range(i + 1, 3):
            for s in (1, -1):
                v = [0, 0, 0]
                v[i] = 1
                v[j] = s
                vecs.append(v)
                ws.append(Fraction(1, 5))
    return vecs, ws


def u_frame(g):
    d = len(g)
    alpha = [Fraction(int(x)) for x in g]
    pair = []
    for a in range(d):
        for b in range(a + 1, d):
            bt = Fraction(min(int(g[a]), int(g[b])), 4 * (d - 1))
            alpha[a] -= 2 * bt
            alpha[b] -= 2 * bt
            for s in (1, -1):
                v = [0] * d
                v[a] = 1
                v[b] = s
                pair.append((v, bt))
    vecs, ws = [], []
    for a in range(d):
        assert alpha[a] > 0
        e = [0] * d
        e[a] = 1
        vecs.append(e)
        ws.append(alpha[a])
    for v, bt in pair:
        vecs.append(v)
        ws.append(bt)
    return vecs, ws


def main():
    job = sys.argv[1]
    cfg = JOBS[job]
    n, cas, kind, t_rat = cfg["n"], cfg["cas"], cfg["kind"], cfg["t_rat"]
    T = 18 * t_rat
    t0 = time.time()
    z = np.load(os.path.join(HERE, f"cg_{job}.npz"))
    res = json.load(open(os.path.join(HERE, f"results_upper_{job}.json")))[job]
    t_num = res["t"]
    T_num = Fraction(round(18 * t_num * 10**12), 10**12)
    delta = T - T_num
    assert delta > 0, "t_rat must exceed the numerical t"
    B = vc.basis_int(kind, n)
    dB = B.shape[1]
    D = K * dB
    Gam = B.T @ B
    assert (Gam == np.diag(np.diag(Gam))).all()
    g = [int(Gam[a, a]) for a in range(dB)]
    # numeric block basis Q
    Q = tu.casimir_blocks(n)[cas]
    assert Q.shape[1] == dB
    leak = np.abs((np.eye(Q.shape[0]) - Q @ Q.T) @ B).max()
    print(
        f"{job}: dB={dB} D={D} basis leakage |(I-QQ^T)B|={leak:.2e} T={T} T_num={float(T_num):.10f} delta={float(delta):.3e}",
        flush=True,
    )
    assert leak < 1e-9
    V = z["vecs"]
    c = z["c"]
    iu = [(r, cc) for r in range(D) for cc in range(r, D)]
    nb = len(iu)
    # ---- step 1: rational numeric part
    cols = []
    DENW = WDEN
    S = [0] * nb
    kept = 0
    for v, cw in zip(V, c):
        if cw < 1e-13:
            continue
        M = v.reshape(3, dB)
        U, s, Vt = np.linalg.svd(M)
        p = U[:, 0]
        q = s[0] * Vt[0]
        xf = B.T @ (Q @ q)
        mx = float(np.abs(xf).max())
        if mx == 0:
            continue
        lam_i = [int(round(float(a) * SCALE)) for a in p]
        x_i = [int(round(float(a) / mx * SCALE)) for a in xf]
        n_i = int(round(18.0 * float(cw) * mx * mx * 10**12))
        if n_i <= 0:
            continue
        vec = [l * x for l in lam_i for x in x_i]
        for k, (r, cc) in enumerate(iu):
            S[k] += n_i * vec[r] * vec[cc]
        cols.append({"lam": lam_i, "x": x_i, "w": str(Fraction(n_i, DENW))})
        kept += 1
    print(f"{job}: rational numeric part: {kept} vectors ({time.time() - t0:.0f}s)", flush=True)
    target, _, _ = vc.target_matrix(kind, n, T)
    R = [target[r][cc] - Fraction(S[k], DENW) for k, (r, cc) in enumerate(iu)]
    Iv = [Fraction(g[r % dB]) if r == cc else Fraction(0) for (r, cc) in iu]
    R0 = [R[k] - delta * Iv[k] for k in range(nb)]
    print(
        f"{job}: max|R| = {float(max(abs(x) for x in R)):.3e}, max|R0| = {float(max(abs(x) for x in R0)):.3e}",
        flush=True,
    )
    # ---- step 2: frame
    lv, lw = lam_frame()
    uv, uw = u_frame(g)
    frame = []
    for a, wa in zip(lv, lw):
        for b, wb in zip(uv, uw):
            frame.append(([int(x) for x in a], [int(x) for x in b], wa * wb))
    nf = len(frame)
    AF = np.zeros((nb, nf), dtype=np.int64)
    for j, (a, b, fw) in enumerate(frame):
        vec = [l * x for l in a for x in b]
        for k, (r, cc) in enumerate(iu):
            AF[k, j] = vec[r] * vec[cc]
    # identity check: sum f_j vec_j = vec(I (x) Gamma)
    chk = [sum(Fraction(int(AF[k, j])) * frame[j][2] for j in range(nf)) - Iv[k] for k in range(nb)]
    assert all(x == 0 for x in chk), "frame does not reproduce I (x) Gamma"
    rank = int(np.linalg.matrix_rank(AF.astype(float)))
    print(
        f"{job}: frame vectors={nf}, rank(A_F)={rank}, frame reproduces I(x)Gamma exactly",
        flush=True,
    )
    # ---- step 3: float least squares for Delta, then exact correction
    r0f = np.array([float(x) for x in R0])
    Dt = np.linalg.lstsq(AF.astype(float), r0f, rcond=None)[0]
    Dq = [Fraction(int(round(float(x) * 10**30)), 10**30) for x in Dt]
    R1 = [
        R0[k] - sum(Fraction(int(AF[k, j])) * Dq[j] for j in range(nf) if AF[k, j] != 0)
        for k in range(nb)
    ]
    print(f"{job}: after float Delta: max|R1| = {float(max(abs(x) for x in R1)):.3e}", flush=True)
    _, _, piv = sla.qr(AF.astype(float), pivoting=True, mode="economic")
    piv = sorted(int(x) for x in piv[:rank])
    Ap = AF[:, piv]
    Mn = (Ap.T.astype(object)).dot(Ap.astype(object))
    rhs = [
        sum(Fraction(int(Ap[k, i])) * R1[k] for k in range(nb) if Ap[k, i] != 0)
        for i in range(rank)
    ]
    dM = DomainMatrix(
        [[QQ(int(Mn[i][j])) for j in range(rank)] for i in range(rank)], (rank, rank), QQ
    )
    dr = DomainMatrix([[QQ(x.numerator, x.denominator)] for x in rhs], (rank, 1), QQ)
    y = dM.lu_solve(dr).to_Matrix()
    yq = [Fraction(int(y[i, 0].p), int(y[i, 0].q)) for i in range(rank)]
    Dy = [Fraction(0)] * nf
    for i, j in enumerate(piv):
        Dy[j] = yq[i]
    omega = [delta * frame[j][2] + Dq[j] + Dy[j] for j in range(nf)]
    ratio = min(float(omega[j] / (delta * frame[j][2])) for j in range(nf))
    print(f"{job}: frame weights: min omega_j/(delta f_j) = {ratio:.4f} (must be > 0)", flush=True)
    assert all(w >= 0 for w in omega), "negative frame weight: increase t_rat"
    for j, (a, b, fw) in enumerate(frame):
        if omega[j] > 0:
            cols.append({"lam": a, "x": b, "w": str(omega[j])})
    cert = {
        "job": job,
        "kind": kind,
        "n": n,
        "T": str(T),
        "t_rat": str(t_rat),
        "eps_upper": str(t_rat / n),
        "note": "18*(B^T G_n B) + T*(I_3 (x) B^T B) = sum w_i (lam_i (x) x_i)(lam_i (x) x_i)^T exactly, w_i >= 0; T = 18*n*eps",
        "vectors": cols,
    }
    out = os.path.join(HERE, f"cert_upper_{job}.json")
    with open(out, "w") as f:
        json.dump(cert, f)
    worst, minw = vc.exact_residual(cert, target)
    print(
        f"{job}: builder self-check exact residual = {worst} (zero: {worst == 0}), min weight {float(minw):.3e}; saved {out} ({time.time() - t0:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
