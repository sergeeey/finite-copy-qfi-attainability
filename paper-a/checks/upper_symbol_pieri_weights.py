"""Reduction of Lemma 6 to a rational identity, tested symbolically for r = 2..7.

Conjectured Pieri weights (read off exactly from the proved moments for r <= 3):
  h_ij = ell_i - ell_j, ell_i = lam_i - i + 1
  p_kl = (1/h_lk) * prod_{m<k, m!=l} (h_lm + 1)/h_lm      (l < k)
  p_kk = prod_{m<k} (h_mk - 1)/h_mk
Lemma 6 <=> sum_a L_a p_al = omega_l * d_{lam+e_l}/d_lam for every l (L_a = lam_a + r + 1 - 2a, omega_l = ell_l).
Also checks sum_l p_kl = 1 and sum_l p_kl ell_l = lam_k (m = 0, 1 moments).
"""

import sympy as sp

for r in range(2, 8):
    lam = sp.symbols("x1:%d" % (r + 1))
    ell = [lam[i] - i for i in range(r)]
    h = lambda i, j: ell[i] - ell[j]

    def p(k, l):
        if l > k:
            return 0
        if l == k:
            out = 1
            for m in range(k):
                out *= (h(m, k) - 1) / h(m, k)
            return out
        out = 1 / h(l, k)
        for m in range(k):
            if m != l:
                out *= (h(l, m) + 1) / h(l, m)
        return out

    ok = True
    for k in range(r):
        s0 = sp.simplify(sum(p(k, l) for l in range(k + 1)) - 1)
        s1 = sp.simplify(sum(p(k, l) * ell[l] for l in range(k + 1)) - lam[k])
        ok = ok and s0 == 0 and s1 == 0
    L = [lam[a] + r - 1 - 2 * a for a in range(r)]  # lam_a + r + 1 - 2(a+1)
    res = []
    for l in range(r):
        ratio = 1
        for m in range(r):
            if m != l:
                ratio *= (h(l, m) + 1) / h(l, m)
        d = sp.simplify(sum(L[a] * p(a, l) for a in range(r)) - ell[l] * ratio)
        res.append(d == 0)
    print(
        "r=%d: moments m=0,1 of p ok: %s; Lemma-6 reduction identity holds for all l: %s"
        % (r, ok, all(res)),
        flush=True,
    )
