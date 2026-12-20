# Information loss as a fidelity with the separable cone (draft, revision 2, 2026-12-15)

Revision 2 corrects revision 1 after an AI review (context-blind subagent of the same model family); the corrections are
listed in `ERROR_LOG.md`, entries 16 to 19.

Status: proof draft. Checked by one AI review (no human review). That review shares its core with the
manuscript appendix, so it is not an independent proof of Fact 1.
Novelty: not established. The pure-state case with one copy and `Lambda = F_Q^-1` is published
(Wang, Chen, Yuan, arXiv:2504.09490, their eqs. (8) and (21)). Hayashi-Ouyang's conic programs use the same cone for
a different functional; no reduction was found in their paper, read in full on 2026-12-15 (see "Nearest prior work").
The quantity itself is not new: for `Lambda = (n F^Q)^-1` it is the `Gamma_p` of Chen, Chen, Yuan
(arXiv:2109.05807, 2206.13095), who give upper bounds for it, not its value (added 2026-12-15, `ERROR_LOG.md` entry 21).

## Setup

- `rho = Q (+) 0` on `H = S (+) K`, `S` the support (dim d), `Q > 0` on `S`.
- SLDs off-diagonal: `L_i = [[0, A_i^dag], [A_i, 0]]`, `i = 1..m` (equivalently `P d_i(rho) P = 0`).
- n copies: `S_n = S^{(x)n}`, `Q_n = Q^{(x)n}`, `K_1` = vectors with exactly one tensor factor in `K`.
  (n copies of `rho` are the same class at n = 1 with a larger `S` and `K`; "n copies" is not a generalisation.)
- `LL: K_1 -> C^m (x) S_n`, `(LL y)_i = P L_i^(n) y`. Then `LL LL^dag = G_n = sum_ij |i><j| (x) sum_p T_ij^(p)`,
  `T_ij = A_i^dag A_j`, and `F^Q_ij = Re Tr(Q T_ij)` per copy.
- `SEP_R = cone{ lambda lambda^T (x) x x^dag : lambda in R^m, x in S_n }`.
- Weight `Lambda` real symmetric, `Lambda >= 0`.
  `M := (sqrt(Lambda) (x) sqrt(Q_n)) LL`, `Gt := M M^dag`. Then `Tr Gt = n Tr(Lambda F^Q)`.
- `Phi(G) := max { F(G, s) : s in SEP_R, Tr s = 1 }`, `F(G, s) = (Tr |sqrt(G) sqrt(s)|)^2`.
  `Phi` is defined on `C^m (x) H^{(x)n}`; for `G` supported on `C^m (x) S_n` it does not change under
  compression of `s` to `C^m (x) S_n` (the compression maps `SEP_R` into itself and does not raise the trace).

## Convex-roof form of Phi

By Uhlmann's theorem and Cauchy-Schwarz over the weights,

    Phi(G) = max over decompositions G = sum_a Y_a Y_a^dag of sum_a mu(Y_a),
    mu(Y)  = max_{lambda, x unit} |<lambda (x) x, Y>|^2 = lambda_max( Re Gram(Y_1..Y_m) ),

where `Y_i in S_n` are the components of `Y` along the parameter index and `Gram_ij = <Y_i, Y_j>`.
`Phi(G) <= Tr G`, with equality iff `G in SEP_R`.
Existence of the maximum: the set `{s in SEP_R, Tr s = 1}` is compact (Caratheodory gives finite
decompositions with bounded length), so a maximising `s` exists; Uhlmann then gives a decomposition of `G`
that attains `F(G, s)`.

## Theorem (at theta0, pointwise convention)

    max over POVMs M on n copies of  Tr(Lambda F_M)  =  Phi(Gt).

Convention at theta0: an outcome of zero probability contributes zero.

### Upper bound

Refine to rank one, `u u^dag` (refinement cannot lower `F_M`; an element with p = 0 has all its
parts with p = 0 and zero derivative). Let `u_S`, `u_1` be the components on `S_n`, `K_1`,
`w = sqrt(Q_n) u_S`, `p = |w|^2`. Because the support block of `L_i` vanishes,
`d_i p = Re u^dag L_i rho_n u = Re <X_i, w>` with `X_i = sqrt(Q_n) (LL u_1)_i`.
With `e = w/|w|` and `Y = M u_1`,

    Tr(Lambda F) for this outcome = sum_k ( Re <Y_k, e> )^2 <= mu(Y).

POVM completeness compressed to `K_1` gives `sum_a u_1a u_1a^dag = I`, hence
`sum_a Y_a Y_a^dag = Gt`. Therefore `Tr(Lambda F_M) <= sum_a mu(Y_a) <= Phi(Gt)`.

### Attainment

Take an optimal decomposition `{Y_a}` (finite). `Y_a` lies in `range(Gt) = range(M)`.
Put `y_a = M^+ Y_a`; then `sum y_a y_a^dag` = projector onto `(ker M)^perp` in `K_1`.
Let `lambda_a` be a top eigenvector of `Re Gram(Y_a)` and `x_a = sum_k lambda_ak Y_ak / sqrt(mu(Y_a))`
(unit vector; `Re <Y_ak, x_a> = sqrt(mu) lambda_ak`). Outcomes

    u_a(+-) = ( y_a +- t Q_n^(-1/2) x_a ) / sqrt(2),      t > 0 small.

Each pair contributes exactly `mu(Y_a)`. Cross terms cancel in `sum u u^dag`. Complete the POVM with
`R = P_{S_n} - t^2 sum_a Q_n^(-1/2) x_a x_a^dag Q_n^(-1/2) >= 0`, a basis of `ker M` in `K_1`, and the
projector onto the sectors with two or more kernel factors. All of these add zero information.

## Consequences

1. With `Lambda > 0`: the SLD bound is attained at n copies iff `Phi(Gt) = Tr Gt` iff `Gt in SEP_R`
   iff `G_n in SEP_R`. This restates Fact 1 of the manuscript through the same conic formulation, so it
   is not an independent second proof of it.
2. The defect `Tr Gt - Phi(Gt)` is the convex roof of `|Y|^2 - lambda_max(Re Gram Y)` (a convex roof of
   the defect of the Gram operator from real-index product vectors; not a distance).
3. Normalisation `Lambda = (n F^Q)^(-1)`: `Tr Gt = m`, reparametrisation invariant.
4. Block additivity: for any `G` and any orthogonal splitting `S_n = V_1 (+) V_2`,
   `Phi(G) <= Phi(P_1 G P_1) + Phi(P_2 G P_2)` (pinching: `mu(Y) <= mu(P_1 Y) + mu(P_2 Y)`).
   Equality when `G` is block diagonal (block decompositions attain the sum).
   For n = 2 this splits the problem into the symmetric and antisymmetric sectors.

## Limit definition of attainability

Question: does the theorem survive if `F_M(theta0)` is defined as a limit `theta -> theta0`,
so that zero-probability outcomes may contribute?

Claim (checked by hand by one AI reviewer: the first pass found a gap in the first version of the argument, a targeted second pass by the same instance accepted the corrected one below; no counterexample; no human review). Let `rho_theta` be a C^1 family
of constant rank in a neighbourhood of `theta0`, with `P d_i(rho) P = 0` at `theta0`. Then for every
finite POVM and every `theta` near `theta0` (the unitary orbits of the Tiles model are a special case),

    Tr(Lambda F_M(theta)) <= Phi( M_theta M_theta^dag ),  and  M_theta -> M_{theta0} (support-kernel part).

Proof sketch. 1. Constant rank gives `(1-P) rho = 0`, so `(1-P) d(rho) (1-P) = 0` (differentiate `(1-P) rho = 0`).
2. For a vector `u`, `p = |w|^2` with `w = rho^{1/2} u`, and
   `d_i p = u^dag d_i(rho) u = Re <X_i, w>` with `X_i = rho^{+1/2} ( P d_i(rho) P + 2 P d_i(rho) (1-P) ) u`;
   `X_i` is linear in `u`, continuous in `theta`.
3. With `Y = sqrt(Lambda) X`, a rank-one outcome with `p > 0` contributes at most `mu(Y)`. Outcomes with
   `p = 0` at `theta != theta0` contribute at most `mu` of the same expression, bounded by the same
   `Phi` (the bound is the same for the pointwise value and for the neighbouring-limit value).
   Completeness gives `sum Y_a Y_a^dag = M_theta M_theta^dag`.
4. `P d(rho) P -> 0` at `theta0` by the class condition, so `M_theta -> M_{theta0}`, which for n copies is
   the `M` above (`P (d rho_n) (1-P) = (1/2) Q_n P L^(n) (1-P)` is non-zero only on `K_1`). `Phi` is continuous.
   Hence `limsup_{theta -> theta0} sup_M Tr(Lambda F_M(theta)) <= Phi(Gt)`.

Scope, stated by the reviewer: constant rank in a neighbourhood of `theta0` is required. For families whose
rank increases away from `theta0` (for example `(1-theta^2) rho + theta^2 sigma`), `rho^{+1/2}` diverges and the
argument does not apply (a kernel outcome can gain probability of order `theta^2`). The manuscript's class
(constant-rank C^1 families) is covered; rank-increasing families are not.
The attainment POVM has continuous `F_M` at `theta0` (each outcome has `p(theta0) > 0`, or has `M u_1 = 0` and
its contribution is squeezed to zero), so the maximum is the same under both definitions.

Precise form (added 2026-12-15 in answer to the gate reviewer's remark "a limsup, not the existence of the limit";
hand argument, not reviewed). For an arbitrary POVM the limit of `Tr(Lambda F_M(theta))` need not exist, and the
claim does not need it. Step 4 bounds the limsup uniformly in `M`; the attainment POVM has a limit equal to
`Phi(Gt)`. Therefore

    sup_M limsup_{theta -> theta0} Tr(Lambda F_M(theta)) = sup_M liminf_{theta -> theta0} Tr(Lambda F_M(theta)) = Phi(Gt),

with `theta -> theta0` along any path and the suprema over finite POVMs, both attained by the same POVM. "Defined
as a limit" in the manuscript means either of these two readings; no statement is made about POVMs for which the
limit fails to exist beyond the upper bound.

Numerical test of the claim: control C6 (`results_certified.json`): generators with added random
support-support and kernel-kernel blocks, direct POVM optimisation at `theta = eps * direction`.

## Nearest prior work (read 2026-12-15)

- Wang, Chen, Yuan, arXiv:2504.09490 (also 2605.23514): for pure states and `Lambda = F_Q^-1`, `n = 1`,
  the corresponding bound is their eqs. (8), (21); for mixed states their bound is
  `Tr(F_Q^-1 F_C) <= n - (1/2) sum (1 - sqrt(1 - |lambda_q|^2))` via purification, which is not tight and is
  trivial for Tiles (the imaginary part vanishes). The identity above generalises the pure-state formula to this
  rank-deficient class, for any `Lambda`.
- Hayashi, Ouyang, arXiv:2209.05218 (full-rank states only): the optimal weighted MSE is a conic linear program over the separable
  cone (their programs P1/D0 to D1 and Theorem 7). Section 4 (programs P1-P5, Theorems 2, 4-6) was read in full
  on 2026-12-15 [VERIFIED-tool, sections 5 to 10 and the appendices not read]. Result: their program P1 minimises
  `Tr[(G (x) rho) X]` (weighted MSE of locally unbiased estimators) over `X` in the real-index separable cone with
  constraints (36), (37) that use the SLD operators `D_j` of a full-rank `rho`; ours maximises the linear Fisher
  trace `Tr(Lambda F)` over measurements, for rank-deficient `rho` under the zero-probability convention, and
  turns it into a fidelity with the same cone. The cone is shared; the functional (MSE minimum versus Fisher-trace
  maximum, the two are not related by a linear map because `F^-1` is not linear), the rank assumption and the
  fidelity form are not in their text. [INFERRED] The identity is therefore not a one-line restatement of P1/D1,
  but no reduction through some other route is excluded.
  Added 2026-12-15 after a literal text search of the whole paper (the search tool is literal, so absence is weak
  evidence): no passage matches "fidelity"; their eq. (7) writes the covariances of locally unbiased estimators as
  `J(Pi)^-1`, so their tight bound is `min_Pi Tr(G J(Pi)^-1)`, a different functional of the classical Fisher matrix
  from the `max_Pi Tr(Lambda J(Pi))` treated here. Sections 5 to 10 and the appendices were still not read in full.
  Added later on 2026-12-15, superseding the last sentence: the rest of the paper was read to the end (computation of
  the bound through a discretised subset of the separable cone and an SDP, the estimator of their Theorem 9, the lower
  bound through the dual with `rho^(-1/2)`, construction of the discretisation, complexity, numerics for `rho = I/n`,
  two applications, Discussion, Appendices A to F). [VERIFIED-tool, read] None of it contains a fidelity functional, a
  maximum of a Fisher trace, a convex-roof form or rank-deficient states. Their Discussion lists as an open problem
  whether the conic framework also covers problems "where instead of minimizing the mean square error, one minimizes
  a different regret function", naming the information regret of their ref. [36] (Lu and Wang, PRL 126, 120503).
  Maximising `Tr(Lambda F)` is minimising the weighted regret `Tr(Lambda (F_Q - F))`, so the identity above is a
  statement of that kind for one class of states. [INFERRED] It was open for those authors when they wrote; that does
  not show it is open now.
- Lu, Wang, arXiv:2008.08888, PRL 126, 120503 (2021) (abstract read only): introduces the information regret
  (the gap between the quantum and the classical Fisher matrices) and a tradeoff relation for it, tight for pure
  states.
- Chen, Chen, Yuan, arXiv:2109.05807 (read: the summary of results, eqs. (10) to (22), by position the first 30,000 of
  146,025 characters, and literal searches of the rest) and arXiv:2206.13095 (main text read). They define
  `Gamma_p = max Tr[F_Q^-1 F_C]` per copy over measurements on `p` copies ("p-local"). This is the headline quantity of
  this draft with `Lambda = (n F^Q)^-1`: Tiles has `Gamma_1 = 2.8586`, `Gamma_2 = 2.99483`, `Gamma_3 = 3`. They assume
  a non-singular `F_Q` and give analytical upper bounds which, in their words, "are in general not saturable":
  (11) `Gamma_p <= n - f(n) ||F_Q^-1/2 Fbar_Imp F_Q^-1/2 / p||_F^2`; (13) `Gamma_p <= n - ||C_p/p||_F^2 / (4(n-1))`,
  `(C_p)_jk = (1/2) ||sqrt(rho^p) [Lt_jp, Lt_kp] sqrt(rho^p)||_1`; (16) a simpler bound with `T_p`; RLD versions (20).
  From (13): `C_p/p = 0` is necessary for attaining the bound with `p` copies (partial commutativity at `p = 1`, weak
  commutativity as `p -> infinity`). They also quote Gill-Massar `Gamma_1 <= d - 1` and Zhu-Hayashi
  `Gamma_2 <= 3(d - 1)/2`; for Tiles (`d = 7` in the compressed model used by the code, 9 in the original space;
  three parameters) these are at least 6 and 9, above the trivial bound 3.
  Relation: they bound `Gamma_p`; the identity gives its value as `Phi(G~)` for the class treated here, which they do
  not state in the parts read. For Tiles all commutators vanish on the support (every 3 x 3 block of `G1` is a
  symmetric matrix, checked in integers), so `C_p = 0` and `T_p = 0` for every `p` and their bounds (11), (13), (16)
  equal 3 (added 2026-12-15 after a blind AI audit asked for the basis of the statement about (16): their eq. (17),
  read, defines `(T_p)_jk = (1/2) E | sum_{r=1..p} <Phi_r| [Lt_j, Lt_k] |Phi_r> |` with each `Phi_r` drawn from the
  eigenvectors of `rho` with positive eigenvalue; those lie in the support, where the commutator block vanishes, so
  `T_p = 0`. Form of (11) used: with the resolution `sum |u_q><u_q| = I` and no transposes, `sum_q F_{u_q}` has
  imaginary part `Tr(rho [L_j, L_k]) / 2i`, which is what `PROTOCOL.md` R2 and `ccy_crosscheck.py` compute; for Tiles
  the value 3 is entered in that script as a consequence of the symmetry test, it is not computed separately.
  `Gamma_3 = 3` rests on the exact certificate of `G_3 in SEP_R` in `08_TILES_SELF_CONTAINED_PACKAGE`, not on files
  of this folder): they give no information about the losses at `n = 1, 2`, which come from separability, not from
  commutators. Control C8 (`ccy_crosscheck.py`, protocol R2 written before the run): on 20 random complex models of
  the same shape with non-vanishing commutators, the Fisher trace of an explicit POVM (equal to the see-saw value to
  1e-8) stayed below `min` of (11) (with the identity resolution, all terms untransposed) and (13) by 0.27 to 0.55.
  One-sided consistency only; it does not test the upper-bound half of the identity. Their Sections IV.1-IV.2
  (read afterwards, characters 32,600 to 45,600) build every mixed-state bound from a resolution `sum |u_q><u_q| = I`
  and the imaginary parts `<u_q| sqrt(rho) [L_j, L_k] sqrt(rho) |u_q>`, with Holevo and Nagaoka as special cases;
  with symmetric blocks `T_jk = T_kj` (Tiles is such a model) all these terms are zero, so the whole family is trivial
  for models with symmetric blocks. It is not trivial for the whole class `P d(rho) P = 0`: on the complex models of
  C8 bound (13) takes values 2.72 to 2.87 (wording corrected 2026-12-15 after the blind AI audit). [VERIFIED-tool, read] The RLD bound (20) was not
  evaluated: [INFERRED] the equation `d rho = rho L^R` has no solution when `d rho` has a kernel-support block.
- Conlon et al., arXiv:2609.35975, appendix "Approximate attainability": two-sided polynomial inequalities
  between the MSE gap and the Frobenius distance of `H` to the real separable set for their encoded model;
  no fidelity identity.
- Streltsov, Kampermann, Bruss (2010): fidelity to separable states equals a convex roof of the pure
  state overlap. The convex-roof step above is this argument with a real index side.
- Wu et al., arXiv:2007.14847: fidelity of imaginarity has a closed form `1/2 + ||rho - rho^T||_1 / 4`; a
  different quantity (single state, maximally imaginary target), not this identity.
- Zhu, Zhang, Zeng, arXiv:2311.10353: geometric measure of the support of the Tiles state, about
  0.0284 (numerical).

Wording to use anywhere else: "generalises the Wang-Chen-Yuan pure-state formula to this rank-deficient class;
uses the same real-index separable cone as the Hayashi-Ouyang conic programs but for a different functional;
no reduction to them found in their Section 4; novelty not established (limited literature search)."

Wording from 2026-12-15 (replaces the sentence above): "gives the value of the Chen-Chen-Yuan measure `Gamma_p`
(more generally of `max Tr(Lambda F)`) as a fidelity with the real-index separable cone, for constant-rank families
with `P d_i rho P = 0`; the pure-state one-copy case is Wang-Chen-Yuan; Chen-Chen-Yuan give upper bounds for the same
quantity, trivial for the Tiles model; Hayashi-Ouyang use the same cone for the mean-square error and leave the
regret version as an open question; novelty not established (literature search by an AI, limited; no expert asked)."
