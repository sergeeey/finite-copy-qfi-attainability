# Protocol: information loss of the Tiles model at 1 and 2 copies

Written 2026-12-15, before any computation in this folder. Statement under test: `THEOREM_DRAFT.md`.

L0: descriptive / computational. A number about one explicitly given model; no causal claim.

## Quantities

Tiles model of the manuscript (`Q = I/3`, three parameters, 3 support + 4 kernel dimensions), at
`theta0 = 0`, `n = 1, 2`.

- `Phi(Gt) = max_M Tr(Lambda F_M)` (by the theorem), loss fraction `l = 1 - Phi(Gt) / Tr Gt`.
- Headline weight `Lambda1 = (n F^Q)^(-1)`: `Tr Gt = 3`, `Phi` = max `Tr(F_Q^-1 F_C)`.
- Control weight `Lambda0 = I`.
- Both weights are fixed here. No other weight is reported as a result.

## Method

- Lower bound on `Phi`: see-saw over decompositions `Gt = sum Y Y^T` (alternate the best real-index
  product vector per term and a polar update of the isometry), at least 30 random starts. From the best
  decomposition build the explicit POVM of the theorem.
- Upper bound on `Phi`: fidelity SDP `max Tr X`, `[[G, X], [X^T, s]] >= 0`, `Tr s = 1`, `s` in the
  level-2 moment relaxation of `SEP_R` (degree 4 in `lambda`, degree 2 in `x`; `x` real is enough
  because `Gt` is real). Level 3 only if level 2 leaves a bracket wider than allowed.
- n = 2: symmetric (dim 6) and antisymmetric (dim 3) sectors separately, then add (block additivity).
- One process, 1 BLAS thread, Idle priority.

## Acceptance criteria

- A1. Bracket width `(Phi_up - Phi_low) / Tr Gt <= 1e-4`. Wider: report the bracket, no single value.
- A2. A statement `l > 0` needs `l_low > 100 x` the largest solver residual.
- A3. The explicit POVM: sums to identity and is positive to 1e-10; `Tr(Lambda F)` computed from
  probabilities and derivatives of the model agrees with the see-saw value to 1e-7.

## Controls (all must pass, otherwise no number is reported)

- C1. Random `G` inside `SEP_R`: both bounds give loss below 1e-5.
- C2. `G = psi psi^T`, `psi = sum_{i=1..3} e_i (x) f_i / sqrt(3)`: both bounds give `Phi = 1/3`.
- C3. `Lambda0`, n = 1: the support value `1 - max <v|P_supp|v>` over real-index product `v` must be
  at least about 0.0284 (complex product vectors, arXiv:2311.10353), and `l` must be at least the
  support value.
- C4. Direct numerical optimisation over rank-one POVMs at n = 1 (no use of the theorem): never above
  `Phi_up`; the best value found is reported next to `Phi_low`.
- C5. Limit test (position B): POVMs (optimised, random, and ones with outcomes orthogonal to the
  support) evaluated at `theta = eps * direction`, `eps = 1e-2, 1e-3, 1e-4`, at least 20 directions,
  including direct optimisation at `theta != 0`. Falsified if any value exceeds `Phi_up + 10 eps`.

## What would refute the theorem

A POVM above `Phi_up` at theta0 (C4), or near theta0 (C5, position B only), or A3 failing.

## What this result would NOT mean

- Not a statement about n >= 3 beyond the already proven zero loss.
- Not a statement about noisy states, other bound entangled states, or experiments.
- Not evidence of novelty; the identity may be a short consequence of known conic programming.
- Numerical brackets are not exact certificates.

## Stop rule

One attempt at this direction. Record the outcome (new, known, or wrong), have it reviewed
independently, and stop. No further direction is opened from it.

## Revision R1 (2026-12-15, after the first run and the AI review (context-blind subagent, same model family); POST-HOC)

The text above is unchanged. Reasons for this revision: the review showed that `Phi_up` was taken from the
primal value of an inexactly solved maximisation, which is not an upper bound, and that two checks in the
code used tolerances the protocol did not state.

- Upper bound: `Phi <= Tr(G H^-1) h(H)` for any `H > 0`, `h(H) = max Tr(H s)` over `s` in `SEP_R`, `Tr s = 1`.
  `h(H) <= c + delta` is taken from an explicit sum-of-squares Gram matrix `S`, projected onto the linear
  constraints, `delta = max(0, -min eig S)`. `Tr(G H^-1)` is computed with 40 digits. `H` may come from any
  source (here: the solver's dual variable); the bound does not depend on solver tolerance.
  For the antisymmetric sector the trivial bound `Phi <= Tr G` is used.
- A1 (post-hoc): `0 <= width <= 1e-4`.
- C4, C5 (post-hoc): compared with the certified bound, no extra tolerance in C4.
- New control C6 (written before it was run): add random Hermitian support-support and kernel-kernel
  blocks to the generators `K_j` (same data at theta0, `P K_j P != 0`); direct optimisation over POVMs at
  `theta = eps * direction`, `eps = 1e-3, 1e-4`. Falsified if any value exceeds `Phi_up + 10 eps`.

## Revision R2 (2026-12-15, written BEFORE the run of `ccy_crosscheck.py`)

Reason: reading Hayashi-Ouyang to the end (their Discussion names "information regret", ref. [36] there) led to
two papers this project had not used: Chen, Chen, Yuan, arXiv:2109.05807 and arXiv:2206.13095. They define
`Gamma_p = max Tr[F_Qp^-1 F_Cp]` over measurements on `p` copies. This is the quantity of Section 6C with
`Lambda = (n F^Q)^-1`. They give analytical upper bounds, stated as not saturable in general:

- (13) of 2109.05807: `Gamma_p <= n - ||C_p/p||_F^2 / (4(n-1))`,
  `(C_p)_jk = (1/2) || sqrt(rho^p) [Lt_jp, Lt_kp] sqrt(rho^p) ||_1`, `Lt` the SLDs in the parametrisation with `F_Q = I`;
- (11) there with all signs plus: `Gamma_p <= n - f(n) ||F_Q^-1/2 F_Im F_Q^-1/2||_F^2`, `f(3) = 1/4`,
  `(F_Im)_jk = Tr(rho [L_j, L_k]) / 2i`.

Question type: descriptive (a consistency check against published bounds). No new claim is tested for truth by it.

Control C8, two parts, fixed before the run:

1. Tiles. Prediction: every 3 x 3 block of the integer matrix `G1_int` is symmetric (the projector on the span of
   real product vectors is invariant under partial transposition), so `P [L_j, L_k] P = 0`, `C_p = 0` for every `p`,
   and both bounds equal 3 for every `p`: they are trivial for Tiles. Checked in integer arithmetic.
   If a block is not symmetric, then `C_p != 0`, bound (13) is below 3 at `p = 3`, and it contradicts the exact
   `n = 3` certificate: that is recorded as a conflict and investigated before anything else.
2. Random models of the same shape (support 3, kernel 4, three parameters, `Q = I/3`) with complex blocks `A_i`,
   where the commutators do not vanish. 20 models, seed 20261215, `Lambda = (F^Q)^-1`, one copy. For each:
   a lower value of `Phi` from a complex see-saw (40 starts); the POVM built from the best decomposition by the
   construction of the attainment proof; its Fisher matrix computed from `p_a` and `d p_a` directly (convention D1).
   Required: POVM completeness to 1e-10; `Tr(Lambda F)` of the POVM equals the see-saw value to 1e-8.
   Falsified if for any model `Tr(Lambda F)` of the POVM exceeds `min(bound 11, bound 13) + 1e-8`. A violation means
   an error in the model code, in my reading of their bounds, or in their bounds; it is recorded and investigated.

What a pass would NOT mean: it does not test the upper-bound half of the identity; it does not show the identity is
new; their bounds are not tight, so agreement is a one-sided consistency check only.

## Revision R3 (2026-12-15, written BEFORE `certify_upper_exact.py` and `verify_upper_exact.py` were run)

Reason: the upper bounds of R1 are floating-point numbers with a margin, computed for the float64 form of a
rank-deficient `Gt`. This revision replaces them by bounds verified in exact rational arithmetic. Question type:
descriptive, computational. The result is conditional on the identity (theorem in `THEOREM_DRAFT.md`), as before.

Formulation without square roots. Put `N = Lambda^-1` (rational: `N = I` or `N = n F^Q`) and `G = G_n / 3^n`
(rational). For a rank-one outcome the contribution to `Tr(Lambda F)` is at most
`mu_N(Z) = max { |<lambda (x) x, Z>|^2 : lambda real, lambda^T N lambda = 1, |x| = 1 }` with `sum Z_a Z_a^dag = G`.
For any real `H > 0`, Cauchy-Schwarz gives `mu_N(Z) <= h_N(H) <Z, H^-1 Z>`, so

    Phi <= h_N(H) Tr(G H^-1),   h_N(H) = max { <lambda (x) x| H |lambda (x) x> : lambda^T N lambda = 1, |x| = 1 }.

On a sector with integer basis `B` (`W = B^T B`, `G_B = (I (x) B)^T G (I (x) B)`, `H` a form in the coordinates `y`):
`Phi_sector <= c Tr(G_B H^-1)` whenever

    c (lambda^T N lambda)^L (y^T W y) - (lambda^T N lambda)^(L-1) (lambda (x) y)^T H (lambda (x) y) = z^T S z,  S >= 0,

`z` the monomials `lambda^beta y_a`, `|beta| = L`. Real `y` suffices because `H` and `W` are real symmetric.
Sectors: n = 1 the whole space (`L = 2`); n = 2 the symmetric sector (`L = 3`) plus the trivial bound
`Phi_anti <= Tr` on the antisymmetric one (block additivity, consequence 4 of the draft).

Certificate: rational `H` (exactly positive definite), rational `c`, rational `S` (exactly positive definite), found by
a float SDP, shifted by `delta (lambda^T N lambda)^L (y^T W y)` to make `S` strictly positive, rounded, projected exactly
onto the linear constraints. `delta` is raised by factors of 10 from 1e-10 (relative) until the exact test passes.

Verifier (`verify_upper_exact.py`, separate code path, Fractions only): recomputes `G_B`, `N`, `W` from
`tiles_exact.py`; checks `H` and `S` positive definite by exact elimination; expands both sides of the polynomial
identity monomial by monomial and compares exactly; evaluates the identity at random rational points as a second
check; computes `c Tr(G_B H^-1)` exactly.

Acceptance (fixed now):
- E1: every certificate VALID in the verifier.
- E2: for each of the four cases the exact upper bound is at least the explicit-POVM value `phi_low` of
  `results_certified.json`. A bound below an achieved value is a contradiction: bug or false theorem; it is recorded
  and investigated, and no number is reported.
- E3: `(Phi_up_exact - phi_low) / trace <= 1e-4` (the same width as A1). If E3 fails the bound is still valid and is
  reported as loose.
- Control C9 (code, known answer): for a random integer real-separable `G` (`d = 3`, `N = I`, level 2) the exact
  bound must be at least `Tr G` (the true `Phi`) and within 1e-5 relative of it. A bound below `Tr G` is a bug.

What a pass would NOT mean: the lower values stay floating-point (explicit POVMs in float64), so only the lower end of
each loss interval becomes exact; the theorem itself is not tested by this; nothing about novelty.

## Revision R4 (2026-12-15, written BEFORE `certify_lower_exact.py` and `verify_lower_exact.py` were written or run)

Reason: after R3 the upper bounds on `Phi` are exact and the lower values are floating point. This revision adds
lower bounds on `Phi` verified in exact rational arithmetic, so that `Phi` is bracketed exactly as a statement about
the functional alone. Question type: descriptive, computational.

Statement used. With `N = Lambda^-1` and `G = G_n / 3^n` (both rational, as in R3),
`Phi = max over decompositions G = sum_a Z_a Z_a^dag of sum_a max_lambda lambda^T Re Gram(Z_a) lambda / (lambda^T N lambda)`.
If `G - G' >= 0` then `Phi(G) >= Phi(G')` (a decomposition of `G'` extends to one of `G`, and every term is
non-negative). Hence for rational real vectors `z_a` in `range(G)`, rational weights and rational `lambda_a`:

    if  G - (1 - eps) sum_a z_a z_a^T >= 0   then   Phi >= (1 - eps) sum_a lambda_a^T Gram(z_a) lambda_a / (lambda_a^T N lambda_a).

Construction. The see-saw of `compute_loss.py` (unchanged, same seeds, real vectors) proposes a decomposition per
sector. Its vectors are written in a rational basis `Rb` of `range(G)` (columns of `G`), the coordinates `c_a` are
rounded to multiples of `2^-40`, `lambda_a` (top generalised eigenvector in floating point) is rounded to multiples of
`2^-30`. With `G = Rb K Rb^T`, the condition is `K - (1 - eps) sum_a c_a c_a^T` positive definite, tested exactly;
`eps` starts at `1e-10` and is multiplied by 10 until the test passes.

Verifier (`verify_lower_exact.py`, standard library and the integer model only): rebuilds `G`, `N`; rebuilds `Rb`
from the listed column indices, computes `K` and checks `Rb K Rb^T = G` exactly (so `Rb` spans the range); tests
positive definiteness by exact elimination; recomputes the bound.

Acceptance, fixed now.
- F1: every certificate VALID.
- F2: exact lower bound `<=` exact upper bound of R3 in all four cases. A lower bound above the upper bound is a
  contradiction (in the code or in the theory); it is recorded and investigated, and no interval is reported.
- F3: `(Phi_up_exact - Phi_low_exact) / trace` is reported; above `1e-4` it is reported as loose.
- Control C10 (known answers): `G = 3 |psi><psi|` with `psi` the maximally entangled vector for `m = d = 3`
  (`Phi = 1`): the exact lower bound must be `<= 1` and `>= 1 - 1e-6`; the separable integer matrix of C9
  (`Phi = Tr G = 809`): `<= 809` and within `1e-6` relative.
- Tampering control of the verifier: raising one weight above what positivity allows, and changing the claimed
  bound, must both be rejected.

What a pass would NOT mean: the exact lower bound is a statement about `Phi`; it becomes a statement about
measurements only through the attainment half of the theorem, whereas the floating-point values of the explicit
POVMs do not use the theorem. Both are kept. The see-saw uses real decompositions; a complex one could only
raise the lower bound. Nothing about novelty.

## Revision R5 (2026-12-15, written BEFORE `control_c11_sector_path.py` was written or run)

Reason: a context-blind AI audit of R3 pointed out that control C9 runs only through `N = I`, `W = I`, level 2,
`d = 3`, with no compression and no antisymmetric trace, while the numbers at `n = 2` use a non-orthonormal basis
(`W != I`), level 3, `d = 6`, and for `Lambda = (n F^Q)^-1` a weight `N != I`. Acceptance test E2 only catches a
bound that is too low. A formula that inflates the bound on that path has no known-answer test. This revision adds one.
`verify_upper_exact.py` was changed only by moving the antisymmetric trace, the basis test and `W` into functions
(so that the control calls the same code) and by correcting its docstring; it is re-run and must print the same lines.

Control C11. `N = 2 F^Q` (the weight of the case `Lambda = (n F^Q)^-1`, `n = 2`). `G` = sum of integer product
terms `(lambda (x) x)(lambda (x) x)^T` on `C^3 (x) C^3 (x) C^3` with `x = a (x) b + b (x) a` (eight terms,
symmetric sector) and `x = a (x) b - b (x) a` (three terms, antisymmetric sector), integer `lambda, a, b` in
`[-2, 2]`, seed 20261216, zero vectors skipped. The matrix is real-separable, so `Phi_N(G) = Tr((N^-1 (x) I) G)`
exactly. The bound is computed through the same functions as the `n = 2` cases: `sym_basis_int(2)`, compression,
`certify_sector(..., d = 6, L = 3)`, then `check_sector`, `compress`, `gram`, `anti_trace` of the verifier.

Pass conditions, fixed now: the certificate is VALID; the antisymmetric trace equals the exact sum over the
antisymmetric terms; the symmetric-sector bound is `>=` the exact sum over the symmetric terms and exceeds it by at
most `1e-5` relative; the total is within `1e-5` relative of `Tr((N^-1 (x) I) G)`.
What a pass would NOT mean: it is one matrix; it tests the code path, not the theorem.
