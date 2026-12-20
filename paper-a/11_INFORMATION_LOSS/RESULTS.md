# Results: information loss of the Tiles model at 1 and 2 copies (revision 2, 2026-12-15)

Protocol: `PROTOCOL.md` (written before the run) with revision R1 (post-hoc, after the first run and the review).
Code: `compute_loss.py`, `refine_n2.py`, `certify_upper.py`. Raw output: `compute_loss_out.txt`,
`refine_n2_out.txt`, `certify_upper_out.txt`; data: `results.json`, `results_n2_refined.json`, `results_certified.json`.
Floating-point computations. Revision 1 of this file contained wording errors (see `ERROR_LOG.md`, entries 16, 17);
they are replaced here, and the first-run "upper" values are not used.

`Phi` = best achievable `Tr(Lambda F)` over all measurements on n copies **by the theorem in `THEOREM_DRAFT.md`**
(AI-reviewed, no human review); loss = `1 - Phi / Tr(Lambda F^Q_n)`.

## Bounds

Lower bound: see-saw over real product vectors (an explicit POVM reaches it, check A3).
Upper bound: `Phi <= Tr(G H^-1) h(H)` for any `H > 0` (Cauchy-Schwarz), with `h(H)` bounded by a sum-of-squares
certificate projected onto its linear constraints, plus the negative part of the Gram matrix and the residual
(protocol R1). Floating point with explicit margin, not a rational certificate; both brackets refer to the float64 `Gt`, which is rank-deficient (rank 4 of 9 at n = 1), where the fidelity is only Hoelder-1/2 continuous, so rounding of 1e-16 could move `Phi` by about 1e-8, more than the widths above. The loss digits listed below survive this; the eleven-digit `Phi` columns and the widths do not. The derivation has not been reviewed
separately; its values are consistent with every lower bound (all widths are non-negative).

## Headline weight `Lambda = (n F^Q)^(-1)` (SLD bound = 3 parameters)

| n | Phi, lower | Phi, upper (certified, R1) | loss |
|---|---|---|---|
| 1 | 2.85857938569 | 2.85857939379 | 4.714 % (0.04714020 to 0.04714020) |
| 2 | 2.99482656162 | 2.99482712381 | 0.1724 % (0.172429 to 0.172448) |
| 3 and more | 3 | 3 | 0: exact certificate at n = 3 (folders 08, 10); n > 3 by monotonicity (Lemma 10), conditional on Fact 1 |

## Control weight `Lambda = I` (SLD bound = 4n/3)

| n | Phi, lower | Phi, upper (certified, R1) | loss |
|---|---|---|---|
| 1 | 1.28816183374 | 1.28816183738 | 3.388 % (0.0338786 to 0.0338786) |
| 2 | 2.66307443708 | 2.66308528837 | 0.134 % (0.134302 to 0.134709) |

Loss digits that survive a 1e-7 change of any bound: 4.71 %, 0.172 %, 3.39 %, 0.134 %.
The sign of the loss at n = 1, 2 does not depend on the numerical bounds: it follows from `G_n not in SEP_R`
(exact certificates, folders 08, 09).

## Acceptance and controls

- A1 (R1: `0 <= width <= 1e-4`, width relative to `Tr G`): passed for all four. The first run, with the primal
  value as "upper bound", gave a negative width for the identity weight at n = 1; withdrawn. At n = 2 the level-2
  relaxation of the first run was too wide (6.6e-4 and 6.8e-4 relative to the trace), level 3 was used, as the protocol allows.
- A2 (loss above 100 x solver residual): passed (largest residual 3.8e-8 in the first run). The certified bound
  does not depend on solver tolerance.
- A3 (explicit POVM, Fisher matrix computed from the model, not from the theorem): passed; agreement with the
  see-saw value to 2e-11 or better; 51 outcomes at n = 1, 172 at n = 2; completeness about 1e-15.
- C1 (random separable G, d = 3, 6): loss below 1e-11. C2 (maximally entangled, Phi = 1/3): reproduced.
- C3: support value 0.028416, equal for real and complex product vectors, matches the published 0.0284.
  Loss at `Lambda = I`, n = 1 (0.033879) is above it, as required.
- C4 (direct optimisation over rank-one POVMs, theorem not used): best 2.858579385488 (headline) and
  1.288161833648 (control); both are below the certified upper bounds (R1: no extra tolerance) and within 2e-10
  of the see-saw values.
- C5 (theta = eps * direction, eps = 1e-2, 1e-3, 1e-4, 20 directions; optimised, random and kernel-adapted POVMs):
  largest value 2.858579384 (headline), 1.288161833 (control): below the certified bounds. Direct optimisation was run
  at eps = 1e-2 and 1e-3 in 3 directions only; at eps = 1e-4 optimisation was not run, so C5 is a weak test of the limit.
- C6 (new in R1; generators with random support-support and kernel-kernel blocks added, same data at theta0;
  direct optimisation at eps = 1e-3, 1e-4, 8 directions, 4 starts): headline weight: best 2.85755 and 2.85709
  (below the bound; the optimiser stops short of `Phi`, so this is also a weak test). Identity weight: best exceeds
  the certified bound by 1.8e-4 at eps = 1e-3 and by 1.7e-6 at eps = 1e-4 (scales like eps^2, consistent with
  `Phi(M_theta M_theta^dag)` continuous in theta; inside the R1 threshold `Phi + 10 eps`). No violation of the
  limit claim found; the claim itself rests on the hand proof in `THEOREM_DRAFT.md`.

- C7 (positive control of the certificate code, `control_certify.py`, added after the run, post-hoc): on cases with known `Phi`
  the certified bound is valid and tight: random real separable `G` (d = 3, `Phi = Tr G` = 19.1004658454): bound 19.1004664460
  (excess 6.0e-7, relative 3e-8); maximally entangled (`Phi = 1/3`): bound 0.3333333402 (excess 6.9e-9). A bound below the known
  value would have been a bug; none occurred. Level 3 (the n = 2 runs, support dimension 6, `control_certify_l3.py`, 2026-12-15):
  random real separable `G`: truth 37.3956724663, bound 37.3956805105 (excess 8.0e-6, relative 2e-7); rank-3 maximally entangled
  vector: truth 1/3, bound 0.3333333430 (excess 9.7e-9). Valid in both cases. This tests the certificate code, not the Tiles `G`.

- C8 (cross-check with the analytical bounds of Chen, Chen, Yuan, arXiv:2109.05807, eqs. (11), (13); `ccy_crosscheck.py`,
  protocol revision R2 written before the run, 2026-12-15; output `ccy_crosscheck_out.txt`, `ccy_crosscheck.json`).
  Part 1, Tiles, integer arithmetic: the largest antisymmetric part of a 3 x 3 block of `G1_int` is 0, so the SLD commutators
  vanish on the support, `C_p = 0` for every `p`, and their bounds equal 3 (the SLD bound). As predicted in R2: the bounds are
  trivial for Tiles; no conflict with exact attainability at `n = 3`. Gill-Massar (`d - 1 = 6`) and Zhu-Hayashi (9) are above 3 too.
  Part 2, 20 random complex models of the same shape (seed 20261215), one copy, `Lambda = (F^Q)^-1`: in every model the POVM
  is complete to 1e-10, its Fisher trace equals the see-saw value to 1e-8 (values 2.197 to 2.571), and it lies below
  `min(bound 11, bound 13)` by 0.269 to 0.553. Pass. Bound (11) was evaluated for one admissible choice (identity resolution,
  no term transposed), which is not its tightest form. What this shows: no conflict between the model code and published
  bounds where those bounds are informative. What it does not show: anything about the upper-bound half of the identity
  (their bounds are far from tight here), or about novelty.

## Exact upper bounds (protocol revision R3, written before the run; 2026-12-15)

`certify_upper_exact.py` (21 s) builds, `verify_upper_exact.py` (5 s, standard library and the integer model only, separate
code path) checks. Output: `upper_exact_certificates.json`, `certify_upper_exact_out.txt`, `verify_upper_exact_out.txt`.
For every sector: rational `H` and `S` positive definite by exact elimination, the polynomial identity equal coefficient by
coefficient and at random rational points, `c Tr(G_B H^-1)` recomputed from the integer model. All VALID.

| case | trace (exact) | `Phi_up` exact (decimal, rounded up) | `phi_low` (float POVM) | width / trace | loss, lower end (exact) | loss, upper end (float) |
|---|---|---|---|---|---|---|
| `Lambda = (n F^Q)^-1`, n = 1 | 3 | 2.858579414596 | 2.858579385691 | 9.6e-9 | 4.714019 % | 4.714021 % |
| `Lambda = (n F^Q)^-1`, n = 2 | 3 | 2.994826638177 | 2.994826561623 | 2.6e-8 | 0.172445 % | 0.172448 % |
| `Lambda = I`, n = 1 | 4/3 | 1.288161837015 | 1.288161833736 | 2.5e-9 | 3.387862 % | 3.387863 % |
| `Lambda = I`, n = 2 | 8/3 | 2.663084793902 | 2.663074437084 | 3.9e-6 | 0.134320 % | 0.134709 % |

- E1 (all certificates VALID): pass. E2 (exact upper bound at least the achieved POVM value): pass in all four cases.
  E3 (width at most 1e-4): pass.
- C9 (known answer): integer real-separable `G` with `Tr G = 809` (the true `Phi`): exact bound 809.0000011788, relative
  excess 1.5e-9, never below the truth. Pass.
- Negative control of the verifier (`verify_upper_exact_negative_control.py`): the untampered sector passes; a lowered `c`, a
  changed entry of `S`, a non-positive `S` and a doubled `H` are each rejected. Pass.
- Solver statuses were `optimal` or `optimal_inaccurate`; this does not matter for validity, because the solver only
  proposes `H`, `c`, `S` and the exact test decides. The relative slack `delta` needed was 1e-9 (n = 1, `Lambda = I`, and C9)
  and 1e-8 (the other three).
- What is exact now: the lower end of each loss interval, given the theorem (upper-bound half) and block additivity.
  What is still floating point: the upper ends (explicit POVMs evaluated in float64). For `Lambda = I`, n = 2 the interval
  is wide because the explicit POVM is the weak side, as before.
- These exact bounds supersede the floating-point upper bounds of revision R1 (kept above for the record); for
  `Lambda = (n F^Q)^-1`, n = 2 the new bound is tighter (width 2.6e-8 instead of 1.9e-7).

## Exact lower bounds on Phi (protocol revision R4, written before the code; 2026-12-15)

`certify_lower_exact.py` (43 s) builds, `verify_lower_exact.py` (2 s, standard library and the integer model) checks.
Output: `lower_exact_certificates.json`, `certify_lower_exact_out.txt`, `verify_lower_exact_out.txt`. All VALID.

| case | `Phi_low` exact | `Phi_up` exact (R3) | width / trace | loss interval, both ends exact |
|---|---|---|---|---|
| `Lambda = (n F^Q)^-1`, n = 1 | 2.858579385405 | 2.858579414595 | 9.7e-9 | [4.714019 %, 4.714021 %] |
| `Lambda = (n F^Q)^-1`, n = 2 | 2.994826552348 | 2.994826638176 | 2.9e-8 | [0.172445 %, 0.172449 %] |
| `Lambda = I`, n = 1 | 1.288161833607 | 1.288161837014 | 2.6e-9 | [3.387862 %, 3.387863 %] |
| `Lambda = I`, n = 2 | 2.663074436773 | 2.663084793901 | 3.9e-6 | [0.134320 %, 0.134709 %] |

- F1 (all VALID): pass. F2 (exact lower bound not above exact upper bound): pass in all four cases. F3 (width at most
  1e-4): pass. `eps = 1e-10` sufficed everywhere.
- C10 (known answers): `3 |psi><psi|`, `Phi = 1`: lower bound 0.9999999999; separable matrix, `Phi = 809`: lower bound
  808.9999999030. Both below the truth and within 1.2e-10 relative. Pass.
- Tampering control: doubled vectors, a changed bound and a negative `eps` are each rejected. Pass.
- The see-saw found, in the antisymmetric sector at n = 2, the full sector trace (8/9 for `Lambda = I`, 1 for
  `Lambda = (n F^Q)^-1`) to 1e-12: the trivial upper bound used there is attained, so the whole loss at n = 2 sits in the
  symmetric sector. [VERIFIED-tool for the numbers; the statement about the loss follows from them and block additivity]
- These are statements about `Phi`. They concern measurements only through the attainment half of the identity; the
  floating-point values of the explicit POVMs (previous sections) do not use the identity and are kept.
- For `Lambda = I`, n = 2 the interval is still wide (3.9e-6): the see-saw is the weak side there (spread 5.6e-4 over
  starts), as before.

## Control C11: known answer on the n = 2 code path (protocol revision R5, written before the code; 2026-12-15)

Added after a context-blind AI audit noted that C9 did not exercise that path. `control_c11_sector_path.py` (14 s):
real-separable integer matrix with eight symmetric-sector and three antisymmetric-sector product terms, `N = 2 F^Q`.
Known value `Tr((N^-1 (x) I) G) = 6353.25 + 1431.25`. Certificate VALID; symmetric-sector bound 6353.250118939589
(relative excess 1.9e-8, never below); antisymmetric trace equal to 1431.25 exactly; builder and verifier compressions
identical. Pass. `verify_upper_exact.py` was re-run after its refactoring (three helper functions, docstring) and printed
the same lines; its tampering control passes again.

## Notes from the context-blind AI audit of 2026-12-15 (checks that cannot fail, or barely)

- In `ccy_crosscheck.py` the Tiles values of bounds (11) and (13) are the constant 3.0, entered once the integer symmetry
  test passes; only the symmetry test can fail.
- `identity_points` in `verify_upper_exact.py` uses the same monomial bookkeeping as the coefficient comparison; it checks
  the bookkeeping, it is not an independent test of the identity.
- `bound_matches_certificate` and the trace comparisons of E1 compare two implementations of the same formulas.
- Part 2 of C8 can fail but is weak: with margins of 0.27 to 0.55 it would not notice a misreading that loosens the bounds.
- The auditor ran no code and could not read arXiv:2109.05807.

## Limits

- One model, `theta = 0` pointwise convention for the theorem; the limit statement holds for C^1 families of
  constant rank near `theta0` (hand proof; one AI reviewer, two passes; no human review). No statement for rank-increasing families.
- No statement about noisy states or experiments.
- Upper bounds: floating-point with an explicit margin in revision R1; replaced on 2026-12-15 by exact rational certificates
  (section "Exact upper bounds"). The lower values (explicit POVMs) remain floating point.
- Novelty not established (see `THEOREM_DRAFT.md`, nearest prior work): the pure-state `n = 1`, `Lambda = F_Q^-1` case is published.
  The headline quantity is the `Gamma_p` of Chen, Chen, Yuan (arXiv:2109.05807); they bound it, the identity gives its value for
  this class (added 2026-12-15, `ERROR_LOG.md` entry 21).
