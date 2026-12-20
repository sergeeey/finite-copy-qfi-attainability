# Tiles model: finite-copy attainability — statements, proofs, and what is NOT established

Status: not peer-reviewed. Everything below is conditional on **Fact 1** (a criterion that is not peer-reviewed, see §0) and has been checked only by the
same model family that produced it; no human expert review exists. Novelty is not established.

## 0. Setting and Fact 1 (assumed, not proved here)

`SEP_R` := cone{ λλᵀ ⊗ xx† : λ ∈ R³, x ∈ C^d }, the real-index separable cone on R³ ⊗ C^d.
A model is given by `G_1` = [T_ij] (i,j = 1..3 index blocks, each T_ij a 3×3 matrix on V = C³), `G_1 ⪰ 0`.
`G_n = Σ_{i,j} |i⟩⟨j| ⊗ Σ_{p=1..n} T_ij^{(p)}` acts on R³ ⊗ V^{⊗n} (T acts on copy p).
**Fact 1 (assumed):** the model is attainable with n copies iff `G_n ∈ SEP_R`.
Correction of 2026-12-15: the earlier label "Hayashi–Ouyang" was wrong (ERROR_LOG, item 15). For a state maximally mixed on its support the Gram criterion is formulated in arXiv:2208.07386, App. E.5 (preprint), with a two-sentence necessity argument; the necessity used here is the project's unreviewed proof (manuscript, Appendix), with the convention that zero-probability outcomes contribute nothing.
`n_min(G_1)` := smallest n with `G_n ∈ SEP_R` (∞ if none).
Schur–Weyl: `G_n = ⊕_λ G^{(λ)} ⊗ I`, hence `G_n ∈ SEP_R` iff every irreducible block `G^{(λ)} ∈ SEP_R`.
Tiles model: `G_1 = I_9 − Σ_{s=1}^5 |ψ_s⟩⟨ψ_s|`, ψ_s the five unit product vectors of the Tiles UPB (list in `tiles_exact.UPB`).

## 1. Verified facts about G_1  (`verify_basics.py`, exact Fractions/sympy)

* G_1 is an orthogonal projector of rank 4 (kernel = span of the 5 ψ_s), trace 4; its blocks satisfy `T_ij = T_ji` (real symmetric); `18·G_1` is an integer matrix.
* QFI for Q = I₃/3: `J_ij = (1/3) tr T_ij = (1/54)[[21,3,−6],[3,30,3],[−6,3,21]]`, exactly as claimed; J ≻ 0, eigenvalues 1/2 and (5 ± √33/3)/12.
  (This is the formula "J = (1/3)[tr T_ij]" — our reading of the claimed matrix; the identification of J with the QFI of the underlying physical model was not checked against the original model definition.)

## 2. Exact results

| statement | evidence |
|---|---|
| n=2 NOT attainable: the Sym² block of G_2 is not in SEP_R | integer witness `cert_n2.npz`, `verify_cert_n2.py` (exact, Bareiss minors of a 63×63 matrix) |
| n=3 attainable: blocks (3,0,0), (2,1,0), (1,1,1) of G_3 all in SEP_R | rational decompositions `cert_pos_300.json` (164 terms), `cert_pos_210.json` (216 terms), 3×3 minors for (1,1,1); `verify_cert_pos.py` |
| hence `n_min = 3` (conditional on Fact 1) | Lemma 10 below gives n=1 excluded and all n ≥ 3 attainable |

The n=2 witness proves non-membership in a level-1 DPS-type relaxation R ⊇ SEP_R (soundness argument, written out in Section 6A′ of the main manuscript `MANUSCRIPT.md`; summary: if G_B = Σ λλᵀ⊗φφ† then ρ = Σ λλᵀ⊗φφ†⊗φφ† is PSD, swap-symmetric, invariant under the index transpose, and PSD under the partial transpose of the second V copy, with Tr_{V'}ρ = G_B). The certificate `W` satisfies ⟨W,X⟩ ≥ 0 on all of R by the exact positive-definiteness of M; ⟨W,G_B⟩ < 0.

## 3. General structure (proved from Fact 1 + elementary facts)

**Lemma 10 (monotonicity in n).** `n·G_{n+1} = Σ_{k=1}^{n+1} embed_{≠k}(G_n)` (each one-body term T^{(p)} appears in exactly n of the n+1 embeddings). `G_n ⊗ I ∈ SEP_R` whenever `G_n ∈ SEP_R` (tensoring the V-side with a PSD operator), `SEP_R` is a convex cone, so `G_n ∈ SEP_R ⇒ G_{n+1} ∈ SEP_R`. Numerically checked (`monotone_identity_check.py` in the main package, error ≤ 7e-15).

**Lemma S (separable models are separable at every n).** If `S ∈ SEP_R` then `G_n(S) ∈ SEP_R` for every n: for one term S = λλᵀ⊗xx†, `G_n(S) = λλᵀ ⊗ Σ_p (xx†)_p`, and Σ_p (xx†)_p is a PSD operator on the whole V^{⊗n} = a sum of yy†. Both lemmas together: the sets `C_n := {G_1 ⪰ 0 : G_n(G_1) ∈ SEP_R}` are **nested convex cones** `C_1 = SEP_R ⊆ C_2 ⊆ C_3 ⊆ …`, all contained in `𝒮 := {G ⪰ 0 : T_ij = T_ji}` (every element of SEP_R has symmetric blocks because λ is real). In particular `n_min(G+H) ≤ max(n_min G, n_min H)` and `n_min(G+S) ≤ n_min(G)` for `S ∈ SEP_R`. Tiles ∈ C_3 ∖ C_2. Scope update (revision 12): for p=r=3, companion paper B, Theorem 4, claims ∪C_n = 𝒮; in contrast its Theorem 6 gives counterexamples for p,r≥3 other than (3,3). These companion claims remain AI-checked only; the general equality is false if the counterexamples are valid. Whether the chain is strictly increasing at every step is not established here.

**Theorem A (rank frontier, conditional on Fact 1 and Horodecki–Lewenstein–Vidal–Cirac).** Let `G ∈ 𝒮` act on R³ ⊗ C³ (index dimension 3, V dimension 3) with `rank G ≤ 3`. Then `n_min(G) = 1`.
*Proof.* `T_ij = T_ji` means `G^{T_index} = G ⪰ 0`, so G is PPT. By quant-ph/0002089 (abstract and introduction read in the primary source: a PPT state with effective local support dimensions M ≤ N, with rank ≤ N is separable; "no rank-3 PPT bound entangled states") G is separable over C: `G = Σ_k |a_k⟩⟨a_k| ⊗ |x_k⟩⟨x_k|`, a_k ∈ C³. Partial transpose on the index factor gives `G = G^{T_index} = Σ_k |ā_k⟩⟨ā_k| ⊗ |x_k⟩⟨x_k|`, so `G = Σ_k ½(|a_k⟩⟨a_k| + |ā_k⟩⟨ā_k|) ⊗ x_kx_k†`, and with a_k = u_k + i v_k, `½(|a⟩⟨a| + |ā⟩⟨ā|) = u uᵀ + v vᵀ` — real λ. Hence `G ∈ SEP_R` and `G_1 ∈ SEP_R` (n=1). ∎
*Consequences.* (i) Within the class 𝒮(3,3) any model with `n_min > 1` has rank ≥ 4 (**rank-optimality of Tiles: rank 4 is the minimum possible, and Tiles has rank 4**). (ii) For G_1=[A_i†A_j], write A=[A_1 ... A_p]: G_1=A†A and rank G_1=rank A≤d. Hence a model in this class with physical dimension r+d<7 (r=3) has rank G_1≤3 and is one-copy attainable. A minimal realization has d=rank G_1 by Gram factorization. (iii) For nonzero G in any dimensions let p_eff=rank Tr_V G, r_eff=rank Tr_index G. Compress to the ranges of the marginals (positivity implies G is supported on their tensor product). The parameter marginal is real symmetric by (S), so the parameter compression can be chosen real and (S) is preserved. The low-rank PPT theorem applies when rank G ≤ max(p_eff,r_eff); after embedding, the real-cone averaging argument still applies. Ambient dimensions cannot replace these effective dimensions: pad the Tiles Gram operator by one zero support column in each A_i, giving a 3×4 rank-4 PPT operator. If it were in SEP_R, compression to the original 3×3 space would make Tiles separable, a contradiction. Thus rank G ≤ 4 in this ambient space is not sufficient. G=0 is trivially in SEP_R.
Not covered: in 𝒮(3,3), rank at least 4 is necessary, not sufficient (a sum of four mutually orthogonal real product projectors has rank 4 and is separable), models with larger index dimension, or non-symmetric-block models.

**Proposition E (stability of n_min = 3 under G_ε = G + εI).** `(G_ε)_n = G_n + nεI`.
(1) n=3 is attainable for every ε ≥ 0: `I ∈ SEP_R` (I = Σ_{i,a} e_ie_iᵀ ⊗ e_ae_a†), SEP_R is a convex cone. (2) The n=2 witness W is a certificate against the whole relaxation R, independent of G, and ⟨W, G_B^ε⟩ is affine in ε; `stability_eps.py` finds exactly `ε* = 3051478/366644817 ≈ 0.008323` (in units where the eigenvalues of G_1 are 0 and 1) such that ⟨W,G_B^ε⟩ < 0 for 0 ≤ ε < ε*. Therefore `n_min(G_ε) = 3` for 0 ≤ ε < ε* (n=1 is excluded because C_1 ⊆ C_2 by Lemma 10). ε* is a certified lower bound for the true n=2 threshold, not its value: W was not optimised against ε, and nothing shows that `n_min(G_ε)` becomes 2 right at ε*. Numerical (non-certified, from earlier Clarabel/SCS runs of the level-1 DPS white-noise minimisation, `checks/tiles_results_out.txt` of the main package): the level-1 relaxation of the Sym² block becomes feasible at white-noise weight p ≈ 0.02235; with trace 16 on dimension 18 this is ε = (p/(1−p))·(4/9) ≈ 0.0102, so the level-1 relaxation threshold is ≈ 0.0102, a numerical lower bound of the true n=2 threshold ε_c2 (the relaxation contains SEP_R) and consistent with, and about 22% above, the certified ε*. The same conversion for n=1 (p ≈ 0.1352, trace 4 on dimension 9) gives ε_c1 ≳ 0.0695. These two numbers carry solver tolerance (≈1e-6) and no exact certificate. For large ε `G_ε` is separable at n=1 (e.g. via the Gurvits–Barnum ball; not verified here).

## 4. What was NOT done

* No proof or reproduction of Fact 1; no external expert check of Fact 1, of Schur–Weyl use, of the n=2 witness soundness, or of Lemma 10.
* No exact threshold ε_c2 (n=2 → n=3) or ε_c1 (n=1 → n=2); only the certified bound ε* above.
* No general theorem for intermediate ranks beyond Theorem A (rank ≤ 3) and the cone structure; rank-4 members other than Tiles were not classified.
* Parameter-side symmetric extensions (6d, 10d) not studied.
* Novelty: Simon 1980 and the full text of quant-ph/9605038 were never read; related work was only screened.
