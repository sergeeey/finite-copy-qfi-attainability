# Claim registry (2026-12-16)

Numbering follows `MANUSCRIPT.pdf`. "AI referee" = a separate model instance given the files and asked to break them;
it is **not** human expertise. No claim has been read by a human mathematician.
"Proved by hand" = a written proof produced by the AI drafting system without code; no human has checked it.

| Claim | Statement | Depends on | Checks | Status |
|---|---|---|---|---|
| Lemma 1 | attainable at n ⇔ G_n ∈ SEP_R | — | AI referee: holds; identity LL† = G_n checked exactly in a small case | n = 1 known in other forms: commuting SLD extensions (Suzuki–Yang–Hayashi, arXiv:1911.02790, App. B.1; restated as Theorem 1 of arXiv:2609.35975 and Theorem 16 of arXiv:2208.07386v4), real separable cone for real data (arXiv:2609.35975, Theorem C.2), Q = I/r (arXiv:2208.07386v4, App. E.5). The cone form for complex supports and n copies, proved directly here, is not claimed as new in substance |
| Proposition 1 | symmetric blocks are necessary | Lemma 1 | AI referee: holds | known (Yang, Pang, Zhou, Jordan) |
| Lemma 2 | finitely many closed pairs | (S) | AI referees: holds | proved by hand |
| Theorem 1 | two local conditions: equivalence and necessity | Lemma 1 | AI referee: holds | proved by hand; necessity of (i) is also in the companion manuscript |
| Theorem 2 | local conditions suffice under (T1), (O) | Lemmas 2, 3; Theorem 1; BSS, Chiribella identity | final blind AI referee: holds, given [BSS, Theorem 2.5]; no numerical global test | proved by hand |
| Theorem 3 | r ≤ 2 or p ≤ 2: attainable at all large n | Lemmas 3–7 | AI referee: ingredients hold | r = 2 and p ≤ 2 have close precedents |
| Theorem 4 | r = p = 3: attainable at all large n | Theorem 2 with B empty; Lemmas 3, 4 | two routes (second: a separate note on singular pairs); AI referees: both hold | proved by hand |
| Theorem 5 | obstruction invisible to restricted single-copy problems | Theorem 1 | exact script; AI referee: holds | exact check; proved by hand |
| Proposition 2 | same restricted range, different minimal face and cross block: one copy fails, all sufficiently many succeed | Lemmas 1, 3, 7 (not Theorem 2) | exact script | exact check; proved by hand |
| Theorem 6 | classification by (r, p) | Theorems 3, 4; two examples | exact scripts for (3,4), (4,3); AI referees: holds | proved by hand; existence for r ≥ 4 is obtained in the companion, r = 3 is unconditional here |
| Appendix C | r = 2, rank B(λ) = 2 for all λ ≠ 0: n ≥ 1/t* − 1 suffices | spin coherent states | two AI referees; mechanism known | proved by hand |

**Final blind referee (2026-12-16, given only the manuscript source).** No false statement found; all theorems,
Lemma 1 and Proposition 2 judged to hold (its own exact scripts for Section 8 and the (3,4), (4,3) examples). It asked
for two missing steps (pointwise conditions versus conditions at pairs; no closed pair after deleting null parameters)
and two smaller clarifications. They were added afterwards; the same referee then checked the four added passages and accepted each. It did not check Appendix A,
the literature attributions, the value of the bound in Proposition 2, or external theorems.

**Second round (2026-12-16, context-blind).** A referee report on the manuscript and a check of every
cross-citation with the companion. No false theorem and no gap in a proof was found; one sentence about the
companion was wrong and several were imprecise, and they were corrected. Recommendation of the referee for a
journal: major revision (positioning and exposition). Not addressed: merging with the companion or releasing
it first, the title, results-first restructuring with a worked example, notation reuse, an example where
Theorem 2 has several closed pairs with non-empty B, further prior work (not verified), and the numerical
derivation of N_0, which exists only in a script. The same referee then accepted every corrected passage about
this paper; the reworded statements about the companion were compared with its text only by the authoring session.

**A defect the AI referees missed.** Earlier drafts, including ones marked "holds" by several AI referees, claimed
that a non-unitary change of basis of the support is harmless for G_n. This is false for n ≥ 2 and was found on a later
re-reading. Theorem 2 was narrowed from linear independence to orthogonality, condition (O). Read AI verdicts above with
this in mind.

Dependency graph: Lemma 1 → Theorem 1 → {Theorem 5, Theorem 2}; Lemmas 2, 3 → Theorem 2 → Theorem 4;
Lemmas 3–7 → Theorem 3; {Theorem 3, Theorem 4, two examples} → Theorem 6. No cycles.

External results used without re-proof: Goodearl–Handelman criterion (statement checked against
BSS, arXiv:0905.4161v1, Theorem 2.5; the original proofs were not read), matrix Fejér–Riesz theorem, Peres–Horodecki criterion for
3×2 (abstract only was checked against the source), Chiribella's identity (re-derived in the text and checked in small
dimensions), the degree of the Segre variety, the existence of the Tiles unextendible product basis.

## Closest published work found (bounded search, 2026-12-16)

- Theorem 1: feasible directions of the PSD cone (Pataki, arXiv:1112.1436). Separable-cone version not found.
- Theorem 5: scalar obstructions for quotients of squared norms (Varolin, arXiv:math/0504229). Matrix version not found.
- Theorem 6: no classification by dimensions found; partial results in arXiv:2208.07386 and 2609.36874.
- The (3,4) base operator is of the same type (2×4, ranks (5,5)) as known PPT entangled states
  (arXiv:quant-ph/9703004, 0907.4979); its own exact certificate does not depend on them.
- Lemma 1 for one copy and a maximally mixed support state, the two-copy operator, and a certified r = p = 3 two-copy
  example: arXiv:2208.07386v4, App. E.5.

- Lemma 1 at n = 1 for rank-deficient models: commuting-extension criterion of Suzuki–Yang–Hayashi (arXiv:1911.02790,
  App. B.1), quoted as Theorem 16 in arXiv:2208.07386v4 and Theorem 1 in arXiv:2609.35975. The appendix was read in
  the arXiv HTML text on 2026-12-17.
- One copy for every model of the class: equivalent to "positive semidefinite implies separable" in
  S(p) ⊗ H(r), decided by Hildebrand (arXiv:math/0701571, Theorem 8.1): p ≤ 2, or r = 1, or r + p ≤ 5. The theorem was
  read in the arXiv text (the journal version was not); the deduction for the class is ours and was not seen stated. Applicability
  checked 2026-12-17: his H+(m) ⊗ S+(n)-separable cone with m = r, n = p is SEP(C^r) of this paper; every positive semidefinite
  element of S(p) ⊗ H(r) is G_1 of some model of the class (G_1 = W†W), and G_1 does not depend on Q.

"Not found" is not evidence of novelty. Read only as abstract: arXiv:2612.24809, 0907.4979, 1112.1436, math/0504229.
Not opened: Castle's thesis, Castle–Powers–Reznick, Ha–Kye, Borwein–Wolkowicz.

## Not established

Novelty of any claim. A two-screener search with a citation chase (2026-12-17, `research_program_2026-12-12/NOVELTY_ASSESSMENT_2026-12-17.md`)
found no work that states Theorems 1, 2, 5 or 6 or the (4,4) example; confidence medium to low, because the full texts of the
closest works were not all read. Lemma 1 is not new in substance: it is the single-copy criterion applied to the n-fold state.
Read afterwards (2026-12-17, arXiv text): arXiv:2609.35975 Appendices G-J and the discussion (complexity of exact and gap attainability for one
copy, quadratic-equation form, finite outcomes, NP-hardness for the Holevo and Nagaoka-Hayashi bounds; no statement about n copies) and
arXiv:2609.36874 with its supplement (Holevo cost, one three-parameter rank-two example closed by two copies, full-rank persistence
theorem; it states as open which rank-deficient models close the gap). No overlap with Theorems 1, 2, 5, 6 or the (4,4) example was found in them.
This covers these two works only; the full texts of the other close works (Section 1 of the novelty file) are still not all read.
Sufficiency without (T1) or without (O). Invariance of finite attainability under a change of the
support basis. An effective number of copies when kernels are present (apart from the example of Proposition 2).

## Earlier record

Zenodo 10.5281/zenodo.24982735 (version 1.0; concept DOI 10.5281/zenodo.24982734), published 2026-12-08, creator "Boyko, Sergey",
CC BY 4.0, type preprint; data checked through the Zenodo API and DataCite on 2026-12-17. Its model (r = 2, 20 kernel
dimensions, S = {4..15}, 12 parameters) satisfies (S) exactly: checked in Gaussian-integer arithmetic on data/instance.json (script `checks/check_S_record24982735.py` in this
archive, with the data file and the saved output): 0 violations among all ordered pairs of the 16 blocks, real rank 12 on S, hence F^Q is positive definite on S (v^T F^Q v = tr(Q W†W), W = Σ v_i A_i). By Theorem 3 here its single-copy obstruction disappears at some finite n. The relation in
the metadata draft is "cites" (DataCite: Cites), because the manuscript now cites the record.

## Review status at release

Released without review by a human expert, by the author's decision. The statements quoted from the companion preprint
(revision 12; all versions: doi:10.5281/zenodo.25312167) are checked only by AI; that preprint is not part of this archive. The single-copy criterion by commuting extensions of the SLDs (Suzuki–Yang–Hayashi, arXiv:1911.02790,
Appendix B.1) was read on 2026-12-17: it is necessary and sufficient for a finite POVM with F^C = F^Q when F^Q is positive
definite, so for models of the class it is the same property as Lemma 1 for n = 1 (equivalence by transitivity, not by a
direct translation for complex supports; the translation is in arXiv:2609.35975, Theorem C.2, for real data).

## Version 2 (2026-12-20)
The D1 Gram criterion (Lemma 1) is unchanged. The appendix now proves the equivalence for common matrix limits and arbitrary effects; this is an AI-assisted proof expansion, not human review. Proposition 2 and Theorem 5 retain their own proofs; the comparison concerns the same restricted range, not the same face. No main theorem statement changes.
