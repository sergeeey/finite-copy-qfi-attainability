# Changelog

## Revision 12 (2026-12-20)

- The certified lower noise cutoffs are given as exact rationals; the two-copy value had been printed rounded upward.
- The numerical pricing check is no longer read as a proof of optimality.
- The low-rank PPT theorem is applied to effective local supports; the 3 x 3 rank frontier is unchanged.
- The sufficient threshold of Theorem 7 is no longer read as necessary.
- Section 6A': the Tiles family is no longer called open ([3, Theorem 4] covers it).
- Added the convention for a singular quantum Fisher matrix.
- Two verifier docstrings no longer claim independence of the model construction; two r = 4 checks use the economical SVD and their saved outputs were regenerated (only round-off figures differ); `verify_cert_lower.py` prints whether the cutoff is certified, and its two output files were regenerated; `verify_cert_lower_controls.py` prints the affine roots as fractions.
- The reference to the companion preprint points to its version 2; Section 2 cites its null-outcome appendix.
- `08_TILES_SELF_CONTAINED_PACKAGE/MATH.md`: the sentence that left open whether the union of the sets C_n is all of S now cites Theorems 4 and 6 of the companion preprint.
- The AI-use disclosure (Section 9 and README) states the two items that the text records as coming from a chat-based AI assistant.
- Section 6A said that every step of the second proof of Lemma 6 had been checked by hand and numerically; it now says that the drafting system re-derived the steps without code and that the script checks two ingredients; the pointer to the script is corrected.
- No theorem statement and no certificate data changed. No human expert review.

## Revision 11 (2026-12-20)

- Header and abstract shortened; revision history moved here.
- Added a table of the status of the main statements.
- Internal revision and protocol labels removed outside Section 9; the note on a first-run script error moved out of Section 6A′ (it is in `ERROR_LOG.md`).
- Statements cut from the abstract remain in the body.
- Section 6C retitled: the quantity studied is known.
- Section 7: remark on one-dimensional kernels and qutrits; references [21]–[24]; Lemma 6 not listed as a contribution; further search note for Section 6D.
- Added `run_all_checks.py` and `requirements.txt`.
- No result or number in a result changed.
- Archive README updated for the new files; `MANIFEST_SHA256.txt` regenerated.
- Found while testing: the two threshold tampering controls in `09_THRESHOLDS/` import the verifier next to them and therefore stop under `python -I`, which the revision 10 README uses for other scripts; run them with `python -B` (`ERROR_LOG.md`, entry 23).
- Corrected: the revision 10 README and `checks/README.md` understated where cvxpy is needed. Every script that imports it, directly or through `checks/tiles_dps.py` or `11_INFORMATION_LOSS/compute_loss.py`, needs it, among them two entries of the default run (`ERROR_LOG.md`, entry 24).
- Section 9 and the archive README: the description of the checks and of the AI systems made more exact.

## Revisions 1–10 (header of revision 10, verbatim)

Research note (preprint), 2026-12-16 (Section 9 and the archive README rewritten 2026-12-17; references [19] and [20] and one paragraph in Section 7 added 2026-12-18, no result changed), doi:10.5281/zenodo.25312168. Revision 10: the upper-bound step of Section 6C is written out; Section 6D added (for the exponential families built from the Tiles and E.5 models, exact attainability at θ = 0 does not extend to nearby θ ≠ 0 for any number of copies); abstract, Sections 7, 8 and 9 updated accordingly. The references to the companion manuscript [3] were also brought up to date: Corollary 5 at r = 3 no longer depends on a computer-assisted certificate, case (c) of Corollary 8 is settled for three parameters, and a second obstruction is mentioned; these statements rest on [3], a companion preprint checked only by AI. Other results are unchanged. Revision 9: Φ(G̃) of Section 6C is now bracketed from both sides in exact rational arithmetic (lower bounds added, protocol revision R4); a known-answer control of the two-copy code path is added (R5); an eighth AI pass (context-blind audit of the revision 8 additions) is recorded in Section 9, with the two statements it found unsupported or too wide corrected (ERROR_LOG entry 22). No number changed. Revision 8: in Section 6C the relation to known results is extended (Hayashi–Ouyang read in full; the quantity is the Γ_p of Chen, Chen and Yuan, whose upper bounds are trivial for the Tiles model; references [16]–[18] added); the upper bounds of Section 6C are now exact rational certificates; the six singular directions of the Tiles model are obtained by an exact computation; the limit statement is made precise; a seventh AI pass over the proofs is recorded in Section 9. No earlier result changed. Revision 7: Section 6C added (information lost by finite-copy measurements, identity at θ = 0, Tiles loss at one and two copies, limit statement for constant-rank families; partly known, novelty not established). Revision 6: the n = 1 noise threshold of the Tiles example is noted as known; the statement attributed to Hayashi–Ouyang is corrected; an explicit three-copy measurement with an exact 81 × 81 certificate is added; the prior formulation of the criterion in [1] for Q = I/r is stated, with necessity resting on the Appendix; abstract and Section 7 updated. Revision 5: rank frontier, cone structure, stability, thresholds. (Revision 4: revision 3 plus, in Section 6A′, exact certificates for the Tiles example, a monotonicity lemma conditional on Fact 1, and a Peres–Horodecki remark for r = 3; revision 3 was revision 2 after an AI referee report plus Section 6A). Not peer-reviewed and not reviewed by a human expert. AI systems were used substantially to derive, check and write this material (Section 9); AI checks do not replace independent human review. No novelty or priority is claimed beyond what Section 7 states.
