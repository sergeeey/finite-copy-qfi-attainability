# Finite-copy attainability of the quantum Fisher information beyond qubit support

Sergey Boyko. Preprint, revision 12. Previous version (revision 11): doi:10.5281/zenodo.25455655; all versions: doi:10.5281/zenodo.25312167. Start with `MANUSCRIPT.md`; changes are listed in `CHANGELOG.md`.

Status: not peer-reviewed and not reviewed by a human expert. The note, proofs and code were produced with AI systems (Claude and ChatGPT)
and checked only by AI, mostly by other instances of Claude (manuscript, Section 9). Novelty is claimed only as far as Section 7 of the manuscript says.
Some statements, marked [3] in the text, rest on a companion preprint (version 2; all versions: doi:10.5281/zenodo.25312179), which is not in this archive.

## Contents

| path | content |
|---|---|
| `MANUSCRIPT.md` | the note (Markdown, Unicode formulas) |
| `checks/` | scripts and outputs for Sections 3 to 6A′; see `checks/README.md` |
| `08_TILES_SELF_CONTAINED_PACKAGE/` | exact Tiles model, certificates and verifiers |
| `09_THRESHOLDS/` | noise thresholds of the Tiles example (protocol and results in Russian) |
| `10_EXPLICIT_MEASUREMENT/` | exact 81 x 81 identity and an explicit three-copy measurement (results in Russian) |
| `11_INFORMATION_LOSS/` | Section 6C: protocol, code, certificates, results |
| `12_VERIFICATION_2026-12-16/` | two scripts for Section 6D and the upper bound of Section 6C |
| `run_all_checks.py` | runs the certificate verifiers and several other checks |
| `requirements.txt` | versions of the Python packages |
| `CHANGELOG.md` | changes between revisions |
| `ERROR_LOG.md` | errors made during the work and their corrections, kept as written |
| `MANIFEST_SHA256.txt` | SHA-256 of every other file |

In the saved outputs the local path of the project folder was removed; nothing else in them was changed.

## Quick check of the exact certificates

Python 3.13.2, numpy 2.3.4, scipy 1.16.3 and sympy 1.14.0 were used; cvxpy with Clarabel is needed by every script that imports it, directly or through `checks/tiles_dps.py`
or `11_INFORMATION_LOSS/compute_loss.py` (searches, certificate construction, numerical checks). In the default run
below, 23 of the 25 entries, among them the exact verifiers, work without it. It is also needed for
`12_VERIFICATION_2026-12-16/theta_commutator_and_upper_bound.py`.

All at once, from the root of the archive:

```
python -B run_all_checks.py          (--full adds four slower scripts)
```

The logs are written to `run_all_logs/`. With `--full`, `checks/upper_symbol_pieri_weights.py` may exceed the time limit at r = 7 (`checks/README.md`).
The two tampering controls in `09_THRESHOLDS/` (`verify_cert_upper_controls.py`, `verify_cert_lower_controls.py`) import the verifier next to them, so run them without `-I`.

One at a time, each script from its own folder:

```
checks:                           python -I dd_check.py
checks:                           python -I tiles_rank_locus_exact.py
08_TILES_SELF_CONTAINED_PACKAGE:  python -I verify_cert_n2.py
08_TILES_SELF_CONTAINED_PACKAGE:  python -I verify_cert_pos.py 300     (also 210 and 111)
09_THRESHOLDS:                    python -I verify_cert_upper.py
09_THRESHOLDS:                    python -I verify_cert_lower.py
10_EXPLICIT_MEASUREMENT:          python -I verify_exact_g3.py
11_INFORMATION_LOSS:              python -I verify_upper_exact.py
11_INFORMATION_LOSS:              python -I verify_lower_exact.py
12_VERIFICATION_2026-12-16:       python -I theta_commutator_e5.py
```

The proofs themselves are not machine-checked.

## Human contribution and AI disclosure

Tools: Claude (Anthropic language models), used through Claude Code in interactive sessions, and ChatGPT (OpenAI), used as a separate chat-based assistant. The author relayed material between the tools. The distribution of specific mathematical results between the tools is not recorded, and no result of this manuscript is attributed here to Claude or to ChatGPT. The text records two items as coming from a chat-based AI assistant that it does not identify: the second proof of Lemma 6 (Section 6A), and the check that led to the corrections of revision 12, including its report and proposed files (Section 9).

Purpose and parts: the problem formulation, the derivations and proofs, the computer code, the exact certificates, the checks, the comparison with the literature and the text of this manuscript and of the archive were produced by the AI systems.

Human role: the author, Sergey Boyko, directed the research, decided what to check and what to claim, relayed material between AI assistants, and made the decisions on authorship, licence, the joint release of this preprint with the companion preprint and release without expert review. The author does not claim to have independently proved the theorems or personally verified the mathematical derivations or the code. No human expert has reviewed this manuscript.

Responsibility: the author, as depositor, is responsible for the content, including any errors. AI checks do not replace independent human review.

## License

CC BY 4.0 for the text, certificates and data (`LICENSE-TEXT.txt`); MIT for the Python scripts (`LICENSE-CODE.txt`).
