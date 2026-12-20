# Finite-copy attainability and persistent obstructions in rank-deficient quantum multiparameter estimation

Sergey Boyko. Preprint, version 2. Previous version: doi:10.5281/zenodo.25312180; all versions: doi:10.5281/zenodo.25312179. Start with `MANUSCRIPT.pdf`.

Status: not peer-reviewed and not reviewed by a human expert. No claim of novelty or priority is made.

| File | Content |
|---|---|
| `MANUSCRIPT.tex`, `MANUSCRIPT.pdf` | manuscript with proofs (the `.tex` is the source) |
| `CLAIMS.md` | claim registry, dependencies, who checked what, limitations |
| `CHANGELOG.md` | changes between versions |
| `QUESTIONS.md` | questions for a human reviewer, most consequential first |
| `checks/` | exact-arithmetic scripts and their outputs |
| `SHA256SUMS.txt` | SHA-256 of every other file |

## Running the checks

Requires Python 3 and sympy (developed with sympy 1.14.0). No network, no solver. Each script exits with code 0 when every
check passes. The `.out` files hold the saved outputs.

    cd checks
    python -X utf8 -I -B verify_barrier_and_control.py
    python -X utf8 -I -B verify_identities.py
    python -X utf8 -I -B verify_manuscript_matrices.py
    python -X utf8 -I -B verify_min_dimensions.py
    python -X utf8 -I -B check_S_record24982735.py

The first four scripts cover the two four-parameter models (Theorem 5 and Proposition 2), the (3,4) and (4,3) examples of
Theorem 6, and small instances of identities used in the proofs. They are not a proof check, and Theorem 2 has none.

The last script checks the statement in the Related work section that the rank-two model of the earlier record
(doi:10.5281/zenodo.24982735) satisfies the symmetry condition (S). It reads `record24982735_instance.json`, a byte-for-byte
copy of `data/instance.json` of that record (SHA-256 7ffac523ea9480d87244c7335a5d03e1dc3b686d7035ebbcf8840ceafababdf8), in exact integer arithmetic with the standard library only. It
tests T_ij = T_ji for all 16 x 16 ordered pairs, the real independence of the matrices (rank 16, and rank 12 for the indices
4 to 15), and has a negative control (a wrong reading of the data layout must violate (S)). The data file is the record's data;
its layout is documented in that record. The record's own verifier makes the same symmetry test for i < j.

## Building the PDF

    pdflatex MANUSCRIPT.tex    (three passes)

## Companion preprint

The manuscript cites the companion preprint "Finite-copy attainability of the quantum Fisher information beyond qubit support:
stationary directions and a full-rank converse" (revision 12; all versions: doi:10.5281/zenodo.25312167) and states which results overlap.

## A correction made before version 1

An earlier draft stated Theorem 2 with linear independence of the boundary kernels and reduced it to orthogonality by a change
of basis of the support. That step is false for a non-unitary change of basis when two or more copies are used. Theorem 2 is now
stated with orthogonality, condition (O). Theorems 1 and 3 to 6 do not depend on the removed step.

## Human contribution and AI disclosure

Tools: Claude (Anthropic language models), used through Claude Code in interactive sessions, and ChatGPT (OpenAI), used as a separate chat-based assistant. The author relayed material between the tools. The distribution of specific mathematical results between the tools is not recorded, and no result of this manuscript is attributed here to Claude or to ChatGPT. The text records one item as coming from a chat-based AI assistant that it does not identify: the check that led to the corrections of version 2, including its report and proposed files.

Purpose and parts: the problem formulation, the derivations and proofs, the computer code, the exact certificates, the checks, the comparison with the literature and the text of this manuscript and of the archive were produced by the AI systems.

Human role: the author, Sergey Boyko, directed the research, decided what to check and what to claim, relayed material between AI assistants, and made the decisions on authorship, licence, the joint release of this preprint with the companion preprint and release without expert review. The author does not claim to have independently proved the theorems or personally verified the mathematical derivations or the code. No human expert has reviewed this manuscript.

Responsibility: the author, as depositor, is responsible for the content, including any errors. AI checks do not replace independent human review.

## License

CC BY 4.0 for the text and data (`LICENSE-TEXT.txt`); MIT for the Python scripts (`LICENSE-CODE.txt`).
