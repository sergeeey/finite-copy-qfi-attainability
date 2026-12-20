# Finite-copy attainability of the quantum Fisher information

Two preprints by Sergey Boyko with their code, certificates and data. Both are deposited on Zenodo. This repository holds the files of the deposited archives so that they can be browsed online.

| folder | preprint | this copy | DOI (all versions) |
|---|---|---|---|
| [`paper-a/`](paper-a/) | Finite-copy attainability of the quantum Fisher information beyond qubit support: stationary directions and a full-rank converse | revision 11 | [10.5281/zenodo.25312167](https://doi.org/10.5281/zenodo.25312167) |
| [`paper-b/`](paper-b/) | Finite-copy attainability and persistent obstructions in rank-deficient quantum multiparameter estimation | version 1 | [10.5281/zenodo.25312179](https://doi.org/10.5281/zenodo.25312179) |

Start with [`paper-a/MANUSCRIPT.md`](paper-a/MANUSCRIPT.md) and [`paper-b/MANUSCRIPT.pdf`](paper-b/MANUSCRIPT.pdf). Cite the Zenodo records, not this repository.

## Status

Not peer-reviewed. No human expert has reviewed or re-derived the proofs. The problem formulation, the proofs, the code, the checks and the text were produced by AI systems (Claude and ChatGPT) under the author's direction, and AI checks do not replace independent human review. Novelty and priority are not established. The proofs are not machine-checked; each folder says which statements have computer checks.

## Running the checks

Paper A, from `paper-a/` (packages and versions in `requirements.txt`, details in its README):

```
python -B run_all_checks.py
```

Paper B, from `paper-b/checks/` (needs sympy; all commands in its README):

```
python -X utf8 -I -B verify_identities.py
```

## Errors

Reports of errors, in the proofs or in the code, are welcome as GitHub issues.

## License

CC BY 4.0 for the text, certificates and data; MIT for the Python scripts. See the `LICENSE-TEXT.txt` and `LICENSE-CODE.txt` files in each folder.
