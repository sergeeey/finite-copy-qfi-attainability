# Tiles model — self-contained verification package

Re-verification of the exact certificates that the Tiles model G_1 = I_9 − Σ|ψ_s⟩⟨ψ_s| is not attainable with 2 copies but is with 3
(conditional on Fact 1, not peer-reviewed; see `MATH.md`). Needs only Python ≥ 3.9 with `numpy` and `sympy`. No access to the original project is required.
All arithmetic in the verifiers is exact (Python integers / Fractions); floating point appears only in the numerical cross-check mentioned in `MATH.md`.

## Run (from this folder)

```
python -I verify_basics.py          # rank 4, symmetric blocks, QFI matrix J = (1/54)[[21,3,-6],[3,30,3],[-6,3,21]]
python -I verify_cert_n2.py         # n = 2 negative certificate  -> CERTIFICATE VALID
python -I verify_cert_pos.py 300    # n = 3 block (3,0,0), 164 terms -> VALID
python -I verify_cert_pos.py 210    # n = 3 block (2,1,0), 216 terms -> VALID
python -I verify_cert_pos.py 111    # n = 3 block (1,1,1)            -> VALID
python -I stability_eps.py          # certified eps* for G + eps*I   (needs cert_n2.npz)
```
Expected results are in the `*_out.txt` files written by the last full run (2026-12-14; `verify_cert_pos_out.txt` holds only the last of the three block runs, the other two printed VALID with 164 and 216 terms): all verifiers print VALID, `stability_eps.py` prints
`eps* = 3051478/366644817 = 0.0083227...`. (A later, separate certificate in `../09_THRESHOLDS/` raises this exact lower bound to 2220668887413767/225568709541813294 ≈ 0.0098447559146.)

## Files

| file | role |
|---|---|
| `tiles_exact.py` | exact construction of G_1, G_n (integer 18·G_n), Sym^n basis, Schur–Weyl block bases (sympy nullspace of row-symmetriser + Casimir), exact PD test |
| `verify_basics.py` | basic facts and the QFI matrix |
| `cert_n2.npz` | integer certificate (witness W and Cholesky-type factors) for the n = 2 negative result; the data are scaled by `grid = 2^20` |
| `verify_cert_n2.py` | exact check: ⟨W, G_B⟩ < 0 and the 63×63 integer matrix M ≻ 0 (Bareiss) |
| `cert_pos_300.json`, `cert_pos_210.json` | rational separable decompositions of the n = 3 blocks (vectors m ∈ Z³, g ∈ Z^d, weights w_num/w_den ≥ 0) |
| `verify_cert_pos.py` | recomputes the block basis and G_B, checks that the basis spans one invariant irreducible copy, and the exact identity G_B = Σ w (m⊗g)(m⊗g)ᵀ |
| `stability_eps.py` | exact ε* from the n = 2 witness |
| `MATH.md` | statements, proofs, scope and non-claims |

## How the certificates were found (not needed for verification)
n = 3: column generation over exactly admissible product vectors, then an exact rational solve on the support. n = 2: a level-1 DPS-type SDP/LP and rounding to
integers. The search code is in the main project package (`checks/`), not here; the certificates are checkable without it.

## What this package does not show
It does not prove Fact 1, does not establish novelty, and has not been reviewed by a human expert. Read `MATH.md` §4 before citing anything.
