# Explicit 3-copy measurement for the Tiles model: protocol (written before the run, 2026-12-15)

L0: computational and constructive. No causal or statistical claim.

## Question

Does an explicit POVM on (C^7)^{(x)3}, built from the exact separability certificates of package 08, give classical Fisher information equal to 3 F^Q for the Tiles model, when the Fisher information is computed directly from the definition (probabilities Tr(E_a rho(theta)^{(x)3}))?

A positive answer removes, for the statement "the Tiles family is attainable at n = 3", the dependence on Fact 1 and on the Schur-Weyl reduction: the measurement is checked by itself. It does not touch non-attainability at n = 1, 2.

## Construction

- G_1 = I - sum |psi_s><psi_s| (Tiles). A_i: 4 x 3 blocks of W with W^T W = G_1. H = C^3 (+) C^4, rho_0 = Q (+) 0, U(theta) = exp(i sum theta_i K_i), K_i = [[0, X_i^+], [X_i, 0]], X_i = A_i/(2i).
- Decomposition G_3 = sum lambda lambda^T (x) x x^+ from cert_pos_300.json, cert_pos_210.json and the eigendecomposition of the 3 x 3 block (1,1,1), spread over the isotypic sectors by the average over the six copy permutations.
- Effects as in the sufficiency part of the Appendix of the manuscript.

## Acceptance criteria (all required)

1. max |sum lambda lambda^T (x) x x^+ - G_3| <= 1e-11.
2. Range residual max |L y - lambda (x) x| <= 1e-10.
3. max |sum E_a - I| <= 1e-10; every effect positive semidefinite (min eigenvalue of R >= -1e-12).
4. theta = 0: relative error of F^C against 3 F^Q <= 1e-6, for Q = I/3 and for one random Q > 0 (seed 1).
5. theta = t d (random direction d, t = 1e-2, 1e-3, 1e-4): the relative error decreases as t -> 0. This checks that the value at theta = 0 does not rest on the convention for zero-probability outcomes.
6. Controls must show a relative gap above 1e-2: (a) a random projective measurement on three copies; (b) the same POVM with each pair +x/-x merged into one outcome.

F^Q is computed on one copy from the spectral formula 2 Re <m|d_i rho|n><n|d_j rho|m> / (p_m + p_n), with derivatives by central differences.
