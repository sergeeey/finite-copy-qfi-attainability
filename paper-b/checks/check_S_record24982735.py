"""Symmetry condition (S) on the data of the earlier record doi:10.5281/zenodo.24982735 (version 1.0).

(S) of the manuscript: T_ij = T_ji for all i, j, where T_ij = A_i^H A_j and A_i is the 20 x 2 block of the symmetric
logarithmic derivative that maps the support (dimension r = 2) into its orthogonal complement (dimension 20). Because
T_ji = (T_ij)^H, (S) says that every A_i^H A_j is Hermitian. The record's own verifier (verification/verify_instance.py in
that record) makes the same test for i < j; this script repeats it for all ordered pairs, with exact integer arithmetic and
the standard library only.

Input: record24982735_instance.json, the file data/instance.json of the record copied byte for byte. Block layout
(from the record's verification/common.py): 16 blocks of 80 integers, 40 real parts, then 40 imaginary parts, row-major
20 x 2, A[r][c] = (b[2r+c], b[40+2r+c]).

    python -X utf8 -I -B check_S_record24982735.py

Exit code 0 when every check passes.
"""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

FROZEN_SHA256 = "7ffac523ea9480d87244c7335a5d03e1dc3b686d7035ebbcf8840ceafababdf8"
HERE = Path(__file__).resolve().parent
path = HERE / "record24982735_instance.json"


def mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def conj(a):
    return (a[0], -a[1])


def t_matrix(A, i, j):
    """T_ij = A_i^H A_j, a 2 x 2 matrix of Gaussian integers."""
    out = [[(0, 0), (0, 0)], [(0, 0), (0, 0)]]
    for a in range(2):
        for b in range(2):
            re = im = 0
            for r in range(20):
                z = mul(conj(A[i][r][a]), A[j][r][b])
                re += z[0]
                im += z[1]
            out[a][b] = (re, im)
    return out


def real_rank(vectors):
    """Exact rank of integer vectors by Gaussian elimination over the rationals."""
    rows = [[Fraction(v) for v in vec] for vec in vectors]
    rank = 0
    for col in range(len(rows[0])):
        pivot = next((k for k in range(rank, len(rows)) if rows[k][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for k in range(len(rows)):
            if k != rank and rows[k][col] != 0:
                f = rows[k][col] / rows[rank][col]
                rows[k] = [x - f * y for x, y in zip(rows[k], rows[rank])]
        rank += 1
    return rank


def violations(A):
    bad = []
    for i in range(16):
        for j in range(16):
            if t_matrix(A, i, j) != t_matrix(A, j, i):
                bad.append((i, j))
    return bad


def main() -> int:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    blocks = json.loads(data)["blocks"]
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    check(f"SHA-256 of the instance file is {FROZEN_SHA256}", digest == FROZEN_SHA256)
    check(
        "16 blocks of 80 integers",
        len(blocks) == 16 and all(len(b) == 80 and all(type(v) is int for v in b) for b in blocks),
    )
    A = [[[(b[2 * r + c], b[40 + 2 * r + c]) for c in range(2)] for r in range(20)] for b in blocks]
    bad = violations(A)
    check(f"(S): T_ij == T_ji for all 16 x 16 ordered pairs, violations: {len(bad)}", not bad)
    nonzero = sum(
        1
        for i in range(16)
        for j in range(16)
        if i != j and any(z != (0, 0) for row in t_matrix(A, i, j) for z in row)
    )
    check(
        f"the test is not vacuous: {nonzero} of 240 off-diagonal blocks T_ij are non-zero",
        nonzero > 0,
    )

    # real linear independence of the A_i (each block is a vector of 80 real numbers: 40 real, 40 imaginary parts)
    rank_all = real_rank(blocks)
    rank_s = real_rank(blocks[4:])
    check(f"real rank of all 16 matrices A_i is 16 (found {rank_all})", rank_all == 16)
    check(f"real rank of the twelve matrices with index 4..15 is 12 (found {rank_s})", rank_s == 12)

    # negative control: a column-major reading of the same integers must break (S)
    wrong = [
        [[(b[r + 20 * c], b[40 + r + 20 * c]) for c in range(2)] for r in range(20)] for b in blocks
    ]
    check("control: the wrong block layout violates (S)", len(violations(wrong)) > 0)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
