"""Run every verification script of the archive and print one summary table.

Usage, from the archive root:  python run_all_checks.py  [--full]

Each script is started from its own folder with `python -B`. (`python -I`, which the
revision 10 README shows, stops the two threshold tampering controls from importing
the verifier they test.)
Search and optimisation scripts (certificate construction, DPS, thresholds) are
not run. cvxpy is needed already without --full: check_exact_vs_float.py and
monotone_identity_check.py import checks/tiles_dps.py, which imports it. --full
adds three slow checks of Lemma 6 and theta_commutator_and_upper_bound.py, which
solves with cvxpy.

Status column:
  PASS  exit code 0 and the script printed its own verdict line
  SAME  exit code 0 and the output equals the saved *_out.txt file line by line
  RAN   exit code 0; the script prints numbers and states no verdict, and they are
        not compared here (compare with the saved *_out.txt file where one exists)
  FAIL  non-zero exit, verdict line missing, or time limit reached
The proofs themselves are not machine-checked.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

TILES = "08_TILES_SELF_CONTAINED_PACKAGE"
THR = "09_THRESHOLDS"
POVM = "10_EXPLICIT_MEASUREMENT"
LOSS = "11_INFORMATION_LOSS"
THETA = "12_VERIFICATION_2026-12-16"
TIME_LIMIT_S = 900

# (folder, script, arguments, verdict line or None, needs exit code only)
CHECKS: list[tuple[str, str, tuple[str, ...], str | None, bool]] = [
    ("checks", "dd_check.py", (), None, True),
    ("checks", "tiles_rank_locus_exact.py", (), None, False),
    ("checks", "verify_cert_n2.py", (), "CERTIFICATE VALID", False),
    ("checks", "verify_cert_pos.py", ("300",), "VALID", False),
    ("checks", "verify_cert_pos.py", ("210",), "VALID", False),
    ("checks", "verify_cert_pos.py", ("111",), "VALID", False),
    ("checks", "check_exact_vs_float.py", (), None, False),
    ("checks", "monotone_identity_check.py", (), None, False),
    ("checks", "upper_symbol_moments.py", (), None, False),
    ("checks", "haar_divergence_check.py", (), "OK", False),
    (TILES, "verify_basics.py", (), "ALL BASIC CHECKS PASS", False),
    (TILES, "verify_cert_n2.py", (), "CERTIFICATE VALID", False),
    (TILES, "verify_cert_pos.py", ("300",), "VALID", False),
    (TILES, "verify_cert_pos.py", ("210",), "VALID", False),
    (TILES, "verify_cert_pos.py", ("111",), "VALID", False),
    (TILES, "stability_eps.py", (), None, False),
    (THR, "verify_cert_upper.py", (), "ALL VALID", False),
    (THR, "verify_cert_upper_controls.py", (), None, False),
    (THR, "verify_cert_lower.py", (), None, False),
    (THR, "verify_cert_lower_controls.py", (), None, False),
    (POVM, "verify_exact_g3.py", (), "VALID", False),
    (LOSS, "verify_upper_exact.py", (), "ALL VALID", False),
    (LOSS, "verify_upper_exact_negative_control.py", (), "NEGATIVE CONTROL PASS", False),
    (LOSS, "verify_lower_exact.py", (), "ALL VALID", False),
    (THETA, "theta_commutator_e5.py", (), None, False),
]
# Lines that end a successful run, and words that must not appear. The tampering
# controls print "INVALID" on purpose, so the general rule does not apply to them.
CONTROLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "verify_cert_upper_controls.py": ("negative weight detected: True", (": False",)),
    "verify_cert_lower_controls.py": ("rejected: True", ("rejected: False",)),
    "verify_upper_exact_negative_control.py": ("NEGATIVE CONTROL PASS", ("CONTROL FAIL",)),
    "verify_cert_lower.py": ("LOWER CERTIFICATE VALID", ("INVALID",)),
}
# upper_symbol_pieri_weights.py loops to r = 7; its saved output stops at r = 6 and
# the full loop did not finish within the time limit, so it is run only with --full.
FULL_ONLY = [
    ("checks", "upper_symbol_pieri_weights.py", (), None, False),
    # about five minutes each
    ("checks", "upper_symbol_moments_r4.py", (), None, False),
    ("checks", "upper_symbol_pieri_weights_r4_bruteforce.py", (), None, False),
    (THETA, "theta_commutator_and_upper_bound.py", (), None, False),
]


def run_one(root: Path, folder: str, script: str, args: tuple[str, ...]) -> tuple[int, str]:
    """Return exit code (124 on time-out) and combined output."""
    try:
        done = subprocess.run(
            # not -I: the two tampering controls import the verifier next to them
            [sys.executable, "-B", script, *args],
            cwd=root / folder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIME_LIMIT_S,
        )
    except subprocess.TimeoutExpired:
        return 124, f"time limit of {TIME_LIMIT_S} s reached"
    return done.returncode, done.stdout + done.stderr


def status(code: int, output: str, script: str, verdict: str | None, exit_is_verdict: bool) -> str:
    if code != 0:
        return "FAIL"
    if script in CONTROLS:
        wanted, forbidden = CONTROLS[script]
    elif verdict is not None:
        wanted, forbidden = verdict, ("NOT VALID", "INVALID", "FAIL")
    else:
        return "PASS" if exit_is_verdict else "RAN"
    lines = [line.strip() for line in output.splitlines()]
    if any(word in line for line in lines for word in forbidden):
        return "FAIL"
    return "PASS" if any(line.endswith(wanted) for line in lines) else "FAIL"


# Exact-arithmetic scripts whose whole output must equal the saved *_out.txt file.
COMPARE = {
    "verify_cert_upper_controls.py",
    "verify_cert_lower_controls.py",
    "stability_eps.py",
    "tiles_rank_locus_exact.py",
}


def same_as_saved(output: str, saved: Path) -> bool:
    def lines(text: str) -> list[str]:
        return [s.strip() for s in text.splitlines() if s.strip() and "Warning" not in s]

    return saved.is_file() and lines(output) == lines(saved.read_text(encoding="utf-8"))


def judge(code: int, output: str, folder: Path, check: tuple) -> str:
    """Status of one check, including the comparison with the saved output."""
    _, script, _, verdict, exit_is_verdict = check
    result = status(code, output, script, verdict, exit_is_verdict)
    if result == "FAIL" or script not in COMPARE:
        return result
    saved = folder / f"{Path(script).stem}_out.txt"
    return "SAME" if same_as_saved(output, saved) else "FAIL"


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--full"]
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parent
    checks = CHECKS + (FULL_ONLY if "--full" in sys.argv else [])
    log_dir = root / "run_all_logs"
    log_dir.mkdir(exist_ok=True)
    counts = {"PASS": 0, "SAME": 0, "RAN": 0, "FAIL": 0}
    for number, check in enumerate(checks, 1):
        folder, script, extra = check[:3]
        start = time.monotonic()
        code, output = run_one(root, folder, script, extra)
        result = judge(code, output, root / folder, check)
        counts[result] += 1
        name = "_".join([folder, Path(script).stem, *extra])
        (log_dir / f"{name}.txt").write_text(output, encoding="utf-8")
        print(
            f"{number:>2}/{len(checks)} {result:4} {time.monotonic() - start:7.1f}s  "
            f"{folder}/{script} {' '.join(extra)}",
            flush=True,
        )
    print("  ".join(f"{k} {v}" for k, v in counts.items()) + f"  logs: {log_dir.name}/")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
