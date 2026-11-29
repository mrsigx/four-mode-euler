"""Controls for the four-mode checker: its checking is itself checked.

The tests run check_d2_four_mode_exclusion.py's contour test on deliberately wrong matrices, each in its own
subprocess, and require every wrong run to fail for the right reason. They also require the checker to refuse
python -O and -OO. Standard library only.

    python -I -B test_checker_controls.py

Written by Claude Sonnet 5.5 (claude-sonnet-5-5), lane claude-code:e9bf980c-46e2-4d0c-9cfb-e49bac359460, 2026-11-22.
"""
import concurrent.futures
import importlib.util
import os
import runpy
import subprocess
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CHECKER = HERE / "check_d2_four_mode_exclusion.py"
# Wrong matrix -> text that the failing run must contain.
EXPECTED_FAILURES = {
    "accuracy": "AssertionError",                    # entry accuracy set to 1e-30: the quadrature guard fires
    "doubled": "AssertionError",                     # every entry x2: the exact Stokes entry fires
    "halved": "AssertionError",                      # every entry x1/2
    "column": "differs from the independent value",  # column 13 x2: only the all-entries witness sees it
    "row": "differs from the independent value",     # row 13 x2
    "entry": "differs from the independent value",   # entry [13][13] shifted by 1e-6
}


def child(mode):
    """Run the checker's contour test with one wrong matrix and print the outcome. Exit 0 only if it passed."""
    spec = importlib.util.spec_from_file_location("four_mode_under_control", str(CHECKER))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original = mod.matrix_center
    if mode == "accuracy":
        mod.ENTRY_ERROR = F(1, 10**30)
    elif mode != "clean":
        def changed():
            rows = [list(r) for r in original()]
            for i, r in enumerate(rows):
                for j in range(len(r)):
                    if mode == "doubled" or (mode == "column" and j == 13) or (mode == "row" and i == 13):
                        r[j] *= 2
                    elif mode == "halved":
                        r[j] /= 2
            if mode == "entry":
                rows[13][13] += F(1, 10**6)
            return rows
        mod.matrix_center = changed
    suite = unittest.TestSuite([mod.FourModeTests("test_contour_certificate")])
    result = unittest.TextTestRunner(stream=open(os.devnull, "w"), verbosity=0).run(suite)
    for _, trace in result.failures + result.errors:
        print(trace.strip().splitlines()[-1])
    print("CHILD RESULT:", "PASS" if result.wasSuccessful() else "FAIL")
    return 0 if result.wasSuccessful() else 1


def run(*args):
    done = subprocess.run([sys.executable, "-I", "-B", *args], capture_output=True, text=True, timeout=600)
    return done.returncode, done.stdout + done.stderr


class CheckerControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modes = ["clean", *EXPECTED_FAILURES]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(modes)) as pool:
            futures = {m: pool.submit(run, str(Path(__file__).resolve()), "--child", m) for m in modes}
            cls.outcomes = {m: f.result() for m, f in futures.items()}

    def test_nonfinite_comparisons_are_refused(self):
        match = runpy.run_path(str(HERE / "independent_matrix_witness.py"))["require_match"]
        cases = [
            (float("nan"), 0.0, "non-finite reference"),
            (0.0, float("nan"), "non-finite witness value"),
            (0.0, float("inf"), "non-finite witness value"),
            (1e308, -1e308, "non-finite difference"),
        ]
        for reference, observed, reason in cases:
            with self.subTest(reason=reason, observed=observed):
                center = [[0.0] * 14 for _ in range(14)]
                witness = [[0.0] * 14 for _ in range(14)]
                center[13][13], witness[13][13] = reference, observed
                with patch.dict(match.__globals__, independent_matrix=lambda squares: witness):
                    with self.assertRaisesRegex(ValueError, reason):
                        match(center, [])
        for tolerance in (float("nan"), float("inf"), -1.0):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(ValueError, "finite nonnegative tolerance"):
                    match(center, [], tolerance=tolerance)

    def test_unchanged_matrix_passes(self):
        code, text = self.outcomes["clean"]
        self.assertEqual(code, 0, text)

    def test_wrong_matrices_fail_for_the_right_reason(self):
        for mode, needle in EXPECTED_FAILURES.items():
            code, text = self.outcomes[mode]
            self.assertEqual(code, 1, f"{mode}: {text}")
            self.assertIn(needle, text, f"{mode}: {text}")

    def test_checker_refuses_optimized_python(self):
        for flag in ("-O", "-OO"):
            done = subprocess.run([sys.executable, flag, "-I", "-B", str(CHECKER)],
                                  capture_output=True, text=True, timeout=600)
            self.assertNotEqual(done.returncode, 0, flag)
            self.assertIn("requires Python assertions", done.stdout + done.stderr, flag)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        sys.exit(child(sys.argv[2]))
    unittest.main(verbosity=2)
