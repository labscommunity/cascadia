"""The in-flight cancel check's expected token count (no node needed).

    python3 -m unittest scripts/test_inflight_cancel_check.py

Sources scripts/inflight-cancel-check.sh, which stops after its count helpers when sourced.
"""

from pathlib import Path
import shutil
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("inflight-cancel-check.sh")


def sh(expr):
    out = subprocess.run(
        ["bash", "-c", 'source "$0"; ' + expr, str(SCRIPT)],
        capture_output=True, text=True, check=False,
    )
    return out.returncode, out.stdout.strip()


def verdict(r, tokens, elapsed, ttft, n, prefill=0, d=3):
    """count_basis -> count_expect -> count_ok for one cancel; returns (passes, nexp, tol)."""
    rc, out = sh(
        f'read -r RC S <<<"$(count_basis {r} {tokens} {elapsed} {prefill} {ttft})"; '
        f'read -r e t <<<"$(count_expect "$RC" {d} "$S")"; echo "$e $t"; count_ok {n} "$e" "$t"'
    )
    nexp, tol = (float(x) for x in out.split())
    return rc == 0, nexp, tol


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class CancelCount(unittest.TestCase):
    # The NPU run (Phi-3.5-mini, ov-genai): the 128-token run's task done tok_s 22.96, so
    # elapsed 128 / 22.96 s; D = 3 s; first-token time 0.68 s; the cancelled task held 50 tokens.
    R, TOKENS, D, TTFT = 22.96, 128, 3, 0.68
    EL = round(128 / 22.96, 3)

    def test_old_formula_rejects_the_npu_run(self):
        # No first-token time (S 0) is the old R * D.
        ok, nexp, tol = verdict(self.R, self.TOKENS, self.EL, 0, 50)
        print(f"old: tokens=50 vs R*D = {nexp} +-{tol}: {'accept' if ok else 'reject'}")
        self.assertFalse(ok)
        self.assertAlmostEqual(nexp, 68.88, places=2)

    def test_new_formula_accepts_the_npu_run(self):
        ok, nexp, tol = verdict(self.R, self.TOKENS, self.EL, self.TTFT, 50)
        print(f"new: tokens=50 vs RC*(D-S) = {nexp} +-{tol}: {'accept' if ok else 'reject'}")
        self.assertTrue(ok)

    def test_new_formula_rejects_an_overrun(self):
        ok, nexp, tol = verdict(self.R, self.TOKENS, self.EL, self.TTFT, 120)
        print(f"new: tokens=120 vs RC*(D-S) = {nexp} +-{tol}: {'accept' if ok else 'reject'}")
        self.assertFalse(ok)

    def test_prefill_s_override_keeps_r_and_subtracts_it(self):
        # With --prefill-s, R is already decode-only and D already holds S: R * (D - S).
        rc, out = sh("count_basis 10 128 20 5 0.7")
        self.assertEqual((rc, out), (0, "10 5"))
        rc, out = sh("count_expect 10 8 5")
        self.assertEqual(out.split()[0], "30.000")

    def test_missing_numbers_fall_back_to_r_times_d(self):
        self.assertEqual(sh('count_basis 22.96 "" "" 0 0.68')[1], "22.96 0")
        # A first-token time that leaves under 0.5 s of the run is not used either.
        self.assertEqual(sh("count_basis 22.96 128 1 0 0.68")[1], "22.96 0")

    def test_gpu_change_is_negligible(self):
        # GPU: first token ~0.075 s; tokens / elapsed vs decode-only differ by about that time.
        _, old, _ = verdict(60, 128, round(128 / 60, 3), 0, 180)
        _, new, _ = verdict(60, 128, round(128 / 60, 3), 0.075, 180)
        self.assertLess(abs(new - old) / old, 0.02)


if __name__ == "__main__":
    unittest.main()
