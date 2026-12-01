"""The in-flight cancel check's expected token count (no node needed).

    python3 -m unittest scripts/test_inflight_cancel_check.py

Sources scripts/inflight-cancel-check.sh, which stops after its count helpers when sourced.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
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


# A streamed T0 as sse_stamp records it: the empty role chunk at 2 ms (curl's first byte, what the
# script used before), the first content token at 680 ms.
STAMPED = (
    '0.0020\tdata: {"id":"t","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n'
    "0.0020\t\n"
    '0.6800\tdata: {"id":"t","choices":[{"index":0,"delta":{"content":"The"}}]}\n'
    '0.7200\tdata: {"id":"t","choices":[{"index":0,"delta":{"content":" sea"}}]}\n'
    "0.9000\tdata: [DONE]\n"
)


def measured_s(stamped):
    with tempfile.NamedTemporaryFile("w", suffix=".stamp", delete=False) as f:
        f.write(stamped)
    try:
        return sh(f'first_token_s "{f.name}"')[1]
    finally:
        Path(f.name).unlink()


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class FirstToken(unittest.TestCase):
    def test_first_content_chunk_not_the_role_chunk(self):
        s = measured_s(STAMPED)
        print(f"measured S = {s} (role chunk at 0.002, first content at 0.680)")
        self.assertEqual(s, "0.680")

    def test_completions_text(self):
        self.assertEqual(measured_s('0.0010\tdata: {"choices":[{"text":""}]}\n'
                                    '0.4000\tdata: {"choices":[{"text":"hi"}]}\n'), "0.400")

    def test_no_content_is_empty(self):
        self.assertEqual(measured_s(STAMPED.splitlines(True)[0] + "0.9000\tdata: [DONE]\n"), "")

    def test_stamp_times_a_live_stream(self):
        rc, out = sh(
            "d=$(mktemp -d); t0=$(python3 -c 'import time; print(time.time())'); "
            "{ printf 'data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\\n\\n'; sleep 0.4; "
            "printf 'data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\\n'; } "
            '| sse_stamp "$t0" "$d/s"; first_token_s "$d/s"; rm -rf "$d"'
        )
        self.assertEqual(rc, 0)
        self.assertTrue(0.35 <= float(out) <= 0.9, out)


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class CancelCount(unittest.TestCase):
    # The NPU run (Phi-3.5-mini, ov-genai): the 128-token run's task done tok_s 22.96, so
    # elapsed 128 / 22.96 s; D = 3 s; the cancelled task held 50 tokens. S comes from the measurement.
    R, TOKENS, D = 22.96, 128, 3
    TTFT = float(measured_s(STAMPED))
    EL = round(128 / 22.96, 3)

    def test_first_byte_falls_back_to_the_old_formula(self):
        # What f8db800 measured on the box: curl's first byte, 2 ms -> under 0.01 s -> R * D.
        self.assertEqual(sh("count_basis 22.96 128 5.575 0 0.002")[1], "22.96 0")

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
