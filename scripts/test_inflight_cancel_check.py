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


def basis(r, n0, e0, n1, e1, prefill=0):
    """count_basis -> (RC, S, fit|nofit)."""
    rc, out = sh(f'count_basis {r} {prefill} "{n0}" "{e0}" "{n1}" "{e1}"')
    assert rc == 0, out
    a, b, c = out.split()
    return float(a), float(b), c


def verdict(rc_, s, n, d=3):
    """count_expect -> count_ok for one cancel; returns (passes, nexp, tol)."""
    rc, out = sh(f'read -r e t <<<"$(count_expect {rc_} {d} {s})"; echo "$e $t"; count_ok {n} "$e" "$t"')
    nexp, tol = (float(x) for x in out.split())
    return rc == 0, nexp, tol


def show(tag, n, nexp, tol, ok):
    print(f"{tag}: tokens={n} vs {nexp} +-{tol}: {'accept' if ok else 'reject'}")


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class CancelCount(unittest.TestCase):
    def test_gpu_fit(self):
        # An Intel AI PC GPU run (Phi-3.5-mini, ov-genai): T0 task done tokens=24 elapsed_s=0.5768, LONG 128 in 3.031 s;
        # the cancelled task held 130 tokens at D = 3.
        r, p, fit = basis(42.2, 24, 0.5768, 128, 3.031)
        print(f"GPU fit: r={r} p={p} ({fit})")
        self.assertEqual(fit, "fit")
        self.assertAlmostEqual(r, 42.4, delta=0.1)
        self.assertTrue(0.01 <= p <= 0.06, p)
        ok, nexp, tol = verdict(r, p, 130)
        show("GPU new", 130, nexp, tol, ok)
        self.assertTrue(ok)
        self.assertAlmostEqual(nexp, 126.7, delta=2)

    # NPU first-run failure: R 22.96 -> LONG 128 tokens in 128 / 22.96 = 5.575 s; T0 24 tokens with a
    # 0.6 s prefill at r 26 -> 0.6 + 24 / 26 s. The cancelled task held 50 tokens at D = 3.
    NPU = (22.96, 24, round(0.6 + 24 / 26, 4), 128, round(128 / 22.96, 3))

    def test_npu_old_formula_rejects(self):
        ok, nexp, tol = verdict(22.96, 0, 50)
        show("NPU old R*D", 50, nexp, tol, ok)
        self.assertFalse(ok)
        self.assertAlmostEqual(nexp, 68.88, places=2)

    def test_npu_fit_accepts_50(self):
        r, p, fit = basis(*self.NPU)
        print(f"NPU fit: r={r} p={p} ({fit})")
        self.assertEqual(fit, "fit")
        self.assertAlmostEqual(p, 0.6, delta=0.05)
        ok, nexp, tol = verdict(r, p, 50)
        show("NPU new", 50, nexp, tol, ok)
        self.assertTrue(ok)

    def test_npu_fit_rejects_an_overrun(self):
        r, p, _ = basis(*self.NPU)
        ok, nexp, tol = verdict(r, p, 120)
        show("NPU new", 120, nexp, tol, ok)
        self.assertFalse(ok)

    def test_prefill_s_overrides_s_keeps_r(self):
        r, p, fit = basis(*self.NPU, prefill=5)
        self.assertEqual((fit, p), ("fit", 5.0))
        self.assertAlmostEqual(r, 25.7, delta=0.1)

    def test_fallbacks_are_r_times_d(self):
        for args in [
            (22.96, "", "", 128, 5.575),       # no T0 line
            (22.96, 24, 1.52, "", ""),         # no LONG line
            (22.96, 24, 5.6, 128, 5.575),      # e_long <= e_t0
            (22.96, 130, 1.52, 128, 5.575),    # r <= 0
        ]:
            self.assertEqual(basis(*args), (22.96, 0.0, "nofit"), args)
        self.assertEqual(basis(22.96, "", "", 128, 5.575, prefill=5), (22.96, 5.0, "nofit"))

    def test_prefill_clamped_to_t0(self):
        # A fit giving p < 0 (T0 faster per token than LONG) clamps to 0.
        self.assertEqual(basis(40, 24, 0.4, 128, 3.0)[1], 0.0)


if __name__ == "__main__":
    unittest.main()
