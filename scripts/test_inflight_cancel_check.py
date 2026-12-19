"""The in-flight cancel check's token checks and T0 compare (no node needed).

    python3 -m unittest scripts/test_inflight_cancel_check.py

Sources scripts/inflight-cancel-check.sh, which stops after its helpers when sourced.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("inflight-cancel-check.sh")


def sh(expr, env=None, py=sys.executable):
    out = subprocess.run(
        ["bash", "-c", 'PY="$1"; source "$0"; ' + expr, str(SCRIPT), py],
        capture_output=True, text=True, check=False, env={**os.environ, **(env or {})},
    )
    return out.returncode, out.stdout.strip()


def counts(line, k=1, r=43.76, d=3, prefill=0):
    """cancel_counts on a recorded task line; verdict prints 'PASS|FAIL <label>'."""
    _, out = sh(
        'verdict() { if [ "$2" = ok ]; then echo "PASS $1"; else echo "FAIL $1 (${3:-})"; fi; }; '
        f'ROUND={k} R={r} D={d} PREFILL_S={prefill} NTOL=25; cancel_counts "case 2" "$CK_LINE"',
        env={"CK_LINE": line},
    )
    print(out)
    return out.splitlines()


OV = ("2026-12-01T22:40:05Z  INFO cascadia_engine_openvino::genai: task cancelled task=c1 "
      "tokens={n} tokens_at_signal={at} elapsed_s=3.336")
MOE = ("2026-12-01T19:53:44Z  INFO cascadia_engine_sparse_moe::engine: task cancelled task=c2 "
       "tokens={n} elapsed_s=3.0076221")
REPLACED = "count: replaced by the overrun check (the engine logs tokens_at_signal)"
NA = "overrun check: not available on this engine (no tokens_at_signal in the task line)"


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class Overrun(unittest.TestCase):
    def test_overrun_replaces_the_count_at_k_1_2_6(self):
        # Draft row (K 6): 177 at the cancel with 172 at the signal; the rate count would say ~125.
        for k, n, at in [(1, 50, 50), (2, 128, 127), (6, 177, 172)]:
            out = counts(OV.format(n=n, at=at), k=k)
            self.assertEqual(out, [
                f"PASS case 2: overrun tokens - tokens_at_signal = {n} - {at} = {n - at} <= {k}",
                REPLACED,
            ])

    def test_overrun_rejects_a_long_run_past_the_signal(self):
        for k, n, at in [(1, 52, 50), (2, 131, 128), (6, 190, 172)]:
            out = counts(OV.format(n=n, at=at), k=k)
            self.assertTrue(out[0].startswith(f"FAIL case 2: overrun tokens - tokens_at_signal <= {k}"), out)
            self.assertEqual(out[1], REPLACED)


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class RateCount(unittest.TestCase):
    """No tokens_at_signal (sparse-moe): the original R * (D - PREFILL_S) count."""

    def test_minimax(self):
        # MiniMax-M2 single-stage: the baseline's LONG task line, tokens=128 elapsed_s=0.3789379
        # tok_s=337.7862177417461; D = 3; the cancelled task held 1003 tokens.
        out = counts(MOE.format(n=1003), r=337.786)
        self.assertEqual(out[0], NA)
        self.assertEqual(out[1], "PASS case 2: tokens=1003 ~ D*R = 1013.358 (+-254.339)")

    def test_kimi_prefill_s(self):
        # Kimi-K2.6, --prefill-s 12.7: decode-only R 4.202, D = max(3, 20/R) + 12.7 = 17.460; 22 tokens.
        out = counts(MOE.format(n=22), r=4.202, d=17.460, prefill=12.7)
        self.assertEqual(out[0], NA)
        self.assertEqual(out[1], "PASS case 2: tokens=22 ~ D*R = 20.002 (+-6.000)")

    def test_overruns_still_rejected(self):
        out = counts(MOE.format(n=1400), r=337.786)
        self.assertTrue(out[1].startswith("FAIL case 2: tokens ~ D*R"), out)
        out = counts(MOE.format(n=40), r=4.202, d=17.460, prefill=12.7)
        self.assertTrue(out[1].startswith("FAIL case 2: tokens ~ D*R"), out)


@unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "needs bash and awk")
class LogValues(unittest.TestCase):
    """The node log is client-writable: POST /v1/cancel/{id} logs the raw id."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="icc-log-"))

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_a_crafted_line_runs_no_command_and_gives_no_value(self):
        pwned = self.d / "pwned"
        line = ("2026-12-18T10:00:00Z  INFO cascadia_api: cancelled task=x "
                f'tok_s=1+system("touch\\040{pwned}") tokens=2;system("touch\\040{pwned}") task done')
        rc, out = sh('v=$(numf "$CK_LINE" tok_s); t=$(numf "$CK_LINE" tokens); '
                     'echo "tok_s=[$v] tokens=[$t]"; calc "20 / $(field "$CK_LINE" tok_s)"',
                     env={"CK_LINE": line})
        print(out)
        self.assertFalse(pwned.exists())
        self.assertEqual(out.splitlines()[0], "tok_s=[] tokens=[]")
        self.assertNotEqual(rc, 0)

    def test_numeric_fields_and_calc_keep_working(self):
        line = OV.format(n=177, at=172) + " tok_s=43.76"
        rc, out = sh('echo "$(numf "$CK_LINE" tokens) $(numf "$CK_LINE" elapsed_s) '
                     '$(numf "$CK_LINE" tok_s) $(calc "((20 / 43.76 > 3) ? 20 / 43.76 : 3) + 0.5")"',
                     env={"CK_LINE": line})
        self.assertEqual((rc, out), (0, "177 3.336 43.76 3.500"))


# MiniMax-M2's synthetic T0 as the node streams it: control characters JSON-escaped, C1 controls
# and Latin-1 letters as raw UTF-8 (serde_json escapes only < 0x20).
T0_TEXT = "\u0000'''''\u001dH'\u0097e£êHH\u008eÔH\u008e<ù'\u001dó"


def sse(text):
    frame = {"id": "c", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
    end = {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
           "usage": {"completion_tokens": 24}}
    return ("data: " + json.dumps(frame, ensure_ascii=False) + "\n\ndata: "
            + json.dumps(end) + "\n\ndata: [DONE]\n\n").encode("utf-8")


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class T0Compare(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="icc-t0-"))
        for n in ("a", "b"):
            (self.d / f"{n}.raw").write_bytes(sse(T0_TEXT))
            rc, _ = sh(f'py parse "{self.d}/{n}.raw" 1 "{self.d}/{n}.json"')
            self.assertEqual(rc, 0)
        self.assertEqual(json.loads((self.d / "a.json").read_text())["text"], T0_TEXT)

    def tearDown(self):
        shutil.rmtree(self.d)

    def win(self):
        """A python that prints as Windows Python does to a pipe: cp1252, which has no U+0097 or
        U+008E (the box's traceback: 'charmap' codec can't encode character '\\x97'). -I ignores
        PYTHONIOENCODING, so the wrapper drops it."""
        w = self.d / "py-cp1252"
        w.write_text('#!/bin/sh\n[ "$1" = -I ] && shift\n'
                     f'PYTHONIOENCODING=cp1252 exec "{sys.executable}" "$@"\n')
        w.chmod(0o755)
        return str(w)

    def test_old_check_fails_identical_answers(self):
        rc, _ = sh(f'py same "{self.d}/a.json" "{self.d}/b.json" && '
                   f'[ -n "$(py get "{self.d}/b.json" text)" ]', py=self.win())
        print(f"old T0 check on identical control-byte answers (cp1252): exit {rc}")
        self.assertNotEqual(rc, 0)

    def test_t0_same_passes_identical_answers(self):
        for name, py in (("cp1252", self.win()), ("utf-8", sys.executable)):
            rc, _ = sh(f't0_same "{self.d}/a.json" "{self.d}/b.json"', py=py)
            print(f"t0_same on identical control-byte answers ({name}): exit {rc}")
            self.assertEqual(rc, 0)

    def test_t0_same_still_rejects_a_difference_and_empty(self):
        (self.d / "c.raw").write_bytes(sse(T0_TEXT[:-1] + "x"))
        sh(f'py parse "{self.d}/c.raw" 1 "{self.d}/c.json"')
        self.assertNotEqual(sh(f't0_same "{self.d}/a.json" "{self.d}/c.json"', py=self.win())[0], 0)
        (self.d / "e.raw").write_bytes(sse(""))
        (self.d / "f.raw").write_bytes(sse(""))
        sh(f'py parse "{self.d}/e.raw" 1 "{self.d}/e.json"; py parse "{self.d}/f.raw" 1 "{self.d}/f.json"')
        self.assertNotEqual(sh(f't0_same "{self.d}/e.json" "{self.d}/f.json"')[0], 0)

    def test_a_nul_only_answer_is_not_empty(self):
        for n in ("g", "h"):
            (self.d / f"{n}.raw").write_bytes(sse("\u0000"))
            sh(f'py parse "{self.d}/{n}.raw" 1 "{self.d}/{n}.json"')
        self.assertEqual(sh(f't0_same "{self.d}/g.json" "{self.d}/h.json"')[0], 0)

    def test_parse_keeps_unicode_line_breaks_inside_a_frame(self):
        # serde_json leaves U+0085 and U+2028 raw; str.splitlines() cut the frame in two (F22).
        text = "a\u0085b\u2028c\u2029d\x1ce\x0bf\x0cg"
        (self.d / "u.raw").write_bytes(sse(text).replace(b"\n", b"\r\n"))
        sh(f'py parse "{self.d}/u.raw" 1 "{self.d}/u.json"')
        r = json.loads((self.d / "u.json").read_text())
        self.assertEqual((r["text"], r["frames"], r["done"]), (text, 2, True))


if __name__ == "__main__":
    unittest.main()
