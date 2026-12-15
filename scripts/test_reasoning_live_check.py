"""Offline tests for scripts/reasoning-live-check.py (fake replies, no network).

    python3 -m unittest scripts/test_reasoning_live_check.py
"""

import importlib.util
import os
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reasoning-live-check.py")
_SPEC = importlib.util.spec_from_file_location("reasoning_live_check", _PATH)
rlc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rlc)


class FakeClient:
    """Returns one fixed chat reply; `mock` keeps the `<think>` text check."""

    mock = True

    def __init__(self, usage):
        self.usage = usage

    def chat(self, extra=None, messages=None):
        content = "<think> plan more </think> the answer"
        return {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": self.usage,
        }


def usage(details):
    u = {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
    if details is not None:
        u["completion_tokens_details"] = details
    return u


class ThinkingOff(unittest.TestCase):
    def test_accepts_empty_details(self):
        # Since #200 every usage carries completion_tokens_details, `{}` when
        # nothing is counted.
        rlc.thinking_off(FakeClient(usage({})), {})

    def test_accepts_no_details(self):
        rlc.thinking_off(FakeClient(usage(None)), {})

    def test_rejects_reasoning_tokens(self):
        with self.assertRaises(rlc.Fail):
            rlc.thinking_off(FakeClient(usage({"reasoning_tokens": 3})), {})


if __name__ == "__main__":
    unittest.main()
