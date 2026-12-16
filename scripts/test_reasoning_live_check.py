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
    """Returns one fixed chat reply, as a real (templated) model would."""

    mock = False

    def __init__(self, usage):
        self.usage = usage

    def chat(self, extra=None, messages=None):
        return {
            "choices": [{"message": {"role": "assistant", "content": "the answer"}}],
            "usage": self.usage,
        }


class FakeMock:
    """The mock engine: a split reply, `split_off` when a switch is sent."""

    mock = True

    def __init__(self, split_off):
        self.split_off = split_off

    def chat(self, extra=None, messages=None):
        if extra and not self.split_off:
            m, details = {"content": "<think> plan more </think> the answer"}, {}
        else:
            m, details = {"reasoning_content": " plan more ", "content": " the answer"}, {
                "reasoning_tokens": 4}
        return {"choices": [{"message": dict(m, role="assistant")}], "usage": usage(details)}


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



class ThinkingOffMock(unittest.TestCase):
    # A model with no chat template always thinks, so a switch keeps the split.
    def test_accepts_split_kept(self):
        rlc.thinking_off(FakeMock(split_off=True), {"reasoning": {"effort": "none"}})

    def test_rejects_split_stopped(self):
        with self.assertRaises(rlc.Fail):
            rlc.thinking_off(FakeMock(split_off=False), {"reasoning": {"effort": "none"}})


if __name__ == "__main__":
    unittest.main()
