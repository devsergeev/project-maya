"""serve/test_glm_storms.py - Project Maya: GLM's fragment-storm rule (loop_guard's GLM_STORM_*).

GLM's thinking leans on "hmm" even when it works: bursts of 2-4 inside productive text, up to ~66 in a row in a
stormy stretch that still recovers (09.12: a vision measurement thought that way for 1900 tokens, then fell apart
into "OK - hmm - hmm - ..." for 9000 more - one word at 90%+ of every 200-word window, no exact token-level period
for LoopDetector to see, and too dense with "OK"/"Hmm." inserts for the tight Qwen4 window, which fires on the
healthy style).  The rule: one 2+ letter word 180 of every 200 word tokens, adjacent at least once; the 2nd storm
within STORM_SPAN closes the thinking.  Healthy thinking - even with bursts of 65 - never fires.

    python -m pytest serve/test_glm_storms.py -q
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import loop_guard as LG  # noqa: E402
from serve.server import Service  # noqa: E402

GLM = {"window": LG.GLM_STORM_WORDS, "reps": LG.GLM_STORM_REPS, "close_after": LG.GLM_STORM_CLOSE}
PRODUCTIVE = ("the bowl's top bar sits at the third line and the vertical runs from the cell top to the baseline "
              "which the blue lines mark and the crop is 84 pixels wide so the right side lands at the bbox right")


def pieces(words):
    """The words as the engine's pieces: one token each, a space before it (a piece without one glues the words
    together - "OK" then "hmm" would arrive as one letter run)."""
    return [" " + w for w in words]


def storm_of(text: str, at: int = 1) -> LG.Storm | None:
    """The storm a whole text completes when it is written word by word (each word at token `at`)."""
    det = LG.StormDetector(**GLM)
    hit = None
    for word in text.split():
        hit = det.feed(" " + word, at) or hit
    return det.flush() or hit


class GlmStormDetector(unittest.TestCase):
    """StormDetector at GLM's parameters: what fires, and what healthy "hmm" style must not."""

    def test_a_sustained_storm_fires(self):
        self.assertIsNotNone(storm_of(" ".join(["hmm"] * 300)))

    def test_a_short_burst_does_not_fire(self):
        self.assertIsNone(storm_of(" ".join(["hmm"] * 66)))
        self.assertIsNone(storm_of(" ".join(["hmm"] * 179)))

    def test_the_threshold_is_the_window_share(self):
        # the window holds the last 200 word tokens: 20 content words then 180 hmm's is exactly 180/200 and fires;
        # 179 among them (22 content words, 179 hmm's) does not
        self.assertIsNotNone(storm_of(" ".join(PRODUCTIVE.split()[:20]) + " " + " ".join(["hmm"] * 180)))
        self.assertIsNone(storm_of(" ".join(PRODUCTIVE.split()[:22]) + " " + " ".join(["hmm"] * 179)))

    def test_the_second_storm_within_the_span_closes(self):
        det = LG.StormDetector(**GLM)
        at, closes = 0, []
        for _ in range(2):                              # (300 hmm's, a break of 30, 300 again: 2nd within STORM_SPAN)
            for _ in range(300):
                hit = det.feed(" hmm", at)
                at += 1
                if hit is not None:
                    closes.append(hit.close)
                    break
            at += 30                                    # (the break: separator words would be feeds too)
        self.assertEqual(closes, [False, True])


class GlmGuardPolicy(unittest.TestCase):
    """ToolSafeGuard with GLM's storm parameters: the thinking's storms are caught, the style is not."""

    THINK_END = 1000

    def guard(self, storms=None, thinking=True):
        ids = {}

        def piece(t):
            return ids.get(t, "")

        return LG.ToolSafeGuard(self.THINK_END, thinking, piece=piece, storms=GLM if storms is None else storms), ids

    def push_all(self, words, **kw):
        """The actions a whole word stream produces (each word its own token, as the pieces of " hmm" arrive)."""
        guard, ids = self.guard(**kw)
        produced, acts = [], []
        for i, w in enumerate(words):
            ids[i] = w
            produced.append(i)
            act = guard.push(i, len(produced))
            if act is not None:
                acts.append(act)
                if act.kind == LG.CLOSE_THINKING:
                    produced.append(self.THINK_END)
                guard.resume(produced, act)
        if guard.in_think:                              # (the thinking ends: its last word is a word)
            produced.append(self.THINK_END)
            act = guard.push(self.THINK_END, len(produced))
            if act is not None:
                acts.append(act)
        return acts, guard

    def incident_words(self, productive_paragraphs=6):
        """The 09.12 storm's shape: paragraphs of real work with "hmm" pairs and one burst of ~65 that recovers,
        then paragraphs that are nothing but "OK - hmm - hmm - ... - Hmm." (their bursts run out of the window)."""
        words = []
        for _ in range(productive_paragraphs):
            words += PRODUCTIVE.split()[:20]
            words += ["hmm", "hmm", "hold", "on", "the", "bar", "sits", "hmm", "hmm", "OK"]
            words += ["hmm"] * 65                       # (a stormy stretch that still recovers)
            words += ["Hmm", "OK"]
        first_storm_at = len(words)
        for _ in range(4):                              # (the terminal state: hmm is ~100% of the words)
            words += ["OK"] + ["hmm"] * 130 + ["Hmm"] + ["hmm"] * 65 + ["Hmm"] + ["hmm"] * 65 + ["Hmm"]
        return pieces(words), first_storm_at

    def test_healthy_thinking_with_bursts_never_fires(self):
        words = PRODUCTIVE.split()
        words += ["Hmm", "hmm", "hold", "on", "the", "bowl", "hmm", "hmm", "OK"] * 30
        words += PRODUCTIVE.split()[:30]
        acts, _ = self.push_all(pieces(words))
        self.assertEqual(acts, [])

    def test_productive_bursts_of_65_do_not_fire(self):
        words, first_storm_at = self.incident_words()
        acts, _ = self.push_all(words[:first_storm_at])
        self.assertEqual(acts, [])

    def test_the_incident_storm_is_penalised_then_closed(self):
        words, first_storm_at = self.incident_words()
        acts, guard = self.push_all(words)
        self.assertEqual([a.kind for a in acts], [LG.PENALTY, LG.CLOSE_THINKING])
        self.assertTrue(all(a.storm and a.where == "thinking" and a.drop == 0 for a in acts))
        self.assertGreaterEqual(acts[0].at, first_storm_at)   # (nothing fired in the productive part)
        self.assertFalse(guard.in_think)                      # (the thinking is closed: the answer follows)

    def test_off_for_other_engines(self):
        words, _ = self.incident_words()
        acts, _ = self.push_all(words, storms=False)
        self.assertEqual(acts, [])

    def test_qwen4_defaults_and_dict_form_agree(self):
        for storms in (True, {}):
            acts, _ = self.push_all([" or"] * 12, storms=storms)
            self.assertEqual([a.kind for a in acts], [LG.PENALTY, LG.PENALTY, LG.CLOSE_THINKING], storms)

    def test_a_storm_inside_a_tool_call_is_left_alone(self):
        words = ["<tool_call>"] + pieces(["hmm"] * 300) + ["</tool_call>"] + [" now"]
        acts, _ = self.push_all(words)
        self.assertEqual(acts, [])


class StormParams(unittest.TestCase):
    """The server's per-engine parameters (Service._storm_params): Qwen4's own, GLM's rule, nobody else's."""

    def params_for(self, kind):
        svc = Service.__new__(Service)
        svc.engine = type("Engine", (), {"info": {"engine_kind": kind}})()
        return svc._storm_params()

    def test_qwen4_gets_its_own_defaults(self):
        self.assertEqual(self.params_for("qwen4moe"), {})

    def test_glm_gets_the_long_window(self):
        self.assertEqual(self.params_for("glm-fast"), {**GLM, "echo": True})

    def test_nobody_else_gets_storms(self):
        self.assertFalse(self.params_for("ds41"))
        self.assertFalse(self.params_for("mm31"))

    def test_an_engine_without_info_gets_none(self):
        svc = Service.__new__(Service)
        svc.engine = type("Engine", (), {"info": None})()
        self.assertFalse(svc._storm_params())


if __name__ == "__main__":
    unittest.main()
