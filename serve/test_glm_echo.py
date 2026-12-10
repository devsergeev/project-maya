"""serve/test_glm_echo.py - Project Maya: GLM's near-copy echo rule (loop_guard's ECHO_*) and the storm detector's
Unicode words.

GLM-5.3's thinking, once stuck, goes round in near-copies: sentence after sentence a slight variation of what was
written one or two cycles ago - in Russian ("Хм, подождите! Хм, может быть ...", 10.12: 40-170 of them in one
answer, whole thinking budgets burned, content empty) and in English ("ARGH!!! STOP!!! OK - noted: ..." once a
sentence).  The copies drift - a word slips out, another comes in, a typo comes and goes - so no exact token-level
period (LoopDetector) and no single repeated word (StormDetector, whose 90%-of-window rule a "Хм" at ~5% of the
words cannot meet) names them.  The rule: a sentence is a copy when its word-bigram set meets an older one's (at
least 2 counted sentences older) at Jaccard >= 0.7, and half the last eight counted sentences are copies.  Healthy
thinking never fires (calibrated on the 10.12 logs: 16 storms, 11 healthy thinkings).  The words of a storm are
letters in any script now: "подождите" storms like "hmm".

    python -m pytest serve/test_glm_echo.py -q
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import loop_guard as LG  # noqa: E402
from serve.server import Service  # noqa: E402

GLM = {"window": LG.GLM_STORM_WORDS, "reps": LG.GLM_STORM_REPS, "close_after": LG.GLM_STORM_CLOSE, "echo": True}

CYCLE = ("Хм, подождите! Хм, а может быть в исходнике нога есть, и я неправильно читаю колонки чушки: может быть, "
         "чашка это нога плюс закругление плюс полки, и нога от нижнего левого конца чушки вверх-право, и след ноги "
         "виден на промежуточных колоннах, но я не заметил из-за порога? Хм, нет.")
CYCLED = ("Хм, так, подождите! Хм, может быть, я должен принять форму исходника как есть и правку пользователя как "
          "описание исправления нарисованной ноги в коде: форма Я в коде должна быть исправлена на форму исходника, "
          "и нога в коде крутая слева должна быть заменена на наклонную прямую от нижнего левого угла ячейки "
          "вверх-право с закруглением выше. Хм, и в исходнике такая форма тоже есть, но я не заметил её из-за "
          "размытия JPEG? Хм, нет.")
PRODUCTIVE = ("Так, форма Я передо мной: правая стойка во всю высоту, верхняя полка, нижняя на двух третях, и нога "
              "слева. Проверяю наклон ноги по колоннам исходника: линия от левого конца нижней стороны через точки "
              "x917 продолжается в верхний правый угол ячейки, значит комментарий в коде верен, а путь ноги надо "
              "переписать по нему и оставить скругление радиусом одна десятая высоты над ногой.")
PARAGRAPHS = (
    "Так, форма Я передо мной: правая стойка во всю высоту, верхняя полка, нижняя на двух третях, и нога слева. "
    "Комментарий в коде описывает наклонную ногу, а путь ведёт почти вертикально, значит путь надо переписать.",
    "Считаю наклон по колоннам исходника: след ноги идёт от нижнего левого угла ячейки вверх вправо, и прямая через "
    "крайние точки чёрного поднимается к верхнему правому углу, так что продолжение проходит через угол.",
    "Скругление выше ноги радиусом одна десятая высоты: рисую дугу от конца наклонной прямой до левой стороны "
    "стойки, центр дуги на высоте конца прямой, и дуга выпуклостью наружу ячейки.",
    "Теперь правка кода: путь ноги становится отрезком от нуля единицы до точки пересечения с нижней стороной, и "
    "после него идёт дуга скругления; запускаю рендер буквы и сравниваю с исходником по колоннам.",
    "Сравнение по колоннам: чёрные пиксели совпадают со стойкой и полками, наклонная прямая попадает в след ноги в "
    "пределах пикселя, значит форма готова и можно переходить к следующей букве алфавита.",
)


def feed_text(det, text):
    """The text as the engine's pieces: one word or mark a token, as Detokenizer's push hands it over."""
    hit = None
    for piece in text.split(" "):
        hit = det.feed(piece + " ") or hit
    return det.flush() or hit


def loop_text(cycles=6):
    """The 10.12 storm's shape: two long paragraphs that keep coming back with small drift between them."""
    parts = []
    for k in range(cycles):
        parts.append(CYCLE if k % 2 == 0 else CYCLED)
        parts.append("Хм, так, подождите! Хм, если её продлить, диагональ приходит в верхний правый угол ячейки,"
                     "значит нога наклонная, и путь в коде от (0, 0.55) до (0.04, 1) ей не соответствует, и надо "
                     f"переписать по комментарию, шаг {k}. Хм, нет.")
    return " ".join(parts)


class EchoDetector(unittest.TestCase):
    """EchoDetector's thresholds: the storms fire, the healthy style does not."""

    def test_a_drifting_loop_fires(self):
        self.assertIsNotNone(feed_text(LG.EchoDetector(), loop_text()))

    def test_a_tight_english_loop_fires(self):
        # (once a sentence, word for word: the copies are one and two counted sentences back)
        unit = ("ARGH!!! STOP!!! OK - noted: the diagonal's line extended goes through the top-right corner of the "
                "cell - hmm.")
        self.assertIsNotNone(feed_text(LG.EchoDetector(), " ".join([unit] * 8)))

    def test_healthy_thinking_never_fires(self):
        # (five different paragraphs of real work, once each: a re-phrased repeat or two stay sparse)
        self.assertIsNone(feed_text(LG.EchoDetector(), " ".join(PARAGRAPHS) + " " + PRODUCTIVE))

    def test_short_and_listing_sentences_do_not_count(self):
        # (only "Хм, нет." ticks and a long unpunctuated listing: nothing counted, nothing fires)
        det = LG.EchoDetector()
        self.assertIsNone(feed_text(det, " ".join(["Хм, нет."] * 40)))
        self.assertIsNone(feed_text(det, " ".join(["x_%d = data[%d] * scale + offset_value" % (i, i)
                                                   for i in range(60)])))

    def test_the_second_echo_within_the_span_closes(self):
        det = LG.EchoDetector()
        closes = []
        for _ in range(3):
            hit = feed_text(det, loop_text(cycles=4))
            if hit is not None:
                closes.append(hit.close)
            det.clear()                             # (the next cycle's echo counts from here)
        self.assertEqual(closes[0], False)
        self.assertTrue(any(closes))

    def test_feed_equals_whole_text(self):
        # (token by token and one whole piece: the same echoes at the same sentences)
        a, b = LG.EchoDetector(), LG.EchoDetector()
        text = loop_text()
        self.assertIsNotNone(feed_text(a, text))
        self.assertIsNotNone(b.feed(text))


class StormUnicode(unittest.TestCase):
    """StormDetector's words are letters in any script now."""

    def test_a_cyrillic_storm_fires(self):
        self.assertIsNotNone(feed_text(LG.StormDetector(), " ".join(["подождите"] * 40)))

    def test_a_cyrillic_burst_does_not_fire(self):
        self.assertIsNone(feed_text(LG.StormDetector(), " ".join(["Хм", "нет"] * 2 + ["работаю", "дальше"])))

    def test_the_glm_window_reads_cyrillic(self):
        det = LG.StormDetector(**{"window": LG.GLM_STORM_WORDS, "reps": LG.GLM_STORM_REPS,
                                  "close_after": LG.GLM_STORM_CLOSE})
        text = " ".join(PRODUCTIVE.split()[:20] + ["хм"] * 180)
        self.assertIsNotNone(feed_text(det, text))


class GlmGuardPolicy(unittest.TestCase):
    """ToolSafeGuard with GLM's storm parameters and the echo: the storms are caught, the style is not."""

    THINK_END = 1000

    def guard(self, storms=None):
        ids = {}

        def piece(t):
            return ids.get(t, "")

        return LG.ToolSafeGuard(self.THINK_END, True, piece=piece, storms=GLM if storms is None else storms), ids

    def push_all(self, text, storms=None):
        """The actions a whole word stream produces (each word its own token)."""
        guard, ids = self.guard(storms=storms)
        produced, acts = [], []
        for i, w in enumerate(text.split(" ")):
            ids[i] = w + " "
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

    def test_the_incident_loop_is_penalised_then_closed(self):
        acts, guard = self.push_all(loop_text(cycles=8))
        kinds = [a.kind for a in acts]
        self.assertIn(LG.CLOSE_THINKING, kinds)
        self.assertEqual(kinds[0], LG.PENALTY)
        self.assertTrue(all(a.echo and a.where == "thinking" and a.drop == 0 for a in acts))
        self.assertFalse(guard.in_think)                # (the thinking is closed: the answer follows)

    def test_healthy_thinking_never_fires(self):
        acts, _ = self.push_all(" ".join(PARAGRAPHS) + " " + PRODUCTIVE)
        self.assertEqual(acts, [])

    def test_off_without_the_echo_key(self):
        storms = {"window": LG.GLM_STORM_WORDS, "reps": LG.GLM_STORM_REPS, "close_after": LG.GLM_STORM_CLOSE}
        guard, _ = self.guard(storms=storms)
        self.assertIsNone(guard.echo)
        acts, _ = self.push_all(loop_text(cycles=8), storms=storms)
        self.assertEqual([a.kind for a in acts if a.echo], [])

    def test_an_echo_describes_itself(self):
        acts, _ = self.push_all(loop_text(cycles=8))
        self.assertIn("sentences near-copies", acts[0].describe())


class StormParams(unittest.TestCase):
    """The server's per-engine parameters (Service._storm_params): GLM's carries the echo."""

    def params_for(self, kind):
        svc = Service.__new__(Service)
        svc.engine = type("Engine", (), {"info": {"engine_kind": kind}})()
        return svc._storm_params()

    def test_glm_gets_the_echo(self):
        self.assertEqual(self.params_for("glm-fast"), GLM)

    def test_qwen4_gets_its_own_defaults(self):
        self.assertEqual(self.params_for("qwen4moe"), {})

    def test_nobody_else_gets_storms(self):
        self.assertFalse(self.params_for("ds41"))
        self.assertFalse(self.params_for("mm31"))


if __name__ == "__main__":
    unittest.main()
