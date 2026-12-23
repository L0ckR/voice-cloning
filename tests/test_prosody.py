"""Synthetic fixtures only. No private text or speaker data required."""

import importlib.util
import unittest

from recipe import annotations as a


class AnnotationTests(unittest.TestCase):
    def test_timing_and_gaps(self):
        grid = {
            "01": [
                {
                    "start": 0.1,
                    "end": 0.4,
                    "expected": 2,
                    "peak": 2,
                    "vowels": [[0.14, 0.2], [0.24, 0.3]],
                }
            ]
        }
        tiers, rows = a.build(["Вода́."], ["vɐˈda"], grid, [1.0])
        self.assertEqual(len(tiers["Vowels target"]), 2)
        self.assertEqual(rows[0][1:5], (1.1, 1.4, "Вода́", "vɐˈda"))
        self.assertIn('"IntervalTier"', a.textgrid(tiers, 2))
        self.assertEqual(
            list(a.intervals(tiers["Words"], 2)),
            [(0.0, 1.1, ""), (1.1, 1.4, "Вода́"), (1.4, 2, "")],
        )
        with self.assertRaises(ValueError):
            a.build(["Вода́."], ["a b"], grid, [1.0])
        with self.assertRaises(ValueError):
            a.textgrid(tiers, 1.2)

    def test_rejects_overlap(self):
        with self.assertRaises(ValueError):
            list(a.intervals([(0, 0.5, "a"), (0.48, 0.6, "b")], 1))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "use the audio environment")
    def test_conservative_selection(self):
        from recipe import choose_pitch as choice

        word = {"expected": 1, "peak": 1}
        self.assertEqual(choice.score([word], [[1, 0.5]], 0.01, 0.99), (1, -0.5))
        self.assertIsNone(choice.score([word], [[1, 0.5]], -0.01, 0.99))
        self.assertIsNone(choice.score([word], [[1, 0.5]], 0.01, 0.97))
        self.assertIsNone(choice.score([word], [[1, 1.2]], 0.01, 0.99))
        self.assertIsNone(choice.score([word], [[1, 0.5]], float("nan"), 0.99))
        self.assertIsNone(
            choice.score([{"expected": 2, "peak": 1}], [[1, 0.5]], 0.01, 0.99)
        )


@unittest.skipUnless(
    importlib.util.find_spec("parselmouth"), "use the audio environment"
)
class ContourTests(unittest.TestCase):
    def test_question_and_statement(self):
        from recipe import contour

        spans = list(contour.regions("Что э́то? Тут вода́. Есть ли лёд?"))
        self.assertEqual([x[2] for x in spans], ["wh", "statement", "polar"])
        self.assertEqual([x[:2] for x in spans], [(0, 1), (2, 3), (4, 6)])

    def test_voice_and_silence(self):
        import numpy as np

        from recipe import contour

        sr = 24000
        y = np.sin(2 * np.pi * 215 * np.arange(sr) / sr) * 0.2
        y[:2400] = 0
        y[-2400:] = 0
        goal = np.linspace(2, -2, contour.SIZE)
        bank = [
            {
                "shape": goal,
                "kind": "statement",
                "level": 0,
                "span": 6,
                "syllables": 3,
                "duration": 0.8,
            }
        ]
        out, scores = contour.edit(
            y, sr, "Молоко́.", [{"start": 0.1, "end": 0.9}], bank, strength=0.75
        )
        self.assertEqual(out.shape, y.shape)
        np.testing.assert_array_equal(out[:2300], y[:2300])
        np.testing.assert_array_equal(out[-2300:], y[-2300:])
        self.assertLess(scores[0][1], scores[0][0])
        with self.assertRaises(ValueError):
            contour.edit(y, sr, "Молоко́.", [], bank)
