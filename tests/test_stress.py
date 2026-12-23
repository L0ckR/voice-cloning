"""Synthetic vowel-like tones for the prominence heuristic."""

import importlib.util
import json
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np

    from recipe.stress import estimate
else:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class StressTests(unittest.TestCase):
    sr = 16000

    def setUp(self):
        self.y = 0.1 * np.sin(2 * np.pi * 200 * np.arange(self.sr) / self.sr)
        self.spans = [(0.1, 0.2), (0.4, 0.5), (0.7, 0.8)]

    def test_longer_nucleus(self):
        self.spans[1] = (0.4, 0.56)
        result = estimate(self.y, self.sr, self.spans)
        self.assertEqual(result["peak"], 2)
        self.assertGreater(result["margin"], 0.2)
        scores = sorted(result["scores"])
        self.assertAlmostEqual(result["margin"], scores[-1] - scores[-2])
        json.dumps(result, allow_nan=False)

    def test_level_and_global_gain(self):
        self.y[: self.sr // 4] *= 2
        result = estimate(self.y, self.sr, self.spans)
        self.assertEqual(result["peak"], 1)
        quieter = estimate(self.y / 10, self.sr, self.spans)
        np.testing.assert_allclose(result["scores"], quieter["scores"], atol=1e-8)

    def test_pitch_is_a_weak_cue(self):
        n = self.sr // 2
        self.y[n:] = 0.1 * np.sin(2 * np.pi * 250 * np.arange(n) / self.sr)
        result = estimate(self.y, self.sr, self.spans)
        self.assertEqual(result["peak"], 3)
        self.assertLess(result["margin"], 0.15)
        self.spans[0] = (0.1, 0.28)
        self.assertEqual(estimate(self.y, self.sr, self.spans)["peak"], 1)

    def test_ties_and_singletons(self):
        result = estimate(self.y, self.sr, self.spans)
        self.assertIsNone(result["peak"])
        single = estimate(self.y, self.sr, [(0.15, 0.17)])
        self.assertEqual(single["peak"], 1)
        self.assertEqual(single["margin"], 0)

    def test_incomplete_or_unusable_alignment(self):
        for intervals in [
            [],
            [None, (0.4, 0.5)],
            [(0.2, 0.25), (np.nan, 0.5)],
            [(0.2, 0.25), (0.24, 0.3)],
            [(0.2, 0.25), (0.4, 0.4)],
            [(0.2, 0.25), (0.9, 1.2)],
        ]:
            with self.subTest(intervals=intervals):
                result = estimate(self.y, self.sr, intervals)
                self.assertIsNone(result["peak"])
                self.assertEqual(len(result["scores"]), len(intervals))
                self.assertEqual(result["margin"], 0)
                json.dumps(result, allow_nan=False)

    def test_missing_audio(self):
        for fill in [0, np.nan]:
            self.y[: self.sr // 4] = fill
            result = estimate(self.y, self.sr, self.spans)
            self.assertIsNone(result["peak"])
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
