"""Synthetic F0 and local edit tests. Run in the audio analysis environment."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("parselmouth"), "use the analysis environment"
)
class PitchTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        from recipe.pitch import shift

        self.shift = shift
        self.sr = 24000
        self.y = (0.25 * np.sin(2 * np.pi * 200 * np.arange(self.sr) / self.sr)).astype(
            np.float32
        )

    def test_up_down_and_limit(self):
        import numpy as np
        import parselmouth as pm

        for correction in (1.3, -1.6, 8.0, -8.0):
            with self.subTest(correction=correction):
                y = self.shift(
                    self.y,
                    self.sr,
                    [0.1, 0.2, 0.8, 0.9],
                    [0, correction, correction, 0],
                )
                self.assertEqual(y.shape, self.y.shape)
                self.assertEqual(y.dtype, np.float32)
                np.testing.assert_array_equal(y[:2400], self.y[:2400])
                np.testing.assert_array_equal(y[-2400:], self.y[-2400:])
                hz = (
                    pm.Sound(y[7200:16800], self.sr)
                    .to_pitch()
                    .selected_array["frequency"]
                )
                measured = 12 * np.log2(np.median(hz) / 200)
                self.assertAlmostEqual(
                    measured, np.clip(correction, -2.2, 2.2), delta=0.1
                )
                self.assertLess(np.max(np.abs(np.diff(y))), 0.04)

    def test_inactive_and_unvoiced(self):
        import numpy as np

        data = self.y.copy()
        data[9000:15000] = np.random.default_rng(42).normal(0, 0.01, 6000)
        changed = self.shift(data, self.sr, [0, 0.9], [1, 1])
        np.testing.assert_array_equal(data[9600:14400], changed[9600:14400])
        np.testing.assert_array_equal(self.shift(data, self.sr, [0, 1], [0, 0]), data)
        silence = np.zeros_like(data)
        np.testing.assert_array_equal(
            self.shift(silence, self.sr, [0, 1], [1, 1]), silence
        )
        with self.assertRaises(ValueError):
            self.shift(data, self.sr, [0, 0], [1, 1])


if __name__ == "__main__":
    unittest.main()
