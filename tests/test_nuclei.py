"""Vowel timing tests with synthetic tones and CTC probabilities."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("numpy"):
    import numpy as np

    from recipe import nuclei
else:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class NucleiTests(unittest.TestCase):
    def test_positions_match_ctc(self):
        text = "В лёд, и́ — во́ду. Елка!"
        sequence, _ = nuclei.align.parse(text)
        info = list(nuclei.words(text))
        self.assertEqual(
            [sequence[a:b] for a, b, _, _ in info], ["в", "лед", "и", "воду", "елка"]
        )
        self.assertEqual([x[-1] for x in info], [None, 1, 1, 1, None])
        self.assertEqual([len(x[2]) for x in info], [0, 1, 1, 2, 2])

    def test_grid(self):
        time = np.arange(16000) / 16000
        y = 0.1 * np.sin(2 * np.pi * 200 * time)
        y[time >= 0.54] *= 3
        labels = [1, 2, 3, 4, 5, 6]
        logp = np.full((45, 7), -30.0)
        logp[:, 0] = 0
        peaks = [5, 9, 15, 20, 25, 30]
        prob = np.array([0.95, 0.5, 0.8, 0.9, 0.6, 0.9])
        logp[peaks, labels] = np.log(prob)
        logp[peaks, 0] = np.log(1 - prob)
        items = nuclei.grid(y, "К воде́", logp, labels)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["vowels"], [])
        self.assertIsNone(items[0]["peak"])
        self.assertIsNone(items[0]["expected"])
        self.assertAlmostEqual(items[0]["confidence"], 0.95)
        self.assertAlmostEqual(items[1]["confidence"], 0.8)
        self.assertEqual(items[1]["peak"], 2)
        self.assertEqual(items[1]["expected"], 2)
        self.assertGreater(items[1]["margin"], 0.18)
        self.assertLessEqual(items[0]["end"], items[1]["start"])
        a, b = items[1]["vowels"]
        self.assertTrue(
            items[1]["start"] <= a[0] < a[1] <= b[0] < b[1] <= items[1]["end"]
        )
        self.assertEqual(nuclei.grid(y, "К воде́", logp[:4], labels), [])
        json.dumps(items, allow_nan=False)

    def test_skip_missing_and_continue_after_bad_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / "marked.txt"
            text.write_text("Дом\n\nЛес\nЁлка", encoding="utf-8-sig")
            folder = root / "trial"
            folder.mkdir()
            for name in ("01.wav", "03.wav"):
                (folder / name).touch()
            out = root / "grid.json"
            args = ["nuclei", "--text", text, "--out", out, "--device", "cuda", folder]
            with (
                patch("sys.argv", list(map(str, args))),
                patch.object(nuclei, "load_model") as load,
                patch.object(nuclei.align, "audio", side_effect=[ValueError(), 1]),
            ):
                load.return_value.return_value = [{"expected": 1}]
                nuclei.main()
                load.assert_called_once_with("cuda")
                load.return_value.assert_called_once_with(1, "Ёлка")
            self.assertEqual(
                json.loads(out.read_bytes()),
                {"trial": {"01": [], "03": [{"expected": 1}]}},
            )


if __name__ == "__main__":
    unittest.main()
