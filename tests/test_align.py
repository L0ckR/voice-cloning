"""Synthetic CTC emissions and tones. No model or real recording required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("numpy"):
    import numpy as np

    from recipe import align
else:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class AlignmentTests(unittest.TestCase):
    def test_normalization_and_offsets(self):
        sequence, marked = align.parse("И ёжик,   со-сна́ми! У до́ма.")
        self.assertEqual(sequence, "и|ежик|со|снами|у|дома")
        self.assertEqual(marked, [(1, [2, 4], 1), (3, [12, 14], 1), (5, [19, 21], 1)])
        self.assertEqual(align.parse("Вода́. Лето. Ещё́.")[1][-1][2], 2)
        self.assertEqual(align.parse("Но́га́")[1], [])

    def test_viterbi_repeated_letters_and_impossible_paths(self):
        path = [0, 1, 1, 0, 1, 2, 0]
        logp = np.full((len(path), 3), -10.0)
        logp[np.arange(len(path)), path] = 0.0
        logp[1, 1] = -0.5
        peaks = align.ctc_peaks(logp, [1, 1, 2])
        np.testing.assert_array_equal(peaks, [2, 4, 5])
        self.assertIsNone(align.ctc_peaks(logp[:3], [1, 1, 2]))
        self.assertIsNone(align.ctc_peaks(logp, []))

    def test_prominence_and_abstention(self):
        # Six characters, including the separator, with a louder last vowel.
        labels = [1, 2, 3, 4, 5, 6]
        logp = np.full((45, 7), -20.0)
        logp[:, 0] = 0
        peaks = [5, 9, 15, 20, 25, 30]
        logp[peaks, 0] = -20
        logp[peaks, labels] = 0
        time = np.arange(align.RATE) / align.RATE
        y = 0.1 * np.sin(2 * np.pi * 200 * time)
        y[time >= 0.54] *= 3
        _, marked = align.parse("И вода́")
        hit = align.score(y, logp, labels, marked)
        self.assertEqual(hit["hit"], 1)
        self.assertEqual(hit["words"][0]["peak"], 2)
        self.assertEqual(hit["words"][0]["index"], 1)
        self.assertEqual(
            align.score(y, logp, labels, align.parse("И во́да")[1])["miss"], 1
        )
        logp[30, 6] = -8
        logp[30, 0] = 0
        uncertain = align.score(y, logp, labels, marked)
        self.assertEqual(uncertain["unclear"], 1)
        self.assertIsNone(uncertain["words"][0]["peak"])

    def test_cli_partial_folders_and_private_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / "marked.txt"
            text.write_text("Вода́\n\nЗи́ма", encoding="utf-8-sig")
            for name, key in [("a", "02"), ("b", "01")]:
                (root / name).mkdir()
                (root / name / f"{key}.wav").touch()
            report = root / "report.json"
            args = ["align", "--text", text, "--out", report, root / "a", root / "b"]

            def dummy(y, line):
                return align.score(y, np.empty((0, 3)), [1], align.parse(line)[1])

            with (
                patch("sys.argv", list(map(str, args))),
                patch.object(align, "load_model", return_value=dummy),
                patch.object(align, "audio", return_value=np.zeros(1)),
            ):
                align.main()
            data = json.loads(report.read_bytes())
            self.assertEqual(set(data["a"]), {"02"})
            self.assertEqual(set(data["b"]), {"01"})
            self.assertEqual(data["a"]["02"]["words"][0]["expected"], 1)
            self.assertEqual(data["b"]["01"]["words"][0]["expected"], 2)
            decoded = json.dumps(data, ensure_ascii=False)
            self.assertNotIn(str(root), decoded)
            self.assertNotIn("Вода", decoded)


if __name__ == "__main__":
    unittest.main()
