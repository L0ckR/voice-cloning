"""Synthetic tests for the three-way agreement and accent pass."""

import unittest
from collections import Counter

from recipe.refine import repair, spelling


def recognized(text):
    return {
        "text": text,
        "tokens": list(text),
        "times": [i * 0.04 for i in range(len(text))],
    }


class RefineTests(unittest.TestCase):
    def test_vote_preserves_punctuation(self):
        clean = "корабль прибыл в тихий порт"
        counts = Counter()
        self.assertEqual(
            repair("Корабль прибыл в тихий торт!", clean, recognized(clean), counts),
            "Корабль прибыл в тихий порт!",
        )
        self.assertEqual(counts["corrections"], 1)

    def test_ambiguity_abstains(self):
        self.assertIsNone(
            repair(
                "Этот цвет слишком тёмный.",
                "этот свет слишком темный",
                recognized("этот след слишком темный"),
                Counter(),
            )
        )

    def test_mark_pauses_and_repetitions(self):
        text = "лети лети высоко"
        data = recognized(text)
        i = text.index("в")
        for j in range(i, len(text)):
            data["times"][j] += 0.65
        self.assertEqual(
            repair("Лети лети высоко.", text, data, Counter()), "Лети лети, высоко."
        )

    def test_accent_and_ambiguity(self):
        lex = (
            {"елка": "ёлка", "небо": "нёбо"},
            {"небо": "нёбо"},
            {"замок": "з+амок", "дорога": "дор+ога"},
            {"замок": ["з+амок", "зам+ок"]},
        )
        self.assertEqual(
            spelling("Елка, небо, замок, дорога.", lex), "Ёлка, небо, замок, дорога."
        )
        self.assertEqual(
            spelling("Елка, небо, замок, дорога.", lex, True),
            "Ёлка, небо, замок, доро́га.",
        )
