"""Offline regression checks. Fixtures are synthetic and never use a real chat."""

import json
import tempfile
import unittest
from pathlib import Path

from recipe import prepare, voice


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "chat"
        self.folder.mkdir()
        (self.folder / "sample.ogg").write_bytes(b"fixture")
        (self.folder.parent / "outside.ogg").write_bytes(b"outside")
        self.path = self.folder / "result.json"

    def export(self, messages):
        self.path.write_text(
            json.dumps({"type": "personal_chat", "id": 1, "messages": messages}),
            encoding="utf-8-sig",
        )

    def test_only_local_incoming_originals(self):
        msg = {
            "from_id": "user1",
            "file": "sample.ogg",
            "media_type": "voice_message",
            "duration_seconds": 5,
        }
        self.export(
            [
                msg,
                dict(msg, from_id="user2"),
                dict(msg, forwarded_from=None),
                dict(msg, forwarded_from_id="x"),
                dict(msg, media_type="video_message"),
                dict(msg, file="../outside.ogg"),
                dict(msg, file=r"..\outside.ogg"),
                dict(msg, file="//server/share/sample.ogg"),
                dict(msg, file="missing.ogg"),
            ]
        )
        _, rows = voice.candidates(self.path)
        self.assertEqual(rows, [(5, (self.folder / "sample.ogg").resolve())])

    def test_changed_export(self):
        f = self.folder / "sample.ogg"
        rank = [(5.0, f)]
        before = voice.fingerprint(rank)
        f.write_bytes(b"changed")
        self.assertNotEqual(before, voice.fingerprint(rank))

    def test_split_only_at_silence(self):
        spans = [
            {"start": 0, "end": 5 * prepare.RATE},
            {"start": 6 * prepare.RATE, "end": 9 * prepare.RATE},
            {"start": 10 * prepare.RATE, "end": 18 * prepare.RATE},
        ]
        result = list(prepare.regions(spans))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][1], spans[1]["end"])
        self.assertEqual(result[1][0], spans[2]["start"])


if __name__ == "__main__":
    unittest.main()
