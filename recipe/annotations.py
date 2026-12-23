"""Build local word, target IPA and vowel tiers for a concatenated WAV."""

import argparse
import csv
import json
import re
import wave
from pathlib import Path


def intervals(items, duration):
    """Cover the whole recording, including empty intervals between words."""
    at = 0.0
    for start, end, value in items:
        if start < at - 1e-6 or end <= start or end > duration + 1e-6:
            raise ValueError("Check timestamps and paragraph offsets")
        if start - at > 1e-6:
            yield at, start, ""
            at = start
        yield at, min(end, duration), value
        at = min(end, duration)
    if at < duration:
        yield at, duration, ""


def build(lines, phonetics, grid, offsets):
    words, ipa, vowels, rows = [], [], [], []
    for i, (line, sounds, offset) in enumerate(
        zip(lines, phonetics, offsets, strict=True), 1
    ):
        script = re.findall(r"[а-яё][а-яё\u0301]*", line, re.IGNORECASE)
        entries = grid[f"{i:02}"]
        for word, sound, entry in zip(script, sounds.split(), entries, strict=True):
            a, b = offset + entry["start"], offset + entry["end"]
            words.append((a, b, word))
            ipa.append((a, b, sound))
            letters = re.findall(r"[аеёиоуыэюя]\u0301?", word.lower())
            for letter, (t0, t1) in zip(letters, entry["vowels"], strict=True):
                vowels.append((offset + t0, offset + t1, letter))
            target, peak = entry["expected"], entry["peak"]
            if not target:
                status = ""
            elif not peak:
                status = "неясно"
            else:
                status = "совпало" if target == peak else "проверить"
            rows.append(
                (
                    i,
                    round(a, 4),
                    round(b, 4),
                    word,
                    sound,
                    target or "",
                    peak or "",
                    status,
                )
            )
    return {"Words": words, "IPA target": ipa, "Vowels target": vowels}, rows


def textgrid(tiers, duration):
    # Praat short text format. Labels describe targets, not measured phonemes.
    parts = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "0",
        f"{duration:.7f}",
        "<exists>",
        str(len(tiers)),
    ]
    for name, tier in tiers.items():
        spans = list(intervals(tier, duration))
        parts.extend(
            ['"IntervalTier"', f'"{name}"', "0", f"{duration:.7f}", str(len(spans))]
        )
        for a, b, word in spans:
            word = word.replace('"', '""')
            parts.extend([f"{a:.7f}", f"{b:.7f}", f'"{word}"'])
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("text", "ipa", "grid", "offsets", "wav"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--take", required=True)
    args = parser.parse_args()

    def lines(path):
        return [
            s for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()
        ]

    grid = json.loads(args.grid.read_text(encoding="utf-8"))[args.take]
    offsets = json.loads(args.offsets.read_text(encoding="utf-8"))
    tiers, rows = build(lines(args.text), lines(args.ipa), grid, offsets)
    with wave.open(str(args.wav), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    outputs = [args.wav.with_suffix(ext) for ext in (".TextGrid", ".tsv")]
    if any(p.exists() for p in outputs):
        parser.error("Choose a WAV without existing annotation files")
    content = textgrid(tiers, duration)
    with outputs[0].open("x", encoding="utf-8") as file:
        file.write(content)
    with outputs[1].open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(
            [
                "Абзац",
                "Начало, с",
                "Конец, с",
                "Слово",
                "Целевая МФА",
                "Ударный слог",
                "Выделенный слог",
                "Проверка",
            ]
        )
        writer.writerows(rows)
    print("Aligned items", len(rows), "vowels", len(tiers["Vowels target"]))


if __name__ == "__main__":
    main()
