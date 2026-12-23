"""Clean local transcripts using three decoders. Preserve the existing split."""

import gzip
import json
import re
from collections import Counter
from difflib import SequenceMatcher

if __package__:
    from . import prepare, voice
    from .verify import key
else:
    import prepare
    import voice
    from verify import key

WORD = re.compile("[а-яё]+", re.IGNORECASE)
VOWELS = "аоуыэиеёюя"
ACUTE = "\u0301"


def dictionaries():
    from huggingface_hub import hf_hub_download

    def load(name):
        p = hf_hub_download(
            "ruaccent/accentuator", f"dictionary/{name}.json.gz", local_files_only=True
        )
        with gzip.open(p, "rt", encoding="utf-8") as file:
            return json.load(file)

    return load("yo_words"), load("yo_homographs"), load("accents"), load("omographs")


def spelling(text, lex, mark=False):
    """Accent only unambiguous forms. Never infer the meaning of a homograph."""
    yo, ambiguous, accents, variants = lex

    def convert(match):
        w = match[0]
        lower = w.lower()
        if lower not in ambiguous and lower in yo:
            fix = yo[lower]
            if fix.replace("ё", "е") == lower:
                w = "".join(
                    new.upper() if old.isupper() else new for old, new in zip(w, fix)
                )
        lower = w.lower()
        if not mark or lower in variants or lower in ambiguous or "ё" in lower:
            return w
        if sum(c in VOWELS for c in lower) < 2:
            return w
        pattern = accents.get(lower, "")
        i = pattern.find("+")
        if (
            i < 0
            or i >= len(w)
            or pattern.replace("+", "") != lower
            or lower[i] not in VOWELS
        ):
            return w
        return w[: i + 1] + ACUTE + w[i + 1 :]

    return WORD.sub(convert, text)


def edits(original, other):
    mapper = SequenceMatcher(None, original, other, autojunk=False)
    return {
        (i, j): other[a:b] for tag, i, j, a, b in mapper.get_opcodes() if tag != "equal"
    }


def agreement(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def repair(text, small, giga, stats):
    """Use exact two-against-one lexical edits with unchanged surrounding context."""
    base = voice.words(text)
    if not base or len(base) != len(list(WORD.finditer(text))):
        return None
    other = voice.words(small)
    third = voice.words(giga["text"])
    c = edits(base, other)
    d = edits(base, third)
    matches = list(WORD.finditer(text))
    changes = []
    for (i, j), new in c.items():
        if d.get((i, j)) != new or max(len(new), j - i) > 2:
            continue
        if any(not WORD.fullmatch(w) for w in new):
            continue
        # Avoid deleting fillers, repeated words, boundaries or punctuation.
        if not new or i == j:
            continue
        left, right = matches[i].start(), matches[j - 1].end()
        if re.search(r"[^\sа-яё]", text[left:right], re.IGNORECASE):
            continue
        replacement = " ".join(new)
        if text[left].isupper():
            replacement = replacement.capitalize()
        changes.append((left, right, replacement))
    for left, right, replacement in sorted(changes, reverse=True):
        text = text[:left] + replacement + text[right:]
    tokens = voice.words(text)
    # Every remaining discrepancy must have support from at least one other ASR.
    weak = set()
    for idx, alt in enumerate((other, third)):
        paired = SequenceMatcher(None, tokens, alt, autojunk=False)
        missed = {
            i
            for tag, a, b, _, _ in paired.get_opcodes()
            if tag != "equal"
            for i in range(a, b)
        }
        if idx == 0:
            weak = missed
        else:
            weak &= missed
    if weak:
        return None
    a, b = "".join(tokens), "".join(third)
    if (
        agreement(a, b) < 0.936
        or agreement(tokens, third) < 0.79
        or agreement(a, "".join(other)) < 0.905
    ):
        return None
    # Long acoustic gaps inside plain word boundaries can carry phrasing.
    chars = "".join(giga["tokens"])
    timings = giga["times"]
    words = list(WORD.finditer(chars))
    if len(words) != len(third) or len(timings) != len(chars):
        raise ValueError("Check third ASR alignment")
    matches = list(WORD.finditer(text))
    mapped = {}
    for i, j, n in SequenceMatcher(
        None, tokens, third, autojunk=False
    ).get_matching_blocks():
        mapped.update((i + k, j + k) for k in range(n))
    count = 0
    for i in range(len(matches) - 2, -1, -1):
        j = mapped.get(i)
        if j is None or mapped.get(i + 1) != j + 1:
            continue
        end = matches[i].end()
        if not text[end : matches[i + 1].start()].isspace():
            continue
        pause = timings[words[j + 1].start()] - timings[words[j].end() - 1]
        if 0.52 <= pause <= 1.50:
            text = text[:end] + "," + text[end:]
            count += 1
    stats["corrections"] += len(changes)
    stats["pause_commas"] += count
    return text


def run():
    cache = voice.PRIVATE
    giga = {tuple(x["key"]): x for x in prepare.load(cache / "giga.json")}
    small = {
        tuple(key(x)): r["text"]
        for x, r in zip(
            prepare.load(cache / "segments.json"),
            prepare.load(cache / "small.json"),
            strict=True,
        )
    }
    lex = dictionaries()
    summary = {}
    seen = set()
    for split in ("val", "train"):
        original = prepare.load(cache / f"{split}.json")
        out = []
        stats = Counter()
        for m in original:
            ident = tuple(key(m))
            g = giga[ident]
            if (
                not 160 <= g["pitch"] <= 285
                or not 1.8 <= g["span"] <= 16
                or g["voiced"] < 0.28
                or m["sim"] < 0.465
                or m["contrast"] < 20
            ):
                stats["acoustic_exclusions"] += 1
                continue
            edits_count = Counter()
            fixed = repair(m["text"], small[ident], g, edits_count)
            if not fixed:
                stats["text_exclusions"] += 1
                continue
            fixed = spelling(fixed, lex)
            plain = "".join(voice.words(fixed))
            if not plain or plain in seen:
                stats["duplicates"] += 1
                continue
            seen.add(plain)
            stats.update(edits_count)
            stats["restored_yo"] += max(
                0, fixed.lower().count("ё") - m["text"].lower().count("ё")
            )
            stats["updated"] += fixed != m["text"]
            question = "?" in fixed
            # Keep varied contours but avoid a bias toward extreme pitch or noise.
            emphasis = (
                split == "train"
                and m["sim"] >= 0.515
                and 180 <= g["pitch"] <= 255
                and (question or 7.3 <= g["span"] <= 12.5 or g["fall"] < -2.0)
            )
            marked = spelling(fixed, lex, True) if emphasis else fixed
            stats["emphasis"] += int(emphasis)
            stats["accents"] += marked.count(ACUTE)
            stats["questions"] += int(question)
            out.append(dict(m, text=fixed, emphasis=emphasis, marked=marked))
        if not out:
            raise ValueError("No complete examples for this split.")
        stats.update(original=len(original), kept=len(out))
        summary[split] = dict(stats, minutes=round(sum(x["sec"] for x in out) / 60, 2))
        prepare.save(cache / f"refined_{split}.json", out)
        print(split, summary[split])
    prepare.save(voice.WORK / "refined_stats.json", summary)


if __name__ == "__main__":
    run()
