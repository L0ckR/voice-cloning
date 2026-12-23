"""Transfer phrasing from private, local training examples to synthetic speech."""

import argparse
import re
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import parselmouth as pm

if __package__:
    from . import prepare, voice
    from .pitch import shift
else:
    import prepare
    import voice
    from pitch import shift

SIZE = 23
VOWELS = "уеыаоэяиюё"


def regions(line):
    """Split only at sentence boundaries, preserving word indices."""
    start = 0
    for m in re.finditer(r"[^.?!…]+[.?!…]*", line):
        s = m[0].strip()
        words = voice.words(s.replace("\u0301", ""))
        if not words:
            continue
        kind = "statement"
        if "?" in s:
            kind = (
                "wh"
                if any(
                    w
                    in {
                        "что",
                        "зачем",
                        "где",
                        "когда",
                        "почему",
                        "как",
                        "кто",
                        "сколько",
                        "куда",
                        "какой",
                    }
                    for w in words[:4]
                )
                else "polar"
            )
        syll = sum(ch in VOWELS for w in words for ch in w)
        yield start, start + len(words) - 1, kind, syll
        start += len(words)


def track(y, sr):
    pitch = pm.Sound(y, sampling_frequency=sr).to_pitch_ac(
        time_step=0.01, pitch_floor=90, pitch_ceiling=500, voicing_threshold=0.5
    )
    freq = pitch.selected_array["frequency"]
    ok = (freq > 0) & np.isfinite(freq)
    t = pitch.xs()[ok]
    semis = 12 * np.log2(freq[ok] / 215)
    # Reject isolated octave errors, preserve intonational movements.
    if len(t) >= 5:
        local = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(semis, 2, mode="edge"), 5),
            axis=1,
        )
        semis = np.where(abs(local - semis) > 7, local, semis)
    return t, semis


def curve(values):
    med = float(np.median(values))
    points = np.linspace(0, len(values) - 1, SIZE)
    radius = max(3, len(values) / 28)
    contour = np.array(
        [
            np.median(values[max(0, round(p - radius)) : round(p + radius) + 1])
            for p in points
        ]
    )
    return np.clip(contour - med, -7, 7), med


def extract(rows, records, giga):
    """Only anonymous contour features leave this function."""
    bank = []
    for m in records:
        if m["sim"] < 0.51:
            continue
        g = giga[(m["id"], m["i"], m["j"])]
        tokens = voice.words(m["text"])
        chars = "".join(g["tokens"])
        aligned = list(re.finditer("[а-яё]+", chars))
        mapping = {}
        for i, j, n in SequenceMatcher(
            None, tokens, voice.words(chars), autojunk=False
        ).get_matching_blocks():
            mapping.update((i + k, j + k) for k in range(n))
        y = prepare.decode(rows, m["id"])[m["i"] : m["j"]]
        times, values = track(y, 16000)
        for start, end, kind, syll in regions(m["text"]):
            if start not in mapping or end not in mapping or syll < 4:
                continue
            t0 = g["times"][aligned[mapping[start]].start()] - 0.055
            t1 = g["times"][aligned[mapping[end]].end() - 1] + 0.085
            ts = values[(times >= t0) & (times <= t1)]
            if len(ts) < 45 or not 1 <= t1 - t0 <= 10:
                continue
            span = float(np.diff(np.percentile(ts, [10, 90]))[0])
            shape, median = curve(ts)
            if not (4.2 <= span <= 11.8 and -2.7 <= median <= 2.9):
                continue
            if np.max(abs(np.diff(shape))) > 7:
                continue
            bank.append(
                {
                    "kind": kind,
                    "syllables": syll,
                    "duration": round(t1 - t0, 3),
                    "span": round(span, 3),
                    "level": round(median, 3),
                    "shape": shape.round(3).tolist(),
                }
            )
    return bank


def build(export):
    rows = voice.export_rows(export)
    train = prepare.load(voice.PRIVATE / "refined_train.json")
    reserved = set(prepare.load(voice.WORK / "holdout.json"))
    reserved.update(r["id"] for r in prepare.load(voice.PRIVATE / "val.json"))
    if any(m["id"] in reserved for m in train):
        raise ValueError("Check data split")
    giga = {tuple(x["key"]): x for x in prepare.load(voice.PRIVATE / "giga.json")}
    bank = extract(rows, train, giga)
    if not bank:
        raise ValueError("Insufficient contours")
    prepare.save(voice.PRIVATE / "intonation.json", bank)
    print(
        "Private contours",
        {k: sum(r["kind"] == k for r in bank) for k in ("statement", "wh", "polar")},
    )


def target(bank, source, kind, syll, duration):
    def score(example):
        gap = (
            0
            if example["kind"] == kind
            else 4
            if "statement" in (kind, example["kind"])
            else 1.6
        )
        shape = np.asarray(example["shape"])
        return (
            gap
            + 0.31 * np.mean(np.abs(shape - source))
            + 0.75 * abs(np.log(example["duration"] / duration))
            + 0.9 * abs(np.log(example["syllables"] / max(1, syll)))
            + 0.15 * abs(example["span"] - 7.5)
            + 0.07 * abs(example["level"])
        )

    return min(bank, key=score)


def edit(y, sr, line, words, bank, strength=0.5, threshold=0.0):
    """Match the pitch trend on voiced time. No duration or formant scaling."""
    if not bank or not 0 < strength <= 1 or not 0 <= threshold < 1.85:
        raise ValueError("Expected valid contour bank, strength and threshold")
    times, f0 = track(y, sr)
    knots = np.arange(0, len(y) / sr, 0.01)
    delta = np.zeros(len(knots))
    phrases = []
    bounds = list(regions(line))
    if not words or not bounds or bounds[-1][1] + 1 != len(words):
        raise ValueError("Timing grid does not match the script")
    for start, end, kind, syll in bounds:
        t0 = words[start]["start"]
        t1 = words[end]["end"]
        mask = (times >= t0) & (times <= t1)
        t = times[mask]
        if len(t) < 22:
            continue
        shape, median = curve(f0[mask])
        donor = target(bank, shape, kind, syll, t1 - t0)
        goal = np.array(donor["shape"])
        # Preserve the source's short-term dynamics. Change its register by at most 0.4 st.
        register = np.clip(0.24 * (donor["level"] - median), -0.4, 0.4)
        offsets = np.clip((goal - shape) * strength + register, -1.85, 1.85)
        indices = np.linspace(0, len(t) - 1, SIZE)
        local = np.interp(knots, np.interp(indices, np.arange(len(t)), t), offsets)
        window = np.clip(np.minimum(knots - t0, t1 - knots) / 0.065, 0, 1)
        delta += window * local
        phrases.append((t0, t1, goal, shape))
    # Smooth control points on a 90 ms window to keep consonants and syllables distinct.
    window = np.hanning(11)
    delta = np.convolve(delta, window / window.sum(), mode="same")
    if threshold:
        delta *= np.clip((np.abs(delta) - threshold) / 0.3, 0, 1)
    z = shift(y, sr, knots, np.clip(delta, -1.85, 1.85))
    if np.max(np.abs(z)) >= 0.999:
        z *= 0.98 / np.max(np.abs(z))
    tnew, new = track(z, sr)
    metrics = []
    for t0, t1, goal, shape in phrases:
        v = new[(tnew >= t0) & (tnew <= t1)]
        if len(v) < 10:
            continue
        after, _ = curve(v)
        metrics.append(
            [float(np.mean(abs(goal - shape))), float(np.mean(abs(goal - after)))]
        )
    return z, metrics


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
            np.float32
        ) / 32768, f.getframerate()


def save_wav(path, y, sr):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(y * 32768).clip(-32768, 32767).astype("<i2").tobytes())


def render(folder, text, grid, out, strength, threshold):
    bank = prepare.load(voice.PRIVATE / "intonation.json")
    lines = [x for x in text.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    alignments = prepare.load(grid)[folder.name]
    out.mkdir(exist_ok=False, parents=True)
    stats = []
    phrases = {}
    for key, words in alignments.items():
        if not re.fullmatch(r"[0-9]{2,}", key) or not 1 <= int(key) <= len(lines):
            raise ValueError("Invalid paragraph number")
        path = folder / (key + ".wav")
        y, sr = read_wav(path)
        edited, metrics = edit(
            y, sr, lines[int(key) - 1], words, bank, strength, threshold
        )
        save_wav(out / path.name, edited, sr)
        stats += metrics
        phrases[key] = metrics
    if not stats:
        raise ValueError("No matching contours")
    print(
        "Phrase count",
        len(stats),
        "mean contour error before and after (semitones)",
        np.mean(stats, axis=0),
    )
    prepare.save(out / "distances.json", stats)
    prepare.save(out / "phrases.json", phrases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    modes.add_parser("extract").add_argument("export", type=Path)
    r = modes.add_parser("apply")
    for name in ("folder", "text", "grid", "out"):
        r.add_argument("--" + name, type=Path, required=True)
    r.add_argument("--strength", type=float, default=0.5)
    r.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Apply only larger changes (semitones)",
    )
    a = p.parse_args()
    if a.mode == "extract":
        build(a.export)
    else:
        if not 0 < a.strength <= 1:
            p.error("strength must be between 0 and 1")
        render(a.folder, a.text, a.grid, a.out, a.strength, a.threshold)
