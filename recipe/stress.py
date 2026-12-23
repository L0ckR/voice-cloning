"""Screen alternate readings for relative vowel prominence, entirely offline.

Supply one ordered interval per written vowel, in seconds from the start of
the waveform. For spiky CTC outputs use approximate phone boundaries, e.g.
midpoints between adjacent character peaks, trimming intervening pauses.
Keep missing positions as None so the syllable numbers cannot shift.

This heuristic has no lexicon. Phrase accents, final lengthening, vowel
quality and alignment errors can all change the winner. Compare the same
word in different takes and listen to ambiguous cases. The margin measures
separation in arbitrary score units and has no probabilistic interpretation.
"""

import numpy as np


def _pitch(x, sr):
    """Approximate F0 for a short nucleus, ignoring weak periodicity."""
    x = x - x.mean()
    lo, hi = round(sr / 500), min(round(sr / 80), len(x) // 2)
    if hi <= lo + 1 or np.max(np.abs(x)) < 1e-6:
        return np.nan
    # Normalize each lag by the energy of the two overlapping slices.
    energy = np.r_[0.0, np.cumsum(x * x)]
    lag = np.arange(lo - 1, hi + 2)
    denom = np.sqrt(energy[len(x) - lag] * (energy[-1] - energy[lag]))
    ac = np.correlate(x, x, mode="full")[len(x) - 1 + lag] / np.maximum(denom, 1e-12)
    peaks = (ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:])
    # Prefer the shortest period near the strongest periodic peak.
    good = np.flatnonzero(peaks & (ac[1:-1] >= max(0.6, 0.9 * ac[1:-1].max())))
    return sr / (lo + good[0]) if len(good) else np.nan


def estimate(y, sr, vowels):
    """Return one-based peak, top-two score difference and per-vowel scores.

    An incomplete alignment, silent nucleus or unvoiced word yields no peak.
    A single voiced vowel has no competitor and gets a zero margin.
    """
    y = np.asarray(y)
    if y.ndim != 1 or not np.isfinite(sr) or sr < 4000:
        raise ValueError("Expected mono audio and a sampling rate of at least 4 kHz.")
    vowels = list(vowels) if vowels is not None else []
    empty = {"peak": None, "margin": 0.0, "scores": [0.0] * len(vowels)}
    try:
        spans = np.asarray(vowels, dtype=float)
    except (TypeError, ValueError):
        return empty
    if (
        not vowels
        or spans.shape != (len(vowels), 2)
        or not np.isfinite(spans).all()
        or spans[0, 0] < 0
        or spans[-1, 1] > len(y) / sr + 1 / sr
        or np.any(spans[:, 1] <= spans[:, 0])
        or np.any(spans[1:, 0] < spans[:-1, 1])
    ):
        return empty

    levels, pitches = [], []
    for start, end in spans:
        center = round((start + end) * sr / 2)
        # A CTC label may occupy only one frame. Use a short window around
        # its center to retain multiple cycles for the autocorrelation.
        radius = round(0.022 * sr)
        x = y[max(0, center - radius) : center + radius].astype(float)
        if len(x) < 0.02 * sr or not np.isfinite(x).all():
            return empty
        rms = x.std()
        if rms < 1e-5:
            return empty
        levels.append(20 * np.log10(rms))
        pitches.append(_pitch(x, sr))

    voiced = np.isfinite(pitches)
    if not voiced.any() or np.ptp(levels) > 30:
        return empty
    if len(vowels) == 1:
        return {**empty, "peak": 1}

    # Bound durations to reduce the influence of blank frames and long tails.
    # Use a small F0 weight because a question can raise an unstressed vowel.
    duration = np.log2(np.clip(spans[:, 1] - spans[:, 0], 0.04, 0.2))
    length = np.clip(duration - np.median(duration), -1, 1)
    intensity = np.clip((np.asarray(levels) - np.median(levels)) / 8, -1, 1)
    tone = np.zeros(len(vowels))
    if voiced.sum() >= 2:
        semitones = 12 * np.log2(np.asarray(pitches)[voiced])
        tone[voiced] = np.clip((semitones - np.median(semitones)) / 6, -1, 1)
    scores = 0.55 * length + 0.35 * intensity + 0.10 * tone
    runner_up, best = np.argsort(scores)[-2:]
    margin = float(scores[best] - scores[runner_up])
    peak = int(best + 1) if margin > 1e-6 and voiced[best] else None
    return {"peak": peak, "margin": margin if peak else 0.0, "scores": scores.tolist()}
