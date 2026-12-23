"""Small, time-local F0 edits on voiced intervals using Praat PSOLA."""

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

STEP = 0.005
LIMIT = 2.2


def _align(original, synth, start, width):
    """Match the waveform phase over a pitch period before joining signals."""
    left = max(0, start - width)
    right = min(len(synth), start + 2 * width)
    ref = original[start : start + width]
    nearby = synth[left:right]
    energies = np.r_[0.0, np.cumsum(nearby * nearby)]
    energy = energies[width:] - energies[:-width]
    similarity = 2 * np.correlate(nearby, ref) / (energy + np.dot(ref, ref) + 1e-15)
    delays = np.arange(len(similarity)) + left - start
    best = int(np.argmax(similarity - 0.04 * np.abs(delays) / width))
    if similarity[best] < 0.75:
        return None
    return delays[best]


def _splice(output, source, synth, lo, hi, first_period, last_period, sr):
    """Use one phase-matched join at either end. Leave uncertain edits alone."""
    n = hi - lo
    if n < max(round(0.03 * sr), 3 * (first_period + last_period)):
        return
    left = _align(source, synth, lo, first_period)
    right = _align(source, synth, hi - last_period, last_period)
    if left is None or right is None:
        return
    # Taper the small alignment delays to zero, leaving the central F0 untouched.
    index = np.arange(n)
    ramp = min((n - first_period - last_period) // 2, round(0.06 * sr))
    delay = np.zeros(n)
    mix = np.ones(n)
    for offset, width, direction in ((left, first_period, 1), (right, last_period, -1)):
        delay[::direction][:width] = offset
        delay[::direction][width : width + ramp] = (
            offset * np.cos(np.linspace(0, np.pi / 2, ramp)) ** 2
        )
        mix[::direction][:width] = np.sin(np.linspace(0, np.pi / 2, width)) ** 2
    pos = np.clip(lo + index + delay, 0, len(synth) - 1)
    base = pos.astype(np.int64)
    interp = synth[base] + (pos - base) * (
        synth[np.minimum(base + 1, len(synth) - 1)] - synth[base]
    )
    output[lo:hi] = mix * interp + (1 - mix) * source[lo:hi]


def shift(y, sr, times, semitones):
    """Apply a piecewise-linear correction in seconds, clamped to ±2.2 semitones.

    Times must increase strictly. Only contiguous voiced runs under nonzero
    corrections are edited. Very short or poorly aligned runs are left intact.
    The input is never modified. The result is mono float32 at the original rate.
    """
    source = np.asarray(y, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    steps = np.asarray(semitones, dtype=np.float64)
    if (
        source.ndim != 1
        or not np.isfinite(source).all()
        or not np.isfinite(sr)
        or sr <= 1000
    ):
        raise ValueError("Expected finite mono samples at a valid sample rate")
    if (
        times.ndim != 1
        or steps.shape != times.shape
        or not np.isfinite(times).all()
        or not np.isfinite(steps).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected finite corrections at strictly increasing times")
    output = source.astype(np.float32)
    if len(times) < 2 or not steps.any() or len(source) < 0.06 * sr:
        return output

    sound = pm.Sound(source, sampling_frequency=sr)
    manipulation = call(sound, "To Manipulation", STEP, 90, 500)
    tier = call(manipulation, "Extract pitch tier")
    count = call(tier, "Get number of points")
    if not count:
        return output
    t, hz = np.array(
        [
            (call(tier, "Get time from index", i), call(tier, "Get value at index", i))
            for i in range(1, count + 1)
        ]
    ).T
    change = np.interp(t, times, np.clip(steps, -LIMIT, LIMIT), left=0, right=0)
    active = np.flatnonzero(np.abs(change) > 1e-6)
    if not len(active):
        return output

    call(tier, "Remove points between", 0.0, sound.xmax)
    for ti, fi in zip(t, hz * np.exp2(change / 12), strict=True):
        call(tier, "Add point", float(ti), float(fi))
    call([tier, manipulation], "Replace pitch tier")
    synth = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    if len(synth) != len(source) or not np.isfinite(synth).all():
        raise ValueError("Invalid Praat resynthesis")
    # Tier points are absent during unvoiced speech. Never bridge those gaps.
    breaks = np.flatnonzero(np.diff(t[active]) > 1.5 * STEP) + 1
    for run in np.split(active, breaks):
        a, b = run[0], run[-1]
        lo = max(0, int(np.ceil(sr * max(times[0], t[a] - STEP / 2))))
        hi = min(len(source), int(sr * min(times[-1], t[b] + STEP / 2)))
        _splice(output, source, synth, lo, hi, round(sr / hz[a]), round(sr / hz[b]), sr)
    return output
