"""Screen stress in numbered synthetic WAVs with an offline Russian CTC model.

Use the same nonempty lines as render.py, with an acute accent after each
target vowel or the letter ё. The report uses input folder names as labels,
so use neutral names. No audio, words or input paths are stored.

Forced alignment can invent a placement for a mispronounced or missing word.
Check the transcript separately. CTC character peaks give only approximate
vowel boundaries. Phrase emphasis and final lengthening can also change the
most prominent vowel. Review flagged readings by ear before rejecting them.
"""

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

if __package__:
    from .stress import estimate
else:
    from stress import estimate

RATE = 16000
MODEL = "bond005/wav2vec2-base-ru"
ACUTE = "\u0301"
VOWELS = "аеёиоуыэюя"


def parse(text):
    """Keep character offsets synchronized with the exact string sent to CTC."""
    sequence, marked = [], []
    text = unicodedata.normalize("NFC", text.lower())
    for index, token in enumerate(re.findall(r"[а-яё][а-яё\u0301]*", text)):
        if sequence:
            sequence.append("|")
        positions, targets = [], set()
        for i, char in enumerate(token):
            if char == ACUTE:
                continue
            if char in VOWELS:
                positions.append(len(sequence))
                if char == "ё" or token[i + 1 : i + 2] == ACUTE:
                    targets.add(len(positions))
            sequence.append("е" if char == "ё" else char)
        if len(positions) > 1 and len(targets) == 1:
            marked.append((index, positions, targets.pop()))
    return "".join(sequence), marked


def ctc_peaks(logp, labels, blank=0):
    """Viterbi over interleaved blank/label states, one peak per character."""
    frames = len(logp)
    labels = np.asarray(labels, dtype=int)
    repeated = labels[1:] == labels[:-1]
    if not len(labels) or frames < len(labels) + repeated.sum():
        return None
    states = np.full(2 * len(labels) + 1, blank)
    states[1::2] = labels
    skip = np.zeros(len(states), dtype=bool)
    skip[3::2] = ~repeated  # Adjacent equal targets require a blank between.
    prev = np.full(len(states), -np.inf)
    prev[0] = 0.0
    back = np.empty((frames, len(states)), dtype=np.int8)
    candidates = np.full((3, len(states)), -np.inf)
    for t, row in enumerate(logp):
        candidates[0] = prev
        candidates[1, 1:] = prev[:-1]
        candidates[2, 2:] = prev[:-2]
        candidates[2, ~skip] = -np.inf
        back[t] = candidates.argmax(axis=0)
        prev = candidates.max(axis=0) + row[states]
    state = len(states) - 2 + int(np.argmax(prev[-2:]))
    if not np.isfinite(prev[state]):
        return None
    peaks = np.full(len(labels), -1)
    for t in reversed(range(frames)):
        if state % 2:
            j = state // 2
            if peaks[j] < 0 or logp[t, labels[j]] > logp[peaks[j], labels[j]]:
                peaks[j] = t
        state -= int(back[t, state])
    return peaks


def intervals(centers, duration):
    """Split gaps at adjacent character midpoints and cap long pauses."""
    mid = (centers[1:] + centers[:-1]) / 2
    left = np.maximum(centers - 0.075, np.r_[max(0, centers[0] - 0.04), mid])
    right = np.minimum(centers + 0.075, np.r_[mid, min(duration, centers[-1] + 0.04)])
    return np.column_stack((left, right))


def consensus(y, spans):
    """Abstain on unstable timing or a weak margin. Cutoffs are heuristic."""
    readings = [estimate(y, RATE, spans + dt) for dt in (-0.015, 0, 0.015)]
    peak = readings[1]["peak"]
    if peak is None or sum(r["peak"] == peak for r in readings) < 2:
        return None, 0.0
    margins = [r["margin"] if r["peak"] == peak else 0 for r in readings]
    margin = float(np.median(margins))
    return (peak if margin >= 0.18 else None), round(margin, 4)


def score(y, logp, labels, marked):
    """Report only marked multisyllable words with a single target stress."""
    result = {"hit": 0, "miss": 0, "unclear": 0, "words": []}
    peaks = ctc_peaks(logp, labels)
    if peaks is not None:
        # This model uses a 320-sample stride and a 400-sample receptive field.
        spans = intervals((peaks * 320 + 200) / RATE, len(y) / RATE)
        reliable = logp[peaks, labels] >= np.log(0.01)
    for index, positions, expected in marked:
        peak, margin = None, 0.0
        if peaks is not None and reliable[positions].all():
            peak, margin = consensus(y, spans[positions])
        category = "unclear" if peak is None else "hit" if peak == expected else "miss"
        result[category] += 1
        result["words"].append(
            {"index": index, "expected": expected, "peak": peak, "margin": margin}
        )
    return result


def load_model(device):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    folder = Path(
        hf_hub_download(MODEL, "pytorch_model.bin", local_files_only=True)
    ).parent
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(folder, local_files_only=True)
    model = (
        Wav2Vec2ForCTC.from_pretrained(
            folder, local_files_only=True, use_safetensors=False, weights_only=True
        )
        .to(device)
        .eval()
    )
    if model.config.pad_token_id != 0 or model.config.inputs_to_logits_ratio != 320:
        raise ValueError("Unexpected CTC configuration")

    @torch.inference_mode()
    def evaluate(y, text):
        sequence, marked = parse(text)
        labels = [vocab[c] for c in sequence]
        inputs = extractor(y, sampling_rate=RATE, return_tensors="pt").to(device)
        logp = model(**inputs).logits[0].log_softmax(-1).cpu().numpy()
        return score(y, logp, labels, marked)

    return evaluate


def audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != RATE:
        y = resample_poly(y, RATE, sr)
    if len(y) < 400 or not np.isfinite(y).all():
        raise ValueError("Invalid audio")
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report file.")
    names = {p.name for p in args.folders}
    if len(names) != len(args.folders) or not all(names):
        parser.error("Use distinct folder names.")
    lines = [
        s for s in args.text.read_text(encoding="utf-8-sig").splitlines() if s.strip()
    ]
    if not any(parse(s)[1] for s in lines):
        parser.error("Supply stressed multisyllable words.")
    evaluate = load_model(args.device)
    report = {}
    for folder in args.folders:
        rows = {}
        for i, line in enumerate(lines, 1):
            key = f"{i:02}"
            path = folder / f"{key}.wav"
            if path.is_file():
                rows[key] = evaluate(audio(path), line)
        if not rows:
            parser.error("Each folder needs at least one matching numbered WAV.")
        report[folder.name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
