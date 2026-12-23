"""Export an offline CTC timing grid for numbered synthetic WAVs.

Word and vowel times are approximate character boundaries, in seconds.
Confidence is the mean CTC posterior at character peaks, excluding separators.
It does not measure stress accuracy. Use neutral folder names as report keys.
"""

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

if __package__:
    from . import align
else:
    import align


def words(text):
    """Include unmarked words, consonant-only prepositions and monosyllables."""
    text = unicodedata.normalize("NFC", text.lower())
    start = 0
    for token in re.findall(r"[а-яё][а-яё\u0301]*", text):
        j = start
        positions, targets = [], []
        for i, char in enumerate(token):
            if char == align.ACUTE:
                continue
            if char in align.VOWELS:
                positions.append(j)
                if char == "ё" or token[i + 1 : i + 2] == align.ACUTE:
                    targets.append(len(positions))
            j += 1
        yield start, j, positions, targets[0] if len(targets) == 1 else None
        start = j + 1  # align.parse inserts one CTC separator.


def grid(y, text, logp, labels):
    peaks = align.ctc_peaks(logp, labels)
    if peaks is None:
        return []
    centers = (peaks * 320 + 200) / align.RATE
    spans = align.intervals(centers, len(y) / align.RATE)
    posterior = np.exp(logp[peaks, labels]).clip(0, 1)
    if not np.isfinite(posterior).all() or np.any(spans[:, 0] >= spans[:, 1]):
        return []
    results = []
    for start, stop, positions, expected in words(text):
        peak, margin = None, 0.0
        # A solitary vowel has no competitor for the prominence score.
        if len(positions) > 1 and np.all(posterior[positions] >= 0.01):
            peak, margin = align.consensus(y, spans[positions])
        results.append(
            {
                "start": float(spans[start, 0]),
                "end": float(spans[stop - 1, 1]),
                "vowels": spans[positions].tolist(),
                "expected": expected,
                "peak": peak,
                "margin": margin,
                "confidence": float(posterior[start:stop].mean()),
            }
        )
    return results


def load_model(device):
    # align.load_model returns only summary scores. Keep the logits locally
    # here to compute the frame times and character probabilities as well.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    folder = Path(
        hf_hub_download(align.MODEL, "pytorch_model.bin", local_files_only=True)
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
        sequence, _ = align.parse(text)
        if not sequence or np.max(np.abs(y)) < 1e-5:
            return []
        labels = [vocab[c] for c in sequence]
        inputs = extractor(y, sampling_rate=align.RATE, return_tensors="pt").to(device)
        logp = model(**inputs).logits[0].log_softmax(-1).cpu().numpy()
        return grid(y, text, logp, labels)

    return evaluate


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
    evaluate = load_model(args.device)
    report = {}
    for folder in args.folders:
        rows = {}
        for i, line in enumerate(lines, 1):
            key = f"{i:02}"
            path = folder / f"{key}.wav"
            if not path.is_file():
                continue
            try:
                rows[key] = evaluate(align.audio(path), line)
            except (OSError, ValueError, RuntimeError, EOFError):
                rows[key] = []
        if not rows:
            parser.error("Each folder needs at least one matching numbered WAV.")
        report[folder.name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
