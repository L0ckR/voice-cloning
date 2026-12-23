"""Score numbered Russian speech renders locally against held-out voice notes.

Nonempty lines in the input text correspond to 01.wav, 02.wav, etc. Folders
may contain a subset. The report uses folder_01, folder_02, ... in argument
order. Only renders are transcribed. No audio, words, embeddings or file paths
are saved in the report.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import voice
else:
    import voice

try:
    import numpy as np
except ImportError:
    np = None  # Keep --help usable outside the evaluation environment.


RATE = 16000


class EvaluationError(Exception):
    """Messages contain stage labels and counts only."""


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unrecognized arguments, including paths.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help for the expected options.\n")


def word_errors(expected, actual):
    """Levenshtein distance with a numeric count of inserted words."""
    if not expected:
        raise EvaluationError("An input line contains no recognizable words")
    previous = [(j, j) for j in range(len(actual) + 1)]
    for i, word in enumerate(expected, 1):
        row = [(i, 0)]
        for j, token in enumerate(actual, 1):
            diag, diag_extra = previous[j - 1]
            up, up_extra = previous[j]
            left, left_extra = row[-1]
            row.append(
                min(
                    (diag + (word != token), diag_extra),
                    (up + 1, up_extra),
                    (left + 1, left_extra + 1),
                )
            )
        previous = row
    edits, extra = previous[-1]
    return {
        "words": len(expected),
        "errors": edits,
        "wer": edits / len(expected),
        "missing_or_changed": edits - extra,
        "extra_words": extra,
    }


def speaker_model():
    import kaldi_native_fbank as knf
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "voxceleb_resnet34_LM.onnx",
        local_files_only=True,
    )
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068":
        raise EvaluationError("Unexpected WeSpeaker model checksum")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    settings = knf.FbankOptions()
    settings.frame_opts.window_type = "hamming"
    settings.frame_opts.dither = 0
    settings.frame_opts.snip_edges = True
    settings.mel_opts.num_bins = 80

    def embed(y):
        f = knf.OnlineFbank(settings)
        f.accept_waveform(RATE, (y * 32768).tolist())
        f.input_finished()
        features = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])
        features -= features.mean(axis=0)
        vector = model.run(["embs"], {"feats": features[None]})[0][0]
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise EvaluationError("Invalid speaker vector")
        return vector / norm

    return embed


def decode(path):
    from faster_whisper.audio import decode_audio

    y = decode_audio(str(path), sampling_rate=RATE)
    if y.size < RATE // 2 or not np.isfinite(y).all() or np.mean(y * y) < 1e-6:
        raise EvaluationError("Short, silent or invalid recording")
    return y


def prosody(y):
    import parselmouth
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    p = parselmouth.Sound(y, sampling_frequency=RATE).to_pitch_ac(
        time_step=0.01, pitch_floor=90, pitch_ceiling=500, voicing_threshold=0.5
    )
    hz = p.selected_array["frequency"]
    hz = hz[np.isfinite(hz) & (hz > 0)]
    spans = get_speech_timestamps(
        y,
        VadOptions(
            threshold=0.5,
            min_speech_duration_ms=150,
            min_silence_duration_ms=220,
            speech_pad_ms=20,
        ),
    )
    if len(hz) < 12 or not spans:
        raise EvaluationError("Insufficient voiced speech")
    lo, median, hi = np.percentile(hz, [10, 50, 90])
    # Compare up to 200 ms of voiced frames at each end.
    width = min(20, len(hz) // 2)
    semitones = 12 * np.log2(hz / 100)
    fall = np.median(semitones[:width]) - np.median(semitones[-width:])
    duration = (spans[-1]["end"] - spans[0]["start"]) / RATE
    speech = sum(s["end"] - s["start"] for s in spans) / RATE
    return {
        "seconds": len(y) / RATE,
        "pitch_hz": float(median),
        "span_st": float(12 * np.log2(hi / lo)),
        "fall_st": float(fall),
        "phrase_seconds": duration,
        "speech_seconds": speech,
        "pauses": len(spans) - 1,
        "pause_pct": max(0.0, 100 * (1 - speech / duration)),
    }


def recognize(model, y, expected):
    parts, _ = model.transcribe(
        y, language="ru", beam_size=5, temperature=0, condition_on_previous_text=False
    )
    tokens = voice.words(" ".join(part.text for part in parts))
    result = word_errors(expected, tokens)
    result["syllables"] = len(re.findall("[аеёиоуыэюя]", "".join(tokens)))
    return result


def summary(rows, similarities):
    """Pool pairwise cosines and pause durations, use file medians for F0."""
    duration = sum(r["phrase_seconds"] for r in rows)
    speech = sum(r["speech_seconds"] for r in rows)
    result = {
        "count": len(rows),
        "seconds": sum(r["seconds"] for r in rows),
        "pause_pct": max(0.0, 100 * (1 - speech / duration)),
        "speaker_median": float(np.median(similarities)) if similarities.size else None,
    }
    for key in ("pitch_hz", "span_st", "fall_st"):
        result[key] = float(np.median([r[key] for r in rows]))
    if "errors" in rows[0]:
        errors = sum(r["errors"] for r in rows)
        words = sum(r["words"] for r in rows)
        syllables = sum(r["syllables"] for r in rows)
        result.update(
            words=words,
            errors=errors,
            wer=errors / words,
            exact=sum(r["errors"] == 0 for r in rows),
            syllables_per_sec=syllables / duration,
            articulation_syllables_per_sec=syllables / speech,
        )
    return result


def references(export, holdout, embed):
    ranks = json.loads(holdout.read_text(encoding="utf-8-sig"))
    candidates = voice.export_rows(export)
    if (
        not isinstance(ranks, list)
        or not ranks
        or not all(type(i) is int and 1 <= i <= len(candidates) for i in ranks)
        or len(set(ranks)) != len(ranks)
    ):
        raise EvaluationError("Expected distinct 1-based holdout ranks")
    stats, vectors = [], []
    for pos, rank in enumerate(ranks, 1):
        try:
            y = decode(candidates[rank - 1][1])
            stats.append(prosody(y))
            vectors.append(embed(y))
        except Exception as exc:  # noqa: BLE001 - prevent disclosure of file paths
            raise EvaluationError(
                f"Holdout item {pos} failed ({type(exc).__name__})"
            ) from None
    x = np.stack(vectors)
    pairs = (x @ x.T)[np.triu_indices(len(x), 1)]
    return x, summary(stats, pairs)


def evaluate(args):
    lines = [
        voice.words(s)
        for s in args.text.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    if not lines or not all(lines):
        raise EvaluationError("Expected at least one word on every nonempty input line")
    keys = [f"{i:02}" for i in range(1, len(lines) + 1)]
    renders = []
    for idx, folder in enumerate(args.folders, 1):
        label = f"folder_{idx:02}"
        indices = [key for key in keys if (folder / f"{key}.wav").is_file()]
        if not indices:
            raise EvaluationError(f"No matching numbered WAVs in {label}")
        renders.append((label, folder, indices))
    if args.baseline is not None:
        required = sorted(
            {key for _, _, indices in renders for key in indices}, key=int
        )
        if any(not (args.baseline / f"{key}.wav").is_file() for key in required):
            raise EvaluationError(
                "Baseline is missing one or more requested paragraphs"
            )
        renders.insert(0, ("baseline", args.baseline, required))

    embed = speaker_model()
    x, ref = references(args.export, args.holdout, embed)
    print("Holdout", json.dumps(ref), flush=True)
    model = voice.recognizer()
    result = {"holdout": ref, "folders": {}}
    baseline_scores = {}
    for label, folder, indices in renders:
        paragraphs, scores = {}, {}
        for key in indices:
            try:
                y = decode(folder / f"{key}.wav")
                stats = prosody(y)
                stats.update(recognize(model, y, lines[int(key) - 1]))
                stats["syllables_per_sec"] = (
                    stats["syllables"] / stats["phrase_seconds"]
                )
                scores[key] = x @ embed(y)
                stats["speaker_median"] = float(np.median(scores[key]))
            except Exception as exc:  # noqa: BLE001 - prevent disclosure of file paths
                raise EvaluationError(
                    f"{label} paragraph {key} failed ({type(exc).__name__})"
                ) from None
            paragraphs[key] = stats
            print(
                label,
                key,
                f"speaker={stats['speaker_median']:.3f}",
                f"wer={stats['wer']:.3f}",
                flush=True,
            )
        totals = summary(list(paragraphs.values()), np.stack(list(scores.values())))
        item = {"summary": totals, "paragraphs": paragraphs}
        if label == "baseline":
            baseline_scores = scores
        elif args.baseline is not None:
            old = result["folders"]["baseline"]["paragraphs"]
            item["baseline_summary"] = summary(
                [old[i] for i in indices],
                np.stack([baseline_scores[i] for i in indices]),
            )
        result["folders"][label] = item
        print(label, json.dumps(totals), flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--export", type=Path, required=True, help="Single-chat Telegram JSON"
    )
    parser.add_argument(
        "--holdout", type=Path, required=True, help="JSON array of 1-based ranks"
    )
    parser.add_argument(
        "--text", type=Path, required=True, help="UTF-8 text, one line per WAV"
    )
    parser.add_argument(
        "--baseline", type=Path, help="Optional numbered WAVs for comparison"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if np is None:
        raise EvaluationError("NumPy is unavailable. Use the evaluation environment.")
    inputs = (args.export, args.holdout, args.text)
    if args.out.suffix.lower() != ".json" or args.out.resolve() in (
        p.resolve() for p in inputs
    ):
        raise EvaluationError("Use a separate JSON output file")
    report = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
        output = Path(tmp.name)
    try:
        output.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(output, args.out)
    finally:
        output.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except EvaluationError as exc:
        sys.exit(str(exc))
    except Exception as exc:  # noqa: BLE001 - prevent disclosure of file paths
        # Decoder, filesystem and JSON exception details may contain private data.
        sys.exit(
            f"Evaluation failed ({type(exc).__name__}). Check inputs and cached models."
        )
