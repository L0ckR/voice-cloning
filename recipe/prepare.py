"""Prepare private Russian speech data from a local Telegram export.

Run the list stage to see one-based ranks and durations. For scan, choose
a reference and optionally more recordings of the same consenting speaker.
The small and turbo stages use cached models. The choose stage splits by
source recording, keeping all segments from each message in one partition.
"""

import argparse
import json
import os
import random
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

if __package__:
    from . import voice
else:
    import voice

WORK = voice.WORK
CACHE = voice.PRIVATE
RATE = 16000


def save(path, data):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode(rows, rank):
    import numpy as np
    from faster_whisper.audio import decode_audio

    try:
        y = decode_audio(str(rows[rank - 1][1]), sampling_rate=RATE)
    except (OSError, EOFError, ValueError, RuntimeError, TypeError) as exc:
        raise ValueError(
            f"Unable to decode rank {rank} ({type(exc).__name__})."
        ) from None
    if not len(y) or not np.isfinite(y).all():
        raise ValueError(f"Invalid audio at rank {rank}.")
    return y


def speech(y):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        threshold=0.6,
        min_speech_duration_ms=300,
        min_silence_duration_ms=320,
        speech_pad_ms=35,
    )
    return get_speech_timestamps(y, options)


def regions(spans):
    start = end = voiced = 0
    for span in spans:
        left, right = span["start"], span["end"]
        if end and (right - start > 15 * RATE or left - end > 1.3 * RATE):
            yield start, end, voiced
            end = voiced = 0
        if not end:
            start = left
        end = right
        voiced += right - left
    if end:
        yield start, end, voiced


def levels(y):
    import numpy as np

    blocks = y[: len(y) // 320 * 320].reshape(-1, 320)
    db = 10 * np.log10(np.mean(blocks**2, axis=1) + 1e-10)
    quiet, loud = np.percentile(db, [10, 90])
    return loud, loud - quiet


def reserve(rows, anchors, size, seed):
    """Deduplicate entire sources before reserving independent evaluation files."""
    import numpy as np

    used = {voice.audio_digest(rows[r - 1][1]) for r in anchors}
    if len(used) != len(anchors):
        raise ValueError("Reference and anchors must contain distinct recordings.")
    sources = []
    for rank, (duration, path) in enumerate(rows, 1):
        if duration < 3 or rank in anchors:
            continue
        digest = voice.audio_digest(path)
        if digest not in used:
            used.add(digest)
            sources.append(rank)
    pool = [r for r in sources if 6 <= rows[r - 1][0] <= 11]
    random.Random(seed).shuffle(pool)
    target = size if size is not None else max(2, round(0.1 * len(pool)))
    control = []
    for rank in pool:
        try:
            y = decode(rows, rank)
        except ValueError:
            continue
        if (
            not 5.2 * RATE <= len(y) <= 11.9 * RATE
            or np.mean(np.abs(y) > 0.995) > 0.0002
        ):
            continue
        loud, contrast = levels(y)
        if loud < -40 or contrast < 15:
            continue
        if sum(s["end"] - s["start"] for s in speech(y)) >= 0.6 * len(y):
            control.append(rank)
            if len(control) == target:
                break
    if len(control) < target or len(sources) - len(control) < 2:
        raise ValueError(
            "Insufficient independent recordings for holdout and splits. "
            "Add clean 6–11 s messages or reduce --holdout-size."
        )
    return control, [r for r in sources if r not in control]


def scan(rows, anchors, size, seed):
    import numpy as np

    # Match the evaluation model, feature normalization and checksum.
    if __package__:
        from .evaluate import speaker_model
    else:
        from evaluate import speaker_model

    control, ranks = reserve(rows, anchors, size, seed)
    embed = speaker_model()
    refs = np.stack([embed(decode(rows, r)) for r in anchors])

    def inspect(rank):
        try:
            y = decode(rows, rank)
        except ValueError:
            print("Skipped unreadable rank", rank)
            return []
        found = []
        for start, end, voiced in regions(speech(y)):
            if not 3.25 * RATE <= end - start <= 15 * RATE or voiced < 0.68 * (
                end - start
            ):
                continue
            i, j = max(0, start - 1600), min(len(y), end + 1920)
            x = y[i:j]
            if np.mean(np.abs(x) > 0.995) > 0.00025:
                continue
            loud, contrast = levels(x)
            if loud < -36 or contrast < 17:
                continue
            similarity = float(np.median(refs @ embed(x)))
            if similarity < 0.405:
                continue
            if len(x) > 8 * RATE and any(
                np.median(refs @ embed(half)) < 0.27 for half in np.array_split(x, 2)
            ):
                continue
            found.append(
                {
                    "id": rank,
                    "i": i,
                    "j": j,
                    "sec": round(len(x) / RATE, 4),
                    "sim": round(similarity, 4),
                    "contrast": round(float(contrast), 2),
                }
            )
        return found

    items = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for count, group in enumerate(executor.map(inspect, ranks), 1):
            items.extend(group)
            if count % 100 == 0:
                print("Scanned", count, "of", len(ranks), flush=True)
    if len({m["id"] for m in items}) < 2:
        raise ValueError("Fewer than two independent sources passed the audio checks.")
    save(WORK / "holdout.json", control)
    save(CACHE / "segments.json", items)
    print("Selected", len(items), "segments, holdout", len(control), flush=True)


def label(rows, model_id, device):
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_suppressed_tokens

    items = load(CACHE / "segments.json")
    dest = CACHE / f"{model_id}.json"
    labels = load(dest) if dest.exists() else []
    if len(labels) > len(items):
        raise ValueError("Inconsistent ASR cache.")
    if len(labels) == len(items):
        return
    model = WhisperModel(
        voice.asr_path(model_id),
        device=device,
        local_files_only=True,
        compute_type="float16" if device == "cuda" else "int8",
    )
    tok = Tokenizer(model.hf_tokenizer, True, language="ru", task="transcribe")
    prompt = model.get_prompt(tok, previous_tokens=[], without_timestamps=True)
    suppress = get_suppressed_tokens(tok, [-1])

    def feature(item):
        clip = decode(rows, item["id"])[item["i"] : item["j"]]
        return pad_or_trim(model.feature_extractor(clip))

    batch_size = (6 if model_id == "turbo" else 12) if device == "cuda" else 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        for off in range(len(labels), len(items), batch_size):
            batch = items[off : off + batch_size]
            features = np.stack(list(pool.map(feature, batch)))
            results = model.model.generate(
                model.encode(features),
                [prompt] * len(batch),
                beam_size=4,
                max_length=142,
                suppress_blank=True,
                suppress_tokens=suppress,
                return_scores=True,
                return_no_speech_prob=True,
                sampling_temperature=0,
            )
            if len(results) != len(batch):
                raise RuntimeError("Unexpected ASR batch length.")
            for result in results:
                labels.append(
                    {
                        "text": tok.decode(result.sequences_ids[0]).strip(),
                        "score": round(result.scores[0], 4),
                        "nospeech": round(result.no_speech_prob, 4),
                    }
                )
            if off % 96 == 0 or len(labels) == len(items):
                save(dest, labels)
                print(model_id, len(labels), "of", len(items), flush=True)


def choose(anchors, seed):
    items = load(CACHE / "segments.json")
    small, turbo = (load(CACHE / f"{name}.json") for name in ("small", "turbo"))
    if len(items) != len(small) or len(items) != len(turbo):
        raise ValueError("Complete both ASR stages before choosing clips.")
    reserved = set(load(WORK / "holdout.json")).union(anchors)
    if any(m["id"] in reserved for m in items):
        raise ValueError("Reserved source found in candidate data.")

    best = {}
    for item, s, t in zip(items, small, turbo):
        text = t["text"]
        words = voice.words(text)
        key = "".join(words)
        if re.search(
            r"[a-z0-9<>\\/\[\]{}@]|субтитр|продолжение следует|редактор|подпишись|спасибо за просмотр",
            text,
            re.IGNORECASE,
        ):
            continue
        if (
            len(set(words)) < max(4, 0.5 * len(words))
            or len(key) < 14
            or len(text) > 275
        ):
            continue
        if not 2.25 < len(re.findall("[аоуыэиеёюя]", text.lower())) / item["sec"] < 7.8:
            continue
        match = SequenceMatcher(
            None, "".join(voice.words(s["text"])), key, autojunk=False
        ).ratio()
        if (
            match < 0.87
            or t["score"] < -0.55
            or s["score"] < -0.84
            or t["nospeech"] > 0.5
        ):
            continue
        score = (
            match
            + 0.15 * t["score"]
            + 0.10 * s["score"]
            + 0.35 * item["sim"]
            + 0.002 * min(item["contrast"], 40)
        )
        if key not in best or score > best[key]["quality"]:
            best[key] = dict(
                item, text=text, agreement=round(match, 4), quality=round(score, 4)
            )

    usable = sorted(best.values(), key=lambda m: -m["quality"])
    ids = sorted({m["id"] for m in usable})
    if len(ids) < 2:
        raise ValueError("At least two independent recordings must pass ASR checks.")
    random.Random(seed).shuffle(ids)
    validation = set(ids[: max(1, round(0.1 * len(ids)))])
    stats = {}
    for split in ("train", "val"):
        samples = [m for m in usable if (m["id"] in validation) == (split == "val")]
        stats[split] = {
            "n": len(samples),
            "minutes": round(sum(m["sec"] for m in samples) / 60, 2),
            "messages": len({m["id"] for m in samples}),
        }
        save(CACHE / f"{split}.json", samples)
        print(split, stats[split])
    save(WORK / "data_stats.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument(
        "stages", nargs="+", choices=("list", "scan", "small", "turbo", "choose")
    )
    parser.add_argument(
        "--locate",
        type=int,
        help="Show the relative audio path for one rank in list mode",
    )
    parser.add_argument(
        "--reference", type=int, help="Primary one-based rank, required for scan"
    )
    parser.add_argument(
        "--anchor",
        type=int,
        action="extend",
        nargs="+",
        default=[],
        help="Additional one-based ranks for speaker filtering",
    )
    parser.add_argument(
        "--holdout-size", type=int, help="Number of independent evaluation recordings"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda", help="ASR device"
    )
    args = parser.parse_args()
    if args.stages == ["list"]:
        _, rows = voice.candidates(args.export)
        if args.locate is not None:
            if not 1 <= args.locate <= len(rows):
                parser.error("Choose a rank from the list.")
            path = rows[args.locate - 1][1]
            print(path.relative_to(args.export.resolve().parent))
            return
        print("rank\tseconds")
        for rank, (duration, _) in enumerate(rows, 1):
            print(f"{rank}\t{duration:g}")
        return
    if "list" in args.stages or args.locate is not None:
        parser.error("Use list and its --locate option separately from other stages.")
    if args.holdout_size is not None and args.holdout_size < 1:
        parser.error("--holdout-size must be positive.")
    # Some transcription dependencies load their native libraries during import.
    dll_handle = voice.enable_cuda_dlls() if args.device == "cuda" else None
    try:
        run(args, parser)
    finally:
        if dll_handle is not None:
            dll_handle.close()


def run(args, parser):
    rows = voice.export_rows(args.export)
    if "scan" in args.stages:
        if args.stages[0] != "scan" or args.reference is None:
            parser.error("Run scan first and specify --reference.")
        anchors = [args.reference, *args.anchor]
        if len(set(anchors)) != len(anchors) or not all(
            1 <= i <= len(rows) for i in anchors
        ):
            parser.error("Choose distinct ranks from the list stage.")
        selection = {
            "reference": args.reference,
            "anchors": anchors,
            "seed": args.seed,
            "holdout_size": args.holdout_size,
            "fingerprint": voice.fingerprint(rows),
        }
        if voice.SELECTION.exists():
            if load(voice.SELECTION) != selection:
                parser.error("Selection changed. Use a fresh local_sft directory.")
        elif CACHE.exists() and any(CACHE.iterdir()):
            parser.error("Unrecognized cache. Use a fresh local_sft directory.")
        else:
            WORK.mkdir(mode=0o700, exist_ok=True)
            CACHE.mkdir(mode=0o700, exist_ok=True)
            scan(rows, anchors, args.holdout_size, args.seed)
            save(voice.SELECTION, selection)
    elif not voice.SELECTION.exists():
        parser.error("Run scan before later stages.")
    selection = load(voice.SELECTION)
    if args.reference is not None and args.reference != selection["reference"]:
        parser.error("The reference must match the scan.")
    if args.anchor and args.anchor != selection["anchors"][1:]:
        parser.error("The anchors must match the scan.")
    for stage in args.stages:
        if stage in ("small", "turbo"):
            label(rows, stage, args.device)
        elif stage == "choose":
            choose(selection["anchors"], selection["seed"])


if __name__ == "__main__":
    main()
