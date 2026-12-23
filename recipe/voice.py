"""Offline helpers for a single Telegram personal-chat export."""

import hashlib
import json
import math
import os
import re
import sysconfig
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "local_sft"
PRIVATE = WORK / "private"
SELECTION = PRIVATE / "selection.json"
AUDIO_TYPES = {".ogg", ".oga", ".opus", ".wav", ".mp3", ".m4a"}

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    TOKENIZERS_PARALLELISM="false",
)


def enable_cuda_dlls():
    """Allow a separate transcription environment to use the training DLLs."""
    if os.name == "nt":
        venv = str(ROOT / ".venv")
        packages = sysconfig.get_path("platlib", vars={"base": venv, "platbase": venv})
        dlls = Path(packages) / "torch" / "lib"
        if dlls.is_dir():
            os.environ["PATH"] = str(dlls) + os.pathsep + os.environ.get("PATH", "")
            return os.add_dll_directory(str(dlls))
    return None


def candidates(src):
    """Return (display name, [(duration, path), ...]) in stable reference rank order."""
    src = Path(src).resolve()
    try:
        chat = json.loads(src.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise ValueError("Cannot read the Telegram JSON export.") from None
    if (
        not isinstance(chat, dict)
        or chat.get("type") != "personal_chat"
        or not str(chat.get("id", "")).isdigit()
        or not isinstance(chat.get("messages"), list)
    ):
        raise ValueError("Export one personal chat in JSON format.")
    peer = "user" + str(chat["id"])
    rows = []
    for msg in chat["messages"]:
        if not isinstance(msg, dict) or msg.get("from_id") != peer:
            continue
        if msg.get("media_type") != "voice_message" or any(
            k.startswith("forwarded_from") for k in msg
        ):
            continue
        raw = msg.get("file")
        if not isinstance(raw, str) or not raw or "\0" in raw or ":" in raw:
            continue
        # Reject absolute paths, network shares and traversal before touching disk.
        rel = PureWindowsPath(raw)
        if rel.anchor or ".." in rel.parts or rel.suffix.lower() not in AUDIO_TYPES:
            continue
        try:
            path = src.parent.joinpath(*rel.parts).resolve(strict=True)
            if not path.is_relative_to(src.parent) or not path.is_file():
                continue
            duration = float(msg.get("duration_seconds") or 0)
        except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(duration) and duration >= 0:
            rows.append((duration, path))
    # Ties retain Telegram's order. Downstream IDs are one-based ranks, never message IDs.
    rows.sort(key=lambda row: (not 4 <= row[0] <= 14, abs(row[0] - 9)))
    return chat.get("name", ""), rows


def audio_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def fingerprint(rows):
    """Detect reordering or replacement without persisting private paths."""
    h = hashlib.sha256()
    for duration, path in rows:
        h.update(duration.hex().encode("ascii") + b"\0" + audio_digest(path))
    return h.hexdigest()


def export_rows(src):
    _, rows = candidates(src)
    if not rows:
        raise ValueError("No incoming voice files were found in this export.")
    if SELECTION.exists():
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if fingerprint(rows) != selection["fingerprint"]:
            raise ValueError("The export changed. Use a fresh local_sft directory.")
    return rows


def words(text):
    return re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))


def asr_path(model_id):
    """Resolve the model directory from one cached weight file, even for partial snapshots."""
    from huggingface_hub import hf_hub_download

    repos = {
        "small": "Systran/faster-whisper-small",
        "turbo": "dropbox-dash/faster-whisper-large-v3-turbo",
    }
    weights = hf_hub_download(repos[model_id], "model.bin", local_files_only=True)
    directory = Path(weights).parent
    if not (directory / "tokenizer.json").is_file():
        raise ValueError(f"Missing local tokenizer.json for {model_id}.")
    return str(directory)


def recognizer():
    from faster_whisper import WhisperModel

    return WhisperModel(
        asr_path("small"),
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        local_files_only=True,
    )


recognize = recognizer
