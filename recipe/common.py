import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    TOKENIZERS_PARALLELISM="false",
)
import numpy as np
import torch
from huggingface_hub import hf_hub_download

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
WEIGHTS = Path(hf_hub_download(BASE, "model.safetensors", local_files_only=True)).parent
WORK = ROOT / "local_sft"
CACHE = WORK / "private"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 24000:
        y = resample_poly(y, 24000, sr)
    return y.astype(np.float32)


def clipkey(m):
    return f"{m['id']}_{m['i']}_{m['j']}"


def base_model():
    from qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(
        str(WEIGHTS),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )


def conditioning(speaker, n=1):
    return {
        "ref_code": [None] * n,
        "ref_spk_embedding": [speaker] * n,
        "x_vector_only_mode": [True] * n,
        "icl_mode": [False] * n,
    }
