"""Render synthetic WAV files from a merged local model. No reference needed."""

import os

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
)
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from transformers import set_seed


def render(args):
    lines = [
        x.strip()
        for x in args.text.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]
    indices = args.lines or list(range(1, len(lines) + 1))
    if not lines or any(i < 1 or i > len(lines) for i in indices) or args.batch < 1:
        raise ValueError("Check input lines and batch size")
    args.out.mkdir(exist_ok=True, parents=True)
    if any((args.out / f"{i:02}.wav").exists() for i in indices):
        raise FileExistsError("Use a new folder for renders or select missing lines")
    model = Qwen3TTSModel.from_pretrained(
        str(args.model.resolve()),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    assert model.get_supported_speakers() == ["local_voice"]
    set_seed(args.seed)
    for offset in range(0, len(indices), args.batch):
        group = indices[offset : offset + args.batch]
        texts = [lines[i - 1] for i in group]
        print("Synthesizing", group, flush=True)
        wavs, sr = model.generate_custom_voice(
            text=texts,
            speaker="local_voice",
            language="Russian",
            non_streaming_mode=True,
            temperature=args.temperature,
            subtalker_temperature=0.88,
            top_k=50,
            top_p=0.98,
            repetition_penalty=1.05,
            max_new_tokens=args.max_tokens,
        )
        if len(wavs) != len(group):
            raise ValueError("Unexpected batch length")
        for idx, wav in zip(group, wavs):
            y = np.asarray(wav).reshape(-1)
            if (
                len(y) < 0.4 * sr
                or not np.isfinite(y).all()
                or np.max(np.abs(y)) < 0.001
            ):
                raise ValueError(f"Unusable audio in paragraph {idx}")
            y *= min(0.94 / np.max(np.abs(y)), 0.07 / np.sqrt(np.mean(y * y) + 1e-8))
            sf.write(args.out / f"{idx:02}.wav", y, sr, subtype="PCM_16")
            print("Wrote", idx, round(len(y) / sr, 3), "seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--lines", type=int, nargs="+")
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--seed", type=int, default=109)
    p.add_argument("--temperature", type=float, default=0.78)
    p.add_argument("--max-tokens", type=int, default=250)
    render(p.parse_args())
