"""Encode real clips without materializing a second archive of WAV files."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import voice
from common import CACHE, WEIGHTS, audio, clipkey, read
from qwen_tts import Qwen3TTSTokenizer
from safetensors.torch import save_file


def main():
    rows = voice.export_rows(Path(sys.argv[1]))
    if not voice.SELECTION.is_file():
        raise ValueError("Run prepare.py scan first")
    items = sorted(read(CACHE / "segments.json"), key=lambda m: m["sec"], reverse=True)
    torch.cuda.set_per_process_memory_fraction(0.42)

    def clip(m):
        y = audio(rows[m["id"] - 1][1])
        y = y[round(m["i"] * 1.5) : round(m["j"] * 1.5)]
        assert abs(len(y) / 24000 - m["sec"]) < 0.05
        gain = min(
            0.94 / (np.max(abs(y)) + 1e-8), 0.07 / np.sqrt(np.mean(y * y) + 1e-8)
        )
        return y * gain

    codec = Qwen3TTSTokenizer.from_pretrained(
        str(WEIGHTS / "speech_tokenizer"), device_map="cuda:0", dtype=torch.float32
    )
    dest = CACHE / "codes.safetensors"
    out = {}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(items), 3):
            batch = items[i : i + 3]
            waves = list(pool.map(clip, batch))
            with torch.inference_mode():
                result = codec.encode(waves, sr=24000).audio_codes
            for m, a, c in zip(batch, waves, result):
                assert (
                    c.shape[1] == 16
                    and abs(c.shape[0] - len(a) / 1920) < 1.1
                    and 0 <= c.min() <= c.max() < 2048
                )
                out[clipkey(m)] = c.cpu().short().contiguous().clone()
            if i % 48 == 0:
                torch.cuda.empty_cache()
                print(
                    "encoded",
                    len(out),
                    len(items),
                    round(time.monotonic() - start, 1),
                    "s",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "GB",
                )
    assert len(out) == len(items)
    save_file(out, str(dest))
    print(
        "ready",
        len(out),
        "max VRAM GB",
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )


if __name__ == "__main__":
    main()
