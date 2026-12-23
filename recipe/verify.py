"""Third local ASR pass, acoustic features and pause positions. Keeps text private."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import prepare, voice
else:
    import prepare
    import voice


def key(m):
    return [m[k] for k in ("id", "i", "j")]


def analyze(y):
    import numpy as np
    import parselmouth

    p = parselmouth.Sound(y, sampling_frequency=16000).to_pitch_ac(
        time_step=0.01, pitch_floor=90, pitch_ceiling=500, voicing_threshold=0.5
    )
    hz = p.selected_array["frequency"]
    hz = hz[np.isfinite(hz) & (hz > 0)]
    if len(hz) < 20:
        return {"pitch": 0, "span": 0, "fall": 0, "voiced": 0}
    lo, median, hi = np.percentile(hz, [10, 50, 90])
    fall = 12 * np.log2(np.median(hz[:20]) / np.median(hz[-20:]))
    return {
        "pitch": round(float(median), 2),
        "span": round(float(12 * np.log2(hi / lo)), 2),
        "fall": round(float(fall), 2),
        "voiced": round(len(hz) * 160 / len(y), 3),
    }


def recognizer():
    import onnx_asr
    import onnxruntime as rt
    from huggingface_hub import hf_hub_download

    location = hf_hub_download(
        "istupakov/gigaam-v3-onnx", "v3_ctc.int8.onnx", local_files_only=True
    )
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 6
    opt.inter_op_num_threads = 1
    return onnx_asr.load_model(
        "gigaam-v3-ctc",
        path=Path(location).parent,
        quantization="int8",
        sess_options=opt,
        providers=["CPUExecutionProvider"],
    ).with_timestamps()


def verify(rows):
    cache = voice.PRIVATE
    data = prepare.load(cache / "train.json") + prepare.load(cache / "val.json")
    data.sort(key=lambda m: m["sec"])
    dest = cache / "giga.json"
    found = prepare.load(dest) if dest.exists() else []
    if len(found) > len(data) or any(t["key"] != key(m) for t, m in zip(found, data)):
        raise ValueError("Transcript cache does not match the current split")
    model = recognizer()

    def clip(m):
        return prepare.decode(rows, m["id"])[m["i"] : m["j"]]

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(len(found), len(data), 6):
            part = data[i : i + 6]
            ys = list(pool.map(clip, part))
            stats = [pool.submit(analyze, y) for y in ys]
            outputs = model.recognize(ys, sample_rate=16000)
            for m, result, job in zip(part, outputs, stats, strict=True):
                found.append(
                    dict(
                        key=key(m),
                        text=result.text,
                        tokens=list(result.tokens),
                        times=[round(float(t), 3) for t in result.timestamps],
                        **job.result(),
                    )
                )
            if i % 60 == 0 or len(found) == len(data):
                prepare.save(dest, found)
                print(
                    "Verified",
                    len(found),
                    "/",
                    len(data),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    verify(voice.export_rows(parser.parse_args().export))
