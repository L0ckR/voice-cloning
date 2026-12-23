"""Generate an offline sample from a fixed public test phrase on CPU."""

import argparse
import hashlib
import json
import os
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

PHRASE = "Привет! Сегодня отличная погода. Пойдём гулять?"


def tokenize(folder, text):
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    lines = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    model = models.BPE(
        vocab=vocab,
        merges=[
            tuple(s.split(" ")) for s in lines if s and not s.startswith("#version")
        ],
    )
    tokenizer = Tokenizer(model)
    pattern = Regex(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return np.array(tokenizer.encode(text).ids, dtype=np.int32)


def choose(logits, previous, rng):
    scores = logits.copy()
    scores[2048:] = -np.inf
    if len(previous) >= 3:
        scores[2150] = logits[2150]
    for token in {int(row[0]) for row in previous}:
        scores[token] *= 1.05 if scores[token] < 0 else 1 / 1.05
    top = scores.argsort()[::-1][:50]
    probs = np.exp((scores[top].astype(float) - scores[top[0]]) / 0.76)
    probs /= probs.sum()
    probs[np.cumsum(probs) - probs >= 0.98] = 0
    return rng.choice(top, p=probs / probs.sum())


def synthesize(folder, ids, seed):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    def load(stem):
        return ort.InferenceSession(
            str(folder / f"{stem}.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    rng = np.random.default_rng(seed)
    (x,) = load("prefix").run(None, {"ids": ids})
    samples = {"prefix": x, "ids": ids}
    talkers = [load(f"talker{i}") for i in range(4)]
    residual = load("residual")
    past = [np.empty((7, 2, 8, 0, 128), dtype=np.float32)] * 4
    codes = []
    logits_history = []
    hidden_history = []
    for frame in range(180):
        for i, t in enumerate(talkers):
            x, past[i], *outputs = t.run(None, {"x": x, "past": past[i]})
        (logits,) = outputs
        first = choose(logits, codes, rng)
        if first == 2150:
            break
        logits_history.append(logits)
        hidden_history.append(x[-1])
        x, code = residual.run(
            None,
            {
                "hidden": x[-1],
                "first": np.array([first], np.int32),
                "noise": rng.random(15, dtype=np.float32),
            },
        )
        codes.append(code)
    else:
        raise RuntimeError("Generation hit the frame limit without EOS")
    del t, talkers, residual, past
    print(f"Generated {len(codes)} frames, EOS reached", flush=True)
    codes = np.stack(codes)
    if codes.min() < 0 or codes.max() >= 2048:
        raise ValueError("Invalid code")
    (audio,) = load("decoder").run(None, {"codes": codes})
    if (
        audio.shape != (len(codes) * 1920,)
        or not np.isfinite(audio).all()
        or audio.std() < 0.001
    ):
        raise ValueError("Invalid waveform")
    samples.update(
        logits=np.stack(logits_history),
        hidden=np.stack(hidden_history),
        codes=codes,
        audio=audio,
    )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--diagnostics",
        type=Path,
        help="Local .npz for comparison with the source model",
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    os.umask(0o077)
    for target in (args.wav, args.diagnostics):
        if target and target.resolve().is_relative_to(
            Path(__file__).resolve().parents[1]
        ):
            parser.error(
                "Keep the sample and private diagnostics outside the code repository"
            )
    manifest = json.loads((args.folder / "manifest.json").read_text())
    required = {
        "vocab.json",
        "merges.txt",
        "prefix.onnx",
        "talker0.onnx",
        "talker1.onnx",
        "talker2.onnx",
        "talker3.onnx",
        "residual.onnx",
        "decoder.onnx",
    }
    if (
        manifest["format"] != "qwen3-tts-onnx-v1"
        or manifest["sample_rate"] != 24000
        or {item["name"] for item in manifest["files"]} != required
    ):
        raise ValueError("Unexpected mobile manifest")
    for item in manifest["files"]:
        path = args.folder / item["name"]
        if path.parent != args.folder or path.stat().st_size != item["size"]:
            raise ValueError("Unexpected filename or length")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != item["sha256"]:
                raise ValueError("Model checksum mismatch")
    ids = tokenize(args.folder, PHRASE)
    print("BPE IDs", ids, flush=True)
    data = synthesize(args.folder, ids, args.seed)
    with wave.open(str(args.wav), "wb") as file:
        file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        file.writeframes(np.rint(data["audio"] * 32767).astype("<i2").tobytes())
    if args.diagnostics:
        np.savez(args.diagnostics, **data)
    print(
        f"Duration {len(data['audio']) / 24000:.2f} s, amplitude RMS {data['audio'].std():.4f}"
    )


if __name__ == "__main__":
    main()
