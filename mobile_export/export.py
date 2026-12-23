"""Export a local Qwen3-TTS 1.7B custom voice for mobile and browser inference."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from decoder import decoder
from safetensors import safe_open
from talker import prefix, residual, talker


def manifest(out):
    files = []
    for name in (
        "vocab.json",
        "merges.txt",
        "prefix.onnx",
        "talker0.onnx",
        "talker1.onnx",
        "talker2.onnx",
        "talker3.onnx",
        "residual.onnx",
        "decoder.onnx",
    ):
        path = out / name
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        files.append({"name": name, "size": path.stat().st_size, "sha256": digest})
    metadata = {"format": "qwen3-tts-onnx-v1", "sample_rate": 24000, "files": files}
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out / "manifest.json")


def validate(source):
    cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    tc = cfg["talker_config"]
    predictor = tc["code_predictor_config"]
    speech = json.loads(
        (source / "speech_tokenizer" / "config.json").read_text(encoding="utf-8")
    )
    if (
        cfg["tts_model_type"] != "custom_voice"
        or cfg["tts_model_size"] != "1b7"
        or cfg["tokenizer_type"] != "qwen3_tts_tokenizer_12hz"
        or len(tc["spk_id"]) != 1
        or tc["codec_eos_token_id"] != 2150
        or tc["num_code_groups"] != 16
        or tc["hidden_size"] != 2048
        or tc["num_hidden_layers"] != 28
        or predictor["num_hidden_layers"] != 5
        or predictor["hidden_size"] != 1024
        or speech["output_sample_rate"] != 24000
        or speech["decode_upsample_rate"] != 1920
        or speech["decoder_config"]["num_quantizers"] != 16
    ):
        raise ValueError(
            "Expected the 12 Hz Qwen3-TTS 1.7B architecture with a single custom voice"
        )
    for stage in (tc, predictor):
        if (
            stage["num_attention_heads"],
            stage["num_key_value_heads"],
            stage["head_dim"],
            stage["rope_theta"],
            stage["rms_norm_eps"],
            stage["hidden_act"],
        ) != (16, 8, 128, 1000000, 1e-6, "silu"):
            raise ValueError("Unsupported transformer architecture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Local model folder containing model.safetensors"
    )
    parser.add_argument(
        "output", type=Path, help="New private directory outside the checkout"
    )
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]) or out.is_relative_to(
        source
    ):
        parser.error(
            "Choose an output path outside the source model and code repository"
        )
    validate(source)
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with safe_open(source / "model.safetensors", framework="pt") as weights:
        prefix(weights, source, out)
        for part in range(4):
            talker(weights, part, out)
        residual(weights, source, out)
    with safe_open(
        source / "speech_tokenizer" / "model.safetensors", framework="pt"
    ) as weights:
        decoder(weights, source, out)
    for name in ("vocab.json", "merges.txt"):
        shutil.copyfile(source / name, out / name)
    manifest(out)


if __name__ == "__main__":
    main()
