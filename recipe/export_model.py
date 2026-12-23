"""Build a standalone single-speaker checkpoint from a local adapter."""

import argparse
import shutil
from pathlib import Path

import torch
from common import BASE, WEIGHTS, read, write
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ASSETS = (
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "speech_tokenizer/config.json",
    "speech_tokenizer/preprocessor_config.json",
    "speech_tokenizer/model.safetensors",
)
SPEAKER_ID = 3000
SPEAKER = "local_voice"


def merge(weight, left, right):
    if (
        weight.shape != (right.shape[0], left.shape[1])
        or right.shape[1] != left.shape[0]
    ):
        raise ValueError("Incompatible adapter matrices")
    return (weight.float() + right.float() @ left.float()).to(weight.dtype)


@torch.no_grad()
def export(adapter, dest):
    torch.set_num_threads(6)
    with safe_open(str(adapter), framework="pt") as handle:
        meta = handle.metadata()
        if meta.get("base") != BASE or meta.get("scale") != "1":
            raise ValueError("Use an adapter from this training recipe")
    delta = load_file(str(adapter))
    cfg = read(WEIGHTS / "config.json")
    cfg["tts_model_type"] = "custom_voice"
    cfg["talker_config"]["spk_id"] = {SPEAKER: SPEAKER_ID}
    cfg["talker_config"]["spk_is_dialect"] = {SPEAKER: False}
    weights = {}
    patches = 0
    with safe_open(str(WEIGHTS / "model.safetensors"), framework="pt") as handle:
        for key in handle.keys():  # noqa: SIM118 - safe_open is not a dict
            if not key.startswith("talker."):
                continue
            val = handle.get_tensor(key)
            module = key.removeprefix("talker.").removesuffix(".weight")
            if module + ".left" in delta:
                val = merge(
                    val, delta.pop(module + ".left"), delta.pop(module + ".right")
                )
                patches += 1
            if key == "talker.model.codec_embedding.weight":
                val = val.clone()
                val[SPEAKER_ID] = delta.pop("speaker").flatten().to(val.dtype)
            weights[key] = val
        if delta or not patches:
            raise ValueError("Unmerged or missing adapter weights")
        dest.mkdir(exist_ok=False, parents=True)
        for file in ASSETS:
            (dest / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WEIGHTS / file, dest / file)
        write(dest / "config.json", cfg)
        save_file(weights, str(dest / "model.safetensors"), metadata={"format": "pt"})
    print("Exported", len(weights), "tensors including", patches, "merged projections")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    export(a.adapter, a.out)
