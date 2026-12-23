"""Check an offline mobile smoke test against the original local PyTorch checkpoint."""

import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from qwen_tts import Qwen3TTSModel


def report(label, reference, actual):
    ref = reference.double().cpu()
    test = torch.from_numpy(actual).double()
    assert ref.shape == test.shape, (label, ref.shape, test.shape)
    cosine = torch.nn.functional.cosine_similarity(ref, test, dim=-1).mean().item()
    rmse = ((ref - test) ** 2).mean().sqrt().item()
    print(f"{label}: mean cosine {cosine:.6f}, RMSE {rmse:.3g}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("diagnostics")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = np.load(args.diagnostics, allow_pickle=False)
    m = Qwen3TTSModel.from_pretrained(
        args.source,
        dtype=torch.float32,
        device_map="cpu",
        attn_implementation="eager",
        local_files_only=True,
    )
    t = m.model.talker
    phrase = "Привет! Сегодня отличная погода. Пойдём гулять?"
    ids = m._tokenize_texts([m._build_assistant_text(phrase)])[0]
    np.testing.assert_array_equal(ids[0, 3:-5].cpu().numpy(), data["ids"])

    # Capture the official prompt before generation. No reference recording needed.
    class Captured(Exception):
        pass

    prompt = {}

    def intercept(*args, **kwargs):
        prompt.update(kwargs)
        raise Captured

    original = t.generate
    t.generate = intercept
    try:
        m.generate_custom_voice(
            text=phrase,
            speaker=next(iter(m.model.config.talker_config.spk_id)),
            language="Russian",
            non_streaming_mode=True,
        )
    except Captured:
        pass
    finally:
        t.generate = original
    prefix = prompt["inputs_embeds"]
    report("Prefix", prefix[0], data["prefix"])
    codes = torch.from_numpy(data["codes"]).long()
    layers = [t.get_input_embeddings(), *list(t.code_predictor.get_input_embeddings())]
    audio_embeddings = sum(layer(codes[:, i]) for i, layer in enumerate(layers))
    # Feed the exact same generated codes to both models so sampling cannot
    # compound small numerical differences into a wholly different waveform.
    x = torch.cat(
        [prefix, audio_embeddings[None, :-1] + prompt["tts_pad_embed"]], dim=1
    )
    hidden = t.model(inputs_embeds=x, use_cache=False).last_hidden_state[
        0, prefix.shape[1] - 1 :
    ]
    report("Hidden", hidden, data["hidden"])
    report("Logits", t.codec_head(hidden)[:, :2048], data["logits"][:, :2048])
    wav = m.model.speech_tokenizer.model.decoder(codes.T[None]).flatten()
    report("Decoder", wav, data["audio"])


if __name__ == "__main__":
    main()
