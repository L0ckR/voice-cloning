"""Train an attention LoRA for both stages of the 12 Hz Qwen3-TTS Base."""

import argparse
import math
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import voice as av
from common import (
    BASE,
    CACHE,
    WORK,
    audio,
    base_model,
    clipkey,
    conditioning,
    read,
    write,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn


class LoRA(nn.Module):
    """FP32 master weights. The scaling factor is alpha / rank = 1."""

    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        self.left = nn.Parameter(
            torch.empty(rank, layer.in_features, device=layer.weight.device)
        )
        self.right = nn.Parameter(
            torch.zeros(layer.out_features, rank, device=layer.weight.device)
        )
        nn.init.kaiming_uniform_(self.left, a=math.sqrt(5))

    def forward(self, x):
        z = F.linear(x, self.left.to(x.dtype))
        return self.base(x) + F.linear(z, self.right.to(x.dtype))


def attach(talker, rank):
    patches = {}
    for name, mod in list(talker.named_modules()):
        if not (name.endswith("self_attn") and ".layers." in name):
            continue
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            layer = LoRA(getattr(mod, projection), rank)
            setattr(mod, projection, layer)
            patches[f"{name}.{projection}"] = layer
    if not any(n.startswith("code_predictor.") for n in patches):
        raise ValueError("Missing predictor")
    if not any(n.startswith("model.") for n in patches):
        raise ValueError("Missing talker")
    return patches


def store_adapter(path, patches, spk, epoch):
    weights = {"speaker": spk.detach().contiguous().cpu()}
    for name, layer in patches.items():
        weights[name + ".left"] = layer.left.detach().cpu()
        weights[name + ".right"] = layer.right.detach().cpu()
    tmp = path.with_suffix(".tmp")
    save_file(
        weights,
        str(tmp),
        metadata={
            "base": BASE,
            "epoch": str(epoch),
            "scale": "1",
            "layout": "non_streaming",
        },
    )
    tmp.replace(path)


@torch.no_grad()
def restore_adapter(path, patches, speaker_template):
    """Warm start the existing parameters. AdamW and its schedule start fresh."""
    params = {
        f"{name}.{side}": getattr(layer, side)
        for name, layer in patches.items()
        for side in ("left", "right")
    }
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if (
            meta.get("base") != BASE
            or meta.get("scale") != "1"
            or meta.get("layout") != "non_streaming"
            or not meta.get("epoch", "").isdecimal()
        ):
            raise ValueError("Incompatible adapter metadata")
        if set(handle.keys()) != set(params) | {"speaker"}:
            raise ValueError("Missing or unexpected adapter tensors")
        # Check the whole checkpoint before changing any trainable parameter.
        for key, target in {**params, "speaker": speaker_template}.items():
            value = handle.get_tensor(key)
            if (
                value.shape != target.shape
                or not value.is_floating_point()
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid tensor {key}. Check model and --rank.")
        speaker = handle.get_tensor("speaker").to(speaker_template)
        if not torch.isfinite(speaker).all() or not speaker.any():
            raise ValueError("Invalid speaker embedding")
        for key, parameter in params.items():
            parameter.copy_(handle.get_tensor(key))
    print("Initialized LoRA and speaker from epoch", meta["epoch"])
    return speaker


def repeat_emphasis(training, records, encode_marked=None):
    """Keep ordinary input and optionally add a stress-marked second reading."""
    extra = []
    accented = []
    for example, record in zip(training, records, strict=True):
        marked = record.get("emphasis", False)
        if not isinstance(marked, bool):
            raise TypeError("Expected a boolean emphasis flag")
        if marked:
            text = record.get("marked", record.get("text"))
            if text == record.get("text"):
                extra.append(example)
            elif text.replace("\u0301", "") == record["text"] and encode_marked:
                accented.append(dict(record, text=text))
            else:
                raise ValueError("Invalid marked input")
    if accented:
        extra.extend(encode_marked(accented))
    return training + extra


@torch.no_grad()
def text_prefix(tts, ids, spk, lang):
    t = tts.model.talker
    cfg = tts.model.config
    c = cfg.talker_config

    def text(ids):
        return t.text_projection(t.get_text_embeddings()(ids))

    def indices(*vals):
        return ids.new_tensor([vals])

    def codec(*vals):
        return t.get_input_embeddings()(indices(*vals))

    bos, eos, pad = text(
        indices(cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id)
    ).chunk(3, dim=1)
    role = text(ids[:, :3])
    language = codec(
        c.codec_think_id,
        c.codec_think_bos_id,
        c.codec_language_id[lang.lower()],
        c.codec_think_eos_id,
    )
    body = torch.cat([text(ids[:, 3:-5]), eos], dim=1)
    prefix = torch.cat(
        [
            role,
            pad + language,
            pad + spk.reshape(1, 1, -1),
            bos + codec(c.codec_pad_id),
            body + codec(c.codec_pad_id),
            pad + codec(c.codec_bos_id),
        ],
        dim=1,
    )
    return prefix[0], pad[0]


def check_prefix(tts, spk, lang):
    # Compare against the actual installed generation path, without generating.
    class Stop(Exception):
        pass

    captured = []

    def intercept(**kw):
        captured.append(kw["inputs_embeds"].detach().clone())
        raise Stop()

    sample = "Привет! Как звучит фраза?"
    with patch.object(tts.model.talker, "generate", side_effect=intercept):
        try:
            tts.generate_voice_clone(
                text=sample,
                language=lang,
                voice_clone_prompt=conditioning(spk),
                non_streaming_mode=True,
            )
        except Stop:
            pass
    ids = tts._tokenize_texts([tts._build_assistant_text(sample)])[0]
    prefix, _ = text_prefix(tts, ids, spk, lang)
    torch.testing.assert_close(prefix, captured[0][0], atol=0.002, rtol=0.01)
    print("Verified prefix against generation API", len(prefix))


@torch.no_grad()
def examples(tts, spk, lang, data, codes):
    t = tts.model.talker
    output = []
    for m in data:
        ids = tts._tokenize_texts([tts._build_assistant_text(m["text"])])[0]
        prefix, pad = text_prefix(tts, ids, spk, lang)
        c = codes[clipkey(m)].to(device=t.device, dtype=torch.long)
        assert c.shape[1] == 16
        frame = torch.stack(
            [t.get_input_embeddings()(c[:, 0])]
            + [
                emb(c[:, i + 1])
                for i, emb in enumerate(t.code_predictor.get_input_embeddings())
            ],
            1,
        ).sum(1)
        x = torch.cat([prefix, frame + pad], dim=0)
        # Hidden state at BOS predicts the first code. Last frame predicts EOS.
        y = torch.cat([c[:, 0], c.new_tensor([t.config.codec_eos_token_id])])
        output.append((x, len(prefix) - 1, y, c))
    return output


def losses(t, batch, aux_frames, training):
    x = nn.utils.rnn.pad_sequence([row[0] for row in batch], batch_first=True)
    # Right padding only follows valid frames, so causal attention cannot read it.
    h = t.model(
        inputs_embeds=x, use_cache=False, output_hidden_states=False
    ).last_hidden_state
    states = []
    labels = []
    frames = []
    contexts = []
    for k, (_, start, y, c) in enumerate(batch):
        q = h[k, start : start + len(y)]
        assert len(q) == len(c) + 1
        states.append(q)
        labels.append(y)
        frames.append(c)
        contexts.append(q[:-1])
    main = F.cross_entropy(t.codec_head(torch.cat(states)).float(), torch.cat(labels))
    codes = torch.cat(frames)
    context = torch.cat(contexts)
    # Bound memory for the 15 residual groups. Validation uses fixed positions.
    if len(codes) > aux_frames:
        idx = (
            torch.randperm(len(codes), device=x.device)[:aux_frames]
            if training
            else torch.linspace(0, len(codes) - 1, aux_frames, device=x.device)
            .round()
            .long()
        )
        context = context[idx]
        codes = codes[idx]
    embs = [context, t.get_input_embeddings()(codes[:, 0])]
    for i, layer in enumerate(t.code_predictor.get_input_embeddings()[:-1]):
        embs.append(layer(codes[:, i + 1]))
    out = t.code_predictor.forward_finetune(
        inputs_embeds=torch.stack(embs, dim=1), use_cache=False
    )
    logits = out.logits.float()
    assert logits.shape[:2] == codes[:, 1:].shape
    residual = F.cross_entropy(logits.flatten(0, 1), codes[:, 1:].reshape(-1))
    return torch.stack([main, residual])


def batches(items, bs, rng):
    # Sort within small shuffled groups to keep padding and memory predictable.
    data = list(items)
    if rng:
        rng.shuffle(data)
    blocks = []
    for start in range(0, len(data), bs * 12):
        ordered = sorted(data[start : start + bs * 12], key=lambda x: len(x[0]))
        blocks.extend(ordered[i : i + bs] for i in range(0, len(ordered), bs))
    if rng:
        rng.shuffle(blocks)
    return blocks


@torch.no_grad()
def validate(t, items, args):
    t.eval()
    parts = [losses(t, b, args.frames, False) for b in batches(items, args.batch, None)]
    return torch.stack(parts).mean(0).cpu().tolist()


def main(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.79)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    prefix = "refined_" if args.refined else ""
    train = read(CACHE / f"{prefix}train.json")
    val = read(CACHE / f"{prefix}val.json")
    holdout = set(read(WORK / "holdout.json"))
    train_ids = {x["id"] for x in train}
    val_ids = {x["id"] for x in val}
    ref = read(av.SELECTION)["reference"]
    if (
        train_ids & val_ids
        or (train_ids | val_ids) & holdout
        or ref in (train_ids | val_ids | holdout)
        or not train
        or not val
    ):
        raise ValueError("Check split and reference selection")
    codes = load_file(str(CACHE / "codes.safetensors"))
    rows = av.export_rows(args.export)
    assert 1 <= ref <= len(rows)
    tts = base_model()
    tts.model.requires_grad_(False)
    t = tts.model.talker
    if args.init_adapter:
        with safe_open(str(args.init_adapter), framework="pt", device="cpu") as src:
            spk = src.get_tensor("speaker").to(t.get_input_embeddings().weight)
    else:
        voice = audio(rows[ref - 1][1])
        spk = tts.model.extract_speaker_embedding(voice, sr=24000).detach().clone()
        del voice
    print(
        "Training",
        len(train),
        "validation",
        len(val),
        "speaker norm",
        round(spk.float().norm().item(), 3),
    )
    # Qwen infers talker.dtype from the first parameter. Check the BF16
    # generation path before inserting the FP32 LoRA master weights.
    check_prefix(tts, spk, args.language)
    patches = attach(t, args.rank)
    if args.init_adapter:
        spk = restore_adapter(
            args.init_adapter, patches, t.get_input_embeddings().weight[0]
        )
    training = examples(tts, spk, args.language, train, codes)
    validation = examples(tts, spk, args.language, val, codes)
    if args.refined:
        training = repeat_emphasis(
            training,
            train,
            lambda rows, codes=codes: examples(tts, spk, args.language, rows, codes),
        )
        print("Extra training examples per epoch", len(training) - len(train))
    del codes, train, val
    if args.checkpointing:
        t.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    params = [p for p in t.parameters() if p.requires_grad]
    print("LoRA parameter count", sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    dest = WORK / args.run
    dest.mkdir(parents=True, exist_ok=False)
    n = math.ceil(len(training) / args.batch)
    steps = args.epochs * math.ceil(n / args.accumulate)
    warm = max(2, round(steps * 0.06))
    start = time.monotonic()
    history = []
    best = float("inf")
    step = 0
    for epoch in range(args.epochs + 1):
        train_mean = None
        if epoch:
            t.train()
            blocks = batches(training, args.batch, rng)
            rec = []
            for j in range(0, len(blocks), args.accumulate):
                chunk = blocks[j : j + args.accumulate]
                optimizer.zero_grad(set_to_none=True)
                for b in chunk:
                    pair = losses(t, b, args.frames, True)
                    loss = (pair[0] + args.aux * pair[1]) / len(chunk)
                    loss.backward()
                    rec.append(pair.detach())
                norm = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, error_if_nonfinite=True
                )
                step += 1
                fraction = max(0, (step - warm) / max(1, steps - warm))
                lr = (
                    args.lr
                    * min(step / warm, 1)
                    * (0.18 + 0.82 * (0.5 + 0.5 * math.cos(math.pi * fraction)))
                )
                optimizer.param_groups[0]["lr"] = lr
                optimizer.step()
                if step == 1 or step % 20 == 0 or j + args.accumulate >= len(blocks):
                    print(
                        "epoch",
                        epoch,
                        "step",
                        step,
                        "/",
                        steps,
                        "loss",
                        torch.stack(rec[-20:]).mean(0).tolist(),
                        "grad",
                        round(float(norm), 2),
                        "peakGB",
                        round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        "seconds",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            train_mean = torch.stack(rec).mean(0).tolist()
        cm, cr = validate(t, validation, args)
        metric = cm + args.aux * cr
        if not math.isfinite(metric):
            raise ValueError("Nonfinite validation")
        log = {
            "epoch": epoch,
            "steps": step,
            "train": train_mean,
            "codec": cm,
            "residual": cr,
            "combined": metric,
            "seconds": round(time.monotonic() - start, 1),
            "vram": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        }
        print("Validation", log, flush=True)
        history.append(log)
        write(dest / "history.json", history)
        if epoch:
            store_adapter(dest / f"epoch-{epoch}.safetensors", patches, spk, epoch)
            if metric < best:
                best = metric
                write(dest / "best.json", log)
    print("Finished", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument(
        "--init-adapter",
        type=Path,
        help="Warm start from a saved LoRA and speaker with a fresh optimizer",
    )
    p.add_argument(
        "--refined",
        action="store_true",
        help="Use refined train/val splits and repeat marked training clips once",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--language", default="Russian")
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--aux", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--run", default="run01")
    args = p.parse_args()
    if (
        not args.run
        or Path(args.run).name != args.run
        or args.run in {".", "..", "private"}
    ):
        p.error("Choose a new run directory name")
    main(args)
