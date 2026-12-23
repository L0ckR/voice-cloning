"""Export the non-streaming Russian prefix, cached talker, and residual code predictor."""

import json

import numpy as np
from graphs import Graph, rope_table, value
from onnx import TensorProto as T


def fixed_text(g, tokens):
    # These embeddings are constant across all calls to this speaker.
    x = g.weights.get_slice("talker.model.text_embedding.weight")
    x = np.concatenate([x[i : i + 1].float().numpy() for i in tokens])
    for i in (1, 2):
        stem = f"talker.text_projection.linear_fc{i}"
        x = x @ g.load(stem + ".weight").T + g.load(stem + ".bias")
        if i == 1:
            x = x / (1 + np.exp(-x))
    return x


def prefix(weights, source, out):
    cfg = json.loads((source / "config.json").read_text())
    tc = cfg["talker_config"]
    speaker = next(iter(tc["spk_id"].values()))
    g = Graph(weights)
    fixed = fixed_text(
        g,
        [
            cfg["im_start_token_id"],
            cfg["assistant_token_id"],
            198,
            cfg["tts_bos_token_id"],
            cfg["tts_eos_token_id"],
            cfg["tts_pad_token_id"],
        ],
    )
    role, bos, eos, pad = fixed[:3], fixed[3:4], fixed[4:5], fixed[5:]
    codec = g.load("talker.model.codec_embedding.weight")
    pad_audio = codec[[tc["codec_pad_id"]]]
    control = [
        tc["codec_think_id"],
        tc["codec_think_bos_id"],
        tc["codec_language_id"]["russian"],
        tc["codec_think_eos_id"],
        speaker,
    ]
    start = np.concatenate([role, pad + codec[control], bos + pad_audio])
    end = np.concatenate([eos + pad_audio, pad + codec[[tc["codec_bos_id"]]]])
    x = g.embedding("ids", "talker.model.text_embedding.weight")
    x = g.silu(g.linear(x, "talker.text_projection.linear_fc1", bias=True))
    x = g.linear(x, "talker.text_projection.linear_fc2", bias=True)
    x = g.op("Add", x, g.float(pad_audio))
    g.op("Concat", g.float(start), x, g.float(end), axis=0, name="x")
    g.save(
        out / "prefix.onnx", [value("ids", "N", dtype=T.INT32)], [value("x", "S", 2048)]
    )


def block(g, x, stem, rope, mask, past):
    """16 query heads, 8 KV heads, 128 channels. Both backbones use this geometry."""
    norm = g.rms(x, stem + ".input_layernorm")
    attn = stem + ".self_attn"
    q = g.reshape(g.qlinear(norm, attn + ".q_proj"), -1, 16, 128)
    k = g.reshape(g.qlinear(norm, attn + ".k_proj"), -1, 8, 128)
    v = g.reshape(g.qlinear(norm, attn + ".v_proj"), -1, 8, 128)
    q = g.rotary(g.rms(q, attn + ".q_norm"), rope)
    k = g.rotary(g.rms(k, attn + ".k_norm"), rope)
    k = g.op("Transpose", k, perm=[1, 0, 2])
    v = g.op("Transpose", v, perm=[1, 0, 2])
    if past is not None:
        k = g.op("Concat", past[0], k, axis=1)
        v = g.op("Concat", past[1], v, axis=1)
    # Group query heads by KV head, avoiding copies of the entire cache.
    q = g.op("Transpose", g.reshape(q, -1, 8, 2, 128), perm=[1, 2, 0, 3])
    kt = g.op("Transpose", k, perm=[0, 2, 1])
    scores = g.op("MatMul", q, g.unsqueeze(kt, 1))
    scores = g.op("Mul", scores, g.float(128**-0.5))
    if mask is not None:
        scores = g.op("Add", scores, mask)
    probs = g.op("Softmax", scores, axis=-1)
    values = g.op("MatMul", probs, g.unsqueeze(v, 1))
    values = g.reshape(g.op("Transpose", values, perm=[2, 0, 1, 3]), -1, 2048)
    x = g.op("Add", x, g.qlinear(values, attn + ".o_proj"))
    norm = g.rms(x, stem + ".post_attention_layernorm")
    mlp = stem + ".mlp"
    gated = g.op(
        "Mul",
        g.silu(g.qlinear(norm, mlp + ".gate_proj")),
        g.qlinear(norm, mlp + ".up_proj"),
    )
    return g.op("Add", x, g.qlinear(gated, mlp + ".down_proj")), (k, v)


def talker(weights, part, out):
    g = Graph(weights)
    x = "x"
    pos, mask = g.positions(x, "past")
    cs = [
        g.op("Gather", g.init(name, table), pos)
        for name, table in zip(("cos", "sin"), rope_table(2048))
    ]
    presents = []
    for layer in range(7):
        pair = g.gather("past", layer)
        past = g.gather(pair, 0), g.gather(pair, 1)
        x, cache = block(
            g, x, f"talker.model.layers.{part * 7 + layer}", cs, mask, past
        )
        presents.extend(g.unsqueeze(t, 0, 1) for t in cache)
    # Concatenate in [layer, key/value] order, preserving dynamic time.
    all_kv = g.op("Concat", *presents, axis=0)
    g.op("Reshape", all_kv, g.const([7, 2, 8, -1, 128]), name="present")
    inputs = [value("x", "S", 2048), value("past", 7, 2, 8, "P", 128)]
    outputs = [value("y", "S", 2048), value("present", 7, 2, 8, "L", 128)]
    if part == 3:
        x = g.rms(x, "talker.model.norm")
        logits = g.linear(g.gather(x, [-1]), "talker.codec_head")
        g.op("Squeeze", logits, g.const([0]), name="logits")
        outputs.append(value("logits", 3072))
    g.op("Identity", x, name="y")
    g.save(out / f"talker{part}.onnx", inputs, outputs)


def residual(weights, source, out):
    cfg = json.loads((source / "config.json").read_text())
    g = Graph(weights)
    pad = fixed_text(g, [cfg["tts_pad_token_id"]])
    stem = "talker.code_predictor"
    tables = rope_table(16)
    codes = ["first"]
    emb = g.embedding("first", "talker.model.codec_embedding.weight")
    summed = g.op("Add", emb, g.float(pad))
    x = g.op("Concat", g.unsqueeze("hidden", 0), emb, axis=0)
    cache = [None] * 5
    for i in range(15):
        x = g.linear(x, stem + ".small_to_mtp_projection", bias=True)
        mask = None if i else g.float([[0, -1e4], [0, 0]])
        cs = [g.float(t[i + 1 : i + 2] if i else t[:2]) for t in tables]
        for j in range(len(cache)):
            x, cache[j] = block(g, x, f"{stem}.model.layers.{j}", cs, mask, cache[j])
        x = g.rms(x, stem + ".model.norm")
        logits = g.qlinear(g.gather(x, [-1]), f"{stem}.lm_head.{i}")
        values, idx = g.op("TopK", g.reshape(logits, 2048), g.const([50]), count=2)
        probs = g.op("Softmax", g.op("Div", values, g.float(0.88)), axis=-1)
        cdf = g.op("CumSum", probs, g.const(0))
        below = g.op("Cast", g.op("Less", cdf, g.gather("noise", i)), to=T.INT64)
        slot = g.op("Min", g.op("ReduceSum", below, keepdims=1), g.const(49))
        code = g.op("Cast", g.op("Gather", idx, slot), to=T.INT32)
        codes.append(code)
        x = g.embedding(code, f"{stem}.model.codec_embedding.{i}.weight")
        summed = g.op("Add", summed, x)
    g.op("Identity", summed, name="x")
    g.op("Concat", *codes, axis=0, name="codes")
    g.save(
        out / "residual.onnx",
        [value("hidden", 2048), value("first", 1, dtype=T.INT32), value("noise", 15)],
        [value("x", 1, 2048), value("codes", 16, dtype=T.INT32)],
    )
