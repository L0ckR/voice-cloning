"""Waveform decoder. Implement the 12.5 Hz, 16-codebook variant with ONNX ops."""

import json

import numpy as np
from graphs import Graph, rope_table, value
from onnx import TensorProto as T


def transformer(g, x, cfg):
    stem = "decoder.pre_transformer"
    x = g.linear(x, stem + ".input_proj", bias=True)
    pos, mask = g.positions(x, window=cfg["sliding_window"])
    tables = rope_table(2048, cfg["head_dim"], cfg["rope_theta"])
    cs = [
        g.op("Gather", g.init(name, table), pos)
        for name, table in zip(("cos", "sin"), tables)
    ]
    eps = cfg["rms_norm_eps"]
    for i in range(cfg["num_hidden_layers"]):
        layer = f"{stem}.layers.{i}"
        norm = g.rms(x, layer + ".input_layernorm", eps)
        attn = layer + ".self_attn"
        q, k, v = [
            g.reshape(g.linear(norm, f"{attn}.{name}_proj"), -1, 16, 64)
            for name in "qkv"
        ]
        q = g.op("Transpose", g.rotary(q, cs), perm=[1, 0, 2])
        k = g.op("Transpose", g.rotary(k, cs), perm=[1, 2, 0])
        v = g.op("Transpose", v, perm=[1, 0, 2])
        scores = g.op("Mul", g.op("MatMul", q, k), g.float(64**-0.5))
        probs = g.op("Softmax", g.op("Add", scores, mask), axis=-1)
        vals = g.op("Transpose", g.op("MatMul", probs, v), perm=[1, 0, 2])
        proj = g.linear(g.reshape(vals, -1, 1024), attn + ".o_proj")
        x = g.op(
            "Add", x, g.op("Mul", proj, g.w(layer + ".self_attn_layer_scale.scale"))
        )
        norm = g.rms(x, layer + ".post_attention_layernorm", eps)
        mlp = layer + ".mlp"
        gated = g.op(
            "Mul",
            g.silu(g.linear(norm, mlp + ".gate_proj")),
            g.linear(norm, mlp + ".up_proj"),
        )
        proj = g.linear(gated, mlp + ".down_proj")
        x = g.op("Add", x, g.op("Mul", proj, g.w(layer + ".mlp_layer_scale.scale")))
    return g.linear(g.rms(x, stem + ".norm", eps), stem + ".output_proj", bias=True)


def decode_group(g, name, count, offset):
    stem = "decoder.quantizer.rvq_" + name
    summed = None
    for i in range(count):
        book = f"{stem}.vq.layers.{i}._codebook"
        usage = g.load(book + ".cluster_usage").clip(min=1e-5)
        embeddings = g.load(book + ".embedding_sum") / usage[:, None]
        row = g.op(
            "Gather", g.init(book, embeddings), g.gather("codes", offset + i, axis=1)
        )
        summed = row if summed is None else g.op("Add", summed, row)
    kernel = g.load(stem + ".output_proj.weight")
    return g.op("MatMul", summed, g.init(stem + ".output_proj", kernel[:, :, 0].T))


def convolution(g, x, stem, *, up=1, dilation=1, groups=1):
    w = g.w(stem + ".conv.weight")
    b = g.w(stem + ".conv.bias")
    kernel = g.initializers[w].dims[-1]
    if up > 1:
        return g.op("ConvTranspose", x, w, b, strides=[up], pads=[0, kernel - up])
    return g.op(
        "Conv",
        x,
        w,
        b,
        group=groups,
        dilations=[dilation],
        pads=[(kernel - 1) * dilation, 0],
    )


def convnext(g, x, stem):
    h = convolution(g, x, stem + ".dwconv", groups=1024)
    h = g.op("Transpose", h, perm=[0, 2, 1])
    h = g.op(
        "LayerNormalization",
        h,
        g.w(stem + ".norm.weight"),
        g.w(stem + ".norm.bias"),
        epsilon=1e-6,
    )
    h = g.linear(h, stem + ".pwconv1", bias=True)
    erf = g.op("Erf", g.op("Mul", h, g.float(2**-0.5)))
    h = g.op("Mul", g.op("Mul", h, g.float(0.5)), g.op("Add", erf, g.float(1)))
    h = g.linear(h, stem + ".pwconv2", bias=True)
    h = g.op("Mul", h, g.w(stem + ".gamma"))
    return g.op("Add", x, g.op("Transpose", h, perm=[0, 2, 1]))


def snake(g, x, stem):
    alpha = np.exp(g.load(stem + ".alpha"))[None, :, None]
    inv_beta = 1 / (np.exp(g.load(stem + ".beta"))[None, :, None] + 1e-9)
    sin = g.op("Sin", g.op("Mul", x, g.float(alpha)))
    return g.op("Add", x, g.op("Mul", g.op("Mul", sin, sin), g.float(inv_beta)))


def decoder(weights, source, out):
    cfg = json.loads((source / "speech_tokenizer" / "config.json").read_text())[
        "decoder_config"
    ]
    g = Graph(weights)
    x = g.op("Add", decode_group(g, "first", 1, 0), decode_group(g, "rest", 15, 1))
    x = convolution(
        g, g.unsqueeze(g.op("Transpose", x, perm=[1, 0]), 0), "decoder.pre_conv"
    )
    x = transformer(g, g.op("Transpose", g.gather(x, 0), perm=[1, 0]), cfg)
    x = g.unsqueeze(g.op("Transpose", x, perm=[1, 0]), 0)
    for i, stride in enumerate(cfg["upsampling_ratios"]):
        x = convolution(g, x, f"decoder.upsample.{i}.0", up=stride)
        x = convnext(g, x, f"decoder.upsample.{i}.1")
    x = convolution(g, x, "decoder.decoder.0")
    for i, stride in enumerate(cfg["upsample_rates"], 1):
        block = f"decoder.decoder.{i}.block"
        x = snake(g, x, block + ".0")
        x = convolution(g, x, block + ".1", up=stride)
        for j, dilation in enumerate((1, 3, 9), 2):
            stem = f"{block}.{j}"
            h = convolution(
                g, snake(g, x, stem + ".act1"), stem + ".conv1", dilation=dilation
            )
            h = convolution(g, snake(g, h, stem + ".act2"), stem + ".conv2")
            x = g.op("Add", x, h)
    x = snake(g, x, "decoder.decoder.5")
    x = convolution(g, x, "decoder.decoder.6")
    g.op("Clip", g.reshape(x, -1), g.float(-1), g.float(1), name="audio")
    g.save(
        out / "decoder.onnx",
        [value("codes", "T", 16, dtype=T.INT32)],
        [value("audio", "samples")],
    )
