"""Trim a v1 prefix while keeping the original Qwen tokenizer and token IDs.

Only prefix.onnx is written. Keep the original vocab.json and merges.txt.
The prefix output length is 11 + the number of tokens after decomposition.
Words represented by removed tokens may sound different. Use --full-ascii
to retain even rare ASCII code and Latin tokens at the cost of a larger file.
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

EMBED = "talker.model.text_embedding.weight"
WIDTH = 8


def keep(token, piece, full_ascii):
    # Preserve every byte, split UTF-8 token, Cyrillic token, and Russian
    # punctuation. Keep frequent Latin words, initials and proper nouns.
    if token < 256 or "\ufffd" in piece or re.search("[\u0400-\u04ff]", piece):
        return True
    if not re.search("[a-zA-Z]", piece) and re.fullmatch(
        "[\x00-\xbf\u0300-\u036f\u2000-\u2122\u2212]+", piece
    ):
        return True
    if not piece.isascii():
        return False
    return (
        full_ascii
        or (token < 16384 and piece.lstrip().isalpha())
        or bool(re.fullmatch(r" ?(?:[A-Z]{1,5}|[A-Za-z]{1,2})|[A-Z][a-z]+", piece))
        or (token < 32768 and bool(re.fullmatch(r" [A-Z][a-zA-Z]+", piece)))
    )


def plan(folder, full_ascii=False):
    """Expand removed BPE merges into retained IDs without dropping any bytes."""
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    rules = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    pairs = [s.split(" ") for s in rules if s and not s.startswith("#version:")]
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [b for b in range(256) if b not in visible]
    symbols = [chr(b) for b in visible] + [chr(256 + i) for i in range(len(hidden))]
    decode = dict(zip(symbols, visible + hidden, strict=True))
    if len(vocab) != 151643 or len(pairs) != len(vocab) - 256:
        raise ValueError("Expected Qwen v1 byte-level BPE")
    rows, pieces, expansion = [], [], []
    for token in range(len(vocab)):
        if token < 256:
            symbol = symbols[token]
            split = []
        else:
            left, right = pairs[token - 256]
            symbol = left + right
            split = expansion[vocab[left]] + expansion[vocab[right]]
        if vocab[symbol] != token:
            raise ValueError("vocab.json and merges.txt disagree")
        data = bytes(decode[c] for c in symbol)
        if len(split) > WIDTH or keep(
            token, data.decode("utf-8", "replace"), full_ascii
        ):
            split = [len(rows)]
            rows.append(token)
            pieces.append(data)
        if b"".join(pieces[idx] for idx in split) != data:
            raise ValueError("BPE expansion changed UTF-8 bytes")
        expansion.append(split)
    # Row 0 is padding in the remapping table. Real rows start at 1.
    mapping = np.zeros((len(vocab), WIDTH), dtype=np.int32)
    for i, split in enumerate(expansion):
        mapping[i, : len(split)] = [idx + 1 for idx in split]
    return np.asarray(rows, dtype=np.int32), mapping


def transform(model, rows, mapping):
    graph = model.graph
    weights = {item.name: item for item in graph.initializer}
    if (
        list(weights[EMBED].dims) != [151936, 2048]
        or weights[EMBED].data_type != T.INT8
    ):
        raise ValueError("Expected the original int8 v1 prefix")
    for name in (EMBED, EMBED + ".scale"):
        item = weights[name]
        item.CopyFrom(nh.from_array(nh.to_array(item)[rows], name))
    for node in graph.node:
        if node.op_type == "Gather" and node.input[1] == "ids":
            node.input[1] = "rows"
    graph.initializer.extend(
        [
            nh.from_array(mapping, "bpe_map"),
            nh.from_array(np.array([-1], np.int64), "flat_shape"),
            nh.from_array(np.array(0, np.int32), "zero"),
            nh.from_array(np.array(1, np.int32), "one"),
            nh.from_array(np.array(2.0**-16, np.float32), "undo_scale"),
        ]
    )
    nodes = [
        h.make_node("Gather", ["bpe_map", "ids"], ["indices"]),
        h.make_node("Reshape", ["indices", "flat_shape"], ["flat"]),
        h.make_node("Greater", ["flat", "zero"], ["valid"]),
        h.make_node("Compress", ["flat", "valid"], ["selected"], axis=0),
        h.make_node("Sub", ["selected", "one"], ["rows"]),
    ]
    # The original BF16 values are stored as FP32. Multiplication by a
    # power of two allows all projection weights to fit in normal FP16.
    # Only use this transformation if it is exactly reversible.
    for index in (1, 2):
        name = f"talker.text_projection.linear_fc{index}.weight"
        item = weights[name]
        w = nh.to_array(item)
        with np.errstate(over="ignore"):
            half = (w * 2.0**16).astype(np.float16)
        if not np.array_equal(half.astype(np.float32) * 2.0**-16, w):
            continue
        item.CopyFrom(nh.from_array(half, name + ".storage"))
        nodes.append(
            h.make_node("Cast", [name + ".storage"], [name + ".fp32"], to=T.FLOAT)
        )
        nodes.append(h.make_node("Mul", [name + ".fp32", "undo_scale"], [name]))
    for node in reversed(nodes):
        graph.node.insert(0, node)


def verify(source, path, rows, mapping):
    """Compare exact prefix vectors on retained text and on expanded BPE IDs."""
    import onnxruntime as ort
    from smoke import tokenize

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    def load(file):
        return ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])

    baseline = load(source / "prefix.onnx")
    candidate = load(path)
    samples = [
        "Прове́рка: «Новая», — 500 ₽. Ключ №3…",
        "Я люблю музыку! Сыграешь ещё раз?",
        "Привет, WebGPU и Chrome, Windows 11!",
    ]
    for text in samples:
        ids = tokenize(source, text)
        np.testing.assert_array_equal(
            candidate.run(None, {"ids": ids})[0], baseline.run(None, {"ids": ids})[0]
        )
    rng = np.random.default_rng(26)
    for _ in range(10):
        ids = rng.integers(len(mapping), size=97, dtype=np.int32)
        expanded = mapping[ids].ravel()
        reference = rows[expanded[expanded > 0] - 1]
        np.testing.assert_array_equal(
            candidate.run(None, {"ids": ids})[0],
            baseline.run(None, {"ids": reference})[0],
        )
    print("Exact vectors for retained speech and decomposed tokens")


def compact(source, output, full_ascii=False, check=False):
    if output.exists():
        raise FileExistsError("Choose a new prefix path")
    rows, mapping = plan(source, full_ascii)
    model = onnx.load(source / "prefix.onnx")
    transform(model, rows, mapping)
    output.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "prefix.onnx"
        onnx.save_model(model, path)
        onnx.checker.check_model(str(path))
        if check:
            verify(source, path, rows, mapping)
        path.chmod(0o600)
        path.rename(output)
    print("Retained rows", len(rows), "prefix bytes", output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original mobile_v1 directory")
    parser.add_argument(
        "output", type=Path, help="New prefix.onnx path outside the repository"
    )
    parser.add_argument("--full-ascii", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify in ONNX Runtime")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose an output path outside the code repository")
    compact(args.source, args.output, args.full_ascii, args.check)
