"""Repack the Qwen3-TTS ONNX decoder for smaller downloads.

Large kernels are stored as symmetric int8 blocks and the audio codebooks
as float16. DequantizeLinear allows ORT to expand the kernels on demand
instead of materializing a second FP32 decoder during graph optimization.
Refresh the package manifest after replacing the decoder.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_node
from onnx.numpy_helper import from_array, to_array

BLOCK = 32


def quantize(weights):
    """Fit each scale once to its rounded codes before the final rounding."""
    groups = weights.reshape(-1, BLOCK)
    scale = np.abs(groups).max(axis=1, keepdims=True).clip(min=1e-10) / 127
    codes = np.rint(groups / scale).clip(-127, 127)
    numerator = (groups * codes).sum(axis=1, keepdims=True)
    denominator = (codes * codes).sum(axis=1, keepdims=True).clip(min=1)
    scale = (numerator / denominator).clip(min=1e-10)
    return np.rint(groups / scale).clip(-127, 127).astype(np.int8), scale


def compact(model):
    graph = model.graph
    if [v.name for v in graph.input] != ["codes"] or [v.name for v in graph.output] != [
        "audio"
    ]:
        raise ValueError("Expected the standalone waveform decoder")
    expand = []
    # Freeze the list so we never quantize the newly added scales.
    for tensor in tuple(graph.initializer):
        if tensor.data_type != T.FLOAT or len(tensor.raw_data) < 32768:
            continue
        key = tensor.name
        values = to_array(tensor)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite decoder weights")
        if key.startswith("decoder.quantizer."):
            half = values.astype(np.float16)
            if not np.isfinite(half).all():
                raise ValueError("Audio codebook exceeds float16 range")
            tensor.CopyFrom(from_array(half, key + "_fp16"))
            expand.append(make_node("Cast", [tensor.name], [key], to=T.FLOAT))
        elif values.size % BLOCK == 0:
            codes, scale = quantize(values)
            tensor.CopyFrom(from_array(codes, key + "_q"))
            graph.initializer.extend(
                [
                    from_array(scale.ravel(), key + "_s"),
                    from_array(np.array(values.shape, dtype=np.int64), key + "_dims"),
                ]
            )
            expand.extend(
                [
                    make_node(
                        "DequantizeLinear",
                        [tensor.name, key + "_s"],
                        [key + "_r"],
                        axis=0,
                    ),
                    make_node("Reshape", [key + "_r", key + "_dims"], [key]),
                ]
            )
    if not expand:
        raise ValueError("Expected an uncompressed FP32 decoder")
    for node in reversed(expand):
        graph.node.insert(0, node)


def compare(original, compressed, diagnostics):
    """Use a synthetic codes fixture from smoke.py --diagnostics."""
    import onnxruntime as ort

    with np.load(diagnostics, allow_pickle=False) as data:
        codes = data["codes"]
    if codes.ndim != 2 or codes.shape[1] != 16 or not 1 <= len(codes) <= 375:
        raise ValueError("Expected a sequence of 16 audio codes per frame")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.intra_op_num_threads = 4
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False

    def decode(path):
        session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        return session.run(["audio"], {"codes": codes})[0].astype(np.float64)

    a, b = decode(original), decode(compressed)
    if a.shape != b.shape or not np.isfinite(b).all() or a.std() < 1e-4:
        raise ValueError("Invalid reference or compressed output")
    mse = np.mean((a - b) ** 2)
    snr = 10 * np.log10(np.mean(a**2) / max(mse, 1e-30))
    corr = np.corrcoef(a, b)[0, 1]
    print(
        f"Frames {len(codes)}, SNR {snr:.2f} dB, RMSE {mse**0.5:.7f}, correlation {corr:.7f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.is_relative_to(Path(__file__).resolve().parents[1]) or target.exists():
        parser.error("Choose a new file outside the source tree")
    os.umask(0o077)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(args.original)
    compact(model)
    onnx.checker.check_model(model)
    with target.open("xb") as file:
        file.write(model.SerializeToString())
    del model
    print(f"Decoder bytes {args.original.stat().st_size} -> {target.stat().st_size}")
    if args.diagnostics:
        compare(args.original, target, args.diagnostics)


if __name__ == "__main__":
    main()
