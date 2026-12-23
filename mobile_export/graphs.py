"""Small, self-contained ONNX graph writer for Qwen3-TTS 12 Hz CustomVoice."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper


def value(name, *shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def pack_q4(weight):
    """Signed 4-bit values in ORT's unsigned, implicit-zero-point (8) layout."""
    groups = weight.reshape(weight.shape[0], -1, 32)
    # Choose the sign of the scale so the largest extremum gets 8 levels.
    lo, hi = groups.min(-1, keepdims=True), groups.max(-1, keepdims=True)
    scale = np.where(-lo >= hi, -lo, -hi) / 8
    scale[scale == 0] = 1
    # Fit the scale to the rounded codes once to reduce average error.
    q = np.round(groups / scale).clip(-8, 7)
    scale = (groups * q).sum(-1, keepdims=True) / (q * q).sum(-1, keepdims=True).clip(
        min=1
    )
    scale[scale == 0] = 1
    q = (np.round(groups / scale).clip(-8, 7) + 8).astype(np.uint8)
    return q[..., ::2] | (q[..., 1::2] << 4), scale.reshape(-1)


class Graph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes = []
        self.initializers = {}
        self.constants = {}
        self.serial = 0

    def load(self, name):
        return self.weights.get_tensor(name).float().numpy()

    def init(self, name, data):
        if name not in self.initializers:
            self.initializers[name] = numpy_helper.from_array(np.asarray(data), name)
        return name

    def const(self, data, dtype=np.int64):
        v = np.asarray(data, dtype)
        key = (v.dtype, v.shape, v.tobytes())
        if key not in self.constants:
            self.constants[key] = self.init(f"c{len(self.constants)}", v)
        return self.constants[key]

    def float(self, x):
        return self.const(x, np.float32)

    def w(self, key):
        if key not in self.initializers:
            self.init(key, self.load(key))
        return key

    def op(self, kind, *args, name=None, count=1, **attrs):
        self.serial += 1
        names = [name or f"v{self.serial}"] + [
            f"v{self.serial}_{i}" for i in range(1, count)
        ]
        self.nodes.append(
            h.make_node(kind, args, names, name=f"{kind}_{self.serial}", **attrs)
        )
        return names if count > 1 else names[0]

    def save(self, path: Path, inputs, outputs):
        graph = h.make_graph(
            self.nodes, path.stem, inputs, outputs, list(self.initializers.values())
        )
        opsets = [h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)]
        model = h.make_model(
            graph, opset_imports=opsets, ir_version=9, producer_name="voice-cloning"
        )
        tmp = path.with_suffix(".tmp")
        onnx.save_model(model, tmp)
        onnx.checker.check_model(str(tmp))
        tmp.replace(path)
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)

    def qlinear(self, x, stem, bias=False):
        key = stem + ".weight"
        if key not in self.initializers:
            packed, scale = pack_q4(self.load(key))
            self.init(key, packed)
            self.init(key + ".scale", scale)
        n, blocks, _ = self.initializers[key].dims
        y = self.op(
            "MatMulNBits",
            x,
            key,
            key + ".scale",
            K=blocks * 32,
            N=n,
            domain="com.microsoft",
            bits=4,
            block_size=32,
            accuracy_level=1,
        )
        return self.op("Add", y, self.w(stem + ".bias")) if bias else y

    def linear(self, x, stem, bias=False):
        key = stem + ".weight"
        if key not in self.initializers:
            self.init(key, self.load(key).T)
        y = self.op("MatMul", x, key)
        return self.op("Add", y, self.w(stem + ".bias")) if bias else y

    def embedding(self, ids, key):
        """Gather int8 first. Expand only selected rows to float to bound peak RAM."""
        if key not in self.initializers:
            w = self.load(key)
            scales = np.abs(w).max(-1, keepdims=True).clip(min=1e-10) / 127
            self.init(key, np.rint(w / scales).astype(np.int8))
            self.init(key + ".scale", scales)
        values = self.op("Cast", self.op("Gather", key, ids), to=T.FLOAT)
        return self.op("Mul", values, self.op("Gather", key + ".scale", ids))

    def rms(self, x, key, eps=1e-6):
        sq = self.op("Mul", x, x)
        mean = self.op("ReduceMean", sq, axes=[-1], keepdims=1)
        norm = self.op("Sqrt", self.op("Add", mean, self.float(eps)))
        return self.op("Mul", self.op("Div", x, norm), self.w(key + ".weight"))

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def reshape(self, x, *shape):
        return self.op("Reshape", x, self.const(shape))

    def unsqueeze(self, x, *dims):
        return self.op("Unsqueeze", x, self.const(dims))

    def gather(self, x, idx, axis=0):
        return self.op("Gather", x, self.const(idx), axis=axis)

    def size(self, x, axis):
        return self.gather(self.op("Shape", x), axis)

    def rotary(self, x, cs):
        a, b = self.op("Split", x, axis=-1, count=2)
        rotated = self.op("Concat", self.op("Neg", b), a, axis=-1)
        return self.op("Add", self.op("Mul", cs[0], x), self.op("Mul", cs[1], rotated))

    def positions(self, x, past=None, window=None):
        p = self.size(past, 3) if past else self.const(0)
        end = self.op("Add", self.size(x, 0), p)
        pos = self.op("Range", p, end, self.const(1))
        keys = self.op("Range", self.const(0), end, self.const(1))
        delta = self.op("Sub", self.unsqueeze(pos, 1), keys)
        visible = self.op("GreaterOrEqual", delta, self.const(0))
        if window:
            visible = self.op(
                "And", visible, self.op("Less", delta, self.const(window))
            )
        mask = self.op("Where", visible, self.float(0), self.float(-1e4))
        return pos, mask


def rope_table(n, dim=128, theta=1e6):
    phase = np.arange(n)[:, None] * theta ** (-np.arange(0, dim, 2) / dim)
    phase = np.tile(phase[:, None, :], (1, 1, 2))
    return np.cos(phase).astype("float32"), np.sin(phase).astype("float32")
