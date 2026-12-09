#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
"""Export the public CuNNy-4x24-NVL model to Vela's RGB8 -> D2S2 tensor layout."""
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import pickle

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

UPSTREAM = "906031bb00c15dd6a6bbbaa21c0eb0b724ca8437"
WEIGHTS_SHA256 = "eaf7b5c3561672948f5d1e8621a69010574ddaacc3ec5870d07bb15bac308455"
PRESETS = {360: 640, 540: 960, 720: 1280}
LAYERS = ("cin", *(f"conv.{i}" for i in range(4)), "cout")


def restore_array(data, dtype, shape, order):
    if dtype != np.dtype("<f4") or order != "C":
        raise ValueError("unexpected checkpoint array encoding")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


class PublishedWeights(pickle.Unpickler):
    """Do not import or run globals from an arbitrary pickle."""
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.numeric", "_frombuffer"): restore_array,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"unexpected pickle global: {module}.{name}")
        return allowed[module, name]


def read_weights(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("CuNNy weights do not match the pinned public checkpoint")
    data = PublishedWeights(io.BytesIO(raw)).load()
    if data["layers"] != [24] * 5 or not data["rgb"] or not data["quant"] or data["quant-8"]:
        raise ValueError("unexpected CuNNy checkpoint architecture")
    expected = {f"{key}.weight": (24, 24, 3, 3) for key in LAYERS}
    expected.update({"cin.weight": (24, 3, 3, 3), "cout.weight": (12, 24, 3, 3),
                     "cin.bias": (24,), "cout.bias": (12,)})
    for key, shape in expected.items():
        arr = data[key]
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"invalid parameter: {key}")
    return data


def pack_residual(weights):
    """Convert PyTorch RGB-major phase ordering into Vela's phase-major RGB0."""
    source = weights["cout.weight"]
    out = np.zeros((16, 24, 3, 3), dtype=np.float32)
    bias = np.zeros(16, dtype=np.float32)
    for phase in range(4):
        for rgb in range(3):
            out[phase * 4 + rgb] = source[rgb * 4 + phase]
            bias[phase * 4 + rgb] = weights["cout.bias"][rgb * 4 + phase]
    return out, bias


def bilinear_kernel():
    """Bilinear half-pixel residual skip as 4 RGB0 3x3 convolution outputs."""
    out = np.zeros((16, 3, 3, 3), dtype=np.float32)
    for phase in range(4):
        py, px = divmod(phase, 2)
        ny, nx = py * 2, px * 2
        for c in range(3):
            out[phase * 4 + c, c, 1, 1] = .5625
            out[phase * 4 + c, c, ny, 1] = .1875
            out[phase * 4 + c, c, 1, nx] = .1875
            out[phase * 4 + c, c, ny, nx] = .0625
    return out


def make_model(weights, width, height, name):
    nodes, tensors = [], []
    def tensor(name, value):
        tensors.append(numpy_helper.from_array(np.asarray(value), name=name))
        return name
    def node(op, prefix, *inputs, **attrs):
        nodes.append(helper.make_node(op, inputs, [prefix], name=prefix, **attrs))
        return prefix
    pad = tensor("edge_pad", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))
    lower = tensor("zero", np.float32(0))
    upper = tensor("one", np.float32(1))
    def conv(prefix, inputs, kernel, bias=None):
        args = [node("Pad", prefix + "_border", inputs, pad, mode="edge"),
                tensor(prefix + "_w", kernel)]
        if bias is not None:
            args.append(tensor(prefix + "_b", bias))
        return node("Conv", prefix, *args, kernel_shape=[3, 3])
    original = node("Transpose", "input_nchw", "rgb", perm=[0, 3, 1, 2])
    x = original
    for i, layer in enumerate(LAYERS[:-1]):
        x = conv(f"conv{i}", x, weights[layer + ".weight"], weights.get(layer + ".bias"))
        x = node("Clip", f"clamp{i}", x, lower, upper)
    residual_w, residual_b = pack_residual(weights)
    residual = conv("residual", x, residual_w, residual_b)
    baseline = conv("bilinear_skip", original, bilinear_kernel())
    combined = node("Add", "added", residual, baseline)
    bounded = node("Clip", "bounded", combined, lower, upper)
    node("Transpose", "d2s2", bounded, perm=[0, 2, 3, 1])
    graph = helper.make_graph(nodes, name,
        [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, height, width, 3])],
        [helper.make_tensor_value_info("d2s2", TensorProto.FLOAT, [1, height, width, 16])],
        initializer=tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              ir_version=8, producer_name="DroidDeck CuNNy export")
    helper.set_model_props(model, {"cunny_commit": UPSTREAM, "cunny_sha256": WEIGHTS_SHA256})
    onnx.checker.check_model(model, full_check=True)
    return model


def calibration(out, width, height):
    """Synthetic RGB fixtures, independent of user files or game captures."""
    x = np.arange(width, dtype=np.int32)[None, :]
    y = np.arange(height, dtype=np.int32)[:, None]
    rng = np.random.Generator(np.random.PCG64(0xCDD2026))
    patterns = [
        ((x + y) % 256, (x + 3*y) % 256, (3*x - y) % 256),
        (((x//4 + y//4) % 2)*255, ((x//9 + y//17) % 2)*255, ((x//23 + y//7) % 2)*255),
        (np.broadcast_to((x % 256), (height, width)), np.broadcast_to((y % 256), (height, width)),
         ((x+y)//8 % 2)*255),
        tuple(rng.integers(0, 256, size=(3, height, width), dtype=np.uint16)),
    ]
    names = []
    for i, pattern in enumerate(patterns):
        p = out / f"calibration-{i:02}.raw"
        (np.stack(pattern, axis=-1).astype("<f4") / np.float32(255)).tofile(p)
        names.append(p.name)
    (out / "calibration.txt").write_text("\n".join(names) + "\n", encoding="ascii")
    # The Vulkan layer reads native buffers as UNORM8, never converter floats.
    encoding = {"bitwidth": 8, "dtype": "int", "is_symmetric": "False",
                "min": 0.0, "max": 1.0, "offset": 0, "scale": 1/255}
    encodings = {"activation_encodings": {k: [encoding] for k in ("rgb", "d2s2")},
                 "param_encodings": {}}
    (out / "io-encodings.json").write_text(json.dumps(encodings, indent=2) + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--height", type=int, choices=PRESETS, default=540)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = f"cunny_m2x_{args.height}_d2s2"
    model = make_model(read_weights(args.weights), PRESETS[args.height], args.height, name)
    (args.out / f"{name}.onnx").write_bytes(model.SerializeToString(deterministic=True))
    calibration(args.out, PRESETS[args.height], args.height)


if __name__ == "__main__":
    main()
