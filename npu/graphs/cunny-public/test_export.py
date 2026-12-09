#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
"""Compare the actual checkpoint export to an independent CuNNy CPU implementation."""
import os
from pathlib import Path
import unittest

import numpy as np
from onnx.reference import ReferenceEvaluator

from export import calibration, make_model, read_weights


def reference(weights, rgb):
    def conv(x, kernel, bias):
        x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
        result = np.einsum("nhwckl,ockl->nhwo", windows, kernel)
        return result if bias is None else result + bias
    x = rgb
    for layer in ["cin", *(f"conv.{i}" for i in range(len(weights["layers"]) - 1))]:
        x = np.clip(conv(x, weights[layer + ".weight"], weights.get(layer + ".bias")), 0, 1)
    n, h, w, _ = rgb.shape
    x = conv(x, weights["cout.weight"], weights["cout.bias"])
    x = x.reshape(n, h, w, 3, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, 2*h, 2*w, 3)
    # Independent half-pixel bilinear baseline, including sample clamping.
    u = (np.arange(2*w, dtype=np.float32) + .5) * .5 - .5
    v = (np.arange(2*h, dtype=np.float32) + .5) * .5 - .5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = (u-u0)[None, None, :, None], (v-v0)[None, :, None, None]
    src = rgb[:, :, np.clip(u0, 0, w-1), :]*(1-a) + rgb[:, :, np.clip(u0+1, 0, w-1), :]*a
    baseline = src[:, np.clip(v0, 0, h-1), :, :]*(1-b) + src[:, np.clip(v0+1, 0, h-1), :, :]*b
    return np.clip(x + baseline, 0, 1)


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = read_weights(Path(os.environ["CUNNY_WEIGHTS"]))

    def test_output_matches_cunny_and_vela_packing(self):
        h, w = 9, 13
        model = make_model(self.weights, w, h, "reference")
        session = ReferenceEvaluator(model)
        ramp = np.linspace(0, 1, 3*w*h, dtype=np.float32).reshape(1, h, w, 3)
        noise = np.random.default_rng(64).random((1, h, w, 3), dtype=np.float32)
        for rgb in [ramp, noise, np.zeros_like(ramp), np.ones_like(ramp)]:
            with self.subTest(sample=rgb.mean()):
                (packed,) = session.run(None, {"rgb": rgb})
                blocks = packed.reshape(1, h, w, 2, 2, 4)
                self.assertEqual(np.count_nonzero(blocks[..., 3]), 0)
                image = blocks[..., :3].transpose(0, 1, 3, 2, 4, 5).reshape(1, h*2, w*2, 3)
                np.testing.assert_allclose(image, reference(self.weights, rgb), rtol=0, atol=3e-6)

    def test_deterministic_checkpoints_and_calibration(self):
        import tempfile
        def hashes(d):
            return {p.name: p.read_bytes() for p in Path(d).iterdir()}
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            calibration(Path(a), 32, 24)
            calibration(Path(b), 32, 24)
            self.assertEqual(hashes(a), hashes(b))
        a = make_model(self.weights, 960, 540, "cunny_m2x_540_d2s2")
        b = make_model(self.weights, 960, 540, "cunny_m2x_540_d2s2")
        self.assertEqual(a.SerializeToString(deterministic=True), b.SerializeToString(deterministic=True))
        self.assertEqual([d.dim_value for d in a.graph.input[0].type.tensor_type.shape.dim], [1,540,960,3])
        self.assertEqual([d.dim_value for d in a.graph.output[0].type.tensor_type.shape.dim], [1,540,960,16])

    def test_unpinned_checkpoint_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad"
            p.write_bytes(b"not the public checkpoint")
            with self.assertRaisesRegex(ValueError, "pinned public checkpoint"):
                read_weights(p)


if __name__ == "__main__":
    unittest.main()
