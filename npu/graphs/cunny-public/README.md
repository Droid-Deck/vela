# Public-source CuNNy graph recipe

This is a source-only recipe for the LGPLv3 [public CuNNy RGB checkpoints](https://github.com/funnyplanter/CuNNy/tree/906031bb00c15dd6a6bbbaa21c0eb0b724ca8437). It does not repackage any precompiled Vela graph or Qualcomm runtime library. CuNNy is by funnyplanter; its [license](https://github.com/funnyplanter/CuNNy/blob/906031bb00c15dd6a6bbbaa21c0eb0b724ca8437/LICENSE), training source and checkpoint are at the pinned commit.

## Export and CPU check

Use Python 3.11 with the pinned requirements. Obtain the original checkpoint from the linked source:

```sh
python3 -m pip install -r requirements.txt
curl -fL https://raw.githubusercontent.com/funnyplanter/CuNNy/906031bb00c15dd6a6bbbaa21c0eb0b724ca8437/pretrained/4x24-NVL.pickle -o weights.pickle
CUNNY_WEIGHTS="$PWD/weights.pickle" python3 -m unittest -v
python3 export.py --weights "$PWD/weights.pickle" --height 540 --out export-540
```

The exporter accepts only the pinned original `4x24-NVL`, `3x12-NVL`, and `4x16-NVL` checkpoints. The two smaller variants trade model capacity for a chance at lower latency; their hardware and image-quality results must be evaluated separately. It rejects every other checkpoint before parsing. The tests compare actual pixels against an independent implementation of the released CuNNy shader on ramps, noise and flat colors. They cover edge padding, the bilinear skip, RGB phase order, the padding channel, and deterministic exports. No game or user data is needed for calibration.

## Build a Pocket FIT / SM8750 (v79) context

On x86-64 Linux, get [QAIRT 2.48.0.260626 directly from Qualcomm](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) and prepare its Python 3.12 host environment according to the SDK documentation. Then run:

```sh
QAIRT_SDK_ROOT=/path/to/qairt/2.48.0.260626 ./build_context.sh weights.pickle 540 build-v79
```

The builder accepts 360p, 540p and 720p input canvases for 2× scaling. It uses the HTP compiler’s O=3 optimization and an 8 MB scratch budget on v79. Use separate output directories for each checkpoint; the fixed test filename is the same. It checks the serialized context metadata before exposing an output: RGB8 NHWC input, 16-channel D2S2 RGB0 output, and 8-bit normalized quantization with exact external endpoints. A compiler success alone is not evidence that these tensors are safe to use. The ONNX and calibration steps are deterministic; do not assume byte-for-byte parity across QAIRT compiler versions or parity with Vela's separately tuned graphs. Recheck actual output and performance on hardware before distribution.

The open layer and the model recipe are distinct from the target-device runtime. A normal target-SDK-36 Android test app with no native libraries installed on a Pocket FIT Elite was able to load system `libcdsprpc.so` but could not load any of the four required QNN libraries. That is one firmware/device, not a statement about every Snapdragon device. No SDK libraries, firmware files, upstream graph binaries, or runtime installer are included here.
