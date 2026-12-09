# Source of the Vela NPU daemon and its checker

The Vela NPU system image (`vela-npu-sysext-18.raw`, release asset, sha256
`b4f2f260be4fc2f9339411fafe480ac7ee505caa34e3e9428550a0754e700807`) ships two programs of ours as binaries:
`/usr/lib64/vela-npu/fsr4npud` (the NPU daemon) and `/usr/lib64/vela-npu/fsr4npu-check` (its checker). This folder is their
complete source and build recipe (GPL-3.0-or-later, see [Licence](#licence)). Nothing from Qualcomm is in this folder.

| file | what it is | licence |
|---|---|---|
| `fsr4npud.cpp` | the daemon: serves the socket protocol, registers dma-bufs with QNN, runs the graph on the HTP, power vote, watchdog | GPL-3.0-or-later with the section 7 permission |
| `fsr4npu_proto.h` | the wire protocol (daemon and clients) | same |
| `fsr4npu.h`, `fsr4npu.c` | the client library (used by `fsr4npu-check`) | same |
| `fsr4npu_check.c` | `fsr4npu-check`: runs the graph a few times as an ordinary user and prints timing and an output hash | same |
| `build.sh` | the build (cross-compile for aarch64) | same |
| `Dockerfile` | the toolchain the shipped binaries were built with | same |

The original Linux build uses the Qualcomm AI Engine Direct (QNN) headers and
`vulkan/vulkan.h`. Neither set of headers is included. The optional
`qnn_abi_minimal.h` describes the subset of the QAIRT ABI that the daemon uses.

## Build

You need three things.

1. **Docker** (or any machine with an aarch64 GNU cross toolchain: g++ 13.3, binutils 2.42, glibc 2.39 headers and the Vulkan
   headers 1.3.275; the `Dockerfile` shows the packages).
2. **The Qualcomm AI Engine Direct SDK, version 2.47.0.260601** (QAIRT; only its `include/QNN` headers are used). It is not in
   this repository and may not be redistributed by us. Download it from Qualcomm, after accepting the Qualcomm AI Stack
   License:
   `https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.47.0.260601/v2.47.0.260601.zip`
   (Qualcomm Software Center, "Qualcomm AI Runtime SDK"; the file we checked has sha256
   `d3497e110eae82c35a9152a93c0a18bbede402aaf9faa7a97c8079eb0f522b01`). Unpack it: the folder `qairt/2.47.0.260601`
   contains `include/QNN/QnnInterface.h`. That folder is `QNN_SDK_ROOT`.
3. This folder.

```sh
# from the repository root; <sdk> = the unpacked qairt/2.47.0.260601 folder, <out> = an empty output folder
docker build -t vela-npu-build npu/src
docker run --rm -v "$PWD/npu/src:/src:ro" -v <sdk>:/sdk:ro -v <out>:/out \
  -e QNN_SDK_ROOT=/sdk -e OUT=/out vela-npu-build sh /src/build.sh
```

(On Windows with Git Bash, set `MSYS_NO_PATHCONV=1` and write the host paths as `C:/...`.) On an aarch64 Linux machine
you can run `CROSS= QNN_SDK_ROOT=<sdk> sh npu/src/build.sh` with its native g++ 13 and the Vulkan headers.

`build.sh` writes `fsr4npud`, `fsr4npud.stripped`, `fsr4npu.o` and `fsr4npu-check` into `<out>`. The image builder
`../mk_public_sysext.sh` takes `fsr4npud.stripped` and `fsr4npu-check` from there (its `NPUD_BIN` folder) and sets the
library search path of `fsr4npud` with `patchelf --force-rpath --set-rpath /usr/lib64/vela-npu`.

## Android (Bionic, arm64-v8a)

Build with Android NDK (tested with NDK 30.0.16248370), CMake 3.22.1, and Ninja:

```sh
cmake -S npu/src -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DFSR4NPUD_CLEAN_QNN_ABI=ON -DFSR4NPUD_AS_LIBRARY=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-android
```

Set `BUILD_SHARED_LIBS=OFF` for `libfsr4npud.a`, or `FSR4NPUD_AS_LIBRARY=OFF` for a standalone executable. CMake enables 16 KiB ELF `LOAD` alignment for all Android targets. Omit `-DFSR4NPUD_CLEAN_QNN_ABI=ON` to build against Qualcomm SDK headers in `QNN_SDK_ROOT/include/QNN`; the Linux `build.sh` flow is unchanged.

- **`--alloc ahb`**: Allocates a linear `AHardwareBuffer` BLOB and exports its dma-buf FD via runtime-resolved `AHardwareBuffer_getNativeHandle`, releasing it when the client frees its setup or disconnects. On Android, `--alloc auto` falls back to `ahb` when `/dev/dma_heap/system` fails with `EACCES` or `ENOENT`. The wire protocol and tensor offsets are unchanged; logs go to `logcat` under the `fsr4npud` tag.
- **Runtime dependencies**: The SDK-free build targets the QAIRT 2.48 C ABI (core provider 2.36, system provider 1.11) and still requires compatible Android QAIRT/FastRPC runtime libraries and `.bin` graphs at runtime. Nothing proprietary is included in this repository.
- **Library lifecycle**: Include [`fsr4npud_lib.h`](fsr4npud_lib.h) and call `fsr4npud_run_main` on a dedicated thread inside a separate service process (such as Android `:npu`). `fsr4npud_request_stop` exits the loop cleanly without modifying host signal handlers; join the thread before unloading or restarting. FastRPC hard timeouts still exit the service process with status `75` so Android can restart `:npu`.

Host checks (options/power parser and C header):

```sh
c++ -std=c++17 -DFSR4NPUD_CLEAN_QNN_ABI=1 npu/src/tests/options.cpp -o options-test && ./options-test && rm -f options-test
cc -std=c11 -fsyntax-only npu/src/tests/lib-signatures.c
```

On Linux, `python3 npu/src/tests/library.py PATH_TO_LIB PATH_TO_CHECKER` exercises the C API and IPC under `--backend stub --alloc memfd`.

## How the shipped binaries relate to this source

- Built from the release revision with the `Dockerfile` toolchain, `fsr4npu-check` is byte-identical to the file in the
  image, and `fsr4npud.stripped` with the `patchelf` call above is byte-identical to `fsr4npud` in the image. Two builds give
  the same files.
- Package 17 ships the same daemon as package 16: `fsr4npud` in the image has md5 `7d0c16d250d5a386dd6e30c8214421d0`, built from
  `fsr4npud.cpp` with md5 `7dfde51fee9250bd1423530b5dedc1e6`. Compared with package 15, this source adds the
  power governor (on by default), the start self-check and the graph-set choice (`--graph-set auto|released|low`, see
  [`../graphs/pkg17/README.md`](../graphs/pkg17/README.md)).

- Package 18 ships a daemon with the ANF graph families (several sockets, family loading, graph phases): `fsr4npud` in the image has md5
  `97a022306f16e5cf364c822e6afe82e6` (the stripped build `0b5975490b7d97b30f3498bedea95271` with the RPATH set by `patchelf`), built from
  `fsr4npud.cpp` with md5 `d16de77c0fdb021a56013b18d5cf1964` and `fsr4npu_proto.h` (it adds the phase flag `F_PHASE`
  and the kick value `FSR4NPU_KICK_PHASE`). `fsr4npu-check` in the image is the one of package 17; its sources here are not changed and it was
  not rebuilt for package 18. The daemon was built once from these sources; a second build was not made.

## Licence

The five source files are GPL-3.0-or-later, plus the following additional permission (GPL-3.0 section 7), the same text
that is at the top of each file and in [`../../LICENSING.md`](../../LICENSING.md):

```
Additional permission under GNU GPL version 3 section 7

If you modify this Program, or any covered work, by linking or combining it with the Qualcomm AI Engine Direct (QNN)
runtime libraries or the Qualcomm AI Engine Direct SDK header files (or a modified version of them), containing parts
covered by the terms of the Qualcomm AI Stack License, the licensors of this Program grant you additional permission to
convey the resulting work. This includes loading those libraries at run time (for example with dlopen()).
```

The permission is needed by `fsr4npud.cpp` only (it uses the QNN headers and loads the QNN libraries); the other files carry
the same header so that every file of this folder has one licence. The GPL-3.0 text is the `LICENSE` file at the top of the
repository.
