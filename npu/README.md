# Vela NPU system part (package 22)

It lets Vela run FSR 4, FSR 4 Fast and (package 18) ANF on the Hexagon NPU of the Snapdragon 8 Gen 2 (SM8550, HTP v73), of the Snapdragon 8 Gen 3
(SM8650, HTP v75: the same v73 graphs on the v75 runtime) and, experimentally,
of the Snapdragon 8 Elite (SM8750, HTP v79: the AYN Odin 3 and other devices with this chip). Without it Vela runs them on the GPU. It is a system part, so installing it needs **sudo once** (your password).

## Install (Desktop mode → Konsole, game closed)

1. Run: `curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/download/v0.12.0/install-vela-npu.sh | sudo sh`
   Nothing else to download: the image carries the Qualcomm QNN runtime; the installer reads 3 DSP files from your device.
2. It ends with `Vela NPU: OK - all NPU graphs checked work` or `Vela NPU: FAILED - <reason>`. Start the game again; the Vela
   panel shows "on the NPU".

When the NPU service starts, it checks one graph with a known input (the start self-check). If the result is wrong on your unit,
it switches to the `low4/` graphs, which are planned for a smaller memory window. If those are wrong too, the NPU stays off and
Vela runs FSR 4 on the GPU. Details and the environment variables: sections "Package 17" and "Package 18" below. If the check fails on both sets, the installer says so ("Vela NPU: off on this unit ...", exit code 3) instead of "FAILED".

Remove: `curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/download/v0.12.0/uninstall-vela-npu.sh | sudo sh`

## Game resolutions on the NPU

Package 17 has the FSR 4 networks of package 14 (rebuilt in a faster form, same output), for these output sizes: 1920x1080, 1600x900 and 1280x720, and the newer 1600x904, 1440x810, 1280x800,
1152x648 and 960x540. At any other size, FSR 4 runs on the GPU.

- On the Retroid Pocket 6, 960x540 has run on the NPU in a game (RE4). The other four new sizes pass the installer's fixed-input
  check on that device but have not been run in a game yet.
- On the Snapdragon 8 Elite the five new sizes are experimental: not tested there yet.
- On the Snapdragon 8 Gen 3 (SM8650) the v73 graphs run on the HTP v75 runtime. The author of PR #6 checked all 17 graphs
  on a Lenovo Legion Tab Gen 3 (TB321FU): same output hashes as on SM8550. We have no SM8650 device to check it ourselves.
- 1366x768 is not supported on the NPU. The panel asks for 1920x1080.

## What it installs

| where | what | from |
|---|---|---|
| `/var/lib/extensions/armada-vela-npu.raw` | release asset `vela-npu-sysext-22.raw` (squashfs systemd system extension, 122 445 824 bytes, sha256 `aaf019b0b1e1803b332cb960dab3e2d9b49c85c2be5c16b9e9c66a096de897f6`, list in `vela-npu-sysext-22.contents.txt`) | `mk_public_sysext.sh`, byte-reproducible (`REPRO22 IDENTICAL`) |
| inside: `/usr/lib64/vela-npu/fsr4npud`, `fsr4npu-check` | the NPU daemon (one process for all FSR 4 graphs) and its checker | ours, GPL-3.0-or-later; source and build steps: [`src/`](src/README.md) |
| inside: `/usr/lib64/vela-npu/nf4*.bin` (17) | the FSR 4.1.1 network compiled for HTP v73 (also used on SM8650, with the HTP v75 runtime): 1920x1080 / 1600x900 / 1280x720 / 1600x904 / 1440x810 / 1280x800 / 1152x648 / 960x540 output × Performance / Ultra Performance, + exact | ours (from AMD's FSR 4 network) |
| inside: `/usr/lib64/vela-npu/low4/nf4*.bin` (17) + `low4/SELFCHECK` | the same 17 graphs planned for a 4 MB memory window, for units whose NPU gives wrong results with the main set; used only if the start self-check fails | ours; recipe and hashes: [`graphs/pkg17/`](graphs/pkg17/README.md) |
| inside: `/usr/lib64/vela-npu/v79/nf4*.bin` (17) | the same 17 graphs compiled for HTP v79 (SM8750), same file names | ours (from AMD's FSR 4 network) |
| inside: `/usr/lib64/vela-npu/anf{360,480,540,648,720}s32.bin` (5) | the ANF super-resolution network as five graph families for HTP v73 (Snapdragon 8 Gen 2), 32 phase graphs per family, for the render canvases 640x360, 854x480, 960x540, 1152x648 and 1280x720 | compiled by us; recipe and hashes: [`graphs/pkg18/`](graphs/pkg18/README.md) |
| inside: `cdsprpcd`, `libcdsprpc.so`, `libcdsp_default_listener.so` | the FastRPC client and the cDSP listener | quic/fastrpc a56e9d4, BSD-3-Clause |
| inside: `/usr/lib64/vela-npu/libQnnHtp.so`, `libQnnHtpV73Stub.so`, `libQnnSystem.so`; `/usr/lib/rfsa/adsp/libQnnHtpV73Skel.so`, `libQairtHtpV73Skel.so`, `libQnnHtpV73.so` | the Qualcomm AI Engine Direct (QNN) runtime 2.47.0.260601 (host part + HTP v73 part) | Qualcomm AI Engine Direct SDK runtime, unmodified, Qualcomm AI Stack License (sha256 of each file in `mk_public_sysext.sh`) |
| inside: `/usr/lib64/vela-npu/libQnnHtpV79Stub.so`; `/usr/lib/rfsa/adsp/libQnnHtpV79Skel.so`, `libQairtHtpV79Skel.so`, `libQnnHtpV79.so` | the same runtime's HTP v79 part (SM8750) | same |
| inside: `/usr/lib64/vela-npu/libQnnHtpV75Stub.so`; `/usr/lib/rfsa/adsp/libQnnHtpV75Skel.so`, `libQairtHtpV75Skel.so`, `libQnnHtpV75.so` | the same runtime's HTP v75 part (SM8650) | same |
| inside: `/usr/share/licenses/armada-vela-npu/Qualcomm-AI-Stack-LICENSE.pdf`, `QNN_NOTICE.txt` | Qualcomm's licence for that runtime (the SDK's `LICENSE.pdf`) and its third-party Notice File, both unchanged (sha256 in `mk_public_sysext.sh`) | Qualcomm AI Engine Direct SDK 2.47.0.260601 |
| inside: `vela-npu.service`, `vela-npu-listener.service`, `vela-npu-setup.service` (source: [`units/`](units/)) | the daemon runs as a dynamic user in group `render`, no capabilities, read-only system; the listener runs as root with 2 capabilities (it needs the root-only `/dev/fastrpc-cdsp-secure`) | ours |
| inside: `vela-npu-setup.service.d/50-vela-npu-chip.conf`, `vela-npu.service.d/50-vela-npu-chip.conf` (source: [`units/`](units/)) | chip selection: on `qcom,sm8550` and `qcom,sm8650` nothing changes; on `qcom,sm8750` the setup unit links `/run/vela-npu/graphs` to `v79/` and each graph's v79 file is mounted read-only over its v73 path | ours |
| inside: `70-vela-npu.rules`, `modules-load.d/vela-npu.conf` | `/dev/fastrpc-cdsp` and `/dev/dma_heap/system` → group `render`, mode 0660: this is how the daemon reaches the NPU without root; loads `system_heap` | ours |
| `/var/lib/extensions/armada-vela-npu-qnn/` (root:root) | directory extension (name kept from the first installer): DSP shell `fastrpc_shell_unsigned_3`, `libc++.so.1`, `libc++abi.so.1` read from the device's own `dsp` partition | the device |
| `/etc/systemd/system/vela-npu-boot.service` | starts the NPU service `vela-npu.service` after the extension merge at every boot | written by the installer |

How the earlier (packages 12–19) 2-view graph files are built: [docs/npu-graphs.md](../docs/npu-graphs.md) (scripts in [`graphs/`](graphs/)).
Starting from package 20, the optimized One-View FSR 4 graphs, W8A8 MLFI FrameGen graphs (`mlfi_s3_320`, `mlfi_fused*`), and Universal NPU SR graphs (`qsr_*`, `cunny_*`) are shipped as prebuilt context binaries inside the NPU sysext image across `v73` / `low4` / `v79` / `v81`; their internal tuning/generation scripts are not published.
What is new in the package 17 graphs (the E-BS form of the main set, the low4 set, md5 and sha256 of every file): [`graphs/pkg17/README.md`](graphs/pkg17/README.md).

The numbers in the main README were measured with an earlier NPU package. Package 14 measured the same on the Retroid Pocket 6
in the games checked (Control 8.32 ms on the NPU). The extension says `ID=armada VERSION_ID=44`; after an armadaOS update with another VERSION_ID,
systemd-sysext stops loading it and the installer must be run again (it refuses other versions unless `--force`).

Package 15 adds the HTP v75 runtime (SM8650) and changes the daemon's power vote: while a game uses the NPU, the daemon
asks for the NPU's turbo voltage level instead of the top one (max). On the Retroid Pocket 6 this left more power to the
GPU when the chip was hot: Deep Rock Galactic at 1920x1080 with FSR 4 on the NPU ran about 6.5 % faster, 1280x720 games the
same. The level is a daemon option: `--power-corner <max|turbo_plus|turbo|nom_plus|nom|svs_plus|svs|svs2|dcvs>` or the
environment variable `FSR4NPUD_POWER_CORNER` (the option wins; a wrong name stops the daemon). `max` gives the vote of
package 14. The other files, the 34 graphs included, are the same as in package 14.

## Package 17 (Vela 0.8.25)

Package 16 (not released on its own) and package 17 add three things to package 15:

- **Start self-check.** At start, `fsr4npud` runs the graph `nf4_k1h_360` three times on a fixed input and compares the output hash
  (`2606832826ab4c91`). Right: the main graphs are used. Wrong: the same check runs on `low4/nf4_k1h_360`; if that is right, every graph
  is loaded from `low4/`; if it is wrong too, the service stops and Vela runs FSR 4 on the GPU instead of showing a broken picture.
  If the check cannot run, the main graphs are used. Some Retroid Pocket 6 and Odin 2 Portal units give wrong NPU results with the
  main graphs (issue #2); the 4 MB plans of the earlier graph form gave right results on the two units we tested.
  Option `--graph-set auto|released|low` or the environment variable `FSR4NPUD_GRAPH_SET` (`released`: no check, as in package 15;
  `low`: always `low4/`, for tests).
- **Faster graphs, same output.** The 17 v73 graphs of the main set are rebuilt in a form that takes the layers' bias through the NPU's
  own bias input (E-BS): bit for bit the same output, 2 to 31 % less NPU time per frame on the Retroid Pocket 6, depending on the size.
  The two 1440x810 graphs keep their earlier files (the new form was not faster there). Details: [`graphs/pkg17/README.md`](graphs/pkg17/README.md).
  The `low4/` graphs use the same form.
- **Power governor on by default.** The daemon lowers the NPU's core power level step by step while the game's frames have time to
  spare, and raises it again when the NPU starts to hold the frame back. `FSR4NPUD_POWER_GOV=0` turns it off (the fixed `turbo`
  vote of package 15). `--power-corner` / `FSR4NPUD_POWER_CORNER` still set the level it starts from.

The image is the same as package 17 apart from the daemon, the unit, the five ANF graph files and the text files that carry the package number (list of differences: package 18 section below). Package 17 was the same as package 15 apart from these graph files, the daemon, and the two text files that carry the package number.
The package 17 image build is byte-reproducible in five of the six builds we made (the same sha256); one build gave another sha256 and
could not be examined afterwards (the build output was lost). The file contents and the listing of the five equal builds are the
shipped ones.

## Security
- Library search paths: only `/usr/lib64/vela-npu` (`fsr4npud` RPATH, `libcdsp_default_listener` RUNPATH), plus `$ORIGIN`
  on the three unmodified Qualcomm host libraries, which resolves to the same root-owned, read-only folder. The builder
  fails on any search path outside `/usr/lib64/vela-npu` and on any home or `/tmp` path string (the Qualcomm runtime's mkstemp template `/tmp/tmp.XXXXXX` excepted; the daemon runs with `PrivateTmp=yes`).
- All files root:root, no setuid/setgid, nothing group- or world-writable (checked by the builder).
- Device access: `/dev/fastrpc-cdsp` and `/dev/dma_heap/system` get group `render`, mode 0660. On armadaOS the default user
  is in `render`, so the user's own programs can open them too (not only the daemon); `/dev/fastrpc-cdsp-secure` (the
  root PD) stays root-only.

## Qualcomm runtime: conditions
- The 14 Qualcomm files are distributed only inside this image (and the armadaOS `vela-npu` package made from it), as part
  of Vela. They are never offered as separate downloads: the Qualcomm AI Stack License allows distribution "as incorporated
  in Your software application", not on a standalone basis (section 1).
- They are unmodified (no strip, no patchelf); the licence and the Notice File ship next to them, unchanged.
- Export control: see section 10(f) of `Qualcomm-AI-Stack-LICENSE.pdf`.
- Building `fsr4npud` (`src/build.sh`) needs the Qualcomm AI Engine Direct SDK (QAIRT 2.47.0.260601) headers: get the SDK from Qualcomm
  (https://softwarecenter.qualcomm.com; exact download in `src/README.md`); no SDK header is in this repository.
- `fsr4npud` is GPL-3.0-or-later with a GPL-3.0 section 7 additional permission to link with and load the Qualcomm runtime
  (`LICENSING.md`).
- The source of `fsr4npud` and `fsr4npu-check` is in [`src/`](src/README.md) (file table, licences, build steps, and how the image's
  binaries relate to it).

## Package 18 (Vela 0.9.0)

Package 18 is package 17 plus ANF. Everything FSR 4 uses is unchanged: the 17 + 17 + 17 FSR 4 graphs, the self-check and the `low4/` set.

- **ANF graphs.** Five files `anf360s32.bin`, `anf480s32.bin`, `anf540s32.bin`, `anf648s32.bin`, `anf720s32.bin` (HTP v73 only; the
  Snapdragon 8 Elite and the Snapdragon 8 Gen 3 do not get ANF). Each holds 32 graphs, one per jitter phase. What they are, how
  they were built and md5/sha256 of each file: [`graphs/pkg18/README.md`](graphs/pkg18/README.md).
- **The daemon** (`fsr4npud`, md5 `97a022306f16e5cf364c822e6afe82e6` in the image, source in [`src/`](src/README.md)) opens one
  socket per graph name, the 17 FSR 4 names and the five `fsr4npud_anf<canvas>s32` ones. A game reaches the family of its own
  render size only. A family loads when its first client connects (about 0.2 to 0.4 s; meanwhile the daemon answers "busy" and the
  upscaler shows SGSR 2), idle families unload, least recently used first.
- **The unit** (`units/vela-npu.service`, md5 `7871586a2e343ce3a4f3488c3860ba49`): the five family sockets are added to `--graphs`,
  and `--max-loaded 4 --max-loaded-graphs 48` replaces `--max-loaded 3` (a family counts 32 graphs, an FSR 4 graph 1; the DSP
  session holds about 52). Known gap: a family requested while every loaded context has a client and the total would pass 48 is
  loaded anyway.
- **The installer** checks the output hash of phase 0 of each family on a Snapdragon 8 Gen 2 (other chips: "not checked"), and says
  "Vela NPU: off on this unit - the NPU gives wrong results here (checked at start); Vela runs FSR 4 on the GPU" when the daemon
  stops with exit code 4 (both FSR 4 graph sets wrong on the start self-check, issue #2), with exit code 3.
- Differences to package 17 (md5 of the files that changed): `diff_17_18` is in the build log of the release; the changed files are
  the daemon, the unit, `MANIFEST.md5`, `extension-release.armada-vela-npu`, the licence `README.txt` and the five ANF files.
- The package 18 image build is byte-reproducible: two builds gave the same sha256.

## Package 19 (Vela 0.10.1)

Package 19 is package 18 plus an energy-efficient NPU daemon, refreshed HTP v79 graphs and startup fix for SM8750, and experimental HTP v81 support for SM8850 (PR #8).

- **Energy-efficient `fsr4npud` v19** (source in [`src/`](src/README.md)): allows Hexagon HTP idle sleep between frames (`1000 us` latency budget, `FSR4NPUD_POWER_SLEEP=1`, `FSR4NPUD_POWER_SLEEPLAT=1000`), lowers the automatic power governor floor to `svs` (`0x40`), and scales the bus corner down together with the core corner (`rails=both`). All 22 graphs (17 FSR 4 v73 + 5 ANF) match bit-exact on SM8550 with lower system power draw and cooler GPU temperatures.
- **HTP v79 (SM8750 / Snapdragon 8 Elite, issue #7):** replaces the 17 package-14 `v79/` graphs with 17 fresh E-BS `v79/` graphs and updates `units/vela-npu-setup-chip.conf` and `units/vela-npu-chip.conf` so SM8750 does not accidentally run the v73 `low4/SELFCHECK` and exit 4.
- **HTP v81 (SM8850 / Snapdragon 8 Elite Gen 5, PR #8):** adds the 4 unmodified QAIRT 2.47.0.260601 V81 runtime libraries (each sha256-checked in `mk_public_sysext.sh`) and 17 E-BS `v81/` graphs.
- The package 19 image build is byte-reproducible (`REPRO19 IDENTICAL`: two builds produce the exact same sha256 `80127f2bc959c158adbfe48e588a744bd45e3a20427da447b4bef1efc69d7bfd`).

## Package 20 (Vela 0.10.2)

Package 20 replaces all 17×4 = 68 FSR 4.1.1 graphs (`v73`, `low4`, `v79`, `v81`) with **One-View** graphs:

- **13.4% to 41.6% faster Hexagon HTP execution** across all 17 resolutions with **0 B VTCM spill** (including the 4 MB `low4` set) and 100% hash parity across all 4 targets (`17/17 PASS` bit-exact on SM8550 hardware).
- **In-game FPS gain under the energy-efficient `fsr4npud` v19 governor (`svs` + idle sleep):** Deep Rock Galactic 1080p HTP drops `13.62 → 9.00 ms` (`-33.9%`), lifting real FPS from `51.3 → 70.4 FPS` (`+37.2%`) on `fsr4` and `54.3 → 77.6 FPS` (`+42.9%`) on `fsr4fast`, with 1:1 visual parity (`PSNR 36.16 dB`). Manor Lords 720p HTP drops `6.83 → 4.55 ms` (`-33.4%`).
- Byte-reproducible (`REPRO20 IDENTICAL`, sha256 `a4abb30b0aca8ce64f3d38abe437529b0c7e2be7137a7024581074bd66c97ba4`, 5.0 MB smaller than package 19).

## Package 21 (Vela 0.11.0)

Package 21 keeps all 68 One-View FSR 4.1.1 graphs from package 20 (with all 22 `low4/*.bin` VTCM headers patched to `8 MiB` for faulty-VTCM SM8550 units), upgrades `fsr4npud` with upscaler-over-FrameGen queue priority, and adds 7 on-demand graphs × 4 HTP targets (`v73`, `low4`, `v79`, `v81`):

- **AMD FSR 4.0.2 ML Frame Generation (`mlfi_s1`, `mlfi_s3`, W8A16):** live-verified with `VELAFGM1` GameMV + Depth + Stage-3-only acceleration, native HDR (`HDR10_scRGB` / `HDR10 PQ`), and `mlfi_s3` compiled with `vtcm_mb=6` on v73 / `vtcm_mb=4` on low4 (`0` pixel artifacts on SM8550 silicon).
- **Universal Any-Game NPU Upscaler (5 QAT INT8 graphs, `0 B` VTCM spill):**
  - Performance (2×): `qsr_m2x_540_qat` (`2.2 ms`), `qsr_m2x_360_qat` (`1.2 ms`)
  - Ultra (2×): `sesr_xl_540` (`6.2 ms`, 1080p), `qsr_l2x_360_qat` (`5.6 ms`, 720p)
  - Quality (1.5×): `qsr_m15x_720` (`11.0 ms`)
- Multi-chip fixes: `vela-npu.service` `CPUAffinity=4 5`, SM8850 `v81/` selfcheck mask + `soc_id` fallback (`618`/`660`/`661`) + `qcom,qcs8550`.
- Byte-reproducible (`REPRO21 IDENTICAL`, sha256 `6c0e974f041cd1268674979c062ad73fc2847f997c1b69c95de172ddef946a8c`).

## Package 22 (Vela 0.12.0)

Package 22 builds on package 21 and adds:

- **Fused On-NPU Universal FrameGen (`mlfi_fused.bin` × 4 HTP targets: `v73`, `low4`, `v79`, `v81`):** single Hexagon HTP graph chaining `mlfi_s1` + native HTP `GridSample` bilinear bridge + `mlfi_s3` (`19.4 ms` pure HTP exec on SM8550, `0.00 ms` CPU bridge vs `8.3–14.8 ms` on 4 CPU cores; `+50%` shown FPS on 1080p `vkcube`, `78.7 shown FPS` / `1.25 ms` GPU in Bright Memory: Infinite 1080p HDR10 with `gamemv=0`).
- **Auto-Eco Multi-Client NPU Governor (`fsr4npud` v0.12):** `--power-preset auto|eco|perf|max`, live `/run/vela-npu/power/npu-power.ini` (uid 1000 writable via `vela-npu-setup.service`), multi-client contention boost + emergency step-up (`< 1 ms`), `write(done)` before stats, 4096-capped latency vectors, `prio=1` starvation fix, and accurate battery wattage readout (`|current_now| * voltage_now`).
- **Multi-chip drop-in fix:** `vela-npu-chip.conf` now bind-mounts `sesr_xl_540.bin`, `qsr_l2x_360_qat.bin`, and `mlfi_fused.bin` on SM8750/SM8850; `install-vela-npu.sh` accepts `--local` as an alias for `--image`.
- Byte-reproducible (`REPRO22 IDENTICAL`, `security gate ok`, sha256 `aaf019b0b1e1803b332cb960dab3e2d9b49c85c2be5c16b9e9c66a096de897f6`).
