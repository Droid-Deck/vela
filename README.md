<div align="center">

<img src="docs/banner.png" alt="Vela: FSR 4 on your handheld's NPU" width="100%">

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)
[![Platform: armadaOS](https://img.shields.io/badge/platform-armadaOS-16324a)](#supported-devices)
[![Chip: Snapdragon handhelds](https://img.shields.io/badge/chip-Snapdragon%20handhelds-6fb7e6)](#supported-devices)
[![Release](https://img.shields.io/github/v/release/zrprod9-cmyk/vela?color=2ea043)](../../releases/latest)
[![Decky plugin](https://img.shields.io/badge/Decky-plugin-8a5cf6)](https://github.com/SteamDeckHomebrew/decky-loader)

<a href="https://buymeacoffee.com/zrprod9"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-zrprod9-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" alt="Buy me a coffee"></a>

[Performance](#performance) · [Install](#install) · [Games](#games) · [How it works](#how-it-works) · [FAQ](#faq) · [Report a problem](#report-a-problem)

</div>

**Vela** is a [Decky Loader](https://github.com/SteamDeckHomebrew/decky-loader) plugin for **armadaOS** on Snapdragon handhelds.
It brings **FSR 4 upscaling**, **ML Frame Generation (2× / 3×)**, and a **Universal NPU Upscaler** to your games — running the neural networks on the handheld's **Hexagon NPU** so the GPU stays free for the game.

In games with **DLSS, FSR 2/3 or XeSS** (DirectX 12, DirectX 11 and Vulkan), Vela lets you swap in **FSR 4**, **FSR 4 Fast**, **ANF**, **FSR 3**, **DittoSR** or **SGSR 2**. In games without any built-in upscaler, you can still use **Universal NPU Upscale** and **FrameGen**.

<p align="center">
  <a href="docs/compare.png"><img src="docs/compare.png" alt="Bright Memory: Infinite on Retroid Pocket 6, five upscalers at the same spot" width="100%"></a>
  <br><sub>Bright Memory: Infinite on Retroid Pocket 6, 640×360 → 1920×1080 (click for full size).</sub>
</p>

## Features

| | |
|---|---|
| 🧠 **FSR 4 on the NPU** — AMD's FSR 4 network runs on the Hexagon NPU (~3.8 ms at 1080p, ~1.8 ms at 720p), leaving the GPU free for the game | ⚡ **FSR 4 Fast** — lighter mode of FSR 4, nearly as fast on the GPU as SGSR 2 with much sharper image quality |
| 🎞 **NPU Frame Generation (2× / 3×)** — AMD FSR 4.0.2 ML FrameGen on the NPU with GameMV & Universal modes, HUD protection, HDR10/scRGB, and Base FPS Cap | 🔍 **Universal NPU Upscale** — Quality (720p), Balanced (540p), and Performance (540p) NPU upscaling for games without DLSS / FSR / XeSS |
| 🎮 **Works with DLSS, FSR 2/3 and XeSS** — DirectX 12, DirectX 11, and native Vulkan games, plus automatic profiles for Control, Resident Evil 4, and Deep Rock Galactic | 🛡 **Built-in conflict guard** — automatically detects conflicting launch options (`RP6FG`, `lsfg`, disabled Gamescope WSI) and removes them in one click |
| 🔁 **Switch while playing** — change upscalers or toggle FrameGen live; **Off** restores the game cleanly | 🩺 **Report a problem** — one button collects and sends an anonymised report, only when you press Send |

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/perf-light.svg">
  <img alt="Vela 0.15.7 and NPU Package 26 performance on Retroid Pocket 6" src="docs/perf-light.svg" width="100%">
</picture>

- **FSR 4 on the NPU** is nearly **2× faster** in NPU Package 26 (**6.9 → 3.8 ms** at 1080p, **3.2 → 1.8 ms** at 720p) with zero loss in image quality.
- **GameMV FrameGen** runs **2.3× faster on the NPU** (**2.2 → 0.95 ms**) and **25% lighter on the GPU** while keeping full HUD protection, so combining FSR 4 + FrameGen stays smooth.

## Models

| model | what it is |
|---|---|
| **FSR 4** | AMD's FSR 4 network (best image quality). Runs on the NPU when the Vela NPU part is installed, otherwise on the GPU. Works in DX12, DX11, and native Vulkan games |
| **FSR 4 Fast** | Lighter mode of FSR 4 — within ~0.9 ms GPU of SGSR 2 while keeping FSR 4 sharpness and stability |
| **ANF** | Qualcomm Adreno Neural Fusion on the NPU (Snapdragon 8 Gen 2 & 8 Gen 3), between SGSR 2 and FSR 4 in quality |
| **FSR 3** | AMD FSR 3.1 (GPU) |
| **DittoSR** | Vancete's DittoSR, a sharp non-neural upscaler about as fast as SGSR 2 (DX12 and DX11 games) |
| **SGSR 2** | Qualcomm Snapdragon Game Super Resolution 2, the lightest GPU-only upscaler |
| **Universal NPU** | On-NPU upscaling (Quality / Balanced / Performance) for games that have no DLSS, FSR, or XeSS |
| **Off** | The game untouched |

## Supported devices

| device | chip | status |
|---|---|---|
| Retroid Pocket 6 | Snapdragon 8 Gen 2 | ✅ Everything supported: FSR 4, FrameGen & Universal Upscale on the NPU |
| AYN Odin 2 / Odin 2 Mini / Odin 2 Portal / Thor | Snapdragon 8 Gen 2 | ✅ Same chip as the Retroid Pocket 6 |
| Lenovo Legion Tab Gen 3 & other 8 Gen 3 devices | Snapdragon 8 Gen 3 | 🧪 FSR 4, FrameGen & Universal Upscale on the NPU (community-verified) |
| AYN Odin 3 & other 8 Elite devices | Snapdragon 8 Elite | 🧪 FSR 4, FrameGen & Universal Upscale on the NPU (Package 26 graphs, experimental) |
| Snapdragon 8 Elite Gen 5 devices | Snapdragon 8 Elite Gen 5 | 🧪 FSR 4, FrameGen & Universal Upscale on the NPU (Package 26 graphs, experimental) |
| Retroid Pocket 5 / Retroid Pocket Mini | Snapdragon 865 | FSR 3 and SGSR 2 on the GPU (no NPU FSR 4) |

You need **armadaOS** with **Decky Loader**.

## Games

| works | does not work |
|---|---|
| **Upscaler swap (FSR 4 / FSR 3 / SGSR 2):** Resident Evil 4, Control, Bright Memory: Infinite, Deep Rock Galactic, Cyberpunk 2077, The Witcher 3, Manor Lords, and other games with DLSS, FSR 2/3, or XeSS | Online games with kernel anti-cheat |
| **Universal NPU Upscale & FrameGen:** works even in games without DLSS / FSR / XeSS (e.g. Dragon Quest XI S, Metaphor: ReFantazio, GTA IV, indie & older titles) | Games locked below ~20 FPS (FrameGen auto-pauses until base FPS recovers) |

Tell us how your games run: [Report a problem](#report-a-problem).

## Install

> [!NOTE]
> You can install or update Vela from **DeckyHub / Armada Store** when available, or install the release zip directly below.

**1. The plugin**

1. Download `vela-<version>.zip` from the [latest release](../../releases/latest).
2. In Decky: gear icon → **Developer** (developer mode on) → **Install Plugin from ZIP File** → pick the zip.
3. Vela appears in the Quick Access menu.

**2. The NPU part** (recommended — unlocks FSR 4 on the NPU, FrameGen, and Universal NPU Upscale). In Desktop mode, open Konsole, close any running game, and run:

```sh
curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh | sudo sh
```

It asks for your password once and ends with `Vela NPU: OK`. Without it, FSR 4 falls back to the GPU. Details and removal:
[npu/README.md](npu/README.md).

FSR 4 runs on the NPU at 1920×1080, 1600×904, 1600×900, 1440×810, 1280×800, 1280×720, 1152×648, and 960×540. 1366×768 is not supported on the NPU.

<details>
<summary><b>Update and removal</b></summary>

- **Update the plugin:** when a new version is out, the Vela panel shows it (checks once a day, or press **Check now**). Press **Update** and confirm in Decky, or install the new zip manually.
- **Update the NPU package:** re-run the Konsole command above with no game running.
- **Take Vela out of a game:** Vela panel → **Off**. Vela does not modify your game folder (it mounts files only while the game runs), and **Off** restores everything cleanly.
- **Remove the plugin:** set every game to **Off** first, then uninstall Vela in Decky.

</details>

## Usage

1. Select a game in your Steam library and open Quick Access → **Vela**.
2. **Upscale tab:** pick **FSR 4** / **FSR 4 Fast** (or **Universal NPU** for games without DLSS/FSR/XeSS). Restart the game once after enabling Vela for the first time; after that, models switch live while playing.
3. **In the game's settings:** pick the upscaler shown in the panel hint (e.g. DLSS, XeSS, or FSR). For *Control*, *Resident Evil 4*, and *Deep Rock Galactic*, Vela configures this automatically.
4. **FrameGen tab:** toggle **2×** or **3×** Frame Generation live and optionally set a **Base FPS Cap** (e.g. 30 or 40 FPS) for steady pacing.
5. If a game asks for DX11 or DX12, choose **DX12** (DirectX 11 works too, but DX12 is the best-tested path).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/how-it-works-light.svg">
  <img alt="Game, then Vela's OptiScaler fork, then the FSR 4 provider; each frame the network runs on the Hexagon NPU" src="docs/how-it-works-light.svg" width="100%">
</picture>

Vela uses its own fork of [OptiScaler](https://github.com/optiscaler/OptiScaler) (based on
[justradical/Sloptiscaler](https://github.com/justradical/Sloptiscaler)) to intercept the game's upscaler, a Vulkan FSR 4
provider, and lightweight Vulkan layers that offload upscaling and Frame Generation to the Hexagon NPU. If the NPU is ever busy or unavailable, frames seamlessly fall back to the GPU so the game never stalls.

Vela's files stay in its own folder. When a game starts, a small launcher overlays them for that session only, so your installed game files are never modified and Steam's file verification stays clean.

## Report a problem

Vela panel → **System** → **Report a problem** → pick what went wrong → **Collect report** → review the files → **Send**. You get a number **`VELA-XXXXXX`**; quote it when you [open an issue](../../issues/new/choose).

## FAQ

<details>
<summary><b>Why the NPU?</b></summary>

The neural network is the heaviest part of FSR 4 and ML Frame Generation. Snapdragon handhelds have a dedicated Hexagon NPU built for this work, so Vela runs the neural networks there in parallel while leaving the GPU free to render the game.
</details>

<details>
<summary><b>Is it AMD's FSR 4?</b></summary>

The **FSR 4** model runs AMD's FSR 4.1.1 network through a Vulkan provider built from
[dvj5411/fsr4vk](https://github.com/dvj5411/fsr4vk). **FSR 4 Fast** uses the same network with lighter GPU passes around it. **FrameGen** runs AMD's FSR 4.0.2 ML Frame Generation networks on the NPU. Vela is an independent project and not an official AMD product.
</details>

<details>
<summary><b>Does it work on the AYN Odin 3 and other Snapdragon 8 Elite devices?</b></summary>

Yes, experimentally: install NPU Package 26 as shown above. We don't have a Snapdragon 8 Elite unit in-house yet, so please send a report and let us know how it runs.
</details>

## Known issues

- Do not use the Decky **OptiScaler** plugin or another frame generator (**`RP6FG=1`**, Lossless Scaling **`lsfg`**) on the same game as Vela — Vela's conflict detector warns you and can clean launch options in one click.
- Before uninstalling Vela, set your games to **Off**.

## Privacy

Once a day Vela checks GitHub for a newer release (sending only Vela's version number; can be turned off in the panel). Apart from that, Vela never sends anything on its own. **Report a problem** collects run logs, Vela settings for that game, and system versions, strips usernames, device names, IDs, addresses, and passwords, and shows you every file before sending. A local copy stays in `~/homebrew/settings/upscale/reports`. To delete a sent report, send us its `VELA-…` number.

## Source and licences

Everything is GPL-3.0 open source: the plugin (`plugin/`), our OptiScaler fork patches (`fork/`), the FSR 4 provider (`provider/`), the NPU Vulkan layers (`npu-layer/`), and the NPU daemon & scripts (`npu/`). The NPU package includes Qualcomm's AI Engine Direct runtime under Qualcomm's licence. Details: [LICENSING.md](LICENSING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

Bug reports with a `VELA-XXXXXX` number, game compatibility feedback, and pull requests are welcome. Build the plugin with `pnpm install && pnpm build`, then `build_zip.py`.

## Support

If Vela makes your games look better, you can [buy me a coffee](https://buymeacoffee.com/zrprod9) ☕

## Credits

- **OptiScaler** team: https://github.com/optiscaler/OptiScaler
- **justradical / Sloptiscaler**, the ARM64EC OptiScaler build our fork starts from: https://github.com/justradical/Sloptiscaler
- **AMD** for FSR 4, FSR 3 and the FidelityFX SDK; **dvj5411/fsr4vk** for the Vulkan FSR 4 provider.
- **Qualcomm** for Snapdragon Game Super Resolution and AIMET QuickSRNet.
- **Vancete** for DittoSR: https://github.com/Vancete/DittoSR
- **OptiPatcher**, **fakenvapi**, **LatencyFleX** (see the notices).
- **armadaOS / Armada developers** and **Decky Loader**.

<sub>Vela is an independent project. FSR is a trademark of AMD, Snapdragon and Hexagon are trademarks of Qualcomm, DLSS is a trademark of NVIDIA; Vela is not affiliated with or endorsed by them.</sub>
