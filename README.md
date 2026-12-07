<div align="center">

<img src="docs/banner.png" alt="Vela: FSR 4, Frame Generation and AI Upscaling on your Snapdragon handheld's Hexagon NPU" width="100%">

<br>

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)
[![Platform: armadaOS](https://img.shields.io/badge/platform-armadaOS-16324a)](#supported-devices)
[![Chip: Snapdragon handhelds](https://img.shields.io/badge/chip-Snapdragon%208%20Gen%202%20%7C%208%20Gen%203%20%7C%208%20Elite-38bdf8)](#supported-devices)
[![Release](https://img.shields.io/github/v/release/zrprod9-cmyk/vela?color=2ea043)](../../releases/latest)
[![Decky plugin](https://img.shields.io/badge/Decky-plugin-8a5cf6)](https://github.com/SteamDeckHomebrew/decky-loader)

<a href="https://buymeacoffee.com/zrprod9"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-zrprod9-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" alt="Buy me a coffee"></a>

[Image Quality](#games-with-built-in-upscalers) · [FrameGen](#npu-frame-generation) · [Games Without Upscalers](#games-without-built-in-upscalers) · [FPS & Battery](#performance-and-battery-life) · [Install](#install) · [Supported Devices](#supported-devices) · [FAQ](#faq)

</div>

**Vela** is an open-source [Decky Loader](https://github.com/SteamDeckHomebrew/decky-loader) plugin for **armadaOS** on Snapdragon handhelds. It brings **FSR 4 AI upscaling**, **2× / 3× / 4× NPU Frame Generation**, and a **Universal NPU Upscaler** to your PC games, running the heavy neural networks on your handheld's dedicated **Hexagon NPU** so the GPU stays free to render the game.

- **Games with DLSS, FSR 2/3, or XeSS** (DirectX 12, DirectX 11, and Vulkan): swap in **FSR 4**, **FSR 4 Fast**, **FSR 3**, or **SGSR 2**, and switch models live while playing.
- **Games without any built-in upscaler** (indies, JRPGs, classics, older PC games): sharpen `540p`, `720p`, or `800p` straight to crisp `1080p`, `1200p`, or `1440p` on the NPU with higher FPS and lower battery draw.
- **Stack FrameGen on top**: multiply smoothness (`2×`, `3×`, `4×`, `Auto`, or `Target 60 / 90 / 120 / 144 FPS`) with built-in HUD protection and VRR OLED pacing.

---

## Games with Built-in Upscalers

Running FSR 4 on a handheld GPU alone overloads the graphics chip (`17.1 FPS` in *Cyberpunk 2077*). Offloading FSR 4 to the **Hexagon NPU** jumps straight to **`24.6-25.5 FPS`** (`+44-50%` faster than GPU FSR 4, `+63-69%` faster than Native 1080p) with near-native clarity that cleanly beats built-in FSR 3.1.

<p align="center">
  <a href="docs/compare-cyberpunk.png">
    <img src="docs/compare-cyberpunk.png" alt="Cyberpunk 2077 on Retroid Pocket 6: Native 1080p vs Built-in FSR 3.1 vs Vela FSR 4 on Hexagon NPU" width="100%">
  </a>
  <br>
  <sub><b>Cyberpunk 2077</b> on Retroid Pocket 6 (1080p built-in benchmark, 360p -> 1080p upscaled, true 1:1 crops; click for full size).</sub>
</p>

| Mode (Cyberpunk 2077, 1080p) | Render -> Output | Avg FPS | Median FPS | 1% Low | System Power* | Visual & Smoothness Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Native 1080p** (Vela Off) | `1920×1080` | `15.1 FPS` | `15.2` | `10.4` | `7.4 W` | Sharp baseline, too heavy for handheld play |
| **FSR 4 on GPU** *(No NPU)* | `640×360 -> 1080p` | `17.1 FPS` | `17.2` | `12.4` | `8.2 W` | GPU overloaded by neural network (`+13%` only) |
| **Built-in FSR 3.1** *(GPU)* | `640×360 -> 1080p` | `25.6 FPS` | `28.0` | `15.6` | `8.1 W` | Fast, but blurry text and shimmering edges |
| **Vela FSR 4** *(Hexagon NPU)* | `640×360 -> 1080p` | **`24.6 FPS`** | `27.4` | `14.1` | `8.4 W` | **`+44%` over GPU FSR 4**, near-native sharpness |
| **Vela FSR 4 Fast** *(Hexagon NPU)* | `640×360 -> 1080p` | **`25.5 FPS`** | **`28.7`** | **`15.6`** | **`8.1 W`** | **`+50%` over GPU FSR 4**, matches FSR 3.1 speed |
| **Vela FSR 4 Fast + FrameGen 2×** *(NPU)* | `640×360 -> 1080p` | **`48.2 FPS`** | **`51.2`** | `15.3 base` | **`8.3 W`** | **`3.2×` smoother than Native** for just `+0.15 W` |

<sub>*Measured directly on Retroid Pocket 6 (Snapdragon 8 Gen 2, armadaOS, screen backlight off). Add ~1.5 W for typical OLED screen brightness.</sub>

---

## NPU Frame Generation

<p align="center">
  <img src="docs/banner-framegen.png" alt="Vela NPU Frame Generation: 2x, 3x, 4x and Target FPS on Hexagon NPU" width="100%">
</p>

Vela generates intermediate frames directly on the **Hexagon NPU** in ~2.7 ms while your GPU renders the game:

- **Flexible multipliers**: choose **2×**, **3×**, **4×**, **Auto** (automatically steps down under load), or **Target FPS** (`60`, `90`, `120`, or `144 FPS` with smooth fractional pacing).
- **HUD Shield**: protects crosshairs, minimaps, subtitles, and menus so text stays crisp during fast camera pans.
- **VRR OLED & HDR ready**: smooth pacing on 60, 90, 120, and 144 Hz panels with HDR10 support and a built-in **Base FPS Cap** (such as `30 + 2× = 60` or `40 + 2× = 80`) for steady frame times and lower heat.
- **Live toggle**: turn FrameGen on or off mid-game without restarting, and stack it with either **FSR 4** or **Universal NPU Upscale**.

---

## Games Without Built-in Upscalers

<p align="center">
  <img src="docs/banner-universal.png" alt="Vela Universal NPU Upscaling for games without DLSS, FSR, or XeSS" width="100%">
</p>

Thousands of indie games, JRPGs, classics, and older PC titles have no upscaler setting at all. With **Vela Universal NPU Upscale**, you can render the game at `540p`, `720p`, or `800p` to multiply FPS and cut power draw, while the Hexagon NPU reconstructs sharp `1080p`, `1200p`, or `1440p` edges in real time.

<p align="center">
  <a href="docs/compare-universal.png">
    <img src="docs/compare-universal.png" alt="TUNIC real 3D Overworld on Retroid Pocket 6: Native 1080p vs 540p GPU stretch vs Vela Universal NPU" width="100%">
  </a>
  <br>
  <sub><b>TUNIC</b> live 3D Overworld on Retroid Pocket 6 (no built-in upscaler, 540p -> 1080p true 1:1 crops; click for full size).</sub>
</p>

| Mode (TUNIC, Real 3D Overworld, 1080p) | Render -> Output | Measured FPS | vs Native | NPU Time | Result |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Native 1080p** (Vela Off) | `1920×1080` | `58.9 FPS` | Baseline | - | Sharp baseline, dips below 60 FPS (`7.8 W`) |
| **540p GPU Stretch** (Vela Off) | `960×540 -> 1080p` | `79.9 FPS` | `+36%` | - | Fast (`5.4 W`), but noticeably soft stairs, fox & grass |
| **Vela Universal NPU** *(CuNNy HQ)* | `960×540 -> 1080p` | **`75.5 FPS`** | **`+28%`** | **`3.96 ms`** | **Cruises above 60 FPS with near-native 1080p sharpness** |

<sub>Measured live end-to-end on Retroid Pocket 6 in TUNIC's 3D Overworld beach scene with identical camera (`0.24 ms` average NPU wait).</sub>

---

## Performance and Battery Life

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/perf-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/perf-light.svg">
  <img alt="Real hardware FPS and Hexagon NPU speed on Retroid Pocket 6" src="docs/perf-light.svg" width="100%">
</picture>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/battery-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/battery-light.svg">
  <img alt="System power draw and battery efficiency on Retroid Pocket 6" src="docs/battery-light.svg" width="100%">
</picture>

- **Real NPU speedup**: in *Cyberpunk 2077*, running FSR 4 on the Hexagon NPU delivers **`+44%` to `+50%` higher FPS** than running FSR 4 on the GPU (`17.1 -> 24.6-25.5 FPS`) at the same or lower power draw (`8.1 W` vs `8.2 W`).
- **Tiny FrameGen power overhead**: enabling 2× NPU FrameGen raises perceived smoothness from `25.5` to `48.2 FPS` for just **`+0.15 W`**, reaching **`2.85×` more smoothness per Watt** than Native 1080p.
- **Built-in handheld power savers**: choose **Eco / Auto / Performance** NPU power modes right from Quick Access, let **Auto-Eco** kick in automatically below `25%` battery, and rely on automatic idle NPU sleep (`~1.7 W` standby) between games.

---

## Key Features

| | |
|---|---|
| **FSR 4 & FSR 4 Fast on the NPU** <br> Full AMD FSR 4 quality running on the Hexagon NPU in 2-3.7 ms, leaving the GPU free for your game. | **2× / 3× / 4× & Target FPS FrameGen** <br> Smooth AI frame generation with Auto mode, Target 60/90/120/144 FPS, HUD protection, HDR10, and VRR OLED pacing. |
| **Universal NPU Upscale** <br> Crisp AI upscaling (`CuNNy` & `CuNNy HQ`) for games with no built-in upscaler on both 16:9 and 16:10 displays up to 1440p. | **Battery & Thermal Controls** <br> Live NPU Power Modes (Eco / Auto / Performance), Auto-Eco below 25% battery, automatic idle sleep, and thermal throttling guard. |
| **Live In-Game Switching** <br> Switch upscalers, internal grids, sharpness, or FrameGen while playing. Setting **Off** leaves your game folder completely untouched. | **Smart Advisor & Conflict Guard** <br> Detects conflicting launch options (external frame generators or FPS limiters) and offers one-click tuning tips in 11 languages. |

---

## Upscaling Models

| Model | Best For | Where It Runs | Notes |
| :--- | :--- | :--- | :--- |
| **FSR 4** | Maximum sharpness & clarity | Hexagon NPU | Best overall image quality in DX12, DX11, and Vulkan games with DLSS / FSR / XeSS |
| **FSR 4 Fast** | Best FPS + stacking with FrameGen | Hexagon NPU | Half the GPU cost of standard FSR 4 with smooth, stable edges |
| **Universal NPU (CuNNy / HQ)** | Games without DLSS / FSR / XeSS | Hexagon NPU | Upscales 540p, 720p, or 800p to crisp 1080p, 1200p, or 1440p |
| **FSR 3** | GPU-only fallback | Adreno GPU | Works without the NPU package and on Snapdragon 865 handhelds |
| **SGSR 2** | Lightest GPU upscaler | Adreno GPU | Minimal GPU cost for older chips or maximum headroom |
| **Off** | Untouched game | Native | Cleanly removes Vela overlay on next launch |

---

## Supported Devices

| Device | Chip | Status |
| :--- | :--- | :--- |
| **Retroid Pocket 6** | Snapdragon 8 Gen 2 | Fully supported: FSR 4, Universal NPU Upscale & FrameGen |
| **AYN Odin 2 / Mini / Portal / Thor** | Snapdragon 8 Gen 2 | Fully supported (same chip as Retroid Pocket 6) |
| **Lenovo Legion Tab Gen 3 & 8 Gen 3 handhelds** | Snapdragon 8 Gen 3 | Supported: FSR 4, Universal NPU Upscale & FrameGen |
| **AYN Odin 3 & 8 Elite handhelds** | Snapdragon 8 Elite | Supported: FSR 4, Universal NPU Upscale & FrameGen (including Ultra FG) |
| **Snapdragon 8 Elite Gen 5 devices** | Snapdragon 8 Elite Gen 5 | Experimental: FSR 4, Universal NPU Upscale & FrameGen |
| **Retroid Pocket 5 / Mini** | Snapdragon 865 | GPU upscaling (FSR 3 & SGSR 2; no Hexagon NPU FSR 4) |

Requires **armadaOS** with **Decky Loader**.

---

## Install

> [!TIP]
> On the latest **armadaOS**, both the Vela plugin and the NPU package install directly from the Vela Quick Access panel with **one click and no password**.

### 1. Install the Vela Plugin
- Install or update Vela from **DeckyHub / Armada Store** when available, or:
  1. Download `vela-<version>.zip` from the [latest release](../../releases/latest).
  2. In Decky: gear icon -> **Developer** (turn Developer Mode on) -> **Install Plugin from ZIP File** -> pick the zip.
  3. Open Quick Access -> **Vela**.

### 2. Install the NPU Package (Recommended)
Unlocks **FSR 4 on the NPU**, **Universal NPU Upscale**, and **FrameGen**:

- **On latest armadaOS:** open Quick Access -> **Vela** -> **System** -> press **Install NPU** (one click, no sudo password required).
- **Or via Konsole** (Desktop mode, with no game running):

```sh
curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh | sh
```

*(On older armadaOS builds before rootless NPU support, run the same command with `| sudo sh`. Full details and uninstall steps are in [npu/README.md](npu/README.md).)*

<details>
<summary><b>How to use, update, and uninstall</b></summary>

- **Quick start:** select a game in Steam -> open Quick Access -> **Vela** -> pick **FSR 4** / **FSR 4 Fast** (or **Universal NPU** for games without DLSS/FSR/XeSS). Restart the game once after enabling Vela for the first time; after that, settings switch live while playing.
- **In-game upscaler setting:** choose the upscaler shown in Vela's hint (such as DLSS, XeSS, or FSR). For *Control*, *Resident Evil 4*, and *Deep Rock Galactic*, Vela configures this automatically.
- **FrameGen tip:** turn off external FPS limiters (like MangoHud / Aparejo FPS lock) when using FrameGen, and use Vela's built-in **Base FPS Cap** or **Target FPS** instead.
- **Update:** Vela checks for updates in the **System** tab and installs both plugin and NPU updates in one click.
- **Remove cleanly:** set your games to **Off** in Vela (your game files are never modified on disk), then uninstall Vela from Decky.

</details>

---

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/how-it-works-light.svg">
  <img alt="How Vela offloads FSR 4, Universal Upscaling, and FrameGen to the Hexagon NPU" src="docs/how-it-works-light.svg" width="100%">
</picture>

Vela keeps all of its files in its own folder and mounts them only while your game is running, so your Steam install folders stay completely clean. If the NPU is ever busy or unavailable, Vela automatically falls back to the GPU so your game never freezes or crashes.

---

## FAQ & Troubleshooting

<details>
<summary><b>Why run AI upscaling and FrameGen on the NPU?</b></summary>

Running modern neural upscalers like FSR 4 directly on a handheld GPU steals GPU time from the game itself (in *Cyberpunk 2077*, GPU FSR 4 only reaches 17.1 FPS). Snapdragon handhelds include a dedicated Hexagon NPU designed specifically for neural networks, so Vela runs the AI there in parallel while the GPU focuses on rendering the game (jumping to 24.6-25.5 FPS, or 48.2 FPS with FrameGen).
</details>

<details>
<summary><b>Does Vela work with games that have anti-cheat?</b></summary>

Do not use upscaler injection in online multiplayer games with kernel anti-cheat. Vela automatically detects common anti-cheat systems and blocks injection to keep your account safe.
</details>

<details>
<summary><b>Why shouldn't I use an external FPS limiter with FrameGen?</b></summary>

External limiters like MangoHud or Aparejo cap the final framerate *after* FrameGen, which cuts the game's base framerate in half and disrupts frame pacing. Use Vela's built-in **Base FPS Cap** or **Target FPS** setting (or the game's own FPS cap) instead.
</details>

<details>
<summary><b>How do I report a bug?</b></summary>

Open Quick Access -> **Vela** -> **System** -> **Report a problem** -> choose what happened -> **Collect report** -> review the files -> **Send**. You'll get a code like **`VELA-XXXXXX`** that you can share when you [open an issue](../../issues/new/choose).
</details>

<details>
<summary><b>Privacy</b></summary>

Once a day Vela can check GitHub for a newer release (sending only its version number; you can disable this in Settings). Nothing else is ever sent automatically. Problem reports are only created and uploaded when you press **Send**, with personal details (usernames, device names, addresses, and passwords) stripped out and every file shown for review beforehand.
</details>

---

## Open Source, Credits & Support

Vela is open source under **GPL-3.0** (`plugin/`, `fork/`, `provider/`, `npu-layer/`, `npu/`). See [LICENSING.md](LICENSING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party licenses.

- **OptiScaler** team ([optiscaler/OptiScaler](https://github.com/optiscaler/OptiScaler)) and **justradical / Sloptiscaler** ([justradical/Sloptiscaler](https://github.com/justradical/Sloptiscaler))
- **AMD** (FSR 4, FSR 3, FidelityFX SDK) and **dvj5411/fsr4vk** ([dvj5411/fsr4vk](https://github.com/dvj5411/fsr4vk))
- **funnyplanter/CuNNy** (LGPL-3.0) and **RIFE** pretrained open-source models
- **Qualcomm** (SGSR 2, AI Engine Direct runtime)
- **armadaOS** developers and **Decky Loader**

If Vela makes your handheld games look and run better, you can [buy me a coffee](https://buymeacoffee.com/zrprod9) ☕

<sub>Vela is an independent community project. FSR is a trademark of AMD, Snapdragon and Hexagon are trademarks of Qualcomm, and DLSS is a trademark of NVIDIA. Vela is not affiliated with or endorsed by them.</sub>
