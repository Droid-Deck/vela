# Changelog

## 0.25.0 (2026-12-09, with NPU Package 39)

- **Much smaller NPU Package download and built-in multi-chip support:**
  - Shrunk the NPU Package download noticeably (down to about 82 MB from 116 MB for user installs, and nearly half size at 92 MB down from 175 MB for system installs) by shipping a compact universal model pack instead of four separate device-specific copies.
  - Added automatic on-device preparation for Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5: models prepare themselves right on your handheld on first use (about 1 to 2 seconds) and stay cached for fast, zero-wait startups afterward.
  - Updated the built-in NPU installer and plugin checks so all FSR 4, Universal NPU Upscaling, Frame Generation, and smoothing modes are recognized automatically across supported handhelds.
- **Honest status and easier Universal NPU Upscaling controls:**
  - Fixed the top status bar and pill showing green "Active" when a game runs at full native resolution (such as 1080p Borderless or Unity games like *TUNIC*) with Source Resolution on Auto and upscaling is actually paused.
  - Simplified the Source Resolution buttons to match your screen's exact scaling ratios (such as `540p (2×)` and `720p (1.5×)` on 1080p displays) and added 1-tap quick-enable buttons right inside the paused notice.
- *Uses NPU Package 39 (available via the in-panel NPU updater or `install-vela-npu.sh`).*

## 0.24.0 (2026-12-09, with NPU Package 38)

- **Cooler battery life and smoother Frame Generation:**
  - Lowered idle and active power draw between frames when frame rates run high, keeping your handheld cooler and quieter without losing responsiveness.
  - Fixed edge artifacts, ghosting, and frame-pacing hiccups in 3x and 4x Frame Generation on 120 Hz handheld screens, including high-resolution devices like the AYN Odin 3.
  - Improved 900p upscaling sharpness and reduced per-frame overhead across FSR 4, Universal NPU Upscaling, and Frame Generation.
- **Game fixes and broader compatibility:**
  - Fixed the missing installer file for Resident Evil 4 so it installs cleanly out of the box.
  - Fixed Red Dead Redemption 2 startup crashes and low video-memory warnings, with smarter default graphics-memory hints.
  - Improved stability in Dragon's Dogma 2, Pragmata Sketchbook Demo, DirectX 11 games, and Unity Vulkan games.
  - Added smart multi-API game hints and clearer in-panel warnings if your ArmadaOS build or graphics driver is out of date, or if NPU self-check falls back to GPU mode on devices like AYN Odin 2 Portal.
- *Uses NPU Package 38 (available via the in-panel NPU updater or `install-vela-npu.sh`).*

## 0.23.1 (2026-12-07)

- **Fixed Frame Generation locking games to 60 FPS (or 30/15 FPS base) on 120 Hz handheld screens:**
  - Fixed a display-timing bug where fixed-refresh 120 Hz screens (such as AYN Odin 3 and Retroid Pocket 6) were misdetected as variable-refresh displays when toggling Frame Generation modes live (for example, switching from Quality to Fast), causing output to be held back to 60 FPS or 30 FPS and base FPS to drop to 15 to 30 FPS.
  - Turning Frame Generation off live now cleanly restores the game's original presentation mode so framerate returns to full speed right away without needing to toggle your upscaler.
  - Reset frame-timing history on live Quality/Fast switches so brief reconnect pauses never distort frame pacing.
- **Armada Proton compatibility fix (thanks to @virtudude, PR #15):**
  - Included the upstream patch preventing black screens or startup crashes in games like Cyberpunk 2077 on newer Armada Proton builds.
- *Uses NPU Package 37 (no NPU reinstall needed if you already have Package 37).*

## 0.23.0 (2026-12-07)

- **Smoother edges and cleaner image in Universal NPU Upscaling:**
  - Added a new live **Edge smoothing** control (`Off`, `Pre-AA`, `Pre + Post`) in the Upscale tab for Universal NPU Upscaling. `Pre + Post` is enabled by default for `2×` modes (`540p` to `1080p`, `360p` to `720p`, `720p` to `1440p`) to remove sawtooth stair-stepping on diagonal lines, stairs, foliage, and fine edges while keeping textures sharp and adding a small FPS boost.
  - Default sharpness for Universal NPU Upscaling is now set to `Off` so edges stay natural out of the box (you can still turn sharpness up live anytime).
- **Cleaner, focused upscaler list:**
  - Simplified the Upscale tab to focus on the strongest models: **FSR 4**, **FSR 4 Fast**, **FSR 3**, and **SGSR 2** for games with built-in upscalers, and **CuNNy** / **CuNNy HQ** for Universal NPU Upscaling.
  - Games previously configured with retired models (`ANF`, `DittoSR`, `QuickSRNet`, or `SESR-M11`) automatically migrate to their faster, sharper replacements without losing your setup.
- **Frame Generation pacing and stability fixes (from player reports):**
  - Fixed **Auto `2×`/`3×`** dropping base FPS to `20 FPS` when an external `60 FPS` frame limit or VSync is active: FrameGen now detects when output is capped and stays smoothly at `2×` (`30` to `60 FPS`) instead of over-multiplying.
  - Fixed **Target FPS** and **Base FPS Cap** being active at the same time (which could cause heavy input delay and excessive frame synthesis during dips): selecting one now automatically clears the other, and Target FPS stays capped to smooth pacing even when framerate drops.
  - Fixed a frame-sync issue on newer Armada / Mesa builds where some DirectX 12 games with Frame Generation active could stall at `1` to `2 FPS` on startup.
- *Uses NPU Package 37 (no NPU reinstall needed if you already have Package 37).*

## 0.22.0 (2026-12-07, with NPU Package 37)

- **Longer battery life, cooler play, and new NPU Power Mode:**
  - Fixed a standby power drain where the NPU kept running at high power even when no game was active, saving roughly 1 to 2 watts while idle or in menus.
  - Lowered active power draw during gameplay across FSR 4, Universal NPU Upscaling, and Frame Generation without losing smoothness.
  - Added a global **NPU Power Mode** (`Auto`, `Eco`, `Performance`) in the System tab, along with an **Auto-Eco below 25% battery** toggle that automatically lowers NPU power when unplugged and running low.
- **Faster, sharper upscaling and live Low Latency mode:**
  - Added a live **Low Latency** toggle for FSR 4 and FSR 4 Fast right in the Upscale tab so you can prioritize snappier controls without restarting the game.
  - Cut memory usage and sped up startup, live switching, and resolution changes across FSR 4 and Universal NPU Upscaling, while preventing occasional stutter spikes during scene transitions and fixing screen lines or heavy shimmering when switching **FSR 4 Fast** presets live (such as `Auto` to `Performance`).
  - Added full `16:10` and `1440p` support for **CuNNy HQ** with cleaner detail and lighter memory bandwidth across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5.
- **Smoother Frame Generation with Target FPS and high-refresh VRR polish:**
  - Added a **Target FPS** selector (`Off`, `60`, `90`, `120`, `144`) in the FrameGen tab that paces generated frames evenly to match your chosen target, even when your base framerate is not an exact fraction of your display refresh rate.
  - Improved high-refresh OLED and VRR frame pacing (`120 Hz` and `144 Hz`) with steadier `1%` lows, cleaner motion edges, sharper HUD preservation, and faster FrameGen models in NPU Package 37.
  - Smart defaults now pick **Quality** FrameGen automatically on Snapdragon 8 Elite and 8 Elite Gen 5 handhelds, and highlight `Auto 2×/3×` as best for `120 Hz+` screens.
- **Actionable live advisor, live stats bar, and faster Quick Access menu:**
  - Upgraded the live bottleneck hint into an **actionable 1-click advisor** below the tab bar (for example, switching to Fast FrameGen, FSR 4 Fast, `720p`/`648p`, or CuNNy in one tap, or warning when a game is rendering too low at `360p`), alongside a compact one-line live stats readout (`FPS`, NPU time, and GPU load) in the header while a game is running.
  - Made the Quick Access menu open and respond noticeably faster with zero dropped button presses, added `B`-button drawer closing, and added 1-click **Reset This Game** and global **Pause Vela for All Games** controls in the System tab.
  - Tightened pill layouts and labels across all 11 supported interface languages so nothing clips on handheld screens.
- **Crash-proof NPU updates, smaller download, and broad compatibility fixes:**
  - NPU Package 37 is significantly smaller to download and now installs with **automatic rollback**: if a new package ever fails to start or pass its startup check, Vela automatically restores your previous working NPU package and explains what happened in plain language.
  - Added a 1-click **Switch to Password-Free NPU** option for users moving from older system-extension installs, plus an update indicator dot on the System tab when a newer NPU package is ready.
  - Fixed a bug where having an anti-cheat game installed in the same Steam library folder could falsely block neighboring single-player games, expanded anti-cheat safety detection (including *Helldivers 2*, *Call of Duty*, *THE FINALS*, *Marvel Rivals*, *Destiny 2*, and *Lost Ark*), and added automatic recovery if Steam clears Vela launch options.
  - Improved compatibility with *Cyberpunk 2077* on `armada-proton`, *Caravan SandWitch*, *Wo Long: Fallen Dynasty*, *Shadow of the Tomb Raider*, CryEngine and Unity games, DirectX 11 games with XeSS or FSR 2, Heroic and non-Steam shortcuts, OpenGL games, and Armada game tweaks, while upgrading diagnostic reports so NPU logs are always captured cleanly without needing root permissions.

## 0.21.0 (2026-12-07, with NPU Package 36)

- **Faster, lighter Frame Generation and new Auto `2×`/`3×` mode:**
  - Added an **Auto `2×`/`3×`** multiplier option in the FrameGen tab that adapts smoothly to your game's live frame rate on high-refresh displays.
  - Upgraded Frame Generation with faster NPU motion models and lighter GPU processing, lowering NPU and memory load for steadier frame pacing, lower input lag, and cleaner edges around moving objects and HUD elements.
- **Faster, lighter NPU Package 36 and higher efficiency across all modes:**
  - Rebuilt active FSR 4, Universal NPU Upscaling, and Frame Generation models in NPU Package 36 so they run cleanly inside fast on-chip NPU memory across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5, cutting memory traffic sharply (up to two-thirds less at `1440p` and nearly half at `810p`/`900p`) while retiring unused legacy models.
  - Reduced GPU and CPU overhead across FSR 4, FSR 4 Fast, and Universal NPU Upscaling, with cleaner diagonal edges (fixing dark sparkle dots), sharper manual source-resolution overrides (`1.5×` and `2×`), faster HDR10 performance, and much steadier `1%` low framerates.
- **Live Bottleneck Hint in the Vela panel:**
  - When you open the Vela Quick Access panel during gameplay, Vela now detects whether performance is limited by the CPU, GPU, or NPU and offers a clear, one-line suggestion (staying quiet in menus, loading screens, or FPS-capped games, with zero background work while the panel is closed).
- **Game compatibility, driver readiness, and polish:**
  - Fixed crashes in *Dead Space* and reduced per-frame CPU overhead in DirectX 12 upscaling.
  - Added automatic forward-compatibility protection for upcoming Mesa 26.3+ graphics driver updates so DirectX 12 upscaling keeps working out of the box.
  - Added a launch-options warning when manual frame-latency caps (`=1`) are reducing FPS, expanded Snapdragon 8 Gen 3 chip variant detection, and updated all 11 supported interface languages.

## 0.20.0 (2026-12-07, with NPU Package 35)

- **Higher FPS, faster NPU, and lighter GPU work across all modes:**
  - Rebuilt the flagship FSR 4 NPU models to cut memory traffic by over a third with identical image quality, lowering NPU frame times and improving FPS in demanding games like *Cyberpunk 2077*.
  - Optimized GPU passes across FSR 4, Frame Generation, and Universal NPU Upscaling so every mode leaves more graphics headroom for the game itself.
  - Added lighter `648p` and `540p` internal grid options for **FSR 4 Fast**, switchable live in the Upscale tab for extra FPS on `1080p` and `720p` screens.
  - Fixed an issue where enabling Frame Generation silently turned on a third-party low-latency limiter that lowered base FPS in heavy DirectX 12 games; affected games now recover automatically.
  - Sped up DirectX 11 games using in-game upscalers by removing redundant frame flushes and unnecessary per-frame overhead, and brought full motion-vector Frame Generation, dynamic resolution, and sharpness support to native Vulkan games (such as *Red Dead Redemption 2*, *Baldur's Gate 3*, and *No Man's Sky*).
- **Smoother Frame Generation and true VRR OLED pacing (`120 Hz` and `144 Hz`):**
  - Fixed Frame Generation getting stuck in a paused state after loading screens or brief dips in heavy games (`20 to 25 FPS`), added an amber status indicator when paused, and added a 1-click **Keep FrameGen running** option right in the FrameGen tab.
  - Added adaptive pacing for VRR OLED screens (Retroid Pocket 6, Odin 2 Portal, Odin 3) and stopped high-multiplier `3×` and `4×` modes from dropping generated frames during busy scenes.
  - Removed cross-queue stalls and cut presentation wait time sharply so `1%` low frametimes stay smoother, and moved Vela's background worker threads off the main CPU core so they do not interrupt the game.
  - When an NPU upscaler is already active, Frame Generation now picks **Fast** mode automatically by default (while still letting you choose **Quality** manually) and offers a 1-click switch if both compete for NPU time.
- **Manual Source Resolution override for Universal NPU Upscaling (community request):**
  - Added a live **Source Resolution** selector (`Auto`, `540p`, `720p`, `800p`, and `960p` on `1440p+` screens) under Universal NPU Upscaling. Games that render internally at `720p` inside a `1080p` Steam or borderless window can now be upscaled cleanly on the fly with no game restart and no black bars on `16:10` or ultrawide displays.
- **Rootless NPU support for Armada Store and upcoming armadaOS updates:**
  - Added a rootless NPU package (`vela-npu-user-35`) that installs in 1 click directly into the user's home folder with no password prompt on armadaOS builds with built-in NPU runtime support, while keeping full automatic support for existing system-extension installs.
  - Updating from the legacy system extension to rootless mode now hands off to the OS NPU service with no reboot required, and Vela automatically detects Armada Store installs to prevent duplicate copies.
- **Broad game compatibility fixes:**
  - Restored built-in per-game safety profiles across 67+ titles (including *Resident Evil Requiem*, *Red Dead Redemption 2*, *Baldur's Gate 3*, *The Witcher 3*, *Elden Ring*, *Monster Hunter Wilds*, and Unreal Engine 5 games) that were previously overridden by default config entries.
  - Added automatic launcher skipping for `REDprelauncher` and `LariLauncher`, preserved full graphics bandwidth when Frame Generation is left off in standby, and updated all 11 supported interface languages.

## 0.19.0 (2026-12-06, with NPU Package 34)

- **Much lighter `3×` and `4×` Frame Generation:** reduced NPU work in `4×` mode by two-thirds so high refresh rate screens (`120 Hz` and `144 Hz`) stay smooth and cool with less battery drain.
- **Lower input lag and higher FPS:** fixed Frame Generation pacing for snappier controls (`8 to 15 ms` lower latency), removed extra screen-copy overhead in DirectX 12 games for both Frame Generation and Universal NPU Upscaling, freed ~55 MB of unused video memory when FSR 4 or ANF is active, and fixed a bug that halved FPS in some DirectX 11 and DirectX 12 games.
- **Smoother frametimes and better battery life:** eliminated occasional micro-stutters during NPU waits and on-the-fly model loading, smoothed NPU power scaling so handhelds save more battery at `30` and `40 FPS`, and removed background system polling while games are running.
- **Cleaner image, sharper HUD, HDR10, and `16:10` support:**
  - Tiny bright details (stars, sparks, and crosshair dots) are now preserved in Universal NPU Upscaling, subtle grid seams and pure-white artifacts are gone, and FSR 4 now has cleaner edges and a working sharpness slider.
  - Frame Generation keeps thin crosshairs intact, removes dark halos around white subtitles, stops semi-transparent menus from jittering, and reduces smearing around characters during fast third-person camera turns.
  - Added proper HDR10 brightness handling and distortion-free `16:10` (`1280×800` / `1920×1200`) display support.
- **Game compatibility and bug fixes from player reports:**
  - Fixed a crash when turning on FSR in *Resident Evil Requiem* and startup crashes in *Red Dead Redemption 2*.
  - Fixed screen flickering in *Into the Dead: Our Darkest Days* and similar Unity games.
  - Game launchers (such as Rockstar Games Launcher and EA App) are now skipped automatically instead of tying up upscaling or frame generation slots.
  - Fixed switching between Universal NPU Upscaling and FSR 4 (or turning Vela off) leaving old launch flags behind in Steam, and ensured anti-cheat games and games with Vela turned off are left completely untouched.
  - Stopped OptiScaler from checking GitHub for updates on every game launch, fixed stuttering when the NPU service restarts, and made games stored on SD cards work cleanly.
  - Improved the 1-click NPU installer with download integrity checks, disk-backed extraction, compatibility with future OS updates, full install logs inside problem reports, a 1-click Universal NPU Upscaling button for games without built-in upscalers, and more reliable report uploads.

## 0.18.0 (2026-12-04, with NPU Package 33)

- **4× Frame Generation (`30 → 120 FPS`):** added a `4×` mode alongside `2×` and `3×` in the FrameGen tab (switchable live) for 120 Hz and 144 Hz screens, with no extra VRAM usage.
- **Much smoother `3×` and `4×` motion:** fixed a timing bug where generated frames in `3×` and `4×` modes bunched toward the middle instead of spacing evenly between real frames.
- **Lower input lag & cleaner UI:** noticeably snappier controls across `2×`, `3×`, and `4×` FrameGen, less ghosting on fast motion and UI pop-ins (like menus and icons in *DREDGE*), sharper subtitles and semi-transparent HUD elements, and lower GPU usage.
- **Better HDR & motion-vector games:** improved image quality, brightness handling, and HUD protection in HDR games and games that provide motion vectors.
- **Sharper Universal NPU Upscaling + new Quality mode:** upgraded the default **CuNNy** upscaler for cleaner detail, added a higher-detail **CuNNy Quality** option switchable live in the Upscale tab, and added native `16:10` (`1200p`) and improved `1440p` support.
- **Better Upscaling + FrameGen together:** improved how the NPU shares time between upscaling and frame generation so both run smoothly side by side.
- **Bug fixes:**
  - **Fixed `1 FPS` freeze when the NPU service isn't running:** games now fall back cleanly to normal rendering instead of stalling.
  - **Fixed the thin dark/frosted line at the bottom edge of the screen** with CuNNy upscaling (e.g. *Dying Light* on Odin 3, [#14](https://github.com/zrprod9-cmyk/vela/issues/14)).
  - **Fixed native `1080p` games being upscaled to `1440p`** on `1080p` displays when Universal Upscaling was left enabled.
  - **Fixed clipped highlights in HDR games** with Universal Upscaling enabled (HDR games now pass through cleanly instead of being clamped).
  - Various stability fixes for VRR screens, `1366×768` / `1600×900` / `854×480` resolutions, extra Snapdragon 8 Gen 3 chip variants, and cleaner temp-file cleanup after updates.

## 0.17.0 — 2026-12-04 (with NPU Package 31)

- **FrameGen 2.0 — MIT Practical-RIFE `v4.25-lite` (`Quality`) + Ultra-Fast AMD Proto C (`Fast`) + GPU Shader Overhaul:**
  - Added pretrained **Practical-RIFE `v4.25-lite` (MIT)** refactored natively for Hexagon HTP (`rife425_lite_320_pyr_gs16`, `320×192` bidirectional optical flow + occlusion mask) as the new **Quality** default (`~4.95 ms` NPU on SM8550 — **1.49× faster** than `0.16.4`'s `mlfi_fused_320_w8a8` `7.38 ms`, with **`+1.8–2.9 dB`** sharper real gameplay, native `0.94` moving sharpness, zero wavy "jelly" window/fence distortion, and **native 2× / 3× MFG** via direct `t = 1/3, 2/3` inference; [#7](https://github.com/zrprod9-cmyk/vela/issues/7), [#14](https://github.com/zrprod9-cmyk/vela/issues/14)).
  - Added **Fast** mode (`mlfi_fg2_192_s160_3lvl_u8`, **`~3.2 ms` NPU**, `0 B` VTCM spill even on 4 MB chips) with live `Quality / Fast` switching right in the FrameGen tab and seamless `Package 30` fallback.
  - Fixed optical-flow-only double-exposure ghosting on moderate `2–10 px` 60 FPS motion (`warp_mlfi*.comp`), added temporal flow prior (`F_prev`) in `decode_mlfi_s1.comp`, anti-ringing sharpness restoration, and a static/HUD deadzone, plus `pp2` ping-pong DMA-buf pipelining and fused `fg10_mv64` GameMV bridging.
- **Universal NPU SR v2 (`T-NPUSR v2`, Live 4-Level Sharpness, 1440p/1600p, BGRA8 Color Fix):**
  - **Fixed blue-skin / R↔B color swap on BGRA8 games (e.g. *GTA IV*, report `VELA-NLLYS9`):** `outTmpImg` staging now uses native `R8G8B8A8` + hardware 1:1 blit on `BGRA8` swapchains, eliminating the Mesa Turnip mutable-view UBWC channel-swap hazard.
  - Added **live 4-level Sharpness (`Off / Low / Med / High`)** for CuNNy & QuickSRNet with zero restart ([#14](https://github.com/zrprod9-cmyk/vela/issues/14)).
  - Added GPU-only **Anti-Shimmer (`T-NPUSR v2`)** 5-level Pyramid LK-HS temporal resolve (`0.00 ms` extra NPU, fused single-pass `RGB10A2` history), disabled default FXAA Pre-AA for CuNNy (`+1.19 dB` sharper & faster GPU), and unlocked **1440p & 1600p** CuNNy graphs (`cunny_m2x_720_d2s2`, `cunny_m2x_800_d2s2`) plus **1440p FSR 4** (`nf4_k1h_720_1440p`).
- **1-Click In-Plugin NPU Package Installer / Updater (Gaming Mode, No Desktop Mode):**
  - Added a dedicated **NPU Package** card in the System tab (`py_modules/npu_updater.py`) so users can install or update the NPU sysext directly from Gaming Mode without entering Desktop Mode or using root plugin flags.
  - First install prompts once for the `sudo` password on Steam's on-screen keyboard and installs a locked-down root helper (`/var/lib/vela-npu/vela-npu-update.sh` + `visudo`-checked `/etc/sudoers.d/vela-npu-update`, removed cleanly by `uninstall-vela-npu.sh`); all subsequent NPU package updates run in **1 click with no password**.
- **11-Language UI (`Auto` from Steam + Live Manual Selector):**
  - Added full localization (330 strings, 100% key/placeholder verified) for **English**, **简体中文 (`zh-CN`)**, **繁體中文 (`zh-TW`)**, **Русский**, **Українська**, **日本語**, **한국어**, **Español**, **Português (BR)**, **Deutsch**, and **Français** with automatic Steam locale detection and instant live switching in System settings ([#7](https://github.com/zrprod9-cmyk/vela/issues/7)).
- **OptiScaler, FSR 4 Fast & Multi-Chip Polish:**
  - Rebuilt ARM64EC `OptiScaler.dll` fixing live-switch SGSR 2 (`SGSR3Fast_Vk`) and ANF `VELAFGM1` display-res motion-vector scaling (`0060-vela-fg-meta-emitter.patch`).
  - Added **FSR 4 Fast** internal grid selector (`Auto / 810p / 720p / 648p`), Oryon multi-Prime CPU boost fix (`SM8750` / `SM8850`), Snapdragon G3 Gen 3 device recognition, and `NPU Package 31` (`157/157` binaries audited across `v73 / low4 / v79 / v81`, `0` errors).

## 0.16.4 — 2026-12-04 (with NPU Package 30)

- **Much cleaner FrameGen on fast camera pans & turns (`+4.03 dB` full-frame / `+4.17 dB` screen edges):**
  - Upgraded optical-flow post-processing (`decode_mlfi_s1`) from `240×135` to **`480×270`** with coarse 5-tap cross-median filtering, edge-gated neighbor search (`2×2` corners + `±2`-cell wide neighbors), 2-scale symmetric sub-pixel refinement (`±3.0 px` / `±1.25 px`), and HDR Reinhard compression so thin silhouettes and fast pans stay crisp instead of tearing or smearing.
  - Upgraded SDR, 10-bit, and HDR16F warp shaders with proper screen-edge OOB disocclusion, motion-gated ghosting suppression, flow-asymmetry one-sided warping, and fixed a false-positive temporal guard that could erase moving foreground objects over flat backgrounds (such as water or sky).
- **NPU Package 30 (`fsr4npud` daemon fixes for Snapdragon 8 Elite / Gen 5 & 8 Gen 3):**
  - Fixed premature `HMX_V2` power-config probing before `DCVS_V3` during QNN backend initialization (`rc 0x32c9` on HTP `v75` / `v79` / `v81`), keeping `HMX_V2` voting cleanly ordered after `DCVS_V3`.
  - Added `FSR4NPUD_SELFCHECK=strict|warn|off` (`--selfcheck`) so experimental Snapdragon 8 Elite / Gen 5 devices whose runtime produces a different self-check hash can run on the NPU without blocking daemon startup ([#7](https://github.com/zrprod9-cmyk/vela/issues/7)).
- **Plugin & report fixes:**
  - `vela-launch` no longer appends `-dx12` / `-d3d12` when the game's launch command already explicitly passes `-dx11`, `-d3d11`, `-vulkan`, or `-opengl` (fixing startup crashes in games such as *Caravan SandWitch*).
  - Suppressed false-positive `"Steam FPS limit"` banners on high-refresh-rate displays (such as 144 Hz) when Gamescope's environment still holds a stale cap below live FPS.
  - Universal NPU Upscale and FrameGen readiness now verifies that `vela-npu.service` is actually running (showing a clear `"NPU service is not running"` hint when the daemon is down instead of appearing ready).
  - Problem reports now fall back to the last 40 boot-journal lines of `vela-npu` / `vela-npu-setup` when the 30-minute run window is empty, and fixed an unhandled `FileNotFoundError` in static-FSR refresh when no bundled `dxgi.dll` is present.

## 0.16.3 — 2026-12-02 (uses NPU Package 29)

- **Removed unsupported `dinput8.dll` from the manual Proxy DLL selector:** OptiScaler does not support `dinput8.dll` (`Unsupported dll name: DINPUT8.dll`), which caused crashes on startup when selected (for example in *Monster Hunter: World*). Replaced it with `d3d12.dll` so every option in the selector (`dxgi.dll`, `version.dll`, `winmm.dll`, `dbghelp.dll`, `wininet.dll`, `winhttp.dll`, `d3d12.dll`) matches OptiScaler's supported proxy DLLs, and kept automatic cleanup of any leftover `dinput8=n,b` launch overrides.

## 0.16.2 — 2026-12-02 (with NPU Package 29)

- **CuNNy now also covers `720p → 1080p` (`1.5×` SSAA, NPU Package 29):** added `cunny_m15x_720_d2s3` across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5 (`0 B` VTCM spill on 8 MB chips) — runs **CuNNy 2× (`720p → 1440p`) + folded Lanczos-2 supersampling downsample (`1440p → 1080p`)** inside a single NPU graph at **`~3.6 ms` NPU / `~4.1 ms` round-trip** (matching `QuickSRNet 1.5×` speed with tighter tail latency, cleaner diagonals/UI text without ringing, and **2.4× less temporal shimmer** in motion).
- **Fixed NPU Package installation on Snapdragon 8 Elite (Odin 3) and 4 MB VTCM (`low4`) devices:**
  - Added a mandatory 4-chip pre-release audit (`audit_sysext_graphs.py`, inspecting all 145 binaries + x86 HTP simulator checks across `v73`, `low4`, `v79`, `v81`) and rebuilt all 15 `low4/` fallback graphs cleanly for `v73 / 4 MB VTCM`.
  - Updated `install-vela-npu.sh` with cold-load retry, exact `fsr4npu-check` + daemon `rc 0x...` diagnostics on any graph failure, and made the optional optical-flow `mlfi_fused_320_w8a8` check non-blocking on experimental Snapdragon 8 Elite / Gen 5 chips so FSR 4, CuNNy/QuickSRNet SR, and GameMV FrameGen install cleanly.
- **Clearer Universal NPU SR UI feedback:** the active badge and status line now display the actual NPU model currently running (`CuNNy` vs `QuickSRNet`), and the idle/setup hints clarify leaving Steam resolution on `Default` and using **Fullscreen / Windowed** instead of Borderless so in-game resolution changes take effect.

## 0.16.1 — 2026-12-02 (with NPU Package 28)

- **New Universal NPU Upscaler model — CuNNy (`~1.6 ms` on NPU, Package 28):** added `CuNNy-4x24-NVL` (`540p → 1080p` and `360p → 720p`) across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5 with zero NPU memory spill on 8 MB VTCM chips. Compared to `QuickSRNet` (`~2.4 ms`) and `SESR-M11` (`~4.4 ms`), **CuNNy** runs **47%–2.7× faster** while delivering noticeably cleaner UI text, smoother diagonal edges without staircasing, and **~2.7× less temporal shimmer** in motion.
- **Cleaner Universal NPU SR presets (`CuNNy` + `QuickSRNet`):** **CuNNy** is now the recommended default preset for Universal NPU Upscaling, with **QuickSRNet** kept alongside as an `Extra sharp` option (and for `720p → 1080p` 1.5× upscaling). Legacy `SESR-M11` (`ultra`/`sesr`) per-game configs automatically migrate to **CuNNy**, and live zero-restart switching (`Off ↔ CuNNy ↔ QuickSRNet`) works mid-game.

## 0.16.0 — 2026-12-02 (with NPU Package 27)

- **Smoother FrameGen in 30 FPS & DXVK games (such as *DREDGE*):** fixed FrameGen dropping to half speed on games that wait for display presentation, and added a VSync-locked frame pacer so `30 → 60 FPS` runs evenly on 120 Hz screens with smooth motion and no judder.
- **Zero-restart Universal NPU Upscaling & any-resolution support:** Universal NPU Upscaling now runs in zero-overhead standby so you can turn it on, switch between **QuickSRNet** and **SESR-M11**, or turn it off mid-game without restarting. It also now upscales any in-game resolution below native (`480p`, `540p`, `648p`, `720p`, `800×450`, etc.) instead of locking Steam's resolution override.
- **Fixed zoomed / cropped screens in *Stray* and resolution issues in *Persona 3 Reload*, *Metaphor*, and *Dragon Quest XI S*:** games set up on older Vela versions automatically reset leftover Steam `960×540` / `1280×720` resolution overrides back to `Default`.
- **Fixed flashing lights & black screens in FSR 4 (such as *Dead as Disco* on Odin 3):** protected FSR 4's HDR shaders against extreme emissive highlights so bright lights can no longer trigger black flashes through bloom and auto-exposure.
- **Manual target `.exe` & Proxy DLL selector:** added an optional collapsible **Target** selector at the bottom of the **Upscale** tab so you can choose a specific game executable or switch the proxy DLL (`dxgi.dll`, `version.dll`, `winmm.dll`, `dinput8.dll`, `dbghelp.dll`, `wininet.dll`, `winhttp.dll`) per game while keeping automatic detection as the default.
- **NPU Package 27 & Odin 3 installer fix:** rebuilt **SESR-M11** with zero NPU memory spill (much lower memory bandwidth with identical image quality), improved NPU daemon responsiveness and multi-chip support across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5, and removed the unused legacy `mlfi_s1` installer check that failed on Odin 3.

## 0.15.7 — 2026-12-01 (with NPU Package 26)

- **Nearly 2× faster FSR 4 on the NPU (NPU Package 26, same image quality):** rebuilt all FSR 4 NPU graphs across Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite, and 8 Elite Gen 5 — cutting 1080p NPU frame time nearly in half (**6.9 ms → ~3.7 ms**) and 720p from **3.2 ms → ~1.8 ms** with zero loss in image quality.
- **Much faster & lighter FrameGen:** GameMV FrameGen now runs **2.3× faster on the NPU** (**2.2 ms → ~1.0 ms**) and **~25% lighter on the GPU** while keeping the same HUD protection — giving smoother pacing and less impact on base FPS, especially when combining FSR 4 + FrameGen.
- **Smoother frame pacing & fewer hitches:** prevented NPU clock drops that caused frame-time spikes, reduced CPU-to-NPU overhead, and trimmed GPU work in FSR 4's shaders.
- **Fixes & device support:** added support for newer Snapdragon 8 Elite chip variants, updated the conflict detector to catch Lossless Scaling's `.lsfg-arm64` launcher, and clarified the low-base-FPS pause hint in the panel.

## 0.15.6 — 2026-12-01

- **DeckyHub repository identity:** added `"repository": "https://github.com/zrprod9-cmyk/vela"` to `package.json` inside the release ZIP so DeckyHub can match installed copies and offer updates ([#11](https://github.com/zrprod9-cmyk/vela/issues/11)).
- **Clearer upscaler input hint:** games that ship `XeSS` (such as *The Witcher 3*) now show `Select DLSS, XeSS or FSR in game settings.` instead of omitting XeSS.

## 0.15.5 — 2026-12-01

- **Fixed FrameGen randomly getting stuck paused ("Low FPS" / ~29 base FPS) in 30 FPS capped games (such as *Cyberpunk 2077*):** two bugs in the low-base-FPS auto-guard caused it to permanently lock out 30 FPS games — a single ~120 ms shader/streaming hitch at 30 FPS could trip the guard (`emaFrameMs > 46 ms`), and a second trip within 6 seconds latched the resume threshold to `42 / mult` ms (**47.6 base FPS** at 2× or **71.4 base FPS** at 3×), which a 30 FPS capped game could never reach until the user manually toggled Base FPS Cap. The guard now uses a hitch-clamped EMA requiring sustained `< 19 FPS` for 10 consecutive frames (~1 s) before pausing, removes the impossible 47+ FPS latch completely, and always resumes automatically once base FPS returns above `24 FPS` (with gentle 2 s → 5 s → 10 s backoff if an external FPS limit is active).

## 0.15.4 — 2026-12-01

- **Fixed crashes after several minutes of gameplay with FrameGen on (`acquireNextImage rc=-2` / `VK_ERROR_OUT_OF_DEVICE_MEMORY`):** in v0.15.0's 1-frame decoupled presenter, the game thread and FrameGen's background presenter threads could call `vkAcquireNextImageKHR` and `vkQueuePresentKHR` concurrently on the same `VkSwapchainKHR`, violating Vulkan's external synchronization rule and eventually corrupting Gamescope/Mesa WSI state. FrameGen now intercepts `vkAcquireNextImageKHR` / `vkAcquireNextImage2KHR` and serializes all swapchain acquire and present calls with a deadlock-free per-swapchain lock.

## 0.15.3 — 2026-12-01

- **Fixed FrameGen running at half base FPS (e.g. 15 → 30 FPS instead of 30 → 60 FPS) when combined with Universal NPU Upscale:** in v0.15.0's 1-frame decoupled presenter, Gamescope WSI returns a harmless `VK_ERROR_OUT_OF_DATE_KHR` after committing an upscaled `1920×1080` frame on a `960×540` / `1280×720` surface. The FrameGen background thread treated that as a real resize and skipped FrameGen on every even frame (halving effective base FPS and interpolating across 2-frame gaps). FrameGen now ignores this harmless upscaled-surface status while still propagating real window resizes cleanly, restoring full `30 → 60 FPS` (and `60 → 120 FPS`) when combining Universal NPU Upscale + FrameGen.

## 0.15.2 — 2026-12-01

- **Fixed shifted colours with FrameGen on DXVK `BGRA8` games (such as *GTA IV*):** when FrameGen uses its indirect warp path (`dir=0`, e.g. when DXVK supplies its own swapchain format list), the staging image now uses native `R8G8B8A8` with a hardware 1:1 blit instead of a mutable `B8G8R8A8` storage view and manual channel swap, eliminating R/B colour-shift artifacts on Turnip.
- **Automatic conflict detection & one-click removal in the Vela panel:** Vela now detects conflicting launch options and external frame limiters and shows a clear `Conflict` status badge with actionable hints:
  - Stacking another frame generator (**`RP6FG=1`** / **Lossless Scaling `lsfg`**) alongside Vela FrameGen (which cuts base FPS in half, e.g. 15 FPS on 60 Hz) or Universal NPU Upscale (which blocks Gamescope WSI and causes `Surface cap`) — with a one-click **"Remove from launch options"** button.
  - Launch options that disable Gamescope WSI (`DISABLE_GAMESCOPE_WSI=1` / `ENABLE_GAMESCOPE_WSI=0`) while Universal NPU Upscale is enabled — with one-click removal.
  - External **MangoHud / Aparejo** FPS limits (`fps_limit < 60`) in `MANGOHUD_CONFIG` or `MANGOHUD_CONFIGFILE` that cap output after FrameGen.

## 0.15.1 — 2026-11-30

- **Fixed Universal NPU Upscale getting stuck at 540p/720p in games like *Dragon Quest XI S* and *Metaphor: ReFantazio*:** games with borderless/splash/child windows caused Gamescope WSI to fall back to X11, capping the Vulkan surface to `960×540` (or `1280×720`) so the upscaler couldn't open a `1920×1080` output. Vela now automatically enables `ENABLE_GAMESCOPE_WSI=1 GAMESCOPE_WSI_FORCE_BYPASS=1` (and silently upgrades already-configured games' launch options) so Gamescope exposes a full 1080p surface and NPU upscaling activates cleanly.
- **Clearer fallback & one-click recovery when a display surface is capped:** instead of showing the confusing `"Game at 960×540 — set 960×540 in game (or restart)"` message, the panel now reports `"Surface cap"` with a one-click **"Reset Steam resolution to Default"** button so you are never stuck at a lowered resolution.
- **Fixed missing Universal Upscaler logs & Mesa 26.3 format-list safety:** `npusr-*.log` is now written directly to `/tmp/vela-live/` (so problem reports include full upscaler diagnostics), secondary splash windows no longer overwrite live telemetry, and duplicate `VkImageFormatListCreateInfo` structs are avoided on Mesa 26.3 / Adreno 830.

## 0.15.0 — 2026-11-30

- **Much lower FrameGen input lag & smoother 120 Hz pacing:** redesigned the FrameGen presenter around a decoupled two-stage 1-frame pipeline that cuts ~20–30 ms of extra frame-hold latency while keeping 0% FPS loss (`0.02 ms` game-thread wait), eliminates the redundant real-frame copy, and spreads generated and real frames smoothly on 120 Hz displays.
- **Reflex-style low-latency queue control:** added a closed-loop GPU-queue pacer inside FrameGen and lowered `DXVK_MAX_FRAME_LATENCY` to `1` so games don't stack extra frames ahead of the display.
- **Cleaner HUD & text with FrameGen across SDR, 10-bit, and HDR16F:** added a multi-frame temporal HUD protection pass (`hud_mask`) and anti-bleed warping across all three warp shaders, cutting HUD ghosting and warping artifacts by 4–8× during fast camera pans (both GameMV and Universal Fused modes).
- **Fixed DX12 VSync-Off (`MAILBOX`) & `VK_KHR_present_wait2` freezes:** forced safe `FIFO` presentation when `MAILBOX` isn't explicitly requested (fixing *Kena: Bridge of Spirits* DX12) and fixed the `VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR` struct type so DXVK/VKD3D present-wait2 never hangs on swapchain transitions.
- **Live NPU / GPU indicator restored in the Vela panel:** the header badge now clearly shows `FSR 4 · NPU` or `FSR 4 · GPU` while a game is running, and the Upscale tab footer shows live resolution and frame-time telemetry (`640×360 → 1920×1080 · 4.5 ms`).
- **Fixed the "Dismiss" button on the "Last run ended early" prompt:** clicking Dismiss now hides the banner immediately and clears stacked pending prompts for the same game so it no longer reappears right away.

## 0.14.8 — 2026-11-30

- **Fixed black screen & crash in DirectX 12 games with FSR + FrameGen:** resolved a deadlock on `FIFO` swapchains (affecting *The Witcher 3 DX12*, *Bright Memory: Infinite DX12*, and other DX12 titles since v0.14.3), fixed duplicate swapchain format lists on Mesa 26.3 / Adreno 830, kept 3× FrameGen working cleanly on `FIFO`, and improved low-FPS guard tracking during heavy loading stutters.
- **Refined Vela Quick Access Menu layout:** wider tab buttons with no text clipping, custom-fitted toggle switches that stay cleanly inside card borders, single-row header status pills, full ellipsis protection across all tiles and report buttons, and bottom scroll padding so hints are never hidden behind Steam's footer bar.
- **Complete FrameGen & Universal Upscaler logs in problem reports:** `npufg-*.log` and `npusr-*.log` are now automatically bundled inside `gamescope.txt` when sending a report.

## 0.14.7 — 2026-11-30

- **Clearer Universal NPU Upscale preset names:** renamed the three presets from *Quality / Ultra / Performance* to **Quality (`720p · Best`)**, **Balanced (`540p · Sharp`)**, and **Performance (`540p · Fast`)**, ordered from highest quality to highest FPS.

## 0.14.6 — 2026-11-30

- **Fixed Gamepad / D-pad navigation & focus highlight in the panel:** every tab, upscaler tile, multiplier, Base FPS Cap button, and System button now shows a crisp high-contrast focus highlight as you move with the D-pad, uses proper SteamOS row/column focus flow, and keeps focus when switching options.
- **Fixed "Report a problem" upload error (`422: file not allowed: "npu_daemon.txt"`):** NPU daemon logs are now bundled inside `npu_layer.log`, and every report zip is checked against the server's exact allowed file list so uploads can no longer fail with HTTP 422.
- **Already-saved reports can now be sent cleanly:** pressing **Send again** on older saved reports automatically repacks `npu_daemon.txt` and `game_stderr.txt` before uploading.

## 0.14.5 — 2026-11-30

- **Built-in Base FPS Cap for FrameGen (`Off / 30 / 40 / 45 / 60`):** limits the game's render FPS *before* Frame Generation directly on the `FrameGen` tab (live, no restart). Lock base FPS to `30` for smooth `60` (2×) / `90` (3×), or `40` for `80` (2×) / `120` (3×) with lower power draw while keeping Steam's own FPS limiter at 120 / Off.
- **Low-FPS artifact guard:** if base FPS drops below ~22 FPS (for example when Steam's system limiter is set to 30 or 40 FPS with FrameGen on), FrameGen automatically pauses interpolation to avoid smearing and shows a hint in the panel.

## 0.14.4 — 2026-11-30

- **No forced restarts when switching Universal NPU Upscale modes:** the layer now auto-detects `720p` (Quality 1.5×) vs `540p` (Performance / Ultra 2×) dynamically when you change resolution in game settings, while keeping Steam auto-resolution for games without those options in-game.
- **Helpful tip when combining Ultra + FrameGen:** reminds that `Performance + FG` is much lighter and faster (~115–120 FPS) than `Ultra + FG`.

## 0.14.3 — 2026-11-30

- **Fixed FPS limiter with FrameGen:** FrameGen no longer forces `MAILBOX` mode over `FIFO`, so SteamOS / Gamescope FPS limits work properly instead of letting games run uncapped to 180+ FPS. (Power users can still opt into `MAILBOX` via `VELA_NPUFG_MAILBOX=1`.)
- **Universal NPU Upscaler available as a DX11 / fallback option in supported games:** when built-in upscaling is set to `Off` (for example, running *Control* in DX11 to avoid DX12 out-of-memory), the `Upscale` tab now lets you enable Universal NPU Upscaling (`Performance / Quality / Ultra`) directly. Switching back to FSR 4 / FSR 3 / SGSR 2 disables it automatically.

## 0.14.2 — 2026-11-30

- **Fixed "Report a problem" upload error (422):** reports no longer fail with `file not allowed: "game_stderr.txt"` — game crash logs are now bundled inside `gamescope.txt`, and already-saved reports can be resent cleanly with "Send again".
- **FrameGen & Universal NPU Upscaler diagnostics in reports:** problem reports now include FrameGen and NPU Upscaler logs, live status, and layer versions so freezes or issues with FrameGen can be diagnosed properly.

## 0.14.1 — 2026-11-30

- **Fixed false NPU disable on Snapdragon 8 Elite (SM8750, NPU Package 25):** healthy SM8750 units have tiny normal rounding differences between runs that previously triggered the new startup self-check and turned the NPU off. The check now allows normal rounding noise while still safely disabling genuinely faulty chips.
- **Clearer NPU installer output:** removed confusing Retroid Pocket 6 warnings on other Snapdragon devices and simplified the final status summary so it is immediately clear what succeeded and what mode Vela will use.

## 0.14.0 — 2026-11-30

- **Cleaner & faster Universal NPU Upscaling (NPU Package 24):**
  - **Performance (`540p → 1080p`):** sharper image with noticeably less striping while keeping full 120 FPS speed.
  - **Ultra (`540p → 1080p`):** faster (~22% quicker than before) with cleaner textures and almost no grid artifacts.
  - **Quality (`720p → 1080p`):** sharper output and much cleaner flat surfaces (2.7× less striping) at the same speed.
- **Up to 120 FPS with Upscaling + 2× Frame Generation:** improved scheduling between NPU upscaling and Frame Generation, raising combined `SR + FG 2×` performance from ~100 FPS up to **115–120 FPS** in supported games (*DREDGE*, *INSIDE*, *ABZÛ*, *Haste Demo*).
- **Automatic game resolution:** enabling Universal NPU Upscaling now automatically sets Steam's resolution override (`960×540` for Performance/Ultra, `1280×720` for Quality, and back to `Default` when turned off) so games launch at the right render size without manual Windowed-mode tweaks.
- **Redesigned 3-tab Vela panel & live switching:** cleaner layout (`Upscale`, `FrameGen`, `System`), instant switching between `Off / Performance / Ultra` without restarting the game, and live FPS / resolution status in the panel.

## 0.13.0 — 2026-11-29

New

- **3× Multi-Frame Generation (`2×` / `3×` live toggle) & FrameGen v2 (`VK_LAYER_VELA_npufg`, Package 23):**
  - New `mlfi_s3_320.bin` (320×180 W8A16 blend-weight refinement graph, `0 B` VTCM spill across `v73`, `low4`, `v79`, `v81`): **`1.78 ms` p50** on SM8550 turbo (vs `5.90 ms` for v0.12 `mlfi_s3`, **3.31× faster**). In live games (*Bright Memory: Infinite*, 1,290 frames, 0 errors), Auto-Eco steps Hexagon NPU all the way down to minimum **`svs 0x40`** voltage rail while still running at **`2.82 ms` p50**.
  - **Live 3× MFG (`mult=2|3`):** parametric `t = 1/3, 2/3` warp shaders, 8 swapchain images, dual-entry non-blocking `pacerThread`, and live `2× (60–120 Hz)` / `3× (120 Hz)` selector in the Vela panel. Verified on *Bright Memory: Infinite* (1080p HDR10): **~36 real FPS → ~108 shown FPS** (`0.91 ms` GPU for both generated frames, 0 errors).
  - **Resident Evil 4 / DRS `gm=0` fix:** skips `Fsr4Warm` prewarm metadata emission, uses global atomic sequence counter across context recreations, and adds dynamic `VELAFGM1` ring reallocation (`426×240 → 640×360`). Verified on *Resident Evil 4*: **`gm=0 → 100% GameMV`** (`wait = 0.70 ms`, **`41.4 → 54.1+ shown FPS`**, **+31%**).
  - **SDR direct-to-swapchain warp (`dir=1, swapRB=1`):** eliminates the 8 MB intermediate `genImg` copy on `B8G8R8A8_UNORM` / sRGB swapchains (`genCp = 0.00 ms`, `gpu_warp = 0.60 ms`, verified clean colors on *Into the Dead: Our Darkest Days*).
  - GPU & Multi-API optimizations: `fg10_mv64` `ddP` depth reuse, 128-bit coalesced `bridge_gamemv`, UBWC on `histImg`, `oldSwapchain` pacer flush, `pNext` sanitization, `vkQueueBindSparse` / `vkGetDeviceQueue{,2}` hooks, and `VKD3D_SWAPCHAIN_LATENCY_FRAMES=1` / `DXVK_MAX_FRAME_LATENCY=1` in standby.
- **FSR 4 / FSR 4 Fast GPU v2 (`amd_fidelityfx_upscaler_vk.dll`):**
  - **`u15c_v2` (5-tap HW-bilinear Catmull-Rom + reversible HDR tonemap + anti-ringing):** drops FSR 4 Fast 1.5× upscale from **`1.025 ms → 0.500 ms`** (**2.05× faster**).
  - **`k2lu_v3` (zero-LDS FP16 register-cached K2, enabled for FSR 4 Fast ≤720p only):** **`0.611 ms → 0.552 ms` (−9.7%)**; total FSR 4 Fast GPU budget drops **`2.262 ms → 1.672 ms` (−26.1%)**. Standard 1080p keeps faster v0.12 `k2lu` (`1.452 ms`) paired with **`pl_v2`** (`1.998 ms → 1.961 ms`).
- **Universal NPU SR v2 (`VK_LAYER_VELA_npusr`, Package 23) — 3.34× faster + bit-exact SM8550 HTP fix:**
  - New `qsr_m15x_720_v2.bin` (`C_in=64 → Slice(48) → DepthToSpace(4) → QuickSRNet → C_out=32`, all 4 HTP targets `v73`, `low4`, `v79`, `v81`) + `pack_s2d4.comp` + `unpack_d2s3.comp` + async double-buffered unpack (`0.07 ms` CPU wait) + `surfFits` windowed-game guard.
  - Drops NPU time from **`11.03 ms → 3.30 ms` p50 (3.34× faster, `0 B` VTCM spill)** and fixes the SM8550 HTP v73 unaligned `C_in=3` DMA striping bug: **`0 / 6,220,800` differing bytes vs HTP simulator (`RESULT OK` 20/20 runs)**!
- **Vela Panel & Layer Ordering:**
  - Honest status card for games without a built-in upscaler (`Universal NPU Ready` / active green card instead of "Vela does not work here") and live `2×` / `3×` FrameGen selector.
  - Deterministic Vulkan implicit layer manifest order (`VkLayer_VELA_npu.json` → `VkLayer_VELA_npu_20_sr.json` → `VkLayer_VELA_npu_30_fg.json`) with automatic legacy cleanup.
  - Byte-reproducible `vela-npu-sysext-23.raw` (`124 166 144` bytes, `REPRO23 IDENTICAL`, `security gate ok`, sha256 `769982780eb4904fc418f46e4103eb9a2cface87c1cd904d496e11bdd3fa4351`).

## 0.12.0 — 2026-11-29

New

- **Fused On-NPU Universal FrameGen (`mlfi_fused.bin`, Package 22):**
  - Single end-to-end Hexagon HTP graph chaining `mlfi_s1` + native HTP `GridSample` bilinear warp bridge + `mlfi_s3` across all 4 HTP targets (`v73`, `low4`, `v79`, `v81`).
  - Completely eliminates the 4-core CPU NEON bridge in games without GameMV or in menus (**`0.00 ms` CPU** down from `8.3–14.8 ms` on 4 CPU cores!).
  - Verified live on SM8550: **`92.5 shown FPS` vs `61.8 shown FPS`** on 1080p `vkcube` (**+50%**), and **`78.7 shown FPS` (`1.25 ms` total FrameGen GPU, `0.00 ms` CPU bridge, `667/667` frames, 0 errors)** in Bright Memory: Infinite 1080p HDR10 running simultaneously with FSR 4 Fast on the same Hexagon NPU.
- **FrameGen GPU Pipeline Optimization (`VK_LAYER_VELA_npufg`):**
  - **64-bit `atomicMax` GameMV splatting (`fg10_mv64.comp`, `VK_KHR_shader_atomic_int64`):** fuses key+MV passes (6 dispatches vs 8), cutting `fgmv` GPU time from `0.54 ms → 0.41–0.46 ms` (`-22%`).
  - **Zero-Copy Hold-and-Present (`heldRealIdx`, 6 swapchain images):** eliminates the full-frame history-to-swapchain copy (`hCp: 0.30–0.38 ms → 0.00 ms`), preserving `VkPresentIdKHR` / `VkSwapchainPresentFenceInfoEXT` cleanly for `vkd3d-proton` / Reflex.
  - **Non-Blocking `T/2` Frame Pacing (`pacerThread`, live `pacing=0|1`):** presents generated mid-frame immediately and releases the held real frame at `T/2` with instant wake-cancel (`0.00 ms` game-thread stall, strict temporal order).
  - Total 1080p HDR10 GameMV FrameGen GPU cost drops from **`2.15–2.35 ms` → `1.76–1.83 ms`** (`gpu_warp: 0.85–0.97 ms → 0.55–0.59 ms`).
- **FSR 4 / FSR 4 Fast GPU Provider (`amd_fidelityfx_upscaler_vk.dll`):**
  - **Barrier batching + `u15_mid` native format matching (`VELA_OPT_BARRIERS=1`):** removes redundant phantom scratch-clear `ALL_COMMANDS_BIT` barriers and matches `u15_mid` format to the game output (`-5.5%` on `u15`, `-21%` on `dlcc`; FSR 4 Standard total GPU `3.64–3.73 ms → 3.585 ms`).
  - **Optimized Fast prepass (`q1mkb_v2`, `VELA_V12_PRE=1`):** `local_size_x=128` + `pre_wg` (0% dead threads vs 75%), dead depth fetches & Catmull-Rom stripped, packed `f16vec2` matmul, 128-bit `uvec4` stores, 3× smaller SPIR-V (`56 KB` vs `150 KB`).
  - **Zero-overhead-when-off GPU micro-profiler (`VELA_FSR4_PROFILE=1|total`, `VELA_FSR4_PROF_FILE`):** per-stage Adreno timestamp profiling for live games under Proton.
- **Auto-Eco Multi-Client NPU Governor & `fsr4npud` Micro-Latency Fixes (Package 22):**
  - Enabled `eventfd` IPC (`use_efd=1`) in both `VK_LAYER_VELA_npufg` and `VK_LAYER_VELA_npusr` (`0.046–0.087 ms` IPC/inval overhead).
  - Upgraded `fsr4npud` with `--power-preset auto|eco|perf|max`, live `/run/vela-npu/power/npu-power.ini` (uid 1000 writable via `vela-npu-setup.service`), multi-client Auto-Eco frequency scaling (`turbo_plus ↔ turbo ↔ nom_plus` in `< 1 ms`), `write(done)` before stats, 4096-capped latency vectors, `prio=1` starvation fix, and accurate battery wattage telemetry (`|current_now| × voltage_now`).
  - Fixed `vela-npu-chip.conf` for SM8750/SM8850 to bind-mount `sesr_xl_540.bin`, `qsr_l2x_360_qat.bin`, and `mlfi_fused.bin`; added `--local` alias for `--image` in `install-vela-npu.sh`.
  - Byte-reproducible `vela-npu-sysext-22.raw` (`122 445 824` bytes, `REPRO22 IDENTICAL`, `security gate ok`, sha256 `aaf019b0b1e1803b332cb960dab3e2d9b49c85c2be5c16b9e9c66a096de897f6`).

## 0.11.0 — 2026-11-29

New

- **AMD FSR 4.0.2 ML Frame Generation (2×) on Hexagon NPU (`VK_LAYER_VELA_npufg`):**
  - Runs genuine **AMD FSR 4.0.2 ML Frame Generation** (`mlfi_s1` bidirectional optical flow + `mlfi_s3` 5-way occlusion/disocclusion blend weights, W8A16, extracted from FidelityFX SDK v2.4.0) on the Qualcomm Hexagon NPU via `fsr4npud`, paired with a zero-stall async hardware-bilinear Adreno compute warp (`vkCmdCopyImage`, zero queue-mutex overhead on the game's render thread, 4-thread ARM64 NEON SIMD bridge, automatic scene-cut detection, dedicated `VELA_NPUFG_LOG_FILE`).
  - **Automatic GameMV + Depth + Stage-3-Only Acceleration (`VELAFGM1`):** when running alongside Vela's FSR 4 / FSR 4 Fast / DittoSR provider (`amd_fidelityfx_upscaler_vk.dll`), the provider tunnels exact per-frame Game Motion Vectors, Depth, and camera-cut `RESET` flags via `vkCmdUpdateBuffer`. `VK_LAYER_VELA_npufg` runs AMD's depth-dilated splatting (`fg10_mv.comp`, `0.54 ms` GPU) + **zero-CPU in-`cbPack` GPU Stage-3 bridge (`bridge_gamemv.comp`, `0.40 ms` GPU, `0.00 ms` CPU!)**, **skips Stage 1 (`mlfi_s1`, saving `10.5 ms` of NPU time per frame — running Stage 3 only in `~6.1–6.5 ms`!)**, applies the full 5-weight disocclusion blend, and protects static HUD/UI overlays from motion warping. Seamlessly falls back to `mlfi_s1 + mlfi_s3` in menus or games without an upscaler.
  - **Live ON/OFF switching mid-game:** `vela-launch` attaches `VK_LAYER_VELA_npufg` in 0 ms standby mode automatically when Package 21 is installed (also sets `VELA_NPU_SLOW_MS=45` so simultaneous FSR 4 + FG never triggers false GPU fallbacks); toggling **FSR 4 ML FrameGen (2×)** in the Vela panel turns generation on/off live without restarting the game (releasing NPU power immediately when off). Clear restart banners appear whenever a running game needs a restart.
  - **Full native HDR + Direct-to-Swapchain Compute Warp:** bit-exact `R16G16B16A16_SFLOAT` (`HDR10_scRGB`, `warp_mlfi_hdr.comp`) and native 10-bit `A2B10G10R10` (`HDR10 PQ`, `warp_mlfi_10bit.comp`) paths writing directly into swapchain images (`VK_IMAGE_USAGE_STORAGE_BIT`, `0.00 ms` gen-frame copy, `0.96 ms` total `cbWarp` at 1080p!) with perceptual NPU packing — zero overexposure or highlight clipping.
  - **Auto Low-Latency Stack:** enabling FrameGen automatically configures `VKD3D_SWAPCHAIN_LATENCY_FRAMES=1`, `DXVK_MAX_FRAME_LATENCY=1`, `5` swapchain images, UE4/UE5 `r.OneFrameThreadLag=0` (`Engine.ini`, cleanly restored on Off), and OptiScaler `[fakenvapi] ForceReflex=2` / `ForceLatencyFlex=true`.
  - Works in **any Vulkan / DXVK / VKD3D game** — standalone or layered on top of FSR 4 / FSR 4 Fast / FSR 3 / SGSR 2 / DittoSR / ANF.
- **Upgraded FSR 4 Fast (`720p → 1080p` 1.5× pass):**
  - Replaced the FP32 bicubic pass (`u15c.comp`) with **FP16 LDS-tiled HDR-safe AMD FSR 1.0 EASU** (reversible HDR tonemap, 12-tap anisotropic Lanczos-2, `min4/max4` anti-ringing clamp, no RCAS) — sharper edges and zero HDR ringing halos around bright neon/lights.
- **Universal Any-Game NPU Upscaler (`VK_LAYER_VELA_npusr`):**
  - Spatial neural upscaler (**Qualcomm QuickSRNet QAT INT8 & SESR-XL**, BSD-3-Clause) running on Hexagon NPU for games **without** built-in DLSS, FSR, or XeSS.
  - Three opt-in presets in the Vela Decky panel (**Universal NPU Upscaler**):
    - **Quality (1.5×):** `1280×720 → 1920×1080` (`qsr_m15x_720`, `11.0 ms` on SM8550, `0 B` VTCM spill, `+2.3..+5.6 dB` vs Lanczos).
    - **Ultra (2×):** `960×540 → 1920×1080` (`sesr_xl_540`, `6.23 ms` on SM8550) or `640×360 → 1280×720` (`qsr_l2x_360_qat`, `5.65 ms` on SM8550) — higher-capacity neural quality for 2× upscaling with automatic fallback to Medium.
    - **Performance (2×):** `960×540 → 1920×1080` (`qsr_m2x_540_qat`, `2.2 ms` on SM8550) or `640×360 → 1280×720` (`qsr_m2x_360_qat`, `1.2 ms` on SM8550) — fastest zero-copy 2× path.
  - Intercepts both `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` and `vkGetPhysicalDeviceSurfaceCapabilities2KHR`.
- **DittoSR panel status fix:** fixed OptiScaler log parser (`sgsr3.py`) so live `InitFFX Vela live: ... model dittosr -> DittoSR 0.5.4` lines are recognized cleanly without false "did not start" warnings.
- **NPU package 21 (`vela-npu-sysext-21.raw`, `100.99 MB`):**
  - Upgrades `fsr4npud` with **Upscaler-over-FrameGen queue priority** (dispatches upscaler clients before async `mlfi_*` clients in the same wakeup to eliminate NPU stalls).
  - Includes all 17×4 One-View FSR 4 graphs from package 20 plus all 7 new on-demand graphs (`qsr_m2x_540_qat`, `qsr_m2x_360_qat`, `qsr_m15x_720`, `sesr_xl_540`, `qsr_l2x_360_qat`, `mlfi_s1`, `mlfi_s3`) across all 4 HTP targets (`v73`, `low4`, `v79`, `v81`).
  - Fixes SM8550 HTP v73 `mlfi_s3` dot-grid artifact (`vtcm_mb=6` on `v73`, `vtcm_mb=4` on `low4`: `0 / 129,600` bad pixels on hardware).
  - Patches all 24 `low4/*.bin` VTCM headers (`4 → 8 MiB`) for faulty-VTCM SM8550 units (GitHub #2), sets `CPUAffinity=4 5` in `vela-npu.service`, adds SM8850 `v81/` selfcheck mask + `soc_id` fallback (`618`/`660`/`661`) + `qcom,qcs8550` support.
  - Zero idle RAM/power cost: all graphs load strictly on demand via `fsr4npud` v19.
  - Byte-reproducible (`REPRO21 IDENTICAL`, `security gate ok`).

Verification (Retroid Pocket 6, SM8550, stock Mesa 26.2.6)

- **Bright Memory: Infinite 1080p HDR10 PQ (`A2B10G10R10`) — FSR 4 Fast + AMD FSR 4.0.2 ML FrameGen (2×) + `VELAFGM1` In-Pack GPU Bridge:**
  - Native `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (`warp=10bit(dir=1)`, `5 swapchain imgs`), **`1,680 / 1,680` (100%) 3D frames** on `VELAFGM1`, **`0.00 ms` CPU bridge**, **`0.00 ms` `mlfi_s1`**, `mlfi_s3 = 6.51 ms`, total layer GPU time **`2.34 ms`** (`cbPack 1.38 ms` + `cbWarp 0.96 ms`, `genCp 0.00 ms`).
  - `FG=OFF`: **`42.2 real FPS` (`23.69 ms/f`)** → `FG=ON`: **`38.2 real FPS → 76.4 shown FPS` (`26.1 ms/f`, only `+2.4 ms/f` total overhead at 1080p HDR10!)**, visually verified crisp HUD & HDR highlights (`0` errors, `0` fallbacks).
- **Cyberpunk 2077 1080p HDR10_scRGB — FSR 4 Fast (FP16 LDS EASU) + AMD FSR 4.0.2 ML FrameGen (2×) + `VELAFGM1` GameMV Stage-3-Only:**
  - Native `VK_FORMAT_R16G16B16A16_SFLOAT` (`hdrF=1, hdrW=1, gamemv=1, skipS1=1, copy=1/1, 5 swapchain imgs`), **0 HDR overexposure**, **0 pixel-grid artifacts**, **0 HUD warping** (visually verified on 1080p & zoomed crops).
  - **`1,174 / 1,174` (100%) 3D benchmark frames** captured via `VELAFGM1` (`render=640x360, mvFmt=R16G16_SFLOAT, depFmt=D32_SFLOAT_S8_UINT`), **`mlfi_s1` skipped (`0.00 ms`)**, `mlfi_s3 = 6.16 ms`, `wait = 0.00 ms` on 3D frames, `cuts=5` exact camera cuts.
  - Concurrent FSR 4 Fast NPU peak contention cut in half (`kick->done` max `16.31 ms → 8.04 ms`, mean `2.66 ms`, `0` timeouts, `0` errors).
  - Live `fg=1 → fg=0 → fg=1` toggle verified mid-benchmark (clean 0 ms passthrough + HTP power release on OFF, 3 ms reconnect on ON).
- **Manor Lords 720p — AMD FSR 4.0.2 ML FrameGen (2×) (`mlfifg1`):**
  - Native 720p: **`23.7 FPS`** (`p99 43.16 ms`).
  - With AMD FSR 4.0.2 ML FG 2×: **`45.7 FPS` (`×1.93`, `+92.8%`)**, `p99 44.58 ms` (`+1.4 ms`), **`4,325` frames on `@mlfi_s1` (`10.54 ms` p50) + `4,325` frames on `@mlfi_s3` (`4.71 ms` p50)**, `0` errors, `0` GPU faults, 1:1 visual parity verified.
- **Universal NPU Upscaler (`QuickSRNet & SESR-XL QAT INT8`):**
  - SM8550 hardware benchmarks: `qsr_m2x_540_qat` `2.29 ms`, `qsr_m2x_360_qat` `1.18 ms`, `qsr_l2x_360_qat` `5.65 ms`, `sesr_xl_540` `6.23 ms`, `qsr_m15x_720` `11.02 ms` (`0` errors, `0 B` VTCM spill).
- **Plugin unit tests:** `85/85` pass (`test_npu_extra`, `test_dittosr` 65 checks, `test_strings` 200 texts, `test_nofg` 30/30).

## 0.10.2 — 2026-11-29

New

- **NPU package 20 — One-View FSR 4 graphs across all 17 resolutions and all 4 HTP targets (`v73`, `low4`, `v79`, `v81`):**
  - Replaces the previous 2-view FSR 4.1.1 graphs with **One-View** graphs (68 context binaries total, all with **0 B VTCM spill**, including the 4 MB `low4` fallback set).
  - **13.4% to 41.6% faster Hexagon HTP execution** across every resolution and preset (`nf4_k1h`: `8.64 → 6.60 ms`, `nf4_k1h_450`: `5.85 → 3.53 ms`, `nf4_k1h_400`: `3.80 → 2.22 ms`, `nf4_k1h_360`: `3.64 → 2.48 ms`, `nf4_k1h_270`: `2.23 → 1.36 ms`).
  - **Major in-game FPS gain under the energy-efficient `fsr4npud` v19 governor (`svs` + idle sleep):** on 1080p games where the previous 2-view graph ran at `13.6 ms` on `svs`, One-View drops HTP time to `9.0 ms` (`-33.9%`), unlocking **+37% to +43% higher FPS** while keeping the exact same low power draw and 1:1 visual sharpness.
  - **Smaller sysext image:** `77.8 MB` (`-5.0 MB` vs package 19), byte-reproducible (`REPRO20 IDENTICAL`).

Verification (Retroid Pocket 6, SM8550, stock Mesa 26.2.6)

- **Hardware self-check (`V1V17HW`):** `17/17 PASS` bit-exact against x86 HTP simulator hashes across all 4 targets (`v73`, `low4`, `v79`, `v81`).
- **Deep Rock Galactic 1080p (`960×540 → 1920×1080`, `fsr4npud` v19 `svs` + sleep):**
  - HTP time: `13.62 → 9.00 ms` (`-33.9%`), `0` fallbacks.
  - `fsr4`: **`51.3 → 70.4 FPS` (`+19.1 FPS`, `+37.2%`)**, 1% low `36.0 → 45.2 FPS`, p99 `27.33 → 18.66 ms`.
  - `fsr4fast`: **`54.3 → 77.6 FPS` (`+23.3 FPS`, `+42.9%`)**, 1% low `37.8 → 55.6 FPS`, p99 `25.98 → 17.06 ms`.
  - 1:1 visual comparison: `PSNR 36.16 dB`, `MAE 2.31` across two live launches, zero text or edge artifacts.
- **Manor Lords 720p (`640×360 → 1280×720`, `fsr4npud` v19 `svs` + sleep):**
  - HTP time: `6.83 → 4.55 ms` (`-33.4%`), `9,000+` NPU frames, `0` fallbacks.
  - 1% low: `38.6 → 39.8 FPS` (`+1.2 FPS`), visually identical 1:1.
- **Manor Lords 1080p:** visually identical 1:1 (`0` fallbacks).
- **Plugin unit tests:** `84/84` pass.

## 0.10.1 — 2026-11-29

Vela 0.10.1 ships **NPU package 19** with a more energy-efficient NPU daemon, fixes ANF on Snapdragon 8 Gen 3 and the NPU self-check bug on Snapdragon 8 Elite, and adds experimental Snapdragon 8 Elite Gen 5 (SM8850) support.

New
- **More energy-efficient NPU daemon (NPU package 19).** `fsr4npud` now allows Hexagon HTP idle sleep between frames (`1000 us` latency budget), lowers the automatic power governor floor to `svs` (`0x40`), and scales the bus corner down together with the core corner. Same bit-exact output across all 22 graphs (17 FSR 4 + 5 ANF) and same FPS, with lower power draw (`-0.14` to `-0.25 W` vs package 18, up to `-0.93 W` vs fixed turbo, and `-0.44 W` when idle after switching to SGSR 2) and cooler GPU temperatures (`-0.7 °C` in our 720p Manor Lords A/B run, 19 645 NPU frames, 0 errors).
- **Experimental Snapdragon 8 Elite Gen 5 (SM8850, HTP v81) support (PR #8).** Package 19 adds the four unmodified Qualcomm QNN 2.47.0.260601 V81 runtime libraries, 17 E-BS HTP v81 graphs (`v81/`), chip-aware systemd drop-ins, and plugin device detection. We do not have an SM8850 device to test on — please report how it runs in #8.
- **Updated Snapdragon 8 Elite (SM8750, HTP v79) graphs and startup fix (#7).** Package 19 replaces the older package-14 `v79/` graphs with fresh E-BS `v79/` graphs and fixes the systemd chip drop-ins so SM8750 units no longer accidentally run the v73 `low4/SELFCHECK` and exit with code 4. Untested on an AYN Odin 3 by us yet — please report back in #7.
- **Better diagnostic reports.** Problem reports sent from the panel now include `journalctl -u vela-npu`, `systemd-sysext status`, and the Turnip driver SHA-256.

Fixed
- **ANF on Snapdragon 8 Gen 3 (PR #6).** Fixed a plugin bug where `_apply_model_opts` did not pass the NPU state into model selection, preventing ANF from turning on after all 5 ANF families passed the installer check.
- **Honest NPU status in the panel (#2).** When `vela-npu.service` is in a `failed` state, the panel no longer shows a misleading green "on the NPU" status.
- **Updated game compatibility quirks.** `dxgi_quirks` was regenerated from upstream OptiScaler `6de775c5` (`GameConfigs.cpp`: 67 entries, 158 game executables, up from 148).

Verification (Retroid Pocket 6, SM8550, stock Mesa 26.2.6)
- Plugin unit tests: **84/84 pass**.
- `fsr4npud` v19 hardware hash check: **22/22 graphs bit-exact** (17 v73 FSR 4 + 5 ANF), plus `SELFCHECK` exit-4 safety path verified.
- Manor Lords 720p (`v19gov4`, bit-exact `nf4_k1h_360`, pkg 18 vs pkg 19 daemon): `54.3 / 54.3 fps`, `19 645` NPU frames, `0` errors; USB power `6.85 → 6.71 W` mean (`6.60 → 6.35 W` median), GPU `62.3 → 61.6 °C`.
- Haste (Vulkan, cool start, `r101ha3`): FSR 4 `40.5 / 40.4 fps` on the NPU (`13 275` frames, `0` errors), SGSR 2 `49.1 / 49.1 fps`.

Known issues
- Snapdragon 8 Elite (SM8750) and 8 Elite Gen 5 (SM8850) support in package 19 is experimental and untested by us on hardware.
- ANF on Snapdragon 8 Gen 3 (SM8650) was verified bit-exact (5/5 families) by a contributor on a Lenovo Legion Tab Gen 3 (PR #6), not tested by us in a game.
- On some Retroid Pocket 6 units the NPU produces wrong results even with the smaller `low4/` graphs (#2); there the NPU stays off and FSR 4 runs on the GPU.
- FSR 3 and DittoSR in native Vulkan games don't start on our device; Vela uses SGSR 2 there.
- DirectX 12 through `Engine.ini` (#5) is covered by unit tests only.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite (not seen on 8 Gen 2).

## 0.10.0 — 2026-11-25

Vela 0.10.0 makes FSR 4 in Vulkan games really run on the NPU, updates OptiScaler to the current upstream, and adds ANF for Snapdragon 8 Gen 3.

New
- **FSR 4 in Vulkan games now runs on the NPU.** In 0.9.0 the FSR 4 network did not get any work in games that draw with Vulkan (for example Unity games started with -force-vulkan) and the picture was about SGSR 2 quality. Now the work reaches the NPU: in Haste (Vulkan) FSR 4 runs at 43.2 fps on the NPU, SGSR 2 at 49.8 fps. The NPU did 14 160 frames in our run with no errors.
- **OptiScaler updated to the current upstream.** Changes you can notice: fixes in the DirectX 11 path (copying and clearing of images, compute-shader state), XeSS depth and motion vectors in Unreal games, OptiSharpen, DLSS sub-rectangle cropping in the DirectX 12, DirectX 11 and Vulkan backends, Vulkan frame-generation fixes. Our own changes are carried over. Speed is the same as before in our tests (Deep Rock Galactic, Bright Memory: Infinite, Manor Lords).
- **ANF on Snapdragon 8 Gen 3.** ANF (Adreno Neural Fusion, Qualcomm's upscaler, run by Vela on the NPU) can now be offered on Snapdragon 8 Gen 3 units too, after you run the NPU installer once (see How to update). The installer checks that every ANF graph gives the right result on your unit, and Vela shows ANF only if it does. **We could not test this on a Snapdragon 8 Gen 3 device. If you have one, please try it and tell us how it went.**

Fixed
- **Crash in games with DLSS on Proton 11 ARM64.** A Wine bug made the game crash when it checked the DLSS library's signature (seen in Manor Lords with the updated OptiScaler). Vela now clears the stack in those checks so the Wine bug has nothing to hit. Manor Lords runs with FSR 4 and ANF (59 fps, the game's limit) and writes no crash dump.
- **Panel wording for ANF.** The panel now says ANF is Adreno Neural Fusion (Qualcomm) on the NPU.

Steam games, our Retroid Pocket 6, average fps, same scene in both versions:

| game | model | 0.9.0 | 0.10.0 |
|---|---|---|---|
| Deep Rock Galactic, DirectX 12 | FSR 4 | 38.8 | 38.8 |
| Deep Rock Galactic, DirectX 12 | ANF | 41.5 | 41.5 |
| Deep Rock Galactic, DirectX 12 | SGSR 2 | 43.9 | 43.8 |
| Haste, Vulkan | FSR 4 | not working, see the 0.9.0 notes | 43.2 (on the NPU) |
| Haste, Vulkan | SGSR 2 | 49.9 | 49.8 |
| Bright Memory: Infinite, DirectX 11 | FSR 3 | 42.8 | 41.2 (a game's second launch is about 4 fps faster, so this is not a loss) |
| Manor Lords, DirectX 12 | FSR 4 / ANF | 59.5 | 59.2 / 59.3 (the game's 60 fps limit) |

Known issues
- ANF on Snapdragon 8 Gen 3 is untested on a real device (see above). On other chips it is not shown.
- Vela shows itself as an NVIDIA GPU to native Vulkan games so they offer DLSS. We tested this end to end in one game (Haste); if a game misbehaves, tell us.
- DirectX 12 through Engine.ini (#5) is covered by tests only; we have no Unreal game from a launcher on our device. Please report how it goes.
- FSR 3 and DittoSR in native Vulkan games don't start on our device; Vela uses SGSR 2 there.
- On an AYN Odin 3 (Snapdragon 8 Elite, #7) the NPU check fails, so FSR 4 runs on the GPU there; we are looking into it.
- On some Retroid Pocket 6 units the NPU gives wrong results even with the smaller graphs (#2); there the NPU stays off and FSR 4 runs on the GPU. The installer says so.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite. We don't see them on 8 Gen 2.

## 0.9.0 — 2026-11-24

Vela 0.9.0 adds ANF (Adreno Neural Fusion, Qualcomm's upscaler), now running on the NPU, and offers FSR 4 in Vulkan games. It also fixes the DirectX 11 crash in Unreal games.

New
- **ANF on the NPU.** ANF is Adreno Neural Fusion, Qualcomm's upscaler; Vela runs it on the NPU. A new model in the panel. In quality it sits between SGSR 2 and FSR 4, and it is faster than FSR 4: in Deep Rock Galactic at 1920x1080 ANF runs at 41.5 fps, FSR 4 at 38.8 and SGSR 2 at 43.9. ANF needs the new Vela NPU package 18 (see How to update) and shows up in the panel only when the NPU is ready. For now it works on Snapdragon 8 Gen 2 only.
- **FSR 4 in games running in Vulkan (e.g. Unity games started with -force-vulkan).** FSR 4 and FSR 4 Fast are now offered in games that draw with Vulkan. **Correction:** in 0.9.0 the FSR 4 network does not actually run in Vulkan games: the NPU gets no work and the picture is about SGSR 2 quality (our earlier "46.2 fps on the NPU" was wrong). Until the fix, use SGSR 2 in Vulkan games. Vela shows itself as an NVIDIA GPU to these games so they offer DLSS: pick **DLSS** in the game's graphics settings, and that is how Vela's FSR 4 starts. The panel shows a line about it. If a game misbehaves with this, tell us.

Fixed
- **FSR 3 and DittoSR in DirectX 11 games that use their own FSR 2 (Unreal).** The game crashed as soon as Vela's upscaler started. Vela now ignores the extra masks these games hand over and the game keeps running. Checked on Bright Memory: Infinite in DirectX 11: FSR 3 42.8 fps, DittoSR 40.0 fps.
- **The panel shows DittoSR correctly.** The card now reads the DittoSR line of the game log, so a game running DittoSR no longer shows a wrong model.
- **DirectX 11 texts in the panel.** The messages for a game that ran in DirectX 11 now say what is true: Vela's upscaler did not start, and you can try another model or DirectX 12 in the game's graphics settings.
- **The NPU installer on units with a faulty NPU (#2).** When the NPU on a unit gives wrong results, the installer used to print "FAILED - vela-npu.service did not start". It now says that the NPU is off on this unit and Vela runs FSR 4 on the GPU, and links to test 8. The installer also checks the ANF graphs now.

Steam games, our Retroid Pocket 6, average fps, same scene in both versions (Deep Rock Galactic: the game's space rig, 1920x1080 from a 960x540 render):

| game | model | 0.8.26 | 0.9.0 |
|---|---|---|---|
| Deep Rock Galactic, DirectX 12 | FSR 4 | 39.0 | 38.8 |
| Deep Rock Galactic, DirectX 12 | SGSR 2 | 43.9 | 43.9 |
| Deep Rock Galactic, DirectX 12 | ANF | not in this version | 41.5 |
| Haste, Vulkan | FSR 4 | not offered | not working yet, see Known issues |
| Bright Memory: Infinite, DirectX 11 | FSR 3 | crash | 42.8 |
| Bright Memory: Infinite, DirectX 11 | DittoSR | crash | 40.0 |

The Deep Rock Galactic numbers in the 0.8.25 and 0.8.26 notes were measured on the game's news window shown at start, which is much lighter to draw, so they are higher and not comparable with these.

Known issues
- FSR 4 in Vulkan games: the NPU does not get the work, so the FSR 4 network does not run and the picture is about SGSR 2 quality. A fix is in progress; until then use SGSR 2 in Vulkan games.
- ANF works on Snapdragon 8 Gen 2 only for now. On other chips it is not shown.
- Vela shows itself as an NVIDIA GPU to native Vulkan games so they offer DLSS. We tested this end to end in one game (Haste); if a game misbehaves, tell us.
- DirectX 12 through Engine.ini (#5) is covered by tests only; we have no Unreal game from a launcher on our device. Please report how it goes.
- FSR 3 and DittoSR in native Vulkan games don't start on our device; Vela uses SGSR 2 there.
- On some Retroid Pocket 6 units the NPU gives wrong results even with the smaller graphs (#2); there the NPU stays off and FSR 4 runs on the GPU. The installer now says so.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite. We don't see them on 8 Gen 2.

## 0.8.26 — 2026-11-24

Games started from launchers: Heroic, Xodus Nexus and other non-Steam shortcuts. Contributed by indiesaudi (#3, #4, #5), tested on an Odin 2 mini by iloveswiming909.

New
- **Launcher games (#3).** Vela now finds the game behind a non-Steam shortcut made by a launcher: through the launcher's own config (Heroic, Lutris) or, when there is none (Xodus Nexus, store clients inside a Proton prefix), from the running game itself. The game gets its own Vela setup like a Steam game.
- **Live settings in launcher games (#4).** Model changes in the Vela panel now reach games whose launcher hides the Steam id, including Heroic games started through umu.
- **DirectX 12 for Unreal launcher games (#5).** For an Unreal game started from a launcher, Vela turns on DirectX 12 through the game's Engine.ini while Vela is on, and puts the file back byte for byte when it is off.

Checked on our Retroid Pocket 6: a Haste Demo shortcut made by Heroic 2.22.4 (found through Heroic's config, live model changes reached the game), and Steam games unchanged:

| game | model | 0.8.25 | 0.8.26 |
|---|---|---|---|
| Deep Rock Galactic 1920x1080 | FSR 4 | 66.9 | 77.7 (cool start) |
| Deep Rock Galactic 1920x1080 | SGSR 2 | 99.5 | 103.1 (cool start) |
| Manor Lords 1280x720 | FSR 4 | 59.6 | 59.4 |
| Manor Lords 1280x720 | SGSR 2 | 59.8 | 59.7 |

The 0.8.26 Deep Rock Galactic run started on a cool device, so it is higher than a warm run; the launcher change does not touch the upscaler.

Known issues
- DirectX 12 through Engine.ini (#5) is covered by tests only; we have no Unreal game from a launcher on our device. Please report how it goes.
- Native Vulkan games on Unity: Vela can draw through their DLSS path, but Unity only offers DLSS on NVIDIA GPUs, so players can't reach it yet.
- FSR 3 and DittoSR in native Vulkan games don't start on our device; Vela uses SGSR 2 there. FSR 4 is not offered in native Vulkan games yet.
- On some Retroid Pocket 6 units the NPU gives wrong results even with the smaller graphs (#2); there the NPU stays off and FSR 4 runs on the GPU.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite. We don't see them on 8 Gen 2.

## 0.8.25 — 2026-11-24

Faster NPU graphs, a fix for units whose NPU gives wrong FSR 4 output, and a fix for SGSR 2 colours.

New
- **NPU package 17.** Faster FSR 4 on the NPU with the same picture bit for bit. NPU time per frame on our Retroid Pocket 6: 1280x720 output -5 %, 1280x800 -5 %, 1920x1080 Ultra Performance -10 %, 1152x648 -31 %, 960x540 -16 %.
- **Units whose NPU gives wrong FSR 4 output (#2).** When the NPU service starts it checks one graph with a known input. If the result is wrong, it switches to graphs planned for a smaller memory window, which give correct results on the units tested in #2. If those are wrong too, the NPU stays off and Vela runs FSR 4 on the GPU instead of showing a broken picture.
- The NPU power governor is on by default: it lowers the NPU clock when the game has time to spare. FSR4NPUD_POWER_GOV=0 turns it off.
- FSR 4: the GPU part does a little less work per frame (about 0.1 ms), same picture bit for bit.

Our Retroid Pocket 6 (Snapdragon 8 Gen 2), average fps, each version run twice in the order old, new, new, old:

| game | model | 0.8.24 + NPU package 15 | 0.8.25 + NPU package 17 |
|---|---|---|---|
| Deep Rock Galactic 1920x1080 | FSR 4 | 65.8 | 66.9 |
| Deep Rock Galactic 1920x1080 | SGSR 2 | 98.9 | 99.5 |
| Manor Lords 1280x720 | FSR 4 | 59.5 | 59.6 |
| Manor Lords 1280x720 | SGSR 2 | 59.7 | 59.8 |

Manor Lords runs at its frame cap here, so it shows that nothing got slower rather than how much faster.

Fixed
- SGSR 2: wrong brightness and tint in games that report their own exposure (Haste, Ghostrunner, Into the Dead, Manor Lords, Deep Rock Galactic). SGSR 2 got the game's exposure value where it expects the change of exposure between frames.
- Vulkan: when an upscaler can't start, Vela no longer retries it every frame; it falls back to SGSR 2 once.
- Vulkan: SGSR 2 reads depth buffers that also carry stencil correctly.

Known issues
- Native Vulkan games on Unity: Vela can now draw through their DLSS path (the 3D scene used to stay empty), but Unity only offers DLSS on NVIDIA GPUs, so players can't reach it yet.
- FSR 3 and DittoSR in native Vulkan games don't start on our device: AMD's Vulkan module finds no memory type it accepts on the console's GPU driver. Vela uses SGSR 2 there.
- FSR 4 is not offered in native Vulkan games yet.
- Unity Vulkan games: menu backgrounds with many small bright points look a little darker with SGSR 2 than without upscaling.
- On some Retroid Pocket 6 units the NPU gives wrong results even with the smaller graphs (#2); there the NPU stays off and FSR 4 runs on the GPU. We are testing those units.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite. We don't see them on 8 Gen 2.

## 0.8.24 — 2026-11-23

New
- **Snapdragon 8 Gen 3 (SM8650) devices can run FSR 4 on the NPU.** NPU package 15 adds the Qualcomm runtime part for this chip. Contributed by enij90 (github.com/zrprod9-cmyk/vela/pull/6), who checked it on a Lenovo Legion Tab Gen 3.

Changed
- NPU package 15: while a game uses the NPU, it runs one power level lower. When the device is hot this leaves more power to the GPU: about 6 % more fps with FSR 4 on the NPU at 1920x1080 in our test, and no loss at 1280x720. The daemon option `--power-corner max` (or `FSR4NPUD_POWER_CORNER=max`) gives the old level.
- With 0.8.24 and NPU package 15 our Retroid Pocket 6 ran 1 to 11 % more fps than with 0.8.23 in the games we measured (table in the release notes).
- Reports say which upscaler input a game uses.

Fixed
- Games that Steam starts through the Rockstar Games Launcher: the launcher no longer fails with Vela on.

Known issues
- Native Vulkan games: FSR 3, DittoSR and SGSR 2 are built in, but not yet checked in a game on our device; FSR 4 is not offered in Vulkan games yet.
- Snapdragon 8 Gen 3: we have no such device, so package 15 isn't confirmed on a device by us yet. Please send the installer's last lines if you try it.
- Unreal games with XeSS and no depth buffer: Vela now takes the depth from the engine, but this path hasn't run in a game yet.
- Some games crash early on Snapdragon 8 Elite devices; the crash reports say where.
- On some Retroid Pocket 6 and Odin 2 Portal units the NPU part's check fails (github.com/zrprod9-cmyk/vela/issues/2). We are collecting tests from those units.
- Scenes without a depth buffer still use FSR 1.
- FSR 4 Fast: black rectangles in some games on 8 Elite. We don't see them on 8 Gen 2.

## 0.8.23 — 2026-11-22

- **DirectX 11 games get FSR 4.** FSR 4, FSR 4 Fast, FSR 3 and SGSR 2 now work in DirectX 11 games, the same as in DirectX 12, and switch while you play. Checked in Ghostrunner and Bright Memory: Infinite.
- **Unreal games that only have their own FSR 2 in DirectX 11** (Bright Memory: Infinite with -dx11) now run Vela's upscaler instead of it.
- **New model: DittoSR.** A sharp upscaler without a neural network, as fast as SGSR 2, offered wherever FSR 3 is (DirectX 12 and DirectX 11 games). By Vancete, github.com/Vancete/DittoSR.
- Games with a 24-bit or 16-bit depth buffer no longer fall back to SGSR 2 when FSR 4 is picked. This was the cause in a Kingdom Come: Deliverance II report; the game itself wasn't retested here.
- Bright Memory: Infinite no longer crashes at start in DirectX 11 with Vela on.
- DirectX 11 games no longer show a black or white picture with FSR 4.
- Games that send motion vectors in a signed 16-bit format are accepted.
- Non-Steam shortcuts made by Heroic and Lutris are supported.
- When a model can't run in a game, the panel says why and what runs instead.
- Reports say which part of the game crashed, so crashes can be traced.
- Known issues: Vulkan games get nothing from Vela yet; work on it has started. Some games crash early on Snapdragon 8 Elite devices (Witcher 3, Monster Hunter Rise, Tokyo Xtreme Racer, PRAGMATA); the new crash reports should show why. On some Retroid Pocket 6 units the NPU part's check fails (github.com/zrprod9-cmyk/vela/issues/2), being worked on. Clair Obscur: Expedition 33 scenes without a depth buffer still use FSR 1; picking FSR 3.1 or DLSS in the game's menu instead of XeSS may avoid it. Cyberpunk 2077 with FSR 4 Fast: black rectangles on 8 Elite, not seen on 8 Gen 2, not solved.

## 0.8.22 — 2026-11-16

Mostly fixes from player reports.

- Death Stranding Director's Cut starts with Vela on. Vela no longer overrides OptiScaler's own list of games that break when it pretends to be a different GPU, which should also help other games on that list.
- Returnal no longer crashes about 25 seconds after launch (same cause).
- Deep Rock Galactic: Vela launches it in DirectX 12 (Steam's default DirectX 11 launch crashed). Turning Vela off puts back the game's anti-aliasing setting.
- Turning Vela off keeps launch options you added while it was on, doesn't leave a game half set up if something fails, and leaves a read-only settings file alone.
- The panel no longer says "On" when Vela isn't actually running in the game.
- Reports carry the logs, OptiScaler.ini, launch options and GPU kernel messages of the run that had the problem.
- Uninstalling the plugin turns Vela off in your games first.
- A failed update check is retried after an hour instead of the next day.
- Frame generation (test builds only) is removed. Updating from such a build turns it off and restores that game's launch options.
- Known issues: Clair Obscur: Expedition 33 has scenes where DLSS gets no depth buffer; Vela uses FSR 1 there for now (small bright specks on sharp edges are possible), a proper fix is in progress. PRAGMATA crashes with Vela on (seen on 8 Elite). Cyberpunk 2077 with FSR 4 Fast: reports of black rectangles, being checked.

## 0.8.21 — 2026-11-05

- **FSR 4 on the NPU at five more game resolutions:** 1600x904, 1440x810, 1280x800, 1152x648 and 960x540. 960x540 has run in a game so far, the others passed the installer's check. All five are experimental on 8 Elite: not tested there yet.
- **One NPU service instead of seven.** The NPU part (package 14) runs all its FSR 4 networks from a single service.
- **The NPU part needs one reinstall with sudo.** In Desktop mode open Konsole and run the command the panel shows:
  `curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh | sudo sh`
  Until then package 13 keeps working at the resolutions it already had.
- Cyberpunk 2077: the panel no longer sits on “Loading…”.
- The panel sees the NPU part as soon as it is installed, without a restart.
- The panel no longer asks for 1920x1080 while the NPU runs the game's resolution. If the resolution only needs a newer NPU
  part, it says to update that instead.
- Non-Steam shortcuts (Heroic, Lutris…) now say they are not supported yet.
- The panel no longer asks for a report when the NPU only has no network for the game's resolution: the game runs on the GPU and the panel's hint says so.
- Known issue: PRAGMATA crashes with Vela on, seen on 8 Elite. Play it with Vela off. The cause is not found yet.

## 0.8.20 — 2026-11-04

- **Vela no longer writes into game folders.** Its files are shown to the game only while it runs (an overlay), so
  Steam's file check has nothing to repair and **Off** leaves nothing behind. Games set up by an older Vela move over by
  themselves the next time you open the panel with the game closed.
- Games that hand over their image in a compact HDR format (for example PRAGMATA) no longer crash with FSR 4.
- The panel says when a game ran in DirectX 11 (Vela needs DirectX 12) and how to switch it.

## 0.8.19 — 2026-11-03

- **Fix for games hanging at start on Snapdragon 8 Elite devices** (AYN Odin 3, KONKR Pocket FIT Elite). If a game still
  hangs on your device, please send a report.
- **Updates from the panel.** Vela checks for a new version once a day, or when you press **Check now**, and updates with
  one press. The daily check can be turned off.
- Vela stays out of games with anti-cheat and says why in the panel.

## 0.8.18 — 2026-11-03

- **Your launch options are safe.** Vela now adds and removes only its own launch arguments; whatever you had before, or add
  later, stays where it was. If an older version removed something from a game you have not edited since, it comes back.
- The NPU part installer accepts the Snapdragon 8 Elite (Odin 3) results, which are correct but not bit-identical.
- The panel's NPU install command always points to the latest release.

## 0.8.17 — 2026-11-03

NPU part only; the plugin stays `vela-0.8.16.zip`.

- **AYN Odin 3 (Snapdragon 8 Elite): FSR 4 on the NPU, experimental.** The NPU part (package 13) now carries the FSR 4
  network for both chips and picks the right one by itself.
- Snapdragon 8 Gen 2 devices: no change.

## 0.8.16 — 2026-11-02

First public release.

- **FSR 4 Fast**: the same FSR 4 network in a lighter mode, faster than FSR 4.
- **DLSS input works with FSR 4** in more games.
- **Game profiles** switch the in-game upscaler on for Control, Resident Evil 4 and Deep Rock Galactic (your own setting is kept).
- **Chip detection**: each device gets the models its chip can run.
- **Report a problem** button in the panel.
- The panel is in English.
- Godot games are shown as unsupported.
- The NPU part waits for the GPU only for a bounded time, so closing a game can no longer hang the GPU.
