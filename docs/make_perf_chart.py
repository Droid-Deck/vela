"""Generate docs/perf-dark.svg and docs/perf-light.svg matching Vela's README visual style."""
import pathlib

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"

THEMES = {
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#9198a1",
        "track": "#21262d",
        "old": "#484f58",
        "old_txt": "#9198a1",
        "green": "#2ea043",
        "green_hi": "#3fb950",
        "green_bg": "#0f2d1c",
        "blue": "#1f6feb",
        "blue_hi": "#58a6ff",
        "blue_bg": "#0f2540",
        "badge_bg": "#122e1d",
        "badge_stroke": "#2ea043",
        "badge_txt": "#3fb950",
        "pill_bg": "#0f2d1c",
        "pill_txt": "#56d364",
    },
    "light": {
        "bg": "#ffffff",
        "card": "#f6f8fa",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#59636e",
        "track": "#eaeef2",
        "old": "#afb8c1",
        "old_txt": "#59636e",
        "green": "#1a7f37",
        "green_hi": "#2da44e",
        "green_bg": "#dafbe1",
        "blue": "#0969da",
        "blue_hi": "#218bff",
        "blue_bg": "#ddf4ff",
        "badge_bg": "#dafbe1",
        "badge_stroke": "#4ac26b",
        "badge_txt": "#116329",
        "pill_bg": "#dafbe1",
        "pill_txt": "#116329",
    },
}

SPEEDUPS = [
    ("FSR 4 · 1080p Full", "NPU execute", 6.93, 3.78, "−45%"),
    ("FSR 4 · 720p Full", "NPU execute", 3.21, 1.84, "−43%"),
    ("GameMV FrameGen", "NPU execute", 2.20, 0.95, "2.3× faster"),
    ("FrameGen Warp + HUD", "GPU 1080p", 1.00, 0.75, "−25%"),
]

UPSCALERS = [
    ("SGSR 2", "GPU only", 0.9, None, "Lightest"),
    ("FSR 4 Fast", "NPU + GPU", 1.8, 2.0, "Best speed / quality"),
    ("ANF", "NPU + GPU", 2.7, 2.0, "Qualcomm NPU"),
    ("FSR 4 Full", "NPU + GPU", 3.7, 3.8, "Best image quality"),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(theme_name: str) -> str:
    c = THEMES[theme_name]
    out = []
    a = out.append

    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" width="960" height="440" role="img" aria-label="Vela 0.15.7 and NPU Package 26 performance on Retroid Pocket 6">')
    a(f'<rect width="960" height="440" rx="12" fill="{c["bg"]}"/>')

    # Header
    a(f'<text x="24" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{c["text"]}">Performance on Retroid Pocket 6 (Snapdragon 8 Gen 2)</text>')
    a(f'<text x="24" y="58" font-family="{FONT}" font-size="12.5" fill="{c["muted"]}">Measured on real hardware · Vela 0.15.7 + NPU Package 26 · lower time (ms) is faster</text>')

    # Legend top-right
    a(f'<rect x="642" y="24" width="12" height="12" rx="3" fill="{c["old"]}"/>')
    a(f'<text x="660" y="34" font-family="{FONT}" font-size="12" fill="{c["muted"]}">Previous</text>')
    a(f'<rect x="726" y="24" width="12" height="12" rx="3" fill="{c["green"]}"/>')
    a(f'<text x="744" y="34" font-family="{FONT}" font-size="12" fill="{c["muted"]}">New (Pkg 26)</text>')
    a(f'<rect x="836" y="24" width="12" height="12" rx="3" fill="{c["blue"]}"/>')
    a(f'<text x="854" y="34" font-family="{FONT}" font-size="12" fill="{c["muted"]}">GPU time</text>')

    # Left Card: Package 26 Speedup
    lx, ly, lw, lh = 20, 76, 452, 344
    a(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="{c["card"]}" stroke="{c["border"]}" stroke-width="1.2"/>')
    a(f'<text x="{lx+18}" y="{ly+28}" font-family="{FONT}" font-size="14" font-weight="700" fill="{c["text"]}">Vela 0.15.7 + Package 26 Speedup</text>')
    a(f'<text x="{lx+18}" y="{ly+46}" font-family="{FONT}" font-size="12" fill="{c["muted"]}">Zero quality loss vs previous release</text>')

    max_ms_l = 7.5
    bar_x = lx + 18
    bar_max_w = 278
    for idx, (label, sub, old_v, new_v, badge) in enumerate(SPEEDUPS):
        ry = ly + 72 + idx * 64
        a(f'<text x="{bar_x}" y="{ry}" font-family="{FONT}" font-size="13" font-weight="600" fill="{c["text"]}">{esc(label)}</text>')
        a(f'<text x="{bar_x + 158}" y="{ry}" font-family="{FONT}" font-size="11.5" fill="{c["muted"]}">{esc(sub)}</text>')

        # Badge on right
        bw = 82 if len(badge) > 5 else 54
        bx = lx + lw - 18 - bw
        a(f'<rect x="{bx}" y="{ry - 13}" width="{bw}" height="19" rx="9.5" fill="{c["badge_bg"]}" stroke="{c["badge_stroke"]}" stroke-width="1"/>')
        a(f'<text x="{bx + bw/2:.1f}" y="{ry}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{c["badge_txt"]}" text-anchor="middle">{esc(badge)}</text>')

        # Old bar
        ow = max(12.0, (old_v / max_ms_l) * bar_max_w)
        a(f'<rect x="{bar_x}" y="{ry + 9}" width="{bar_max_w}" height="10" rx="5" fill="{c["track"]}"/>')
        a(f'<rect x="{bar_x}" y="{ry + 9}" width="{ow:.1f}" height="10" rx="5" fill="{c["old"]}"/>')
        a(f'<text x="{bar_x + bar_max_w + 10}" y="{ry + 18}" font-family="{FONT}" font-size="11.5" fill="{c["old_txt"]}">{old_v:.2f} ms</text>')

        # New bar
        nw = max(10.0, (new_v / max_ms_l) * bar_max_w)
        a(f'<rect x="{bar_x}" y="{ry + 24}" width="{bar_max_w}" height="12" rx="6" fill="{c["track"]}"/>')
        a(f'<rect x="{bar_x}" y="{ry + 24}" width="{nw:.1f}" height="12" rx="6" fill="{c["green"]}"/>')
        a(f'<text x="{bar_x + bar_max_w + 10}" y="{ry + 34}" font-family="{FONT}" font-size="12" font-weight="700" fill="{c["green_hi"]}">{new_v:.2f} ms</text>')

    a(f'<text x="{lx+18}" y="{ly+lh-14}" font-family="{FONT}" font-size="11.5" fill="{c["muted"]}">Same image quality &amp; HUD protection — verified on device</text>')

    # Right Card: Upscalers at 1080p (GPU + Parallel NPU)
    rx, ry0, rw, rh = 488, 76, 452, 344
    a(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="10" fill="{c["card"]}" stroke="{c["border"]}" stroke-width="1.2"/>')
    a(f'<text x="{rx+18}" y="{ry0+28}" font-family="{FONT}" font-size="14" font-weight="700" fill="{c["text"]}">Upscaler Cost at 1080p (GPU vs NPU)</text>')
    a(f'<text x="{rx+18}" y="{ry0+46}" font-family="{FONT}" font-size="12" fill="{c["muted"]}">NPU runs in parallel — GPU time is what impacts FPS</text>')

    max_ms_r = 4.5
    rbar_x = rx + 18
    rbar_w = 266
    for idx, (name, kind, gpu_ms, npu_ms, note) in enumerate(UPSCALERS):
        yy = ry0 + 76 + idx * 62
        a(f'<text x="{rbar_x}" y="{yy}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{c["text"]}">{esc(name)}</text>')
        a(f'<text x="{rbar_x + 92}" y="{yy}" font-family="{FONT}" font-size="11.5" fill="{c["muted"]}">{esc(note)}</text>')

        # GPU bar
        gw = max(14.0, (gpu_ms / max_ms_r) * rbar_w)
        a(f'<rect x="{rbar_x}" y="{yy + 10}" width="{rbar_w}" height="14" rx="7" fill="{c["track"]}"/>')
        a(f'<rect x="{rbar_x}" y="{yy + 10}" width="{gw:.1f}" height="14" rx="7" fill="{c["blue"]}"/>')
        a(f'<text x="{rbar_x + rbar_w + 10}" y="{yy + 21}" font-family="{FONT}" font-size="12" font-weight="700" fill="{c["blue_hi"]}">GPU {gpu_ms:.1f} ms</text>')

        # Parallel NPU pill underneath
        if npu_ms is not None:
            pill_txt = f"NPU {npu_ms:.1f} ms (runs in parallel)"
            a(f'<rect x="{rbar_x}" y="{yy + 29}" width="174" height="17" rx="8.5" fill="{c["pill_bg"]}"/>')
            a(f'<text x="{rbar_x + 9}" y="{yy + 41}" font-family="{FONT}" font-size="11" font-weight="600" fill="{c["pill_txt"]}">{pill_txt}</text>')
        else:
            a(f'<text x="{rbar_x}" y="{yy + 41}" font-family="{FONT}" font-size="11" fill="{c["muted"]}">No neural network · GPU only</text>')

    a(f'<text x="{rx+18}" y="{ry0+rh-14}" font-family="{FONT}" font-size="11.5" fill="{c["muted"]}">FSR 4 Fast is within ~0.9 ms GPU of SGSR 2 with FSR 4 quality</text>')

    a('</svg>')
    return "\n".join(out) + "\n"


def main():
    docs = pathlib.Path(__file__).resolve().parent
    for mode in ("dark", "light"):
        p = docs / f"perf-{mode}.svg"
        p.write_text(render(mode), encoding="utf-8", newline="\n")
        print(f"Wrote {p} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
