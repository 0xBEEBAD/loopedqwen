"""Generate publication-grade 2x Retina editorial charts (SVG + PNG via rsvg-convert)
for Looped Qwen3.8-27B v2 public release and announcements.

Outputs into `assets/charts/`:
  1. 01_hero_benchmark_comparison.png  — Accuracy across public & held-out suites (T=1 vs T=2 vs T=3 + Base Inkling-2-Mini)
  2. 02_speed_and_latency_breakthrough.png — mlx-serve + Calibrated MTP speed & end-to-end wall-clock time-to-answer
  3. 03_depth_scaling_and_efficiency.png — AIME 2024 monotonic loop scaling + thinking token compression
  4. 04_architecture_and_training_card.png — Architecture flow diagram + single-Mac training/deployment stats

Run:
  python scripts/generate_release_charts.py
"""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

# ── Editorial Dark-Slate Research Palette ───────────────────────────────────
BG = "#0B1020"
PANEL = "#12192E"
PANEL_ALT = "#161F38"
BORDER = "#243052"
GRID = "#1E2947"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
SUBTLE = "#64748B"

# Series colors (high-contrast, colorblind-friendly)
C_T1 = "#64748B"      # Stock Qwen3.8-27B (T=1): cool slate
C_T1_HI = "#94A3B8"
C_T2 = "#38BDF8"      # Looped v2 T=2 (hero): bright sky cyan
C_T2_GLOW = "#0EA5E9"
C_T3 = "#A78BFA"      # Looped v2 T=3: soft violet
C_INK = "#F59E0B"     # Base Inkling-2-Mini (3p): warm amber
C_GREEN = "#34D399"   # Positive delta / speedup: emerald
C_CORAL = "#FB7185"   # Warning / cap hits: coral

FONT_SANS = "SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_svg_to_png(svg_text: str, stem: str, zoom: float = 2.0) -> Path:
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    svg_path.write_text(svg_text)
    subprocess.run(
        ["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)],
        check=True,
    )
    print(f"rendered {png_path} ({png_path.stat().st_size // 1024} KB)")
    return png_path


def svg_shell(w: int, h: int, kicker: str, title: str, subtitle: str, body: str, footer: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0A0F1E"/>
      <stop offset="55%" stop-color="#0E1529"/>
      <stop offset="100%" stop-color="#0B1120"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="18%" cy="0%" r="55%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="rightGlow" cx="88%" cy="15%" r="48%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="t2Grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="t2Vert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="t3Grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="t3Vert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
  </defs>

  <rect width="{w}" height="{h}" fill="url(#bgGrad)"/>
  <rect width="{w}" height="{h}" fill="url(#topGlow)"/>
  <rect width="{w}" height="{h}" fill="url(#rightGlow)"/>

  <!-- Header -->
  <rect x="48" y="34" width="10" height="10" rx="2.5" fill="{C_T2}"/>
  <text x="68" y="43" font-family="{FONT_MONO}" font-size="13" font-weight="600" letter-spacing="1.6" fill="{C_T2}">{esc(kicker)}</text>
  <text x="48" y="84" font-family="{FONT_SANS}" font-size="31" font-weight="700" fill="{TEXT}" letter-spacing="-0.4">{esc(title)}</text>
  <text x="48" y="112" font-family="{FONT_SANS}" font-size="16" font-weight="400" fill="{MUTED}">{esc(subtitle)}</text>
  <line x1="48" y1="130" x2="{w - 48}" y2="130" stroke="{BORDER}" stroke-width="1"/>

  {body}

  <!-- Footer -->
  <line x1="48" y1="{h - 46}" x2="{w - 48}" y2="{h - 46}" stroke="{BORDER}" stroke-width="1"/>
  <text x="48" y="{h - 22}" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">{esc(footer)}</text>
  <text x="{w - 48}" y="{h - 22}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" fill="{MUTED}">github.com/jasontitus/loopedqwen</text>
</svg>
"""


# ════════════════════════════════════════════════════════════════════════════
# CHART 1: HERO BENCHMARK ACCURACY COMPARISON
# ════════════════════════════════════════════════════════════════════════════
def chart_01_hero_benchmarks() -> None:
    W, H = 1400, 840
    # (Label, Sublabel, T1, T2, T3, InklingBase or None, DeltaNote)
    rows = [
        ("HumanEval+ (80×)", "n=164 · Public OOD", 91.5, 93.3, 91.5, 90.2, "+1.8 pp vs Qwen · +3.1 pp vs Inkling"),
        ("AIME 2024 (4k cap)", "n=30 · Zero-Shot OOD Math", 53.3, 60.0, 63.3, None, "+6.7 pp (T=2) · +10.0 pp (T=3)"),
        ("AIME 2022–24 (4k cap)", "n=90 · Zero-Shot OOD Math", 51.1, 55.6, 55.6, None, "+4.4 pp (+12/-8 paired)"),
        ("GSM8K Visible CoT", "n=45 · 1024-tok", 97.8, 100.0, 100.0, 97.0, "+2.2 pp · 50% fewer tokens"),
        ("Coding Test (Think)", "n=100 · Held-Out Suite", 86.0, 100.0, 100.0, None, "+14.0 pp · 0 caps · 78% fewer tok"),
        ("Coding Test (Direct)", "n=100 · Held-Out Suite", 85.0, 100.0, 100.0, None, "+15.0 pp · 100% pass@1"),
    ]

    parts = []
    # Legend bar
    ly = 158
    legend = [
        (48, C_T1, "Stock Qwen3.8-27B (T=1)"),
        (295, C_T2, "Looped Qwen3.8-27B v2 (T=2 · Hero)"),
        (615, C_T3, "Looped Qwen3.8-27B v2 (T=3)"),
        (885, C_INK, "Base Inkling-2-Mini (3p diamond)"),
    ]
    for lx, col, label in legend:
        if "diamond" in label:
            parts.append(f'<polygon points="{lx+7},{ly-10} {lx+14},{ly-3} {lx+7},{ly+4} {lx},{ly-3}" fill="{col}"/>')
        else:
            parts.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="14" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx+22}" y="{ly+2}" font-family="{FONT_SANS}" font-size="14" font-weight="500" fill="{TEXT}">{esc(label)}</text>')

    # Main chart card
    cx, cy, cw, ch = 48, 180, 1304, 496
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')

    bar_x0 = 310
    bar_w = 680  # 0%..100%
    # Vertical grid lines at 0, 25, 50, 75, 100
    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + bar_w * (pct / 100.0)
        parts.append(f'<line x1="{gx:.1f}" y1="{cy+22}" x2="{gx:.1f}" y2="{cy+ch-28}" stroke="{GRID}" stroke-width="1" stroke-dasharray="{"" if pct in (0,100) else "4,4"}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{cy+ch-10}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">{pct}%</text>')

    row_h = 74
    start_y = cy + 28
    for idx, (name, sub, t1, t2, t3, ink, note) in enumerate(rows):
        ry = start_y + idx * row_h
        if idx % 2 == 1:
            parts.append(f'<rect x="{cx+12}" y="{ry-6}" width="{cw-24}" height="{row_h-4}" rx="8" fill="#151E36" opacity="0.55"/>')

        # Row title & subtitle
        parts.append(f'<text x="{cx+26}" y="{ry+23}" font-family="{FONT_SANS}" font-size="16" font-weight="600" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{cx+26}" y="{ry+43}" font-family="{FONT_MONO}" font-size="12" fill="{MUTED}">{esc(sub)}</text>')

        # Bars (3 thin stacked bars: T1, T2, T3)
        bh = 13
        y1, y2, y3 = ry + 6, ry + 23, ry + 40
        w1 = bar_w * (t1 / 100.0)
        w2 = bar_w * (t2 / 100.0)
        w3 = bar_w * (t3 / 100.0)

        parts.append(f'<rect x="{bar_x0}" y="{y1}" width="{w1:.1f}" height="{bh}" rx="3" fill="{C_T1}"/>')
        parts.append(f'<rect x="{bar_x0}" y="{y2}" width="{w2:.1f}" height="{bh}" rx="3" fill="url(#t2Grad)"/>')
        parts.append(f'<rect x="{bar_x0}" y="{y3}" width="{w3:.1f}" height="{bh}" rx="3" fill="url(#t3Grad)" opacity="0.88"/>')

        # Numeric labels beside bars
        parts.append(f'<text x="{bar_x0 + w1 + 8:.1f}" y="{y1+11}" font-family="{FONT_MONO}" font-size="12" fill="{C_T1_HI}">{t1:.1f}%</text>')
        parts.append(f'<text x="{bar_x0 + w2 + 8:.1f}" y="{y2+11}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_T2}">{t2:.1f}%</text>')
        parts.append(f'<text x="{bar_x0 + w3 + 8:.1f}" y="{y3+11}" font-family="{FONT_MONO}" font-size="12" fill="{C_T3}">{t3:.1f}%</text>')

        # Base Inkling-2-Mini reference diamond
        if ink is not None:
            ix = bar_x0 + bar_w * (ink / 100.0)
            parts.append(f'<line x1="{ix:.1f}" y1="{y1-2}" x2="{ix:.1f}" y2="{y3+bh+2}" stroke="{C_INK}" stroke-width="1.5" stroke-dasharray="3,2" opacity="0.85"/>')
            parts.append(f'<polygon points="{ix:.1f},{y2-2} {ix+6.5:.1f},{y2+6.5} {ix:.1f},{y2+15} {ix-6.5:.1f},{y2+6.5}" fill="{C_INK}" stroke="{BG}" stroke-width="1.5"/>')

        # Delta callout pill on right
        px = 1068
        parts.append(f'<rect x="{px}" y="{ry+15}" width="268" height="30" rx="15" fill="#0F2928" stroke="#1E5248" stroke-width="1"/>')
        parts.append(f'<text x="{px+134}" y="{ry+34}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="600" fill="{C_GREEN}">{esc(note)}</text>')

    # Bottom KPI strip (4 cards)
    kpis = [
        ("93.3%", "HumanEval+ (153/164)", "Beats Qwen3.8 (91.5%) & Base Inkling (90.2%)", C_T2),
        ("+10.0 pp", "AIME 2024 Depth Scaling", "53.3% → 60.0% → 63.3% (zero AIME train data)", C_T3),
        ("100.0%", "Step-4 Paired Suite (290/290)", "Coding Think/Direct + GSM8K vs 89.3% stock", C_GREEN),
        ("0.99×", "T=2 Single-Stream Speed", "36.7 vs 37.1 tok/s on M5 Max mlx-serve + MTP", C_INK),
    ]
    kw = (1304 - 3 * 18) / 4
    ky = 694
    for i, (val, head, desc, col) in enumerate(kpis):
        kx = 48 + i * (kw + 18)
        parts.append(f'<rect x="{kx:.1f}" y="{ky}" width="{kw:.1f}" height="86" rx="12" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
        parts.append(f'<rect x="{kx:.1f}" y="{ky}" width="4" height="86" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{kx+18:.1f}" y="{ky+33}" font-family="{FONT_SANS}" font-size="26" font-weight="700" fill="{col}">{esc(val)}</text>')
        parts.append(f'<text x="{kx+18:.1f}" y="{ky+54}" font-family="{FONT_SANS}" font-size="13.5" font-weight="600" fill="{TEXT}">{esc(head)}</text>')
        parts.append(f'<text x="{kx+18:.1f}" y="{ky+72}" font-family="{FONT_SANS}" font-size="11.5" fill="{MUTED}">{esc(desc)}</text>')

    svg = svg_shell(
        W, H,
        "BENCHMARK SCORECARD · LOOPED QWEN3.8-27B V2 (CKPT_600)",
        "Higher Accuracy Across Public & Held-Out Benchmarks",
        "Frozen 8-bit Qwen3.8-27B + 62.8M-param gated_workspace loop adapter (600 steps, single M1 Ultra) · greedy pass@1",
        "\n".join(parts),
        "Measured Nov 2026 on M5 Max / M1 Ultra (mlx-serve + BF16 MTP). Base Inkling-2-Mini (3p): snapshot ed40e7da.",
    )
    render_svg_to_png(svg, "01_hero_benchmark_comparison")


# ════════════════════════════════════════════════════════════════════════════
# CHART 2: SPEED & END-TO-END WALL-CLOCK TIME BREAKTHROUGH
# ════════════════════════════════════════════════════════════════════════════
def chart_02_speed_and_latency() -> None:
    W, H = 1400, 820
    parts = []

    # Two side-by-side panels
    p1x, p1y, p1w, p1h = 48, 154, 636, 514
    p2x, p2y, p2w, p2h = 716, 154, 636, 514
    parts.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')

    # ── LEFT PANEL: Single-Stream B=1 Speed (Python vs mlx-serve + MTP) ──
    parts.append(f'<text x="{p1x+26}" y="{p1y+36}" font-family="{FONT_SANS}" font-size="19" font-weight="700" fill="{TEXT}">Single-Stream Decode Speed (M5 Max)</text>')
    parts.append(f'<text x="{p1x+26}" y="{p1y+58}" font-family="{FONT_SANS}" font-size="13.5" fill="{MUTED}">Calibrated BF16 MTP accepts 3.57 tok/round at T=2 — matching T=1 speed</text>')

    # Legend inside Left Panel
    parts.append(f'<rect x="{p1x+26}" y="{p1y+76}" width="12" height="12" rx="3" fill="{C_T1}"/>')
    parts.append(f'<text x="{p1x+44}" y="{p1y+86}" font-family="{FONT_SANS}" font-size="13" fill="{MUTED}">Python MLX (B=1, no MTP)</text>')
    parts.append(f'<rect x="{p1x+245}" y="{p1y+76}" width="12" height="12" rx="3" fill="{C_T2}"/>')
    parts.append(f'<text x="{p1x+263}" y="{p1y+86}" font-family="{FONT_SANS}" font-size="13" fill="{TEXT}">mlx-serve + Calibrated BF16 MTP (B=1)</text>')

    gx0, gy0, gw, gh = p1x + 62, p1y + 112, p1w - 92, 286
    max_tps = 45.0
    for v in (0, 10, 20, 30, 40):
        yy = gy0 + gh - gh * (v / max_tps)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="{"" if v==0 else "4,4"}"/>')
        parts.append(f'<text x="{gx0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">{v}</text>')
    parts.append(f'<text x="{p1x+18}" y="{gy0+gh/2:.1f}" transform="rotate(-90 {p1x+18} {gy0+gh/2:.1f})" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">tokens / sec</text>')

    groups = [
        ("T = 1 (Stock)", 16.8, 37.1, "2.2×", "3.0–3.5 acc/rd", C_T2),
        ("T = 2 (Hero)", 11.0, 36.7, "3.3×", "3.57 acc/rd", C_T2),
        ("T = 3 (Deep)", 9.2, 29.6, "3.2×", "3.00 acc/rd", C_T3),
    ]
    slot_w = gw / 3.0
    bw = 56
    for i, (lbl, py_tps, ms_tps, mult, acc, col) in enumerate(groups):
        cx_g = gx0 + slot_w * (i + 0.5)
        h_py = gh * (py_tps / max_tps)
        h_ms = gh * (ms_tps / max_tps)
        x_py = cx_g - bw - 6
        x_ms = cx_g + 6
        y_py = gy0 + gh - h_py
        y_ms = gy0 + gh - h_ms

        parts.append(f'<rect x="{x_py:.1f}" y="{y_py:.1f}" width="{bw}" height="{h_py:.1f}" rx="5" fill="{C_T1}"/>')
        grad = "url(#t2Vert)" if col == C_T2 else "url(#t3Vert)"
        parts.append(f'<rect x="{x_ms:.1f}" y="{y_ms:.1f}" width="{bw}" height="{h_ms:.1f}" rx="5" fill="{grad}"/>')

        parts.append(f'<text x="{x_py+bw/2:.1f}" y="{y_py-8:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{C_T1_HI}">{py_tps:.1f}</text>')
        parts.append(f'<text x="{x_ms+bw/2:.1f}" y="{y_ms-8:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{col}">{ms_tps:.1f}</text>')

        # Speedup badge
        parts.append(f'<rect x="{x_ms+4:.1f}" y="{y_ms+10:.1f}" width="{bw-8}" height="22" rx="11" fill="#091526" opacity="0.82"/>')
        parts.append(f'<text x="{x_ms+bw/2:.1f}" y="{y_ms+25:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_GREEN}">{mult}</text>')

        # X axis labels
        parts.append(f'<text x="{cx_g:.1f}" y="{gy0+gh+24}" text-anchor="middle" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{cx_g:.1f}" y="{gy0+gh+42}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{MUTED}">{esc(acc)}</text>')

    # Batched note strip inside left panel
    parts.append(f'<rect x="{p1x+24}" y="{p1y+p1h-44}" width="{p1w-48}" height="30" rx="8" fill="{PANEL_ALT}"/>')
    parts.append(f'<text x="{p1x+p1w/2:.1f}" y="{p1y+p1h-24}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{TEXT}">Batched mlx-serve (c=16): T=1 110–134 · T=2 76–104 · T=3 69–86 tok/s</text>')

    # ── RIGHT PANEL: End-to-End Wall-Clock Time per Answer (T=1 vs T=2) ──
    parts.append(f'<text x="{p2x+26}" y="{p2y+36}" font-family="{FONT_SANS}" font-size="19" font-weight="700" fill="{TEXT}">End-to-End Time per Answer (Interactive B=1)</text>')
    parts.append(f'<text x="{p2x+26}" y="{p2y+58}" font-family="{FONT_SANS}" font-size="13.5" fill="{MUTED}">Shorter &lt;think&gt; traces + 36.7 tok/s MTP make T=2 net faster than T=1</text>')

    parts.append(f'<rect x="{p2x+26}" y="{p2y+76}" width="12" height="12" rx="3" fill="{C_T1}"/>')
    parts.append(f'<text x="{p2x+44}" y="{p2y+86}" font-family="{FONT_SANS}" font-size="13" fill="{MUTED}">Stock Qwen3.8-27B (T=1 · 37.1 tok/s)</text>')
    parts.append(f'<rect x="{p2x+312}" y="{p2y+76}" width="12" height="12" rx="3" fill="{C_GREEN}"/>')
    parts.append(f'<text x="{p2x+330}" y="{p2y+86}" font-family="{FONT_SANS}" font-size="13" fill="{TEXT}">Looped v2 (T=2 · 36.7 tok/s)</text>')

    lat_rows = [
        ("Coding Test (Think)", 35.1, 7.8, "4.5× faster", "1,304 → 285 tok · +14.0 pp"),
        ("GSM8K Visible CoT", 10.7, 5.5, "1.9× faster", "398 → 201 tok · 100.0%"),
        ("HumanEval+ (164)", 19.5, 16.1, "18% faster", "725 → 590 tok · 93.3%"),
        ("AIME 2022–24 (90)", 91.0, 88.4, "3% faster", "3,377 → 3,243 tok · +4.4 pp"),
        ("Coding Test (Direct)", 5.9, 5.6, "5% faster", "218 → 205 tok · +15.0 pp"),
    ]
    # Normalize each row to its own T=1 = 100% bar width so all 5 benchmarks read clearly!
    rb_x = p2x + 26
    rb_w = 390
    ry0 = p2y + 114
    rh = 76
    for idx, (label, s1, s2, badge, detail) in enumerate(lat_rows):
        ry = ry0 + idx * rh
        parts.append(f'<text x="{rb_x}" y="{ry+14}" font-family="{FONT_SANS}" font-size="14.5" font-weight="600" fill="{TEXT}">{esc(label)}</text>')
        parts.append(f'<text x="{rb_x+rb_w+190}" y="{ry+14}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{MUTED}">{esc(detail)}</text>')

        w_t1 = rb_w
        w_t2 = rb_w * (s2 / s1)
        parts.append(f'<rect x="{rb_x}" y="{ry+23}" width="{w_t1:.1f}" height="14" rx="3" fill="{C_T1}"/>')
        parts.append(f'<text x="{rb_x+w_t1+8:.1f}" y="{ry+34}" font-family="{FONT_MONO}" font-size="12" fill="{C_T1_HI}">{s1:.1f}s</text>')

        parts.append(f'<rect x="{rb_x}" y="{ry+41}" width="{w_t2:.1f}" height="14" rx="3" fill="url(#greenGrad)"/>')
        parts.append(f'<text x="{rb_x+w_t2+8:.1f}" y="{ry+52}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_GREEN}">{s2:.1f}s</text>')

        # Pill badge on far right
        bx = p2x + p2w - 118
        parts.append(f'<rect x="{bx}" y="{ry+28}" width="96" height="24" rx="12" fill="#0F2928" stroke="#1E5248" stroke-width="1"/>')
        parts.append(f'<text x="{bx+48}" y="{ry+44}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_GREEN}">{esc(badge)}</text>')

    # Bottom takeaway banner
    by = 690
    parts.append(f'<rect x="48" y="{by}" width="1304" height="68" rx="12" fill="{PANEL_ALT}" stroke="{C_T2}" stroke-opacity="0.45" stroke-width="1"/>')
    parts.append(f'<text x="74" y="{by+28}" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{C_T2}">Key Result: Why T=2 Feels Faster Than Stock T=1</text>')
    parts.append(f'<text x="74" y="{by+51}" font-family="{FONT_SANS}" font-size="14" fill="{TEXT}">Because joint LoopMTP training + 400-step BF16 MTP calibration pushes T=2 to 4.57 verified tokens/step (36.7 tok/s vs 37.1 tok/s), every saved thinking token converts 1:1 into lower wall-clock latency.</text>')

    svg = svg_shell(
        W, H,
        "INFERENCE & WALL-CLOCK LATENCY · MLX-SERVE + CALIBRATED BF16 MTP",
        "Zero Loop Latency Tax: Faster End-to-End Answers at T=2",
        "Native Zig qwen3_5 plugin in mlx-serve (MLX 0.32.5, M5 Max NAX) · bit-exact greedy parity verified across T=1, T=2, T=3",
        "\n".join(parts),
        "Single-stream M5 Max 128 GB (B=1 greedy, calibrated BF16 MTP). Right-panel bars scaled relative to each task's T=1.",
    )
    render_svg_to_png(svg, "02_speed_and_latency_breakthrough")


# ════════════════════════════════════════════════════════════════════════════
# CHART 3: DEPTH SCALING (AIME 2024) + TOKEN COMPRESSION
# ════════════════════════════════════════════════════════════════════════════
def chart_03_depth_scaling() -> None:
    W, H = 1400, 780
    parts = []

    p1x, p1y, p1w, p1h = 48, 154, 636, 540
    p2x, p2y, p2w, p2h = 716, 154, 636, 540
    parts.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')

    # ── LEFT PANEL: AIME 2024 Monotonic Depth Scaling Curve ──
    parts.append(f'<text x="{p1x+26}" y="{p1y+36}" font-family="{FONT_SANS}" font-size="19" font-weight="700" fill="{TEXT}">Zero-Shot OOD Test-Time Loop Scaling (AIME)</text>')
    parts.append(f'<text x="{p1x+26}" y="{p1y+58}" font-family="{FONT_SANS}" font-size="13.5" fill="{MUTED}">No AIME data in training · 4k token cap, medium thinking, greedy pass@1</text>')

    # Legend
    parts.append(f'<circle cx="{p1x+34}" cy="{p1y+82}" r="5" fill="{C_T2}"/>')
    parts.append(f'<text x="{p1x+46}" y="{p1y+86}" font-family="{FONT_SANS}" font-size="13" fill="{TEXT}">AIME 2024 (n=30)</text>')
    parts.append(f'<circle cx="{p1x+190}" cy="{p1y+82}" r="5" fill="{C_T3}"/>')
    parts.append(f'<text x="{p1x+202}" y="{p1y+86}" font-family="{FONT_SANS}" font-size="13" fill="{MUTED}">AIME 2022–2024 Combined (n=90)</text>')

    gx0, gy0, gw, gh = p1x + 64, p1y + 112, p1w - 104, 300
    ymin, ymax = 45.0, 68.0
    for pct in (45, 50, 55, 60, 65):
        yy = gy0 + gh - gh * ((pct - ymin) / (ymax - ymin))
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{gx0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" fill="{SUBTLE}">{pct}%</text>')

    xs = [gx0 + gw * 0.12, gx0 + gw * 0.50, gx0 + gw * 0.88]
    a24 = [53.3, 60.0, 63.3]
    a90 = [51.1, 55.6, 55.6]
    caps90 = [31, 32, 25]
    caps24 = [10, 10, 7]

    def y_of(v: float) -> float:
        return gy0 + gh - gh * ((v - ymin) / (ymax - ymin))

    # Area fill under AIME 2024
    pts24 = " ".join(f"{x:.1f},{y_of(v):.1f}" for x, v in zip(xs, a24))
    poly24 = pts24 + f" {xs[-1]:.1f},{gy0+gh:.1f} {xs[0]:.1f},{gy0+gh:.1f}"
    parts.append(f'<polygon points="{poly24}" fill="{C_T2}" opacity="0.10"/>')

    # Polylines
    pts90 = " ".join(f"{x:.1f},{y_of(v):.1f}" for x, v in zip(xs, a90))
    parts.append(f'<polyline points="{pts90}" fill="none" stroke="{C_T3}" stroke-width="3" stroke-dasharray="7,5"/>')
    parts.append(f'<polyline points="{pts24}" fill="none" stroke="{C_T2}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')

    t_labels = ["T = 1 (Stock)", "T = 2 (Looped)", "T = 3 (Looped)"]
    for i, (x, v24, v90, c24, c90, tlbl) in enumerate(zip(xs, a24, a90, caps24, caps90, t_labels)):
        y24, y90 = y_of(v24), y_of(v90)
        parts.append(f'<circle cx="{x:.1f}" cy="{y90:.1f}" r="6" fill="{C_T3}" stroke="{PANEL}" stroke-width="2"/>')
        parts.append(f'<text x="{x:.1f}" y="{y90+22:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" fill="{C_T3}">{v90:.1f}%</text>')

        parts.append(f'<circle cx="{x:.1f}" cy="{y24:.1f}" r="8" fill="{C_T2}" stroke="{PANEL}" stroke-width="2.5"/>')
        delta_s = "" if i == 0 else f" (+{v24-a24[0]:.1f})"
        parts.append(f'<text x="{x:.1f}" y="{y24-15:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C_T2}">{v24:.1f}%{delta_s}</text>')

        parts.append(f'<text x="{x:.1f}" y="{gy0+gh+28}" text-anchor="middle" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{TEXT}">{tlbl}</text>')
        parts.append(f'<text x="{x:.1f}" y="{gy0+gh+47}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{MUTED}">caps: {c24}/30 · {c90}/90</text>')

    parts.append(f'<rect x="{p1x+24}" y="{p1y+p1h-54}" width="{p1w-48}" height="36" rx="8" fill="#0F2928" stroke="#1E5248" stroke-width="1"/>')
    parts.append(f'<text x="{p1x+p1w/2:.1f}" y="{p1y+p1h-31}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="{C_GREEN}">T=3 cuts AIME cap hits by 19% (31 → 25) and gains +10.0 pp on AIME 2024</text>')

    # ── RIGHT PANEL: Thinking Token Reduction & Cap Elimination ──
    parts.append(f'<text x="{p2x+26}" y="{p2y+36}" font-family="{FONT_SANS}" font-size="19" font-weight="700" fill="{TEXT}">Latent Reasoning Replaces Verbose &lt;think&gt; Tokens</text>')
    parts.append(f'<text x="{p2x+26}" y="{p2y+58}" font-family="{FONT_SANS}" font-size="13.5" fill="{MUTED}">Mean generated tokens and cap hits drop sharply as reasoning moves into recurrent passes</text>')

    eff_rows = [
        ("Coding Test (Think, n=100)", 1304, 285, "-78.2%", "14 → 0 caps"),
        ("GSM8K Visible CoT (n=45)", 398, 201, "-49.5%", "0 → 0 caps"),
        ("HumanEval+ (n=164)", 725, 590, "-18.5%", "4 → 1 caps"),
        ("Coding Test (Direct, n=100)", 218, 205, "-5.7%", "0 → 0 caps"),
        ("AIME 2022–24 (n=90, T=3)", 3377, 3210, "-4.9%", "31 → 25 caps"),
    ]
    rx0 = p2x + 26
    rw = 420
    ry0 = p2y + 92
    rh = 76
    for idx, (lbl, tok1, tok2, pct_s, cap_s) in enumerate(eff_rows):
        ry = ry0 + idx * rh
        parts.append(f'<text x="{rx0}" y="{ry+15}" font-family="{FONT_SANS}" font-size="14.5" font-weight="600" fill="{TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{p2x+p2w-26}" y="{ry+15}" text-anchor="end" font-family="{FONT_MONO}" font-size="12" fill="{C_INK}">{esc(cap_s)}</text>')

        # Normalized bars (T=1 = 100%)
        w2 = rw * (tok2 / tok1)
        parts.append(f'<rect x="{rx0}" y="{ry+24}" width="{rw}" height="13" rx="3" fill="{C_T1}"/>')
        parts.append(f'<text x="{rx0+rw+8}" y="{ry+35}" font-family="{FONT_MONO}" font-size="12" fill="{C_T1_HI}">{tok1:,} tok</text>')

        parts.append(f'<rect x="{rx0}" y="{ry+41}" width="{w2:.1f}" height="13" rx="3" fill="url(#t2Grad)"/>')
        parts.append(f'<text x="{rx0+w2+8:.1f}" y="{ry+52}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{C_T2}">{tok2:,} tok ({pct_s})</text>')

    parts.append(f'<rect x="{p2x+20}" y="{p2y+p2h-54}" width="{p2w-40}" height="36" rx="8" fill="{PANEL_ALT}"/>')
    parts.append(f'<text x="{p2x+p2w/2:.1f}" y="{p2y+p2h-31}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{TEXT}">Identical prompts, greedy temp=0.0, and zero length penalties across all depths</text>')

    svg = svg_shell(
        W, H,
        "TEST-TIME DEPTH SCALING & TOKEN EFFICIENCY",
        "More Latent Compute, Fewer Generated Tokens, Fewer Cap Hits",
        "Recurrent passes absorb multi-step planning in hidden state — eliminating runaway <think> loops while lifting accuracy",
        "\n".join(parts),
        "Looped Qwen3.8-27B v2 (ckpt_600). Uncapped 16k AIME 2024/2025, GPQA Diamond, MBPP+, and LiveCodeBench v6 16k completing overnight.",
    )
    render_svg_to_png(svg, "03_depth_scaling_and_efficiency")


# ════════════════════════════════════════════════════════════════════════════
# CHART 4: ARCHITECTURE & SINGLE-MAC ENGINEERING CARD
# ════════════════════════════════════════════════════════════════════════════
def chart_04_architecture() -> None:
    W, H = 1400, 760
    parts = []

    # Main diagram container
    dx, dy, dw, dh = 48, 152, 1304, 386
    parts.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="{dx+26}" y="{dy+34}" font-family="{FONT_MONO}" font-size="13" font-weight="600" letter-spacing="1.2" fill="{MUTED}">V2 GATED_WORKSPACE RECURRENT ARCHITECTURE + NATIVE MLX-SERVE MTP PATH</text>')

    # Arrow helper
    def arrow(x1: float, y1: float, x2: float, y2: float, col: str = MUTED) -> str:
        return (
            f'<line x1="{x1}" y1="{y1}" x2="{x2-8}" y2="{y2}" stroke="{col}" stroke-width="2.5"/>'
            f'<polygon points="{x2},{y2} {x2-10},{y2-5.5} {x2-10},{y2+5.5}" fill="{col}"/>'
        )

    # Blocks across y = dy + 110..275
    by = dy + 106
    bh = 160

    # 1. Prelude
    parts.append(f'<rect x="82" y="{by}" width="210" height="{bh}" rx="12" fill="{PANEL_ALT}" stroke="{C_T1}" stroke-width="1.5"/>')
    parts.append(f'<text x="187" y="{by+36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_T1_HI}">FROZEN STEM</text>')
    parts.append(f'<text x="187" y="{by+66}" text-anchor="middle" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{TEXT}">Prelude</text>')
    parts.append(f'<text x="187" y="{by+92}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{MUTED}">Layers 0 – 23</text>')
    parts.append(f'<text x="187" y="{by+116}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{SUBTLE}">6 hybrid blocks · 1× pass</text>')
    parts.append(f'<text x="187" y="{by+138}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{C_T2}">saves anchor h₀</text>')

    parts.append(arrow(292, by + bh / 2, 338, by + bh / 2, C_T2))

    # 2. Looped Core container (dashed highlight enclosing feedback loop cleanly)
    cx_box, cy_box, cw_box, ch_box = 338, dy + 68, 464, 286
    parts.append(f'<rect x="{cx_box}" y="{cy_box}" width="{cw_box}" height="{ch_box}" rx="14" fill="#0F1D38" stroke="{C_T2}" stroke-width="2" stroke-dasharray="8,5"/>')
    parts.append(f'<rect x="{cx_box+16}" y="{cy_box-14}" width="228" height="26" rx="13" fill="{C_T2}"/>')
    parts.append(f'<text x="{cx_box+130}" y="{cy_box+3}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="#071120">RECURRENT CORE · T PASSES</text>')

    # 2a. WorkspaceEntry inside loop
    parts.append(f'<rect x="360" y="{by+8}" width="180" height="{bh-16}" rx="10" fill="{PANEL_ALT}" stroke="{C_T3}" stroke-width="1.5"/>')
    parts.append(f'<text x="450" y="{by+38}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_T3}">PASS p ≥ 1 GATE</text>')
    parts.append(f'<text x="450" y="{by+66}" text-anchor="middle" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TEXT}">WorkspaceEntry</text>')
    parts.append(f'<text x="450" y="{by+90}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" fill="{MUTED}">5120-d RMS-matched</text>')
    parts.append(f'<text x="450" y="{by+108}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" fill="{MUTED}">anchor + s_(p-1) mix</text>')
    parts.append(f'<text x="450" y="{by+130}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{C_T3}">zero-init identity</text>')

    parts.append(arrow(540, by + bh / 2, 574, by + bh / 2, C_T2))

    # 2b. Core Layers 24..39
    parts.append(f'<rect x="574" y="{by+8}" width="206" height="{bh-16}" rx="10" fill="{PANEL_ALT}" stroke="{C_T2}" stroke-width="1.5"/>')
    parts.append(f'<text x="677" y="{by+38}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_T2}">SHARED 8-BIT WEIGHTS</text>')
    parts.append(f'<text x="677" y="{by+66}" text-anchor="middle" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TEXT}">Core L24 – L39</text>')
    parts.append(f'<text x="677" y="{by+90}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" fill="{MUTED}">16× CrossPassMixer (r=128)</text>')
    parts.append(f'<text x="677" y="{by+108}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" fill="{MUTED}">Pass-gated LoRA (r=16)</text>')
    parts.append(f'<text x="677" y="{by+130}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{C_GREEN}">Per-pass KV + GDN cache</text>')

    # Feedback loop arrow enclosed cleanly inside the dashed core box
    loop_y = by + bh + 34
    parts.append(f'<path d="M 677 {by+bh-8} L 677 {loop_y} L 450 {loop_y} L 450 {by+bh+2}" fill="none" stroke="{C_T2}" stroke-width="2.5"/>')
    parts.append(f'<polygon points="450,{by+bh-8} 444.5,{by+bh+3} 455.5,{by+bh+3}" fill="{C_T2}"/>')
    parts.append(f'<rect x="492" y="{loop_y-13}" width="144" height="24" rx="12" fill="#0B1930" stroke="{C_T2}" stroke-width="1"/>')
    parts.append(f'<text x="564" y="{loop_y+3}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_T2}">repeat p = 1..T-1</text>')

    parts.append(arrow(802, by + bh / 2, 848, by + bh / 2, C_T2))

    # 3. Coda
    parts.append(f'<rect x="848" y="{by}" width="212" height="{bh}" rx="12" fill="{PANEL_ALT}" stroke="{C_T2}" stroke-width="1.5"/>')
    parts.append(f'<text x="954" y="{by+36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_T2}">READOUT</text>')
    parts.append(f'<text x="954" y="{by+66}" text-anchor="middle" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{TEXT}">Coda L40–63</text>')
    parts.append(f'<text x="954" y="{by+92}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{MUTED}">LoRA r=16 on L40–51 (T&gt;1)</text>')
    parts.append(f'<text x="954" y="{by+114}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{MUTED}">Frozen L52–63 + lm_head</text>')
    parts.append(f'<text x="954" y="{by+138}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" fill="{C_GREEN}">100% bit-exact at T=1</text>')

    parts.append(arrow(1060, by + bh / 2, 1106, by + bh / 2, C_GREEN))

    # 4. Calibrated BF16 MTP Head
    parts.append(f'<rect x="1106" y="{by}" width="216" height="{bh}" rx="12" fill="#0F2928" stroke="{C_GREEN}" stroke-width="1.8"/>')
    parts.append(f'<text x="1214" y="{by+36}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_GREEN}">SPECULATIVE DECODE</text>')
    parts.append(f'<text x="1214" y="{by+66}" text-anchor="middle" font-family="{FONT_SANS}" font-size="19" font-weight="700" fill="{TEXT}">Calibrated MTP</text>')
    parts.append(f'<text x="1214" y="{by+92}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" fill="{TEXT}">15-tensor BF16 sidecar</text>')
    parts.append(f'<text x="1214" y="{by+114}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{C_GREEN}">3.57 acc/rd @ T=2</text>')
    parts.append(f'<text x="1214" y="{by+138}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{C_GREEN}">36.7 tok/s (B=1 M5)</text>')

    # Bottom 4 engineering stat cards
    cards = [
        ("62.8M", "Trainable Parameters", "0.23% of 27B · 240 MB adapter safetensors", C_T2),
        ("47.7 GB", "Peak Training Memory", "600 steps on 1× M1 Ultra (zero SSD swap)", C_T3),
        ("12.2×", "Log-Space WY DeltaNet Scan", "Matrix-parallel chunk scan · <1e-8 grad parity", C_GREEN),
        ("~1.0 GB", "Distributable Release Pack", "240 MB loop + 790 MB MTP · symlinked base", C_INK),
    ]
    cw_c = (1304 - 3 * 18) / 4
    cy_c = 562
    for i, (val, head, desc, col) in enumerate(cards):
        kx = 48 + i * (cw_c + 18)
        parts.append(f'<rect x="{kx:.1f}" y="{cy_c}" width="{cw_c:.1f}" height="122" rx="12" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
        parts.append(f'<rect x="{kx:.1f}" y="{cy_c}" width="{cw_c:.1f}" height="4" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{kx+20:.1f}" y="{cy_c+46}" font-family="{FONT_SANS}" font-size="30" font-weight="700" fill="{col}">{esc(val)}</text>')
        parts.append(f'<text x="{kx+20:.1f}" y="{cy_c+74}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{TEXT}">{esc(head)}</text>')
        parts.append(f'<text x="{kx+20:.1f}" y="{cy_c+96}" font-family="{FONT_SANS}" font-size="12" fill="{MUTED}">{esc(desc)}</text>')

    svg = svg_shell(
        W, H,
        "ARCHITECTURE & APPLE SILICON ENGINEERING",
        "Retrofitting Recurrent Depth onto Frozen 8-Bit Qwen3.8-27B",
        "Zero-init identity at T=1 · full-width workspace recurrence at T≥2 · native Zig mlx-serve plugin with zero weight duplication",
        "\n".join(parts),
        "Training: MLX on Apple M1 Ultra 128 GB (chunked lm_head CE + top-128 sparse KL across T∈{2,3,4} + LoopMTP). Serving: mlx-serve 26.11+ (M1/M2/M5).",
    )
    render_svg_to_png(svg, "04_architecture_and_training_card")


if __name__ == "__main__":
    chart_01_hero_benchmarks()
    chart_02_speed_and_latency()
    chart_03_depth_scaling()
    chart_04_architecture()
    print(f"All 4 editorial charts generated in {OUT}")
