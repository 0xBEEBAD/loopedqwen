"""Generate 16:9 X/Twitter-native high-impact social cards (1200x675 @ 2x = 2400x1350)
for the Looped Qwen3.8-27B v2 launch thread.

Designed for instant legibility on mobile & desktop timelines:
  - Strict 16:9 aspect ratio (zero X auto-cropping)
  - Giant hero typography & high-contrast dark-slate palette
  - Strictly model-to-model (Qwen3.8 Base vs. Looped v2 vs. Inkling-2-Mini Base)
  - T=3 highlighted only where it clearly wins (AIME 2024)

Outputs into `assets/charts/twitter/`:
  1. x_01_hook_hero.png          — Tweet 1: 3-stat thumb-stopping hero card
  2. x_02_accuracy_battle.png    — Tweet 2: 3-way model accuracy scoreboard
  3. x_03_faster_not_slower.png  — Tweet 3: Twice the core depth, faster to every answer
  4. x_04_t3_math_scaling.png    — Tweet 4: Zero-shot AIME 2024 depth scaling (T=1→2→3)

Run:
  python scripts/generate_twitter_cards.py
"""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/charts/twitter"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1200, 675  # Exact 16:9 X/Twitter single-image card (2400x1350 at 2x Retina)

BG = "#080D1A"
PANEL = "#11192E"
PANEL_ALT = "#16213B"
BORDER = "#253459"
GRID = "#1E2B4A"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
SUBTLE = "#64748B"

C_BASE = "#94A3B8"
C_BASE_FILL = "#475569"
C_T2 = "#38BDF8"
C_T3 = "#A78BFA"
C_INK = "#F59E0B"
C_GREEN = "#34D399"

FONT_SANS = "SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render(svg_text: str, stem: str, zoom: float = 2.0) -> Path:
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    svg_path.write_text(svg_text)
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)], check=True)
    print(f"rendered {png_path} ({png_path.stat().st_size // 1024} KB)")
    return png_path


def x_shell(kicker: str, title: str, body: str, footer_left: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070B17"/>
      <stop offset="55%" stop-color="#0E172E"/>
      <stop offset="100%" stop-color="#080D1B"/>
    </linearGradient>
    <radialGradient id="glowCyan" cx="15%" cy="0%" r="60%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowViolet" cx="92%" cy="12%" r="55%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cyanBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="violetBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="amberBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <linearGradient id="greenBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#glowCyan)"/>
  <rect width="{W}" height="{H}" fill="url(#glowViolet)"/>

  <!-- Header -->
  <rect x="44" y="34" width="11" height="11" rx="3" fill="{C_T2}"/>
  <text x="66" y="44" font-family="{FONT_MONO}" font-size="14" font-weight="700" letter-spacing="1.8" fill="{C_T2}">{esc(kicker)}</text>
  <text x="44" y="96" font-family="{FONT_SANS}" font-size="38" font-weight="800" fill="{TEXT}" letter-spacing="-0.6">{esc(title)}</text>

  {body}

  <!-- Footer -->
  <line x1="44" y1="{H - 52}" x2="{W - 44}" y2="{H - 52}" stroke="{BORDER}" stroke-width="1"/>
  <text x="44" y="{H - 24}" font-family="{FONT_MONO}" font-size="13.5" fill="{MUTED}">{esc(footer_left)}</text>
  <text x="{W - 44}" y="{H - 24}" text-anchor="end" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{C_T2}">github.com/jasontitus/loopedqwen</text>
</svg>
"""


# ════════════════════════════════════════════════════════════════════════════
# X CARD 1: THE HOOK — 3 GIANT STAT BLOCKS
# ════════════════════════════════════════════════════════════════════════════
def card_01_hook() -> None:
    parts = []
    parts.append(f'<text x="44" y="132" font-family="{FONT_SANS}" font-size="20" font-weight="400" fill="{MUTED}">Looping 16 middle layers of Qwen3.8-27B via a 0.23% adapter beats Stock Qwen3.8 &amp; Inkling-2-Mini.</text>')

    cards = [
        (
            44, C_T3, "#1A1336",
            "ZERO-SHOT MATH",
            "+10.0 pp",
            "AIME 2024 (4k)",
            "53.3% Base → 60.0% (T=2)",
            "→ 63.3% at T=3 · 0 AIME data",
        ),
        (
            422, C_T2, "#0B2036",
            "PUBLIC CODING",
            "93.3%",
            "HumanEval+ (80×)",
            "Beats Qwen3.8 Base (91.5%)",
            "& Inkling-2-Mini Base (90.2%)",
        ),
        (
            800, C_GREEN, "#062B25",
            "END-TO-END LATENCY",
            "18%–78%",
            "Faster to Answer",
            "99% of base speed (36.7 tok/s)",
            "with far fewer thinking tokens",
        ),
    ]

    for cx, accent, bg_tint, tag, big, metric, line1, line2 in cards:
        cw, ch, cy = 356, 356, 166
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="18" fill="{bg_tint}" stroke="{accent}" stroke-opacity="0.55" stroke-width="1.8"/>')
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="6" rx="3" fill="{accent}"/>')
        parts.append(f'<text x="{cx+26}" y="{cy+44}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" letter-spacing="1.4" fill="{accent}">{esc(tag)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+140}" font-family="{FONT_SANS}" font-size="62" font-weight="800" letter-spacing="-1.6" fill="{TEXT}">{esc(big)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+194}" font-family="{FONT_SANS}" font-size="24" font-weight="700" fill="{accent}">{esc(metric)}</text>')
        parts.append(f'<line x1="{cx+26}" y1="{cy+222}" x2="{cx+cw-26}" y2="{cy+222}" stroke="{BORDER}" stroke-width="1"/>')
        parts.append(f'<text x="{cx+26}" y="{cy+262}" font-family="{FONT_SANS}" font-size="17" font-weight="500" fill="{TEXT}">{esc(line1)}</text>')
        parts.append(f'<text x="{cx+26}" y="{cy+292}" font-family="{FONT_SANS}" font-size="17" font-weight="400" fill="{MUTED}">{esc(line2)}</text>')

    # Bottom pill strip
    parts.append(f'<rect x="44" y="544" width="1112" height="54" rx="12" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>')
    pills = [
        (68, "62.8M params (0.23% of 27B)"),
        (366, "~1.0 GB drop-in overlay"),
        (634, "Switchable T=1 / 2 / 3 at runtime"),
        (952, "Trained on 1 Mac"),
    ]
    for px, label in pills:
        parts.append(f'<circle cx="{px}" cy="571" r="4.5" fill="{C_T2}"/>')
        parts.append(f'<text x="{px+14}" y="576" font-family="{FONT_MONO}" font-size="14" font-weight="600" fill="{TEXT}">{esc(label)}</text>')

    svg = x_shell(
        kicker="LOOPED QWEN3.8-27B · OPEN RELEASE",
        title="Smarter AND Faster With Latent Depth",
        body="\n".join(parts),
        footer_left="Qwen3.8-27B (8-bit) · Looped v2 ckpt_600 · Unmodified Base Inkling-2-Mini (3p)",
    )
    render(svg, "x_01_hook_hero")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 2: 3-WAY MODEL ACCURACY SCOREBOARD
# ════════════════════════════════════════════════════════════════════════════
def card_02_accuracy() -> None:
    parts = []

    # Legend
    ly = 132
    items = [
        (44, C_BASE_FILL, C_BASE, "Qwen3.8-27B Base"),
        (274, C_T2, C_T2, "Looped Qwen3.8 v2 (T=2)"),
        (560, C_INK, C_INK, "Inkling-2-Mini (Base 3p)"),
        (842, C_T3, C_T3, "Looped v2 (T=3 · Math)"),
    ]
    for lx, fill, stroke, txt in items:
        parts.append(f'<rect x="{lx}" y="{ly-12}" width="16" height="16" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx+24}" y="{ly+1}" font-family="{FONT_SANS}" font-size="16" font-weight="600" fill="{TEXT}">{esc(txt)}</text>')

    # 3 big benchmark cards side-by-side (vertical bar groups, zoomed per card so gaps POP!)
    panels = [
        (
            44, "HumanEval+ (80×)", "Public OOD Coding · n=164",
            "+1.8 pp vs Qwen · +3.1 vs Inkling",
            86.0, 95.0,
            [
                ("Inkling", 90.2, "url(#amberBar)", C_INK, False),
                ("Base", 91.5, C_BASE_FILL, C_BASE, False),
                ("T=2 ★", 93.3, "url(#cyanBar)", C_T2, True),
            ],
        ),
        (
            422, "GSM8K CoT", "Math Reasoning",
            "+2.2 pp vs Qwen · +3.0 vs Inkling",
            94.0, 101.2,
            [
                ("Inkling", 97.0, "url(#amberBar)", C_INK, False),
                ("Base", 97.8, C_BASE_FILL, C_BASE, False),
                ("T=2 ★", 100.0, "url(#cyanBar)", C_T2, True),
            ],
        ),
        (
            800, "AIME 2024 (4k)", "Zero-Shot OOD · n=30",
            "+6.7 pp (T=2) → +10.0 pp (T=3)",
            48.0, 66.5,
            [
                ("Base", 53.3, C_BASE_FILL, C_BASE, False),
                ("T=2", 60.0, "url(#cyanBar)", C_T2, False),
                ("T=3 ★", 63.3, "url(#violetBar)", C_T3, True),
            ],
        ),
    ]

    for px, btitle, bsub, delta, vmin, vmax, bars in panels:
        pw, ph, py = 356, 444, 158
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
        parts.append(f'<text x="{px+24}" y="{py+38}" font-family="{FONT_SANS}" font-size="23" font-weight="700" fill="{TEXT}">{esc(btitle)}</text>')
        parts.append(f'<text x="{px+24}" y="{py+62}" font-family="{FONT_MONO}" font-size="13" fill="{MUTED}">{esc(bsub)}</text>')

        # Delta pill
        parts.append(f'<rect x="{px+24}" y="{py+78}" width="{pw-48}" height="32" rx="8" fill="#072B24" stroke="{C_GREEN}" stroke-opacity="0.5" stroke-width="1"/>')
        parts.append(f'<text x="{px+pw/2:.1f}" y="{py+99}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" font-weight="700" fill="{C_GREEN}">{esc(delta)}</text>')

        # Plot area
        gx0, gy0, gw, gh = px + 28, py + 144, pw - 56, 232
        parts.append(f'<line x1="{gx0}" y1="{gy0+gh}" x2="{gx0+gw}" y2="{gy0+gh}" stroke="{BORDER}" stroke-width="1.5"/>')

        bw = 74
        gap = (gw - 3 * bw) / 4
        for idx, (mlbl, val, fill, col, hi) in enumerate(bars):
            bx = gx0 + gap + idx * (bw + gap)
            frac = max(0.08, (val - vmin) / (vmax - vmin))
            bh = frac * (gh - 28)
            by = gy0 + gh - bh
            stroke_attr = f' stroke="#E0F2FE" stroke-width="2.2"' if hi else ""
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="8" fill="{fill}"{stroke_attr}/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-12:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="20" font-weight="800" fill="{col}">{val:.1f}%</text>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{gy0+gh+28}" text-anchor="middle" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{col if hi else TEXT}">{esc(mlbl)}</text>')

    svg = x_shell(
        kicker="MODEL-TO-MODEL BENCHMARK SCOREBOARD",
        title="Qwen3.8 Base vs. Looped v2 vs. Inkling-2-Mini",
        body="\n".join(parts),
        footer_left="Zoomed y-axes show exact pass@1 margins · Greedy (temp=0) · Base Inkling-2-Mini (3p)",
    )
    render(svg, "x_02_accuracy_battle")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 3: TWICE THE CORE DEPTH, YET FASTER TO EVERY ANSWER
# ════════════════════════════════════════════════════════════════════════════
def card_03_latency() -> None:
    parts = []
    parts.append(f'<text x="44" y="132" font-family="{FONT_SANS}" font-size="19.5" fill="{MUTED}">Same stream speed (36.7 vs 37.1 tok/s) × far fewer thinking tokens = net faster wall-clock answers.</text>')

    # Main panel
    px, py, pw, ph = 44, 156, 1112, 368
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')

    # Legend inside panel top
    parts.append(f'<rect x="{px+28}" y="{py+20}" width="16" height="16" rx="4" fill="{C_BASE_FILL}"/>')
    parts.append(f'<text x="{px+52}" y="{py+33}" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{MUTED}">Qwen3.8-27B Base (T=1 · 100% baseline time)</text>')
    parts.append(f'<rect x="{px+430}" y="{py+20}" width="16" height="16" rx="4" fill="{C_T2}"/>')
    parts.append(f'<text x="{px+454}" y="{py+33}" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{C_T2}">Looped Qwen3.8 v2 (T=2 · Time to Answer)</text>')

    rows = [
        ("Coding Think", "34.2s", "7.6s", 7.6 / 34.2, "4.5× FASTER", "-78% tokens · +14 pp"),
        ("GSM8K CoT", "14.5s", "7.5s", 7.5 / 14.5, "1.9× FASTER", "-50% tokens · +2.2 pp"),
        ("HumanEval+ (80×)", "19.5s", "16.1s", 16.1 / 19.5, "18% FASTER", "-18.5% tokens · +1.8 pp"),
        ("AIME 2022–24", "91.0s", "88.4s", 88.4 / 91.0, "3% FASTER", "-4% tokens · +4.4 pp"),
    ]

    bar_x = px + 245
    bar_max = 520
    badge_x = px + 870

    for idx, (name, s1, s2, ratio, speed, note) in enumerate(rows):
        ry = py + 76 + idx * 74
        if idx > 0:
            parts.append(f'<line x1="{px+24}" y1="{ry-16}" x2="{px+pw-24}" y2="{ry-16}" stroke="{GRID}" stroke-width="1"/>')

        parts.append(f'<text x="{px+28}" y="{ry+14}" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="{px+28}" y="{ry+36}" font-family="{FONT_MONO}" font-size="12.5" fill="{SUBTLE}">{esc(note)}</text>')

        # Base bar (100%)
        parts.append(f'<rect x="{bar_x}" y="{ry-2}" width="{bar_max}" height="18" rx="5" fill="{C_BASE_FILL}"/>')
        parts.append(f'<text x="{bar_x + bar_max + 12}" y="{ry+12}" font-family="{FONT_MONO}" font-size="14.5" font-weight="600" fill="{C_BASE}">{esc(s1)}</text>')

        # T=2 bar
        w2 = max(22, bar_max * ratio)
        parts.append(f'<rect x="{bar_x}" y="{ry+22}" width="{w2:.1f}" height="22" rx="5" fill="url(#cyanBar)"/>')
        parts.append(f'<text x="{bar_x + w2 + 12:.1f}" y="{ry+39}" font-family="{FONT_MONO}" font-size="16" font-weight="800" fill="{C_T2}">{esc(s2)}</text>')

        # Giant green speedup pill
        parts.append(f'<rect x="{badge_x}" y="{ry+2}" width="212" height="38" rx="19" fill="#064E3B" stroke="{C_GREEN}" stroke-opacity="0.7" stroke-width="1.4"/>')
        parts.append(f'<text x="{badge_x + 106}" y="{ry+27}" text-anchor="middle" font-family="{FONT_MONO}" font-size="16" font-weight="800" fill="{C_GREEN}">{esc(speed)}</text>')

    # Bottom takeaway bar
    parts.append(f'<rect x="44" y="544" width="1112" height="54" rx="12" fill="#0B2236" stroke="#0EA5E9" stroke-opacity="0.55" stroke-width="1.3"/>')
    parts.append(f'<text x="{W/2:.1f}" y="577" text-anchor="middle" font-family="{FONT_SANS}" font-size="18.5" font-weight="700" fill="{TEXT}">Calibrated MTP keeps T=2 at <tspan fill="{C_T2}">36.7 tok/s</tspan> (vs Base <tspan fill="{C_BASE}">37.1 tok/s</tspan>) — so shorter thinking means <tspan fill="{C_GREEN}">faster answers</tspan>.</text>')

    svg = x_shell(
        kicker="END-TO-END TIME TO ANSWER · BASE VS. LOOPED T=2",
        title="Twice the Core Depth — Yet Faster to Every Answer",
        body="\n".join(parts),
        footer_left="Single-stream end-to-end seconds on Apple M5 Max · Identical server & MTP setup for both models",
    )
    render(svg, "x_03_faster_not_slower")


# ════════════════════════════════════════════════════════════════════════════
# X CARD 4: WHERE T=3 MOVES THE NEEDLE (AIME 2024 ZERO-SHOT SCALING)
# ════════════════════════════════════════════════════════════════════════════
def card_04_t3_scaling() -> None:
    parts = []
    parts.append(f'<text x="44" y="132" font-family="{FONT_SANS}" font-size="19.5" fill="{MUTED}">Switch recurrent depth at runtime with one flag: stay at T=2 for coding, turn up to T=3 for hard math.</text>')

    # Left big visual: AIME 2024 scaling curve (710px wide)
    lx, ly, lw, lh = 44, 158, 720, 440
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx+28}" y="{ly+38}" font-family="{FONT_SANS}" font-size="22" font-weight="700" fill="{TEXT}">AIME 2024 — Zero-Shot Test-Time Scaling</text>')
    parts.append(f'<text x="{lx+28}" y="{ly+62}" font-family="{FONT_MONO}" font-size="13.5" fill="{MUTED}">Zero AIME training data · +10.0 pp from T=1 → T=3 (4k cap)</text>')

    gx0, gy0, gw, gh = lx + 78, ly + 102, 592, 260
    ymin, ymax = 48.0, 68.0

    def map_y(v: float) -> float:
        return gy0 + gh - (v - ymin) / (ymax - ymin) * gh

    for tick in [50, 55, 60, 65]:
        yy = map_y(tick)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{gx0-14}" y="{yy+5:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="13.5" fill="{SUBTLE}">{tick}%</text>')

    pts = [
        (gx0 + 82, 53.3, "Base (T=1)", "16 / 30", C_BASE, ""),
        (gx0 + gw / 2, 60.0, "Looped T=2", "18 / 30", C_T2, "+6.7 pp"),
        (gx0 + gw - 82, 63.3, "Looped T=3", "19 / 30", C_T3, "+10.0 pp"),
    ]

    area_d = f"M {pts[0][0]:.1f},{map_y(pts[0][1]):.1f} L {pts[1][0]:.1f},{map_y(pts[1][1]):.1f} L {pts[2][0]:.1f},{map_y(pts[2][1]):.1f} L {pts[2][0]:.1f},{gy0+gh:.1f} L {pts[0][0]:.1f},{gy0+gh:.1f} Z"
    parts.append(f'<path d="{area_d}" fill="{C_T3}" fill-opacity="0.14"/>')
    parts.append(f'<line x1="{gx0}" y1="{map_y(53.3):.1f}" x2="{gx0+gw}" y2="{map_y(53.3):.1f}" stroke="{C_BASE}" stroke-opacity="0.35" stroke-width="1.5" stroke-dasharray="6,6"/>')
    parts.append(f'<line x1="{pts[0][0]:.1f}" y1="{map_y(pts[0][1]):.1f}" x2="{pts[1][0]:.1f}" y2="{map_y(pts[1][1]):.1f}" stroke="{C_T2}" stroke-width="5.5" stroke-linecap="round"/>')
    parts.append(f'<line x1="{pts[1][0]:.1f}" y1="{map_y(pts[1][1]):.1f}" x2="{pts[2][0]:.1f}" y2="{map_y(pts[2][1]):.1f}" stroke="{C_T3}" stroke-width="5.5" stroke-linecap="round"/>')

    for px, val, lbl, frac, col, delta in pts:
        py = map_y(val)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="13" fill="{col}" stroke="{BG}" stroke-width="4"/>')
        parts.append(f'<text x="{px:.1f}" y="{py-22:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="24" font-weight="800" fill="{col}">{val:.1f}%</text>')
        if delta:
            parts.append(f'<text x="{px:.1f}" y="{py-48:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_GREEN}">{esc(delta)}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy0+gh+30}" text-anchor="middle" font-family="{FONT_SANS}" font-size="16" font-weight="700" fill="{TEXT}">{esc(lbl)}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy0+gh+52}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13.5" fill="{SUBTLE}">{esc(frac)}</text>')

    # Right cheat-sheet panel (368px wide)
    rx, ry, rw, rh = 788, 158, 368, 440
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx+24}" y="{ry+38}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" letter-spacing="1.2" fill="{C_T2}">DEPTH CHEAT SHEET</text>')

    modes = [
        (C_T2, "#0B2438", "T=2 · DEFAULT", "Best Coding & Speed", "93.3% HumanEval+ (peaks here)", "18%–78% faster than Base"),
        (C_T3, "#1D143B", "T=3 · HARD MATH", "Deep Competition Math", "63.3% AIME 2024 (+10.0 pp)", "-19% fewer 4k cap timeouts"),
        (C_BASE, PANEL_ALT, "T=1 · STOCK", "Exact Base Fallback", "Bit-identical Qwen3.8-27B", "Zero overhead · same weights"),
    ]
    for idx, (col, bg_c, badge, title, l1, l2) in enumerate(modes):
        by = ry + 62 + idx * 120
        parts.append(f'<rect x="{rx+22}" y="{by}" width="{rw-44}" height="104" rx="12" fill="{bg_c}" stroke="{col}" stroke-opacity="0.55" stroke-width="1.4"/>')
        parts.append(f'<text x="{rx+38}" y="{by+26}" font-family="{FONT_MONO}" font-size="12.5" font-weight="800" fill="{col}">{esc(badge)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+50}" font-family="{FONT_SANS}" font-size="18.5" font-weight="700" fill="{TEXT}">{esc(title)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+73}" font-family="{FONT_MONO}" font-size="12.5" fill="{MUTED}">{esc(l1)}</text>')
        parts.append(f'<text x="{rx+38}" y="{by+92}" font-family="{FONT_MONO}" font-size="12.5" fill="{C_GREEN if idx < 2 else SUBTLE}">{esc(l2)}</text>')

    svg = x_shell(
        kicker="RUNTIME DEPTH SCALING · ONE MODEL, THREE GEARS",
        title="Dial Up to T=3 When the Math Gets Hard",
        body="\n".join(parts),
        footer_left="One 62.8M adapter · Switch T=1 / 2 / 3 with a single runtime config override — no retraining",
    )
    render(svg, "x_04_t3_math_scaling")


def main() -> None:
    card_01_hook()
    card_02_accuracy()
    card_03_latency()
    card_04_t3_scaling()
    print("All 4 16:9 X/Twitter cards generated cleanly.")


if __name__ == "__main__":
    main()
