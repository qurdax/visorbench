"""Generate assets/tokens_vs_accuracy.svg (standard library only).

Run:  python scripts/make_chart.py
"""

from pathlib import Path

W, H = 900, 520
PL, PR, PT, PB = 78, 868, 104, 444  # plot box
XMAX = 8000
YMIN, YMAX = 65, 92


def sx(tokens):
    return PL + (PR - PL) * tokens / XMAX


def sy(acc):
    return PB - (PB - PT) * (acc - YMIN) / (YMAX - YMIN)


# (name, tokens, accuracy, label dx, label dy, anchor, leader)
HELDOUT = [
    ("Full snapshot of every step", 7401, 88.9, 6, -30, "end", False),
    ("Change list + current compact page", 2318, 87.4, 26, -28, "start", False),
    ("Compact current page", 1773, 88.1, -30, -26, "end", True),
    ("Labeled controls + changes", 1174, 80.0, 10, -12, "start", False),
]
DEV = [
    ("Full snapshot every step", 5228, 89.6, 0, 20, "middle", False),
    ("Change list + current page", 2176, 89.6, 26, -22, "start", True),
    ("Full current snapshot", 2008, 85.6, -10, 4, "end", False),
    ("Compact current page", 1573, 83.8, -10, 4, "end", False),
    ("Line-diff history", 2679, 79.5, 10, 4, "start", False),
    ("Viewport only", 772, 76.1, 10, 4, "start", False),
    ("Screenshot", 1366, 71.6, 10, 4, "start", False),
]

STYLE = """
  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
  .title { font-size: 24px; font-weight: 700; fill: #191919; }
  .sub { font-size: 14px; fill: #555; }
  .axis { font-size: 12px; fill: #555; }
  .axt { font-size: 13px; fill: #333; font-weight: 600; }
  .grid { stroke: #000; stroke-opacity: .09; stroke-width: 1; }
  .base { stroke: #000; stroke-opacity: .35; stroke-width: 1; }
  .held { fill: #257de0; stroke: #fff; stroke-width: 2; }
  .dev { fill: #fff; fill-opacity: 0; stroke: #8a8a8a; stroke-width: 2; }
  .lh { font-size: 13px; fill: #191919; font-weight: 600; }
  .lhv { font-size: 12px; fill: #555; }
  .ld { font-size: 12px; fill: #6b6b6b; }
  .lead { stroke: #8a8a8a; stroke-width: 1; }
  .star { font-size: 14px; font-weight: 700; fill: #1b64be; }
  .arrow { stroke: #1b64be; stroke-width: 2.2; fill: none; }
  .ahead { fill: #1b64be; }
  .ring { fill: none; stroke: #1b64be; stroke-width: 2; }
  .leg { font-size: 12px; fill: #333; }
  @media (prefers-color-scheme: dark) {
    .title { fill: #efefef; }
    .sub, .axis, .lhv { fill: #a8a8a8; }
    .axt, .leg { fill: #d6d6d6; }
    .grid { stroke: #fff; stroke-opacity: .12; }
    .base { stroke: #fff; stroke-opacity: .4; }
    .held { fill: #4c9bf0; stroke: #0d1117; }
    .dev { stroke: #9a9a9a; }
    .lh { fill: #efefef; }
    .ld { fill: #a0a0a0; }
    .lead { stroke: #8a8a8a; }
    .star { fill: #7db8f7; }
    .arrow { stroke: #7db8f7; }
    .ahead { fill: #7db8f7; }
    .ring { stroke: #7db8f7; }
  }
"""


def label(name, t, a, dx, dy, anchor, leader, cls, value=None):
    x, y = sx(t), sy(a)
    lx, ly = x + dx, y + dy
    out = []
    if leader:
        out.append(f'<line class="lead" x1="{x:.1f}" y1="{y:.1f}" x2="{lx - (2 if anchor == "start" else -2):.1f}" y2="{ly - 4:.1f}"/>')
    out.append(f'<text class="{cls}" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{name}</text>')
    if value:
        out.append(f'<text class="lhv" x="{lx:.1f}" y="{ly + 15:.1f}" text-anchor="{anchor}">{value}</text>')
    return out


def main():
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'role="img" aria-labelledby="t d">',
         '<title id="t">Same accuracy, a third of the tokens</title>',
         '<desc id="d">Scatter plot of tokens per step against LLM accuracy. On 8 held-out sites, '
         'the change list plus current compact page scores 87.4% at 2,318 tokens per step, versus '
         '88.9% at 7,401 tokens for a full snapshot of every step.</desc>',
         f'<style>{STYLE}</style>',
         '<text class="title" x="24" y="40">Same accuracy, a third of the tokens</text>',
         '<text class="sub" x="24" y="64">qwen3-vl:8b-instruct, held-out sites, pre-registered</text>']

    # legend (top right)
    lx = 600
    s.append(f'<circle class="held" cx="{lx}" cy="59" r="6"/>')
    s.append(f'<text class="leg" x="{lx + 12}" y="63">Held-out (8 sites, 135 probes)</text>')
    s.append(f'<circle class="dev" cx="{lx}" cy="80" r="5"/>')
    s.append(f'<text class="leg" x="{lx + 12}" y="84">Development (15 sites, 327 probes)</text>')

    # grid + axes
    for acc in range(65, 93, 5):
        y = sy(acc)
        s.append(f'<line class="grid" x1="{PL}" x2="{PR}" y1="{y:.1f}" y2="{y:.1f}"/>')
        s.append(f'<text class="axis" x="{PL - 8}" y="{y + 4:.1f}" text-anchor="end">{acc}%</text>')
    for t in range(0, XMAX + 1, 1000):
        x = sx(t)
        s.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{PT}" y2="{PB}"/>')
        s.append(f'<text class="axis" x="{x:.1f}" y="{PB + 18}" text-anchor="middle">{t:,}</text>')
    s.append(f'<line class="base" x1="{PL}" x2="{PR}" y1="{PB}" y2="{PB}"/>')
    s.append(f'<text class="axt" x="{(PL + PR) / 2:.0f}" y="{PB + 44}" text-anchor="middle">'
             'Tokens per step (lower is cheaper)</text>')
    s.append(f'<text class="axt" transform="translate(22 {(PT + PB) / 2:.0f}) rotate(-90)" '
             'text-anchor="middle">LLM accuracy</text>')

    # highlight arrow: full snapshot -> change list (held-out)
    x1, y1 = sx(7401) - 10, sy(88.9) + 6
    x2, y2 = sx(2318) + 12, sy(87.4) + 4
    cx, cy = (x1 + x2) / 2, sy(82.6)
    s.append(f'<path class="arrow" d="M{x1:.1f},{y1:.1f} Q{cx:.1f},{cy:.1f} {x2 + 8:.1f},{y2 + 3:.1f}"/>')
    s.append(f'<path class="ahead" d="M{x2:.1f},{y2:.1f} l13,-1 l-6,10 z"/>')
    s.append(f'<text class="star" x="{cx:.1f}" y="{sy(83.0):.1f}" text-anchor="middle">'
             '≈ same accuracy, ~1/3 the tokens (held-out)</text>')
    s.append(f'<circle class="ring" cx="{sx(2318):.1f}" cy="{sy(87.4):.1f}" r="11"/>')

    # development series (drawn first, behind)
    for n, t, a, dx, dy, anc, lead in DEV:
        s.append(f'<circle class="dev" cx="{sx(t):.1f}" cy="{sy(a):.1f}" r="5"><title>Dev: {n}, {t:,} tokens, {a}%</title></circle>')
    for n, t, a, dx, dy, anc, lead in DEV:
        s += label(n, t, a, dx, dy, anc, lead, "ld")

    # held-out series
    for n, t, a, dx, dy, anc, lead in HELDOUT:
        s.append(f'<circle class="held" cx="{sx(t):.1f}" cy="{sy(a):.1f}" r="7"><title>Held-out: {n}, {t:,} tokens, {a}%</title></circle>')
    for n, t, a, dx, dy, anc, lead in HELDOUT:
        s += label(n, t, a, dx, dy, anc, lead, "lh", f"{t:,} tok · {a}%")

    s.append('</svg>')
    out = Path(__file__).resolve().parent.parent / "assets" / "tokens_vs_accuracy.svg"
    out.write_text("\n".join(s) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
