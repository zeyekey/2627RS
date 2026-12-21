"""Vector (SVG) figures and tables for the v1.0 report.

Every table and figure in the report is drawn here as SVG from the same rows/numbers the
Word tables used, then embedded in the .docx as a real SVG picture (Office ``asvg:svgBlip``)
with a high-resolution PNG fallback for viewers without SVG support.
Units: the SVG user unit is the millimetre; font sizes are given in points and converted.
"""

from __future__ import annotations

import html
import re
from functools import lru_cache
from pathlib import Path

PT = 0.352778  # mm per point
SANS = "Calibri, Carlito, 'Liberation Sans', Arial, sans-serif"
SERIF = "'Times New Roman', 'Liberation Serif', Times, serif"
INK = "#1a1a1a"
MUTED = "#5f6368"
RULE = "#1a1a1a"
BAND = "#eef1f5"
HEAD = "#dde3ec"
BEST = "#0b4f9c"
C_BLUE = "#2f6db5"   # FashionCLIP / proposed / supported
C_ORNG = "#d9822b"   # CLIP / baseline accent / unsupported
C_GREY = "#9aa0a6"   # neutral / not checkable
ACCENT_FILL = "#eaf1fb"

_FONT_FILES = {
    (False, False): ["Carlito-Regular.ttf", "calibri.ttf", "LiberationSans-Regular.ttf"],
    (True, False): ["Carlito-Bold.ttf", "calibrib.ttf", "LiberationSans-Bold.ttf"],
    (False, True): ["Carlito-Italic.ttf", "calibrii.ttf", "LiberationSans-Italic.ttf"],
    (True, True): ["Carlito-BoldItalic.ttf", "calibriz.ttf", "LiberationSans-BoldItalic.ttf"],
}
_FONT_DIRS = ["/usr/share/fonts/truetype/crosextra", "/usr/share/fonts/truetype/liberation2",
              "/usr/share/fonts/truetype/liberation", "C:/Windows/Fonts", "/Library/Fonts"]


@lru_cache(maxsize=None)
def _font(bold: bool, italic: bool):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for name in _FONT_FILES[(bold, italic)]:
        for d in _FONT_DIRS:
            p = Path(d) / name
            if p.exists():
                return ImageFont.truetype(str(p), 100)
    return None


def text_width(s: str, size_pt: float, bold: bool = False, italic: bool = False) -> float:
    """Width in mm of plain text set in the table font."""
    f = _font(bold, italic)
    if f is None:
        return len(s) * 0.5 * size_pt * PT
    return f.getlength(s) / 100.0 * size_pt * PT


# ---------------------------------------------------------------- markup
_TOK = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|_\{.+?\}|\^\{.+?\})")


def _segments(text: str, bold: bool = False):
    """Split report markup into (text, bold, italic, shift) segments; shift: 0, 'sub', 'sup'."""
    out = []
    for part in _TOK.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append((part[2:-2], True, False, 0))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append((part[1:-1], bold, True, 0))
        elif part.startswith("`"):
            out.append((part[1:-1], bold, False, 0))
        elif part.startswith("_{"):
            out.append((part[2:-1], bold, False, "sub"))
        elif part.startswith("^{"):
            out.append((part[2:-1], bold, False, "sup"))
        else:
            out.append((part, bold, False, 0))
    return out


def plain(text: str) -> str:
    return "".join(s[0] for s in _segments(text))


def _seg_width(segs, size):
    return sum(text_width(t, size * (0.7 if sh else 1.0), b, i) for t, b, i, sh in segs)


def rich(x: float, y: float, text: str, size: float, *, anchor: str = "start", bold: bool = False,
         fill: str = INK, family: str = SANS, italic: bool = False) -> str:
    segs = _segments(text, bold)
    if italic:
        segs = [(t, b, True, sh) for t, b, _, sh in segs]
    spans = []
    for t, b, i, sh in segs:
        attrs = []
        if b:
            attrs.append('font-weight="bold"')
        if i:
            attrs.append('font-style="italic"')
        if sh:
            fs = size * 0.7 * PT
            dy = 0.28 * size * PT if sh == "sub" else -0.38 * size * PT
            attrs.append(f'font-size="{fs:.3f}" dy="{dy:.3f}"')
            spans.append(f"<tspan {' '.join(attrs)}>{html.escape(t)}</tspan>"
                         f'<tspan dy="{-dy:.3f}" font-size="{size * PT:.3f}">\u200b</tspan>')
            continue
        spans.append(f"<tspan {' '.join(attrs)}>{html.escape(t)}</tspan>" if attrs else html.escape(t))
    return (f'<text x="{x:.3f}" y="{y:.3f}" font-family="{family}" font-size="{size * PT:.3f}" '
            f'fill="{fill}" text-anchor="{anchor}">{"".join(spans)}</text>')


def wrap(text: str, width_mm: float, size: float, bold: bool = False) -> list[str]:
    """Greedy word wrap on markup text (markup tokens are kept whole)."""
    words = re.split(r"(?<=\s)", text)
    lines, cur = [], ""
    for w in words:
        trial = cur + w
        if cur and _seg_width(_segments(trial.rstrip(), bold), size) > width_mm:
            lines.append(cur.rstrip())
            cur = w.lstrip()
        else:
            cur = trial
    if cur.strip() or not lines:
        lines.append(cur.rstrip())
    return lines


def _svg(w: float, h: float, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{h:.2f}mm" '
            f'viewBox="0 0 {w:.3f} {h:.3f}">\n' + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------- tables
def svg_table(rows: list[list[str]], widths_mm: list[float], *, size: float = 7.0, header_rows: int = 1,
              align: list[str] | None = None, bold_cells: set | None = None, band: bool = True,
              group_rule_rows: set | None = None) -> tuple[str, float, float]:
    """Booktabs-style table: heavy top/bottom rules, light header band, zebra body rows,
    numbers centred, best values in bold blue. Returns (svg, width_mm, height_mm)."""
    bold_cells = bold_cells or set()
    group_rule_rows = group_rule_rows or set()
    pad_x, pad_y = 1.0, 0.55
    line_h = size * PT * 1.18
    W = sum(widths_mm)
    layout = []
    for r, row in enumerate(rows):
        cells = []
        for c, w in enumerate(widths_mm):
            text = row[c] if c < len(row) else ""
            bold = r < header_rows or (r, c) in bold_cells
            cells.append(wrap(text, w - 2 * pad_x, size, bold))
        n = max(len(x) for x in cells)
        layout.append((cells, n * line_h + 2 * pad_y))
    H = sum(h for _, h in layout) + 0.6
    body = []
    y = 0.3
    for r, (cells, h) in enumerate(layout):
        if r < header_rows:
            body.append(f'<rect x="0" y="{y:.3f}" width="{W:.3f}" height="{h:.3f}" fill="{HEAD}"/>')
        elif band and (r - header_rows) % 2 == 1:
            body.append(f'<rect x="0" y="{y:.3f}" width="{W:.3f}" height="{h:.3f}" fill="{BAND}"/>')
        if r in group_rule_rows:
            body.append(f'<line x1="0" x2="{W:.3f}" y1="{y:.3f}" y2="{y:.3f}" stroke="{MUTED}" stroke-width="0.12"/>')
        x = 0.0
        for c, w in enumerate(widths_mm):
            a = align[c] if align else ("l" if c == 0 else "c")
            bold = r < header_rows or (r, c) in bold_cells
            fill = BEST if (r, c) in bold_cells and r >= header_rows else INK
            lines = cells[c]
            y0 = y + pad_y + (h - 2 * pad_y - len(lines) * line_h) / 2
            for k, ln in enumerate(lines):
                ty = y0 + (k + 0.78) * line_h
                if a == "l":
                    body.append(rich(x + pad_x, ty, ln, size, bold=bold, fill=fill))
                elif a == "r":
                    body.append(rich(x + w - pad_x, ty, ln, size, anchor="end", bold=bold, fill=fill))
                else:
                    body.append(rich(x + w / 2, ty, ln, size, anchor="middle", bold=bold, fill=fill))
            x += w
        if r == header_rows - 1:
            body.append(f'<line x1="0" x2="{W:.3f}" y1="{y + h:.3f}" y2="{y + h:.3f}" stroke="{RULE}" stroke-width="0.18"/>')
        y += h
    body.insert(0, f'<line x1="0" x2="{W:.3f}" y1="0.3" y2="0.3" stroke="{RULE}" stroke-width="0.35"/>')
    body.append(f'<line x1="0" x2="{W:.3f}" y1="{y:.3f}" y2="{y:.3f}" stroke="{RULE}" stroke-width="0.35"/>')
    return _svg(W, H, body), W, H


# --------------------------------------------------------------- figure 1
def _box(x, y, w, h, title, lines, *, accent=False, dashed=False, size=7.2):
    out = []
    stroke = C_BLUE if accent else INK
    fill = ACCENT_FILL if accent else "#ffffff"
    dash = ' stroke-dasharray="1.2 0.8"' if dashed else ""
    out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1.2" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{0.45 if accent else 0.25}"{dash}/>')
    n = 1 + len(lines)
    lh = size * PT * 1.25
    y0 = y + h / 2 - n * lh / 2 + 0.8 * lh
    out.append(rich(x + w / 2, y0, title, size, anchor="middle", bold=True, family=SERIF))
    for k, ln in enumerate(lines, start=1):
        out.append(rich(x + w / 2, y0 + k * lh, ln, size * 0.92, anchor="middle", family=SERIF, fill="#333333"))
    return out


def _arrow(x1, y1, x2, y2, *, dashed=False, color=INK):
    dash = ' stroke-dasharray="1 0.7"' if dashed else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
            f'stroke-width="0.3" marker-end="url(#ah)"{dash}/>')


def fig_architecture() -> str:
    """Compact landscape redraw of the pipeline (Fig. 1)."""
    W, H = 182.0, 59.0
    b = ['<defs><marker id="ah" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="5" markerHeight="5" '
         f'orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{INK}"/></marker></defs>']
    bw, bh = 37.0, 11.5
    xs = [2.0, 46.5, 91.0, 135.5]
    yA, yB = 3.0, 18.5
    # row A: retrieval (workstream B)
    b.append(rich(1.0, 2.2, "B · retrieval (RQ1)", 6.2, bold=True, fill=C_BLUE))
    b += _box(xs[0], yA + 1, bw, bh, "Street photo *q*", ["shopper's visual query"])
    b += _box(xs[1], yA + 1, bw, bh, "Garment detector", ["Grounding DINO (frozen) → c_{q}"])
    b += _box(xs[2], yA + 1, bw, bh, "Image encoder", ["CLIP / FashionCLIP, ViT-B/32, 512-d"])
    b += _box(xs[3], yA + 1, bw + 7, bh, "FAISS IndexFlatIP", ["top-N = 100 candidates C_{q}",
                                                               "DeepFashion Recall@K"], accent=True)
    for i in range(3):
        b.append(_arrow(xs[i] + bw, yA + 1 + bh / 2, xs[i + 1] - 0.4, yA + 1 + bh / 2))
    # row B: personalization (workstream A)
    b.append(rich(1.0, yB + 0.2, "A · personalization (RQ2)", 6.2, bold=True, fill=C_BLUE))
    b += _box(xs[0], yB + 1, bw, bh, "H&M log & catalogue", ["transactions, images, A_{i}"])
    b += _box(xs[1], yB + 1, bw, bh, "Frozen temporal split", ["train / val / test, split first"])
    b += _box(xs[2], yB + 1, bw, bh, "Baselines (20 trials)", ["Pop., Repurchase, ALS, BPR"])
    b += _box(xs[3], yB + 1, bw + 7, bh, "Visual ranker (VBPR)", ["x̂_{u,i} = γ_{u}^{⊤}γ_{i} + θ_{u}^{⊤}E v_{i}",
                                                                  "H&M MAP@K, Recall@K, K = 10, 20"], accent=True)
    for i in range(3):
        b.append(_arrow(xs[i] + bw, yB + 1 + bh / 2, xs[i + 1] - 0.4, yB + 1 + bh / 2))
    # item vectors from encoder into VBPR
    b.append(_arrow(xs[2] + bw * 0.75, yA + 1 + bh, xs[3] + 4, yB + 0.6))
    b.append(rich(xs[2] + bw * 0.71, yA + bh + 3.9, "item vectors *v*_{i}", 5.8, anchor="end", family=SERIF, fill="#333"))
    # demo layer
    yD = 34.5
    b.append(f'<rect x="2" y="{yD:.2f}" width="178" height="8.5" rx="1.2" fill="#fafafa" stroke="{MUTED}" '
             'stroke-width="0.25" stroke-dasharray="1.2 0.8"/>')
    b.append(rich(91, yD + 3.4, "Presentation layer — demo only, not scored offline", 6.8, anchor="middle",
                  bold=True, family=SERIF))
    b.append(rich(91, yD + 6.8, "cascade: re-rank C_{q} by x̂_{u,i} → top-12 (cold users switch to visual order) "
                  "+ deduplicated \u201cvisually closest\u201d top-12", 6.2, anchor="middle", family=SERIF, fill="#333"))
    b.append(_arrow(xs[3] + 22, yA + 1 + bh, xs[3] + 22, yB + 0.6))
    b.append(_arrow(xs[3] + 22, yB + 1 + bh, xs[3] + 22, yD - 0.4))
    # row C: explanation (workstream C)
    yC = 46.5
    b.append(rich(1.0, yC - 0.6, "C · explanation (RQ3)", 6.2, bold=True, fill=C_BLUE))
    b += _box(xs[1], yC, bw, bh, "LLM explanation", ["catalogue fields A_{i} → e_{i}"])
    b += _box(xs[2], yC, bw, bh, "Claim verifier", ["split C(e_{i}), check vs. A_{i}",
                                                    "drop unsupported"], accent=True)
    b += _box(xs[3], yC, bw + 7, bh, "Shown to shopper", ["two lists + verified text"])
    b.append(_arrow(xs[1] + bw, yC + bh / 2, xs[2] - 0.4, yC + bh / 2))
    b.append(_arrow(xs[2] + bw, yC + bh / 2, xs[3] - 0.4, yC + bh / 2))
    b.append(_arrow(xs[1] + bw / 2, yD + 8.5, xs[1] + bw / 2, yC - 0.4))
    return _svg(W, H, b)


# --------------------------------------------------------------- figure 2
def _axis_y(x0, y0, h, vmax, ticks, label, fmt="{:.2f}"):
    out = [f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 - h}" stroke="{INK}" stroke-width="0.2"/>']
    for t in ticks:
        y = y0 - h * t / vmax
        out.append(f'<line x1="{x0 - 0.8}" y1="{y:.2f}" x2="{x0}" y2="{y:.2f}" stroke="{INK}" stroke-width="0.2"/>')
        out.append(f'<line x1="{x0}" y1="{y:.2f}" x2="{x0 + 52}" y2="{y:.2f}" stroke="#e3e5e8" stroke-width="0.15"/>')
        out.append(rich(x0 - 1.2, y + 0.8, fmt.format(t), 5.8, anchor="end", fill=MUTED))
    out.append(f'<text x="{x0 - 8.5}" y="{y0 - h / 2:.2f}" font-family="{SANS}" font-size="{6 * PT:.3f}" '
               f'fill="{MUTED}" text-anchor="middle" transform="rotate(-90 {x0 - 8.5} {y0 - h / 2:.2f})">'
               f'{html.escape(label)}</text>')
    return out


def fig_summary(rq1: dict, rq2: dict, rq3: dict | None) -> str:
    """Three panels: (a) RQ1 Recall@10 with 95% CI; (b) RQ2 MAP@10 ± std; (c) RQ3 verdict shares.
    rq1: {crop_label: (clip, (lo, hi), fclip, (lo, hi))}; rq2: {label: (mean, std)};
    rq3: {"rows": [(label, supported, unsupported, not_checkable)]} or None."""
    W, H = 182.0, 39.0
    b = []
    base, ph = 30.5, 21.5
    # (a) RQ1
    x0 = 12.0
    vmax = max(v[3][1] for v in rq1.values()) * 1.15
    step = 0.05 if vmax < 0.3 else 0.1
    ticks = [round(step * k, 2) for k in range(int(vmax / step) + 1)]
    b += _axis_y(x0, base, ph, vmax, ticks, "Recall@10")
    gw = 52.0 / len(rq1)
    for g, (lab, (c, cci, f, fci)) in enumerate(rq1.items()):
        gx = x0 + g * gw + gw * 0.18
        for k, (v, ci, col) in enumerate(((c, cci, C_ORNG), (f, fci, C_BLUE))):
            bx = gx + k * gw * 0.33
            bh = ph * v / vmax
            b.append(f'<rect x="{bx:.2f}" y="{base - bh:.2f}" width="{gw * 0.3:.2f}" height="{bh:.2f}" fill="{col}"/>')
            lo, hi = base - ph * ci[0] / vmax, base - ph * ci[1] / vmax
            cx = bx + gw * 0.15
            b.append(f'<line x1="{cx:.2f}" x2="{cx:.2f}" y1="{lo:.2f}" y2="{hi:.2f}" stroke="{INK}" stroke-width="0.22"/>')
            b.append(rich(cx, base - bh - 1.6 if hi > base - bh - 3 else hi - 0.8, f"{v:.3f}".lstrip("0"), 5.4,
                          anchor="middle", fill=INK))
        b.append(rich(gx + gw * 0.31, base + 3.2, lab, 6.0, anchor="middle"))
    b.append(rich(x0 - 10, 3.5, "(a) RQ1 retrieval, DeepFashion", 6.8, bold=True))
    for k, (lab, col) in enumerate((("CLIP", C_ORNG), ("FashionCLIP", C_BLUE))):
        lx = x0 + 6 + k * 18
        b.append(f'<rect x="{lx:.2f}" y="{base + 5.3:.2f}" width="2.2" height="2.2" fill="{col}"/>')
        b.append(rich(lx + 3, base + 7.2, lab, 5.8))
    # (b) RQ2
    x0 = 76.0
    vmax = max(m + s for m, s in rq2.values()) * 1.12
    ticks = [round(0.5 * k, 1) for k in range(int(vmax / 0.5) + 1)]
    b += _axis_y(x0, base, ph, vmax, ticks, "MAP@10 (×10⁻²)", fmt="{:.1f}")
    bw = 52.0 / len(rq2)
    best = max(rq2, key=lambda k: rq2[k][0])
    for g, (lab, (m, s)) in enumerate(rq2.items()):
        bx = x0 + g * bw + bw * 0.2
        bh = ph * m / vmax
        col = C_BLUE if lab.startswith("VBPR") else (C_ORNG if lab == best else C_GREY)
        b.append(f'<rect x="{bx:.2f}" y="{base - bh:.2f}" width="{bw * 0.6:.2f}" height="{bh:.2f}" fill="{col}"/>')
        b.append(rich(bx + bw * 0.3, base - bh - 1.2, f"{m:.2f}", 5.4, anchor="middle"))
        b.append(rich(bx + bw * 0.3, base + 3.2, lab, 5.8, anchor="middle"))
    b.append(rich(x0 - 10, 3.5, "(b) RQ2 ranking, H&M validation week", 6.8, bold=True))
    b.append(rich(x0 + 26, base + 7.2, "mean over 5 seeds (std ≤ 0.02, not drawn)", 5.6, anchor="middle", fill=MUTED))
    # (c) RQ3
    x0 = 140.0
    b.append(rich(x0 - 6, 3.5, "(c) RQ3 claim verdicts", 6.8, bold=True))
    if rq3:
        rows = rq3["rows"]
        bar_w = 40.0
        y = 7.0
        for lab, sup, uns, nc in rows:
            tot = sup + uns + nc
            b.append(rich(x0 - 6, y + 1.2, lab, 5.7))
            xx = x0 - 6
            for v, col in ((sup, C_BLUE), (uns, C_ORNG), (nc, C_GREY)):
                w = bar_w * v / tot
                b.append(f'<rect x="{xx:.2f}" y="{y + 2.0:.2f}" width="{w:.2f}" height="3.6" fill="{col}"/>')
                if w > 5:
                    b.append(rich(xx + w / 2, y + 4.8, f"{100 * v / tot:.0f}%", 5.3, anchor="middle", fill="#ffffff",
                                  bold=True))
                xx += w
            y += 8.6
        for k, (lab, col) in enumerate((("supported", C_BLUE), ("unsupported", C_ORNG), ("not checkable", C_GREY))):
            lx = x0 - 6 + k * 14.5
            b.append(f'<rect x="{lx:.2f}" y="{base + 5.3:.2f}" width="2.2" height="2.2" fill="{col}"/>')
            b.append(rich(lx + 3, base + 7.2, lab, 5.6))
    else:
        b.append(rich(x0 + 13, 24, "LLM run pending", 6.5, anchor="middle", fill=MUTED))
    return _svg(W, H, b)


# ------------------------------------------------------------- rendering
def to_png(svg: str, out: Path, dpi: int = 600) -> Path:
    import cairosvg
    out.parent.mkdir(parents=True, exist_ok=True)
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(out), dpi=dpi)
    return out
