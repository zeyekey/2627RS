"""IEEE-conference-style Word layout helpers (A4, two columns, Times 10 pt).

Margins and column sizes follow the v0.3 IEEEtran PDF: 18 mm top, 43 mm bottom,
14.2 mm left and right, two 88.9 mm columns with a 4.2 mm gap.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Mm, Pt

FONT = "Times New Roman"
COL_WIDTH_MM = 88.9


def _set_cols(section, num: int, space_mm: float = 4.2) -> None:
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(space_mm / 25.4 * 1440)))
    sect_pr.append(cols)


def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(18), Mm(43)
    sec.left_margin, sec.right_margin = Mm(14.2), Mm(14.2)
    sec.header_distance, sec.footer_distance = Mm(10), Mm(10)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(10)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(11.5)
    pf.widow_control = True
    return doc


def start_two_columns(doc: Document) -> None:
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec, 2)


def start_one_column(doc: Document) -> None:
    """Continuous one-column section for page-wide tables between two-column text."""
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec, 1)


_TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|_\{.+?\}|\^\{.+?\})")


def add_runs(par, text: str, size: float | None = None, bold: bool = False, italic: bool = False,
             font: str | None = None) -> None:
    """Minimal markup: **bold**, *italic*, `mono`, _{sub}, ^{sup}."""
    for part in _TOKEN.split(text):
        if not part:
            continue
        run_bold, run_italic, mono, sub, sup = bold, italic, False, False, False
        if part.startswith("**") and part.endswith("**"):
            part, run_bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            part, run_italic = part[1:-1], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        elif part.startswith("_{") and part.endswith("}"):
            part, sub = part[2:-1], True
        elif part.startswith("^{") and part.endswith("}"):
            part, sup = part[2:-1], True
        run = par.add_run(part)
        run.bold = run_bold
        run.italic = run_italic
        run.font.name = "Courier New" if mono else (font or FONT)
        if size:
            run.font.size = Pt(size - (1 if mono else 0))
        elif mono:
            run.font.size = Pt(9)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True


def para(doc, text: str, *, indent: bool = True, size: float | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         space_after: float = 0, space_before: float = 0, bold: bool = False, italic: bool = False,
         line: float | None = None, keep_next: bool = False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Pt(10) if indent else Pt(0)
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.keep_with_next = keep_next
    if line:
        pf.line_spacing = Pt(line)
    add_runs(p, text, size=size, bold=bold, italic=italic)
    return p


def bullet(doc, text: str, size: float | None = None):
    p = para(doc, "\u2022\u00a0" + text, indent=False, size=size)
    p.paragraph_format.left_indent = Pt(10)
    p.paragraph_format.first_line_indent = Pt(-7)
    return p


def _small_caps(run) -> None:
    rpr = run._element.get_or_add_rPr()
    sc = OxmlElement("w:smallCaps")
    sc.set(qn("w:val"), "true")
    rpr.append(sc)


def heading1(doc, numeral: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(7)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    pf.first_line_indent = Pt(0)
    label = f"{numeral}. " if numeral else ""
    run = p.add_run(label + title)
    run.font.name = FONT
    run.font.size = Pt(10)
    _small_caps(run)


def heading2(doc, letter: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    run = p.add_run(f"{letter}. {title}")
    run.italic = True
    run.font.name = FONT
    run.font.size = Pt(10)


def run_in(doc, title: str, text: str):
    """Paragraph that starts with an italic run-in heading (IEEE level 3)."""
    return para(doc, f"*{title}:* {text}")


def caption_table(doc, number: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = Pt(9.5)
    r = p.add_run(f"TABLE {number}")
    r.font.size = Pt(8)
    r.font.name = FONT
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(2)
    p2.paragraph_format.keep_with_next = True
    p2.paragraph_format.line_spacing = Pt(9.5)
    upper = "".join(part if _TOKEN.fullmatch(part) else part.upper() for part in _TOKEN.split(title))
    add_runs(p2, upper, size=7)


def _cell_margins(table, left_twips: int = 40, right_twips: int = 40) -> None:
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("left", left_twips), ("right", right_twips), ("top", 0), ("bottom", 0)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def _border(cell, edge: str, size: int = 4) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:color"), "000000")
    borders.append(el)


TABLE_FONT = "Calibri"  # sans-serif table text (instructor feedback on readability)
BAND_FILL = "EBEBEB"  # grey band on every second body row, so wrapped rows stay distinguishable


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def table(doc, rows: list[list[str]], widths_mm: list[float], *, size: float = 7.5, header_rows: int = 1,
          align: list[str] | None = None, note: str | None = None, bold_cells: set[tuple[int, int]] | None = None,
          band: bool = True):
    """Booktabs-like table: rules above and below the header and at the bottom; grey bands on
    every second body row and sans-serif text (v0.3 review feedback)."""
    n_cols = len(widths_mm)
    t = doc.add_table(rows=len(rows), cols=n_cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    _cell_margins(t)
    bold_cells = bold_cells or set()
    for r, row in enumerate(rows):
        tr_pr = t.rows[r]._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        for c in range(n_cols):
            cell = t.cell(r, c)
            cell.width = Mm(widths_mm[c])
            text = row[c] if c < len(row) else ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = Pt(size + 1.5)
            p.paragraph_format.first_line_indent = Pt(0)
            a = (align[c] if align else ("l" if c == 0 else "c"))
            p.alignment = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER,
                           "r": WD_ALIGN_PARAGRAPH.RIGHT}[a]
            add_runs(p, text, size=size, bold=(r < header_rows) or ((r, c) in bold_cells), font=TABLE_FONT)
            if band and r >= header_rows and (r - header_rows) % 2 == 1:
                _shade(cell, BAND_FILL)
            if r == 0:
                _border(cell, "top", 8)
            if r == header_rows - 1:
                _border(cell, "bottom", 4)
            if r == len(rows) - 1:
                _border(cell, "bottom", 8)
    for c in range(n_cols):
        t.columns[c].width = Mm(widths_mm[c])
    if note:
        p = para(doc, note, indent=False, size=6.5, line=7.8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(4)
    else:
        doc.add_paragraph().paragraph_format.line_spacing = Pt(4)
    return t


def floating_figure(doc, image: Path, width_mm: float, caption: str, *, top_mm: float = 0.0) -> None:
    """Page-width picture anchored to the top margin, text wraps above/below.

    Inserted as an inline picture first (python-docx), then converted to an
    anchor so it spans both columns like an IEEE ``figure*``.
    """
    p = doc.add_paragraph()
    run = p.add_run()
    run.add_picture(str(image), width=Mm(width_mm))
    inline = run._element.find(".//" + qn("wp:inline"))
    extent = inline.find(qn("wp:extent"))
    cx, cy = int(extent.get("cx")), int(extent.get("cy"))
    cap_h = int(Mm(9))
    anchor = OxmlElement("wp:anchor")
    for k, v in {"distT": "0", "distB": str(int(Mm(3))), "distL": "0", "distR": "0", "simplePos": "0",
                 "relativeHeight": "251659264", "behindDoc": "0", "locked": "0", "layoutInCell": "1",
                 "allowOverlap": "0"}.items():
        anchor.set(k, v)
    sp = OxmlElement("wp:simplePos")
    sp.set("x", "0")
    sp.set("y", "0")
    anchor.append(sp)
    ph = OxmlElement("wp:positionH")
    ph.set("relativeFrom", "margin")
    al = OxmlElement("wp:align")
    al.text = "center"
    ph.append(al)
    anchor.append(ph)
    pv = OxmlElement("wp:positionV")
    pv.set("relativeFrom", "margin")
    off = OxmlElement("wp:posOffset")
    off.text = str(int(Mm(top_mm)))
    pv.append(off)
    anchor.append(pv)
    ext = OxmlElement("wp:extent")
    ext.set("cx", str(cx))
    ext.set("cy", str(cy))
    anchor.append(ext)
    eff = OxmlElement("wp:effectExtent")
    for k in ("l", "t", "r", "b"):
        eff.set(k, "0")
    anchor.append(eff)
    anchor.append(OxmlElement("wp:wrapTopAndBottom"))
    for child in list(inline):
        if child.tag in (qn("wp:docPr"), qn("wp:cNvGraphicFramePr"), qn("a:graphic")):
            anchor.append(copy.deepcopy(child))
    inline.getparent().replace(inline, anchor)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(1)
    cap = para(doc, caption, indent=False, size=8, line=9.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    cap.paragraph_format.space_after = Pt(4)
    del cap_h


def _frame(p, width_mm: float, y_align: str) -> None:
    ppr = p._p.get_or_add_pPr()
    fr = OxmlElement("w:framePr")
    fr.set(qn("w:w"), str(int(width_mm / 25.4 * 1440)))
    fr.set(qn("w:hSpace"), "0")
    fr.set(qn("w:vSpace"), str(int(4 / 25.4 * 1440)))
    fr.set(qn("w:wrap"), "notBeside")
    fr.set(qn("w:vAnchor"), "margin")
    fr.set(qn("w:hAnchor"), "margin")
    fr.set(qn("w:xAlign"), "center")
    fr.set(qn("w:yAlign"), y_align)
    ppr.insert(0, fr)


def framed_figure(doc, image: Path, width_mm: float, frame_mm: float, caption: str, *, y_align: str = "top") -> None:
    """Picture and caption in one Word frame across both columns (IEEE ``figure*``)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(str(image), width=Mm(width_mm))
    _frame(p, frame_mm, y_align)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.line_spacing = Pt(9.5)
    cap.paragraph_format.space_after = Pt(2)
    add_runs(cap, caption, size=8)
    _frame(cap, frame_mm, y_align)


def equation(doc, text: str, number: int, size: float = 9.5):
    """Display equation centred in the column with its number at the right margin."""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(2)
    pf.space_after = Pt(2)
    pf.line_spacing = Pt(13)
    pf.keep_together = True
    stops = pf.tab_stops
    from docx.enum.text import WD_TAB_ALIGNMENT

    stops.add_tab_stop(Mm(COL_WIDTH_MM / 2), WD_TAB_ALIGNMENT.CENTER)
    stops.add_tab_stop(Mm(COL_WIDTH_MM), WD_TAB_ALIGNMENT.RIGHT)
    add_runs(p, "\t" + text + "\t", size=size)
    add_runs(p, f"({number})", size=10)
    return p


def figure_one_column_span(doc, image: Path, width_mm: float, caption: str) -> None:
    """Page-wide figure: a one-column continuous section between two-column ones."""
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image), width=Mm(width_mm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.line_spacing = Pt(9.5)
    cap.paragraph_format.space_after = Pt(4)
    add_runs(cap, caption, size=8)
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec2, 2)


def save(doc: Document, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


__all__ = [
    "COL_WIDTH_MM",
    "Emu",
    "Mm",
    "Pt",
    "WD_ALIGN_PARAGRAPH",
    "add_runs",
    "bullet",
    "caption_table",
    "equation",
    "figure_one_column_span",
    "floating_figure",
    "heading1",
    "heading2",
    "new_document",
    "para",
    "run_in",
    "save",
    "start_one_column",
    "start_two_columns",
    "table",
]


# ------------------------------------------------------------------ SVG
# Tables and figures are embedded as real SVG (Office 2016+ ``asvg:svgBlip``) with a PNG fallback.
SVG_ASSETS = Path(__file__).resolve().parents[1] / "submission" / "v1.0" / "assets"
_SVG_EXT_URI = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"
_SVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"
_svg_counter = [0]


def add_svg(run, svg: str, width_mm: float, name: str) -> None:
    """Insert ``svg`` into ``run`` at ``width_mm``; also writes ``assets/<name>.svg``."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part

    import report_svg

    SVG_ASSETS.mkdir(parents=True, exist_ok=True)
    svg_path = SVG_ASSETS / f"{name}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    png_path = SVG_ASSETS / "png_fallback" / f"{name}.png"
    report_svg.to_png(svg, png_path)
    run.add_picture(str(png_path), width=Mm(width_mm))
    doc_part = run.part
    _svg_counter[0] += 1
    part = Part(PackURI(f"/word/media/vector{_svg_counter[0]}.svg"), "image/svg+xml", svg.encode("utf-8"),
                doc_part.package)
    rid = doc_part.relate_to(part, RT.IMAGE)
    blip = run._r.findall(".//" + qn("a:blip"))[-1]
    ext_lst = OxmlElement("a:extLst")
    ext = OxmlElement("a:ext")
    ext.set("uri", _SVG_EXT_URI)
    svg_blip = blip.makeelement(f"{{{_SVG_NS}}}svgBlip", nsmap={"asvg": _SVG_NS})
    svg_blip.set(qn("r:embed"), rid)
    ext.append(svg_blip)
    ext_lst.append(ext)
    blip.append(ext_lst)


def svg_table_block(doc, rows: list[list[str]], widths_mm: list[float], *, size: float = 7.0,
                    header_rows: int = 1, align: list[str] | None = None, note: str | None = None,
                    bold_cells: set[tuple[int, int]] | None = None, band: bool = True, name: str = "table",
                    group_rule_rows: set[int] | None = None):
    """Same contract as ``table`` but drawn as one SVG picture."""
    import report_svg

    svg, w, _ = report_svg.svg_table(rows, widths_mm, size=size, header_rows=header_rows, align=align,
                                     bold_cells=bold_cells, band=band, group_rule_rows=group_rule_rows)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.keep_with_next = bool(note)
    add_svg(p.add_run(), svg, w, name)
    if note:
        q = para(doc, note, indent=False, size=6.5, line=7.8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        q.paragraph_format.space_before = Pt(1)
        q.paragraph_format.space_after = Pt(4)
    else:
        p.paragraph_format.space_after = Pt(4)


def svg_figure_span(doc, svg: str, width_mm: float, caption: str, name: str) -> None:
    """Page-wide SVG figure in a one-column continuous section."""
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.keep_with_next = True
    add_svg(p.add_run(), svg, width_mm, name)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.line_spacing = Pt(9.5)
    cap.paragraph_format.space_after = Pt(4)
    add_runs(cap, caption, size=8)
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    _set_cols(sec2, 2)


__all__ += ["add_svg", "svg_table_block", "svg_figure_span"]
