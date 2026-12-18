"""Turn a JSON write-up spec into a styled .docx, then have Pages save it as .pages (and PDF).

    tooling/pages-docs/.venv/bin/python tooling/pages-docs/make_pages.py spec.json OUT_DIR

Spec: {"file": "Name", "title": "...", "subtitle": "...", "accent": "1F6FB2",
       "blocks": [["h1", "..."], ["h2", "..."], ["p", "text with **bold**"],
                  ["bullets", ["...", ...]], ["numbered", [...]],
                  ["table", [["head", ...], ["row", ...], ...]],
                  ["image", "/abs/path.png", 6.0, "caption"], ["code", "..."],
                  ["callout", "..."]]}
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def rgb(hexstr):
    return RGBColor.from_string(hexstr.upper())


def shade(cell, hexstr):
    tc = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexstr)
    tc.append(shd)


def add_runs(par, text, size=None, color=None, mono=False):
    """Supports **bold** and `code` inline."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        bold = part.startswith("**")
        code = part.startswith("`")
        run = par.add_run(part[2:-2] if bold else part[1:-1] if code else part)
        run.bold = bold
        if code or mono:
            run.font.name = "Menlo"
            run.font.size = Pt(9.5)
        elif size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = rgb(color)


def build(spec, out_docx):
    accent = spec.get("accent", "1F6FB2")
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.9)
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    base = doc.styles["Normal"]
    base.font.name = "Helvetica Neue"
    base.font.size = Pt(11)
    for lvl, size in [(1, 17), (2, 13.5)]:
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Helvetica Neue"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = rgb(accent if lvl == 1 else "333333")

    t = doc.add_paragraph()
    add_runs(t, spec["title"], 26, accent)
    t.runs[0].bold = True
    if spec.get("subtitle"):
        s = doc.add_paragraph()
        add_runs(s, spec["subtitle"], 12.5, "666666")
    bar = doc.add_table(rows=1, cols=1)
    shade(bar.rows[0].cells[0], accent)
    bar.rows[0].cells[0].paragraphs[0].add_run(" ").font.size = Pt(2)

    for blk in spec["blocks"]:
        kind = blk[0]
        if kind in ("h1", "h2"):
            doc.add_heading(blk[1], level=1 if kind == "h1" else 2)
        elif kind == "p":
            add_runs(doc.add_paragraph(), blk[1])
        elif kind in ("bullets", "numbered"):
            style = "List Bullet" if kind == "bullets" else "List Number"
            for item in blk[1]:
                add_runs(doc.add_paragraph(style=style), item)
        elif kind == "code":
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.rows[0].cells[0]
            shade(cell, "F2F2F2")
            add_runs(cell.paragraphs[0], blk[1], mono=True)
            doc.add_paragraph()
        elif kind == "callout":
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.rows[0].cells[0]
            shade(cell, spec.get("callout_fill", "EAF2FB"))
            add_runs(cell.paragraphs[0], blk[1])
            doc.add_paragraph()
        elif kind == "table":
            rows = blk[1]
            tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, row in enumerate(rows):
                for j, val in enumerate(row):
                    cell = tbl.rows[i].cells[j]
                    cell.paragraphs[0].text = ""
                    add_runs(cell.paragraphs[0], str(val), 9.5, "FFFFFF" if i == 0 else None)
                    if i == 0:
                        shade(cell, accent)
                        for r in cell.paragraphs[0].runs:
                            r.bold = True
                    elif i % 2 == 0:
                        shade(cell, "F5F8FC")
            doc.add_paragraph()
        elif kind == "image":
            doc.add_picture(blk[1], width=Inches(blk[2] if len(blk) > 2 else 6.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if len(blk) > 3:
                c = doc.add_paragraph()
                c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_runs(c, blk[3], 9.5, "666666")
        else:
            raise ValueError(f"unknown block {kind}")
    doc.save(out_docx)


APPLESCRIPT = '''
on run argv
  set src to POSIX file (item 1 of argv)
  set dstPages to POSIX file (item 2 of argv)
  set dstPdf to POSIX file (item 3 of argv)
  tell application "Pages"
    set d to open src
    delay 1
    save d in dstPages
    export d to dstPdf as PDF
    close d saving no
  end tell
end run
'''


def to_pages(docx_path, pages_path, pdf_path):
    subprocess.run(["osascript", "-e", APPLESCRIPT, str(docx_path), str(pages_path), str(pdf_path)],
                   check=True)


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_dir = out / ".build"
    build_dir.mkdir(exist_ok=True)
    docx_path = build_dir / f"{spec['file']}.docx"
    build(spec, docx_path)
    to_pages(docx_path, out / f"{spec['file']}.pages", out / f"{spec['file']}.pdf")
    print("wrote", out / f"{spec['file']}.pages")
