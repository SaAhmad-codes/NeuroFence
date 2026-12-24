#!/usr/bin/env python3
"""Convert docs/PROJECT_REPORT.md → docs/NeuroFence_Project_Report.docx (submission-ready)."""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "PROJECT_REPORT.md"
OUT = ROOT / "docs" / "NeuroFence_Project_Report.docx"


def add_md_table(doc, rows):
    cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    t = doc.add_table(rows=1, cols=len(cells))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(cells):
        t.rows[0].cells[i].text = re.sub(r"\*\*|`", "", c)
    for r in rows[2:]:
        vals = [c.strip() for c in r.strip().strip("|").split("|")]
        row = t.add_row()
        for i, c in enumerate(vals[:len(cells)]):
            row.cells[i].text = re.sub(r"\*\*|`", "", c)
    doc.add_paragraph()


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i, in_code, in_quote = 0, False, False
    code_buf = []
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                r = p.add_run("\n".join(code_buf))
                r.font.name = "Consolas"; r.font.size = Pt(8.5)
                p.paragraph_format.left_indent = Pt(14)
                code_buf = []
            in_code = not in_code
            i += 1; continue
        if in_code:
            code_buf.append(ln); i += 1; continue

        if ln.strip().startswith("|") and i + 1 < len(lines) and set(lines[i+1].replace("|", "").strip()) <= set("-: ") and lines[i+1].strip():
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            add_md_table(doc, rows); continue

        s = ln.rstrip()
        if s.startswith("# "):
            h = doc.add_heading(s[2:], level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif s.startswith("## "):
            doc.add_heading(s[3:], level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:], level=2)
        elif s.strip() == "---":
            pass
        elif s.startswith("> "):
            p = doc.add_paragraph()
            r = p.add_run(s[2:]); r.italic = True
            p.paragraph_format.left_indent = Pt(20)
        elif re.match(r"^\s*[-*] ", s):
            p = doc.add_paragraph(style="List Bullet")
            _add_rich(p, re.sub(r"^\s*[-*] ", "", s))
        elif re.match(r"^\s*\d+\. ", s):
            p = doc.add_paragraph(style="List Number")
            _add_rich(p, re.sub(r"^\s*\d+\. ", "", s))
        elif s.strip():
            p = doc.add_paragraph()
            _add_rich(p, s.strip())
        i += 1

    doc.save(OUT)
    print(f"DOCX written → {OUT}")


def _add_rich(p, text):
    """minimal **bold** / `code` / *italic* markdown handling"""
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)  # strip md links
    parts = re.split(r"(\*\*.+?\*\*|`.+?`|\*[^*]+?\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            p.add_run(part)


if __name__ == "__main__":
    main()
