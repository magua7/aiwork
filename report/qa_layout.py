"""报告版面自检：统计超宽行（Overfull）及其位置、底部留白过大的页面，并把各页渲染成缩略图拼成接触表。
用法：在 report 目录下运行 python qa_layout.py（需先编译出 main.pdf / main.log）。
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

HERE = Path(__file__).resolve().parent
OVERFULL_PT = 20
BLANK_FRAC = 0.72


def overfull() -> list[tuple]:
    lines = (HERE / "main.log").read_text(encoding="utf-8", errors="replace").split("\n")
    current, out = "", []
    for i, line in enumerate(lines):
        m = re.search(r"\((?:\./|\.\./figures/)?([A-Za-z_0-9]+\.(?:tex|txt|bib))", line)
        if m:
            current = m.group(1)
        m = re.search(r"Overfull \\hbox \(([\d.]+)pt too wide\) in (\w+) at lines (\S+)", line)
        if m and float(m.group(1)) >= OVERFULL_PT:
            ctx = " ".join(x.strip() for x in lines[i + 1:i + 4] if x.strip())
            out.append((float(m.group(1)), m.group(2), m.group(3), current, ctx[:90]))
    return sorted(out, reverse=True)


def pages() -> tuple[int, list, list[str]]:
    doc = fitz.open(HERE / "main.pdf")
    out_dir = Path(tempfile.gettempdir()) / "jd_pages"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("p*.png"):
        old.unlink()
    blank, files = [], []
    for i, page in enumerate(doc):
        text_bottom = max([b[3] for b in page.get_text("blocks") if b[4].strip()] or [0])
        draw_bottom = max([d["rect"].y1 for d in page.get_drawings()] or [0])
        image_bottom = max([r["bbox"][3] for r in page.get_image_info()] or [0])
        frac = max(text_bottom, draw_bottom, image_bottom) / page.rect.height
        if frac < BLANK_FRAC and i < len(doc) - 3:
            blank.append((i + 1, round(frac, 2)))
        name = out_dir / f"p{i + 1:02d}.png"
        page.get_pixmap(dpi=42).save(name)
        files.append(name)
    images = [Image.open(f).convert("RGB") for f in files]
    w, h = images[0].size
    sheets = []
    for k in range(0, len(images), 9):
        sheet = Image.new("RGB", (w * 3, h * 3), "white")
        for j, im in enumerate(images[k:k + 9]):
            sheet.paste(im, ((j % 3) * w, (j // 3) * h))
        path = out_dir / f"sheet{k // 9 + 1}.jpg"
        sheet.save(path, quality=85)
        sheets.append(str(path))
    return len(doc), blank, sheets


if __name__ == "__main__":
    n, blank, sheets = pages()
    print(f"pages: {n}; pages with large bottom whitespace: {blank}")
    print(f"contact sheets: {sheets}")
    rows = overfull()
    print(f"overfull >= {OVERFULL_PT}pt: {len(rows)}")
    for pt, kind, where, current, ctx in rows:
        print(f"{pt:7.1f}pt {kind:11s} lines {where:8s} near {current:22s} {ctx}")
