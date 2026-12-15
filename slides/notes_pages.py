"""Rehearsal handout: slide on top, speaker notes below, one slide per page (PDF).
Run with a python that has PyMuPDF (fitz):  python slides/notes_pages.py"""
import sys
from pathlib import Path
import fitz

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from notes import NOTES

src = fitz.open(HERE / "pdf" / "cse527_final_talk.pdf")
assert len(src) == len(NOTES)
out = fitz.open()
W, H, M = 612, 792, 40                      # US letter, margin
for i, (page, (secs, title, text)) in enumerate(zip(src, NOTES), 1):
    p = out.new_page(width=W, height=H)
    w = W - 2 * M
    h = w * 9 / 16
    p.show_pdf_page(fitz.Rect(M, M, M + w, M + h), src, i - 1)
    p.draw_rect(fitz.Rect(M, M, M + w, M + h), color=(0.7, 0.7, 0.7), width=0.5)
    y = M + h + 18
    p.insert_text((M, y), f"Slide {i}: {title}   ({secs} s)", fontsize=12, fontname="hebo")
    body = fitz.Rect(M, y + 8, W - M, H - M)
    left = p.insert_textbox(body, text, fontsize=12.5, fontname="helv", lineheight=1.35)
    assert left >= 0, f"notes of slide {i} overflow the page"
dst = HERE / "pdf" / "cse527_talk_notes_pages.pdf"
out.save(dst)
print("wrote", dst, len(out), "pages")
