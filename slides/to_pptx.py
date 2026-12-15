"""Image-per-slide PPTX of the talk (for upload to Google Slides), with speaker notes.
Run: /path/to/python with pptx + fitz:  python slides/to_pptx.py"""
import io, sys
from pathlib import Path
import fitz
from pptx import Presentation
from pptx.util import Inches

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from notes import NOTES

doc = fitz.open(HERE / "pdf" / "cse527_final_talk.pdf")
assert len(doc) == len(NOTES)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
for page, (_, title, text) in zip(doc, NOTES):
    png = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")  # 2880x1620
    s = prs.slides.add_slide(prs.slide_layouts[6])
    pic = s.shapes.add_picture(io.BytesIO(png), 0, 0, prs.slide_width, prs.slide_height)
    pic._element.nvPicPr.cNvPr.set("descr", title)  # alt text
    s.notes_slide.notes_text_frame.text = text
out = HERE / "pdf" / "cse527_final_talk.pptx"
prs.save(out)
print("wrote", out, len(doc), "slides")
