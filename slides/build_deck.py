"""Build the 8-minute final talk from the Stony Brook PowerPoint template.

    .venv/bin/python slides/build_deck.py            # -> slides/cse527_final_talk.pptx

Every number on the slides comes from PROGRESS.md / logs (see the speaker notes for the source of each).
Needs the template at slides/template/sbu_template.potx (not committed) and the figures in figures/.
"""
import copy
import io
import sys
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image
from notes import NOTES
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "slides" / "template" / "sbu_template.potx"
OUT = ROOT / "slides" / "cse527_final_talk.pptx"
FIG = ROOT / "figures"

RED, BLUE, BLACK, GREY = RGBColor(0x99, 0, 0), RGBColor(0, 0x54, 0x9A), RGBColor(0, 0, 0), RGBColor(0x55, 0x55, 0x55)
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main", "c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}


def open_template():
    """python-pptx refuses a .potx; the only difference is one content-type string."""
    buf = io.BytesIO()
    with zipfile.ZipFile(TEMPLATE) as zi, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zo:
        for item in zi.infolist():
            data = zi.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main+xml", b"presentationml.presentation.main+xml")
            zo.writestr(item, data)
    buf.seek(0)
    prs = Presentation(buf)
    ids = prs.slides._sldIdLst
    for sld in list(ids):  # drop the template's 51 sample slides
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    return prs


def layout(prs, name):
    return next(l for l in prs.slide_layouts if l.name == name)


def ph(slide, idx):
    return next(p for p in slide.placeholders if p.placeholder_format.idx == idx)


def drop(slide, idx):
    el = ph(slide, idx)._element
    el.getparent().remove(el)


def new_slide(prs, name, notes):
    s = prs.slides.add_slide(layout(prs, name))
    for lp in s.slide_layout.placeholders:  # python-pptx skips the slide-number placeholder: copy it
        if lp.placeholder_format.type == 13:
            el = copy.deepcopy(lp._element)
            el.nvSpPr.cNvPr.set("id", str(max(int(i) for i in s.shapes._spTree.xpath("//p:cNvPr/@id")) + 1))
            s.shapes._spTree.append(el)
    s.notes_slide.notes_text_frame.text = notes
    return s


def put(shape, lines, size=None, color=None, bold=None):
    """Fill a placeholder: one paragraph per line (a tuple (text, level) sets the indent level)."""
    tf = shape.text_frame
    for i, line in enumerate(lines):
        text, level = line if isinstance(line, tuple) else (line, 0)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        r = p.add_run()
        r.text = text
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if bold is not None:
            r.font.bold = bold


def move(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def picture(slide, path, x, y, w, alt, max_h=None):
    wpx, hpx = Image.open(path).size
    h = w * hpx / wpx
    if max_h and h > max_h:
        w, h = max_h * wpx / hpx, max_h
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic, w, h


def textbox(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, name=None):
    """runs: list of paragraphs; a paragraph is a list of (text, size, bold, color)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name or "Text"
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for text, size, bold, color in para:
            r = p.add_run()
            r.text, r.font.size, r.font.bold, r.font.color.rgb = text, Pt(size), bold, color
    return tb


def stat(slide, x, y, w, number, label, color):
    textbox(slide, x, y, w, 1.3, [[(number, 40, True, color)], [(label, 14, False, BLACK)]], name=f"Stat {number}")


def build():
    prs = open_template()

    # 1 ── title ──────────────────────────────────────────────────────────────
    s = new_slide(prs, "Title Slide, 3-Line Heading", NOTES[0][2])
    put(ph(s, 0), ["Recovering a hidden noise schedule"], size=48)
    put(ph(s, 11), ["Black-box probing of diffusion models"])
    put(ph(s, 12), ["Sambhav Shrestha  |  CSE 527"])
    put(ph(s, 13), ["December 2026"])

    # 2 ── problem ────────────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, Text", NOTES[1][2])
    put(ph(s, 0), ["The problem"])
    body = ph(s, 11)
    move(body, 0.67, 1.6, 12.0, 1.9)
    put(body, ["A diffusion model needs its noise schedule, a table of 1,000 numbers, to make images",
               "Leaked weights usually come without that table",
               "Wrong table, same model, same noise: gray or broken images"], size=20)
    pic, w, h = picture(s, FIG / "exp1_damage.png", 0.77, 3.75, 11.9,
                        "Five 4 by 4 grids of images from one model: clean with the true linear table, gray with a cosine table, and noisy or abstract with constant steps 250, 500 and 750.")
    textbox(s, 0.77, 3.75 + h + 0.08, 11.9, 0.3,
            [[("Left to right: true linear table, cosine table, constant t = 250, 500, 750", 12, False, GREY)]], name="Caption")

    # 3 ── method ─────────────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, Text, Any Content", NOTES[2][2])
    put(ph(s, 0), ["How probing works"])
    body = ph(s, 14)
    move(body, 0.67, 1.7, 4.9, 4.9)
    put(body, ["Add a known amount of noise to a clean image",
               "Show it to the model at every step t = 0 to 999",
               "The t where the cleaned-up guess is best is that noise level's step",
               "Repeat at 40 noise levels, fill in all 1,000 steps"], size=18)
    drop(s, 15)
    picture(s, FIG / "probing_example.png", 5.85, 1.75, 6.82,
            "Top row: a clean horse, its noisy version, and the model's cleaned guesses at t = 100, 281 and 600; only 281 looks clean. Bottom: error against t, with its minimum at t = 281.",
            max_h=4.8)

    # 4 ── results ────────────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, Any Content", NOTES[3][2])
    put(ph(s, 0), ["Recovering the table"])
    drop(s, 16)
    picture(s, FIG / "exp8_cifar10_linear_recovered_schedule.png", 0.67, 1.65, 7.6,
            "Two plots of the linear model's noise schedule: recovered red points lie on the true black curve, except at the noisiest end.")
    rows = [("Model", "Median error", "Worst error"), ("Linear table", "0.8", "96.8"), ("Cosine table", "0.9", "12.1"),
            ("Predicts v", "0.8", "113.8"), ("Time labels 0 to 1", "0.9", "53.0"), ("Flow matching", "1.1", "19.9")]
    gf = s.shapes.add_table(len(rows), 3, Inches(0.67), Inches(4.55), Inches(7.6), Inches(1.98))
    gf.name = "Error by model"
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cell = gf.table.cell(r, c)
            cell.text = text
            p = cell.text_frame.paragraphs[0]
            p.font.size, p.font.bold = Pt(14), r == 0
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            cell.margin_top = cell.margin_bottom = Inches(0.03)
    stat(s, 8.75, 1.85, 3.9, "0.8 to 1.1", "steps of 1,000: median error on all five CIFAR-10 models", RED)
    stat(s, 8.75, 3.55, 3.9, "20+ steps", "only at the noisiest end (log-SNR of -6.9 or lower)", BLUE)
    textbox(s, 8.75, 5.25, 3.9, 1.3, [[("Errors in steps out of 1,000. Worst error is the largest single level, nearly all at the noisy end.", 12, False, GREY)]], name="Table note")

    # 5 ── setup search ───────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, 4 Points", NOTES[4][2])
    put(ph(s, 0), ["No config needed"])
    put(ph(s, 13), ["OUTPUT TYPE"])
    put(ph(s, 14), ["Noise, clean image, v or flow velocity", "A vote across 20 noise levels: 20 of 20 on all five models"], size=16)
    put(ph(s, 23), ["MIXING FORMULA"])
    put(ph(s, 18), ["Classic or flow-matching, found by trying both and keeping the better fit"], size=16)
    put(ph(s, 24), ["TIME-LABEL RANGE"])
    put(ph(s, 20), ["0 to 1, 10, 100 or 1,000", "Labels 0 to 1 model: 282 steps off if assumed wrong, 0.9 with the search"], size=16)
    put(ph(s, 25), ["THE TABLE"])
    put(ph(s, 22), ["40 probe points, filled in to 1,000 steps", "Then graded against the answer key, which the code never sees"], size=16)

    # 6 ── image quality ──────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, Any Content", NOTES[5][2])
    put(ph(s, 0), ["Image quality"])
    drop(s, 16)
    pic, w, h = picture(s, FIG / "exp7_recovered_sampling.png", 0.67, 1.6, 8.6,
                        "Four 4 by 4 grids sampled with the true table, the recovered table, the recovered table extended, and a wrong cosine table; only the last is gray and broken.")
    textbox(s, 9.6, 1.75, 3.07, 3.0,
            [[("Same model, same starting noise: only the table changes.", 16, False, BLACK)],
             [("", 8, False, BLACK)],
             [("FID, linear model, 10,000 samples each. Lower is better.", 14, False, GREY)]], name="Figure note")
    y = 1.6 + h + 0.35
    stat(s, 0.67, y, 3.8, "14.58", "true table", BLACK)
    stat(s, 4.77, y, 3.8, "14.79", "recovered, blind (+0.2)", BLUE)
    stat(s, 8.87, y, 3.8, "226.9", "wrong cosine table", RED)
    textbox(s, 0.67, y + 1.15, 12.0, 0.6,
            [[("Flow-matching model: 14.38 true, 14.60 recovered, 289.0 wrong. FID is biased high at 10,000 samples: compare conditions only.", 12, False, GREY)]], name="Flow note")

    # 7 ── probe images (Q4) ──────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, Text, Any Content", NOTES[6][2])
    put(ph(s, 0), ["Which probe images?"])
    body = ph(s, 14)
    move(body, 0.67, 1.7, 4.9, 4.9)
    put(body, ["No training data needed: CIFAR-100, MNIST digits and the model's own samples all work",
               "Smooth gradients degrade it; pure noise fails",
               "Two models, one seed, 64 images per source"], size=18)
    drop(s, 15)
    cd = CategoryChartData()
    cd.categories = ["CIFAR-10 (baseline)", "CIFAR-100", "Own samples", "MNIST", "Gradients", "Pure noise"]
    cd.add_series("Linear model", (0.8, 1.1, 0.6, 2.0, 29.0, 657.2))
    cd.add_series("Flow model", (1.1, 2.6, 1.8, 7.8, 8.7, 500.0))
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(5.85), Inches(1.6), Inches(6.82), Inches(4.95), cd)
    gf.name = "Median error by probe source"
    ch = gf.chart
    ch.has_title = False
    ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
    ch.legend.font.size = Pt(12)
    ch.font.size = Pt(12)
    cat, val = ch.category_axis, ch.value_axis
    cat.reverse_order = True
    cat.tick_labels.font.size = Pt(12)
    val.minimum_scale, val.maximum_scale = 0.1, 1000
    val.has_major_gridlines = True
    val.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    val.has_title = True
    val.axis_title.text_frame.text = "median error, steps of 1,000 (log scale)"
    val.axis_title.text_frame.paragraphs[0].font.size = Pt(12)
    val.axis_title.text_frame.paragraphs[0].font.bold = False
    scaling = val._element.find("c:scaling", NS)
    log = etree.SubElement(scaling, f"{{{NS['c']}}}logBase")
    log.set("val", "10")
    scaling.remove(log)
    scaling.insert(0, log)  # schema order: logBase comes first
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, 0
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked, dl.position = "0.0", False, XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11)
    for series, color in zip(plot.series, (RED, BLUE)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color

    # 8 ── takeaways ──────────────────────────────────────────────────────────
    s = new_slide(prs, "1 Line Heading, 2 Points", NOTES[7][2])
    put(ph(s, 0), ["Takeaways and limits"])
    put(ph(s, 13), ["WHAT WE SHOWED"])
    put(ph(s, 14), ["Probing alone recovers the schedule to about 1 step in 1,000, with no config", "Recovered table: within 0.2 to 0.6 FID of the true one; a wrong table: 227 to 289", "No training data needed"], size=16)
    put(ph(s, 19), ["WHAT IS LEFT"])
    put(ph(s, 18), ["Noisiest end not recovered (errors up to 114 steps)", "FID on 2 of 5 models; one seed; linear_v gap (24 vs about 14) unexplained", "Next: latent models such as Stable Diffusion, few-step distilled samplers"], size=16)

    prs.save(OUT)
    print("wrote", OUT, f"({len(prs.slides)} slides)")


if __name__ == "__main__":
    sys.exit(build())
