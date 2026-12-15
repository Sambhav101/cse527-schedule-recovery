"""Build the 8-minute talk (12 slides) as 1920x1080 HTML in the Stony Brook template look, print it to PDF with headless Chrome.

    .venv/bin/python slides/build_talk.py        # -> slides/pdf/cse527_final_talk.pdf, slides/speaker_notes.md

Needs: Google Chrome, figures/ (from the experiments), slides/assets/ (SBU logos and backgrounds, not committed).
Look and CSS are shared with the CSE 510 talk (scenic-drone-simulator/talk/build_talk.py).
Every number is from figures/exp8_*_summary.json / logs/fid_results.json / logs/q4_table.txt (sources are listed in notes.py).
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from notes import NOTES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SLIDES = ROOT / "slides"
OUT = SLIDES / "out"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

RED, BLUE, GOLD = "#990000", "#00549A", "#FBAE40"
INK, SOFT, LINE, WASH = "#111111", "#4A4A4A", "#D9D9D9", "#F4F4F4"
LIGHTRED = "#D52027"

# (probe source, median step error linear model, flow model): logs/q4_table.txt
Q4 = [("CIFAR-10 (baseline)", 0.8, 1.1), ("CIFAR-100", 1.1, 2.6), ("Own samples", 0.6, 1.8),
      ("MNIST digits", 2.0, 7.8), ("Smooth gradients", 29.0, 8.7), ("Pure noise", 657.2, 500.0)]
# (model, median, worst) steps of 1000: figures/exp8_*_summary.json
EXP8 = [("Linear table", 0.8, 96.8), ("Cosine table", 0.9, 12.1), ("Predicts v", 0.8, 113.8),
        ("Time labels 0 to 1", 0.9, 53.0), ("Flow matching", 1.1, 19.9)]


def probe_chart():
    """Horizontal grouped bars on a log axis (0.1 to 1000)."""
    import math
    x0, scale = 330, 700 / 4  # px per decade
    px = lambda v: x0 + (math.log10(v) + 1) * scale  # noqa: E731
    rows = []
    for i, (label, lin, flow) in enumerate(Q4):
        y = 96 + i * 88
        rows.append(f'<text x="310" y="{y + 36}" text-anchor="end" class="cl">{label}</text>'
                    f'<rect x="{x0}" y="{y}" width="{px(lin) - x0:.1f}" height="32" fill="{RED}"/>'
                    f'<text x="{px(lin) + 10:.1f}" y="{y + 25}" class="cv">{lin:.1f}</text>'
                    f'<rect x="{x0}" y="{y + 36}" width="{px(flow) - x0:.1f}" height="32" fill="{BLUE}"/>'
                    f'<text x="{px(flow) + 10:.1f}" y="{y + 61}" class="cv">{flow:.1f}</text>')
    grid = "".join(f'<line x1="{px(10 ** d):.1f}" y1="84" x2="{px(10 ** d):.1f}" y2="620" stroke="{LINE}" stroke-width="2"/>'
                   f'<text x="{px(10 ** d):.1f}" y="652" text-anchor="middle" class="ca">{10 ** d:g}</text>' for d in range(-1, 4))
    legend = (f'<rect x="{x0}" y="14" width="26" height="26" fill="{RED}"/><text x="{x0 + 36}" y="36" class="cl">Linear model</text>'
              f'<rect x="{x0 + 260}" y="14" width="26" height="26" fill="{BLUE}"/><text x="{x0 + 296}" y="36" class="cl">Flow model</text>')
    return (f'<svg viewBox="0 0 1100 700" width="1000" height="636" aria-label="Median step error by probe source, log scale">'
            f'<style>.cl{{font:400 25px Bitter,serif;fill:{INK}}}.cv{{font:600 23px Bitter,serif;fill:{INK}}}.ca{{font:400 22px Bitter,serif;fill:{SOFT}}}</style>'
            f'{legend}{grid}<line x1="{x0}" y1="84" x2="{x0}" y2="620" stroke="{SOFT}" stroke-width="3"/>{"".join(rows)}'
            f'<text x="{x0 + 350}" y="690" text-anchor="middle" class="ca">median error, steps of 1,000 (log scale)</text></svg>')


S = []


def slide(title, body, eyebrow=""):
    tag = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    return (f'<section class="slide content">{tag}<h1>{title}</h1>{body}'
            f'<img class="logo" src="assets/logo_color.png" alt="Stony Brook University"><div class="num">{len(S) + 1}</div></section>')


PA = "../presentation_assets"
rows8 = "".join(f"<tr><td>{n}</td><td class='r'>{m:.1f}</td><td class='r'>{w:.1f}</td></tr>" for n, m, w in EXP8)

# 1 ── cover
S.append('''<section class="slide cover"><img class="logo-white" src="assets/logo_white.png" alt="Stony Brook University">
<h1>Recovering a hidden noise schedule</h1>
<p class="sub">Black-box probing of diffusion models</p>
<p class="meta"><b>Sambhav Shrestha</b><br>CSE 527, Stony Brook University<br>December 2026</p></section>''')

# 2 ── motivation
S.append(slide("Motivation", '''
<p class="lead2" style="margin:0 0 22px">Model weights circulate without their settings</p>
<div class="cards">
<div class="card"><h2>Usability</h2><p class="cs">settings are set by hand</p>
<ul><li>Stable Diffusion 2 (768) predicts v; that setting sits in a separate config file the user must supply</li>
<li>ComfyUI has a node where users choose the prediction type by hand</li><li>A probing test could set these automatically</li></ul></div>
<div class="card"><h2>Security</h2><p class="cs">is a hidden config a barrier?</p>
<ul><li>If weights leak, the schedule is not documented</li><li>Our results: probing recovers it in minutes</li></ul></div>
<div class="card"><h2>Understanding</h2><p class="cs">how does the model use time?</p>
<ul><li>Probing shows which noise level the model links to each time step</li><li>It also shows where the model barely uses the time step: the noisiest end</li></ul></div>
</div>
<div class="band">Can we sample from a diffusion model without knowing the noise schedule it was trained with?</div>'''))

# 3 ── setup
S.append(slide("The setup", '''
<div class="row" style="gap:64px">
<div class="col" style="width:760px">
<ul class="big-list tight" style="font-size:40px">
<li>Pretend we <b>stole the weights</b>: no schedule, prediction target, time scaling or mixing recipe</li>
<li><b>Probe</b> the model, sample with what we recovered, compare with the truth</li>
<li>The <b>answer key</b> sits behind a separate function; only the grader calls it</li></ul></div>
<div class="col" style="width:904px">
<table class="out" style="width:904px;font-size:32px"><tr><th>Models</th><th>Hidden settings</th></tr>
<tr><td><b>Google DDPM</b>, CIFAR-10, 35.7M params, treated as stolen</td><td>real released model: linear schedule, noise output</td></tr>
<tr><td><b>5 MNIST</b> models we trained</td><td>linear, cosine, v, time labels 0 to 1, flow matching</td></tr>
<tr><td><b>5 CIFAR-10</b> models we trained, 50,000 steps each</td><td>the same five settings</td></tr></table>
</div></div>'''))

# 4 ── problem
S.append(slide("The problem", f'''
<ul class="big-list tight" style="margin-top:6px">
<li>A diffusion model needs its <b>noise schedule</b>, a table of 1,000 numbers, to make images</li>
<li>Wrong table, same model, same noise: <b>gray or broken images</b></li>
<li>Cosine instead of linear: image contrast falls to about a third (RMS 0.167 vs 0.534)</li></ul>
<img class="fig" style="margin-top:30px" src="../figures/exp1_damage.png" width="1728" alt="Five 4 by 4 grids of images from one model: clean with the true linear table, gray with a cosine table, noisy or abstract with constant steps 250, 500 and 750">
<p class="cap">Left to right: true linear table, cosine table, constant t = 250, 500, 750</p>'''))

# 5 ── method
S.append(slide("How probing works", '''
<div class="row">
<div class="col" style="width:640px">
<div class="step"><span class="sn">1</span>Add a known amount of noise to a clean image</div>
<div class="step"><span class="sn">2</span>Show it to the model at every step t = 0 to 999</div>
<div class="step"><span class="sn">3</span>The t where the cleaned-up guess is best is that noise level&rsquo;s step</div>
<div class="step"><span class="sn">4</span>Repeat at 40 noise levels, fill in all 1,000 steps</div>
</div>
<img src="../figures/probing_example.png" width="1030" style="height:auto" alt="Top: a clean horse, its noisy version, and the model's cleaned guesses at t = 100, 281 and 600; only 281 looks clean. Bottom: error against t, minimum at t = 281">
</div>'''))

# 6 ── Google CIFAR
S.append(slide("Google CIFAR-10 model", f'''
<div class="row" style="gap:64px">
<img src="{PA}/2_cifar_recovery/exp2_recovered_schedule_logsnr_only.png" width="860" style="height:auto" alt="Recovered red points on the true black log-SNR curve; the noisiest points stick near step 990">
<div class="col" style="width:800px">
<div class="stat"><span class="huge">0.9</span><span class="st">steps of 1,000: median error over 38 noise levels (output type: noise, 20 of 20 votes)</span></div>
<table class="out" style="width:800px;font-size:27px;margin-top:10px"><tr><th>True step</th><th>Error</th></tr>
<tr><td>below 830 (32 levels)</td><td>median 0.6, max 38</td></tr>
<tr><td>885 to 967 (noisiest)</td><td>stuck near 990, 23 to 105 off</td></tr></table>
<p class="small" style="margin-top:12px">Red: recovered by probing. Black: true table, used only for grading.</p>
</div></div>'''))

# 7 ── MNIST
S.append(slide("MNIST: linear vs cosine", f'''
<img class="fig" style="margin-top:0" src="{PA}/3_linear_vs_cosine/exp3_mnist_samples.png" width="1728" alt="MNIST digits: each model with its own schedule looks clean; with the other model's schedule they are noisy or scribbled">
<table class="out" style="width:1728px;font-size:28px;margin-top:18px"><tr><th>Model</th><th class="r">Error vs its own table</th><th class="r">Error vs the other table</th></tr>
<tr><td>MNIST linear</td><td class="r">1.2 steps</td><td class="r">108 steps</td></tr>
<tr><td>MNIST cosine</td><td class="r">1.7 steps</td><td class="r">97 steps</td></tr></table>'''))

# 8 ── harder settings
S.append(slide("Harder hidden settings", '''
<p class="lead2" style="margin:0 0 6px">Three MNIST models, each hiding one more setting</p>
<div class="objs" style="gap:36px">
<div class="obj" style="width:552px;min-height:430px"><span class="on">6.8</span><h2>v-prediction</h2><p>The vote finds v (20 of 20). Median error 6.8 steps</p></div>
<div class="obj" style="width:552px;min-height:430px"><span class="on">302 &rarr; 1.3</span><h2>Labels 0 to 1</h2><p>Plain test fooled, no warning. A label-range search fixes it (8 of 8 seeds)</p></div>
<div class="obj" style="width:552px;min-height:430px"><span class="on">58 &rarr; 4.9</span><h2>Flow matching</h2><p>Classic mixing fooled the vote. Trying both recipes finds flow + velocity</p></div>
</div>
<p class="measure">Median step error out of 1,000, before and after the fix. The fixes became the setup search (output type, mixing, label range) and an order check that flags failures like these.</p>'''))

# 9 ── Exp 8
S.append(slide("Five CIFAR-10 models", f'''
<div class="row" style="gap:64px">
<div class="col" style="width:1060px">
<img src="../figures/exp8_cifar10_linear_recovered_schedule.png" width="1060" style="height:auto" alt="The linear model's noise schedule: recovered red points lie on the true black curve except at the noisiest end">
<table class="out" style="width:1060px;font-size:27px;margin-top:22px">
<tr><th>Model (trained by us)</th><th class="r">Median</th><th class="r">Worst</th></tr>{rows8}</table>
</div>
<div class="col" style="width:600px">
<div class="stat"><span class="huge">0.8 to 1.1</span><span class="st">steps of 1,000: median error on all five models</span></div>
<div class="stat" style="margin-top:20px"><span class="huge" style="color:{BLUE}">20+ steps</span><span class="st">only at the noisiest end (log-SNR of &minus;6.9 or lower)</span></div>
<p class="small" style="margin-top:12px">Red points: recovered by probing. Black: true table, used only for grading. The v model fails the order check: 3 reversals, all at the noisiest end.</p>
</div></div>'''))

# 10 ── FID
S.append(slide("Image quality", f'''
<img class="fig" style="margin-top:0" src="../figures/exp7_recovered_sampling.png" width="1480" alt="Four 4 by 4 grids sampled with the true table, the recovered table, the recovered table extended, and a wrong cosine table; only the last is gray">
<p class="cap">Same model, same starting noise: only the table changes (Google CIFAR-10 model)</p>
<div class="stats3" style="margin-top:6px">
<div class="s3"><span class="big2">14.58</span><span class="s3t">FID, true table</span></div>
<div class="s3"><span class="big2" style="color:{BLUE}">14.79</span><span class="s3t">recovered blind, +0.2</span></div>
<div class="s3"><span class="big2">226.9</span><span class="s3t">wrong cosine table</span></div>
</div>
<p class="small" style="margin-top:14px">Linear model, 10,000 samples each, lower is better. Flow model: 14.38 true, 14.60 recovered, 289.0 wrong. FID is biased high at this size: compare conditions only.</p>'''))

# 11 ── probe images
S.append(slide("Which probe images?", f'''
<div class="row" style="gap:56px">
<div class="col" style="width:640px">
<ul class="big-list tight" style="padding-left:34px;font-size:36px">
<li><b>No training data needed:</b> CIFAR-100, MNIST digits and the model&rsquo;s own samples all work</li>
<li>Smooth gradients degrade it; <b>pure noise fails</b></li>
<li class="sm">Two models, one seed, 64 images per source</li></ul>
</div>
<div class="chart">{probe_chart()}</div>
</div>'''))

# 12 ── wrap
S.append(slide("Takeaways, limits and extensions", '''
<ul class="big-list tight" style="font-size:32px"><li>Probing alone recovers the schedule on 11 models with no config: median error 0.8 to 6.8 steps of 1,000 (about 1 on CIFAR-10)</li>
<li>It also finds the output type, mixing and label range</li>
<li>Recovered table: within 0.2 to 0.6 FID of the true one; a wrong table: 227 to 289</li>
<li>No training data needed</li></ul>
<div class="two" style="gap:72px;margin-top:36px">
<div class="half"><h2 class="red">Limits</h2>
<ul class="big-list tight" style="font-size:32px"><li>Noisiest end not recovered (errors up to 114 steps)</li>
<li>Models that do not take t as input cannot be probed this way</li></ul></div>
<div class="half"><h2 class="blue">Possible extensions</h2>
<ul class="big-list tight" style="font-size:32px"><li>Latent models such as Stable Diffusion</li>
<li>Few-step distilled samplers</li></ul></div>
</div>'''))

CSS = f'''
@page {{ size: 1920px 1080px; margin: 0 }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
html, body {{ margin: 0; padding: 0; background: #fff }}
.slide {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; page-break-after: always; break-after: page;
  font-family: Bitter, Georgia, serif; font-size: 32px; line-height: 1.3; color: {INK}; background: #fff url(assets/content_bg.png) center/100% 100% no-repeat; padding: 0 96px }}
.slide h1 {{ position: absolute; left: 96px; top: 96px; margin: 0; width: 1728px; font-family: "Alumni Sans", sans-serif; font-weight: 700;
  font-size: 108px; line-height: 0.82; text-transform: uppercase; color: {RED} }}
.content {{ padding-top: 250px }}
.logo {{ position: absolute; left: 96px; bottom: 36px; width: 240px }}
.num {{ position: absolute; right: 96px; bottom: 40px; font: 400 24px Bitter, serif; color: {SOFT} }}
.eyebrow {{ position: absolute; left: 100px; top: 52px; font: 600 26px Bitter, serif; letter-spacing: 0.06em; text-transform: uppercase; color: {BLUE} }}
.objs {{ display: flex; gap: 32px; margin-top: 24px }}
.obj {{ width: 408px; min-height: 520px; background: {WASH}; border-radius: 12px; padding: 24px 26px 28px }}
.obj .on {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 96px; line-height: 0.9; color: {RED}; display: block; white-space: nowrap }}
.obj h2 {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 60px; line-height: 0.95; text-transform: uppercase; color: {BLUE}; margin: 6px 0 8px }}
.obj p {{ margin: 0; font-size: 31px; line-height: 1.3 }}
.measure {{ margin: 30px 0 0; font-size: 28px; color: {SOFT}; line-height: 1.35 }}
.out {{ border-collapse: collapse; line-height: 1.2 }}
.out th {{ text-align: left; font-family: "Alumni Sans", sans-serif; font-size: 40px; text-transform: uppercase; color: {RED}; padding: 0 20px 4px 0; border-bottom: 3px solid {RED} }}
.out td {{ padding: 6px 20px 6px 0; border-bottom: 1px solid {LINE} }}
.out .r {{ text-align: right }}
.row {{ display: flex; gap: 56px; align-items: flex-start }}
.col {{ display: flex; flex-direction: column }}
.step {{ display: flex; align-items: flex-start; gap: 22px; margin-bottom: 30px; font-size: 32px; line-height: 1.3 }}
.sn {{ flex: none; font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 76px; line-height: 0.8; color: {RED}; width: 40px }}
.lead2 {{ font-size: 36px; font-weight: 600; color: {BLUE}; line-height: 1.3 }}
.two {{ display: flex }}
.half {{ width: 828px }}
.half h2 {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 80px; line-height: 0.9; text-transform: uppercase; margin: 0 0 18px }}
.red {{ color: {RED} }} .blue {{ color: {BLUE} }}
.big-list {{ margin: 0; padding-left: 36px; font-size: 34px; line-height: 1.32 }}
.big-list li {{ margin-bottom: 20px }} .big-list.tight li {{ margin-bottom: 14px }}
.big-list li.sm {{ font-size: 26px; color: {SOFT} }}
.stat {{ display: flex; flex-direction: column; margin-bottom: 18px }}
.huge {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 150px; white-space: nowrap; line-height: 0.85; color: {RED} }}
.st {{ font-size: 30px; line-height: 1.25 }}
.small {{ font-size: 25px; line-height: 1.3; color: {SOFT}; margin: 0 }}
.fig {{ display: block; margin: 0 auto; height: auto }}
.cap {{ margin: 8px 0 14px; text-align: center; font-size: 26px; color: {SOFT} }}
.stats3 {{ display: flex; gap: 36px }}
.s3 {{ width: 552px; background: {WASH}; border-radius: 12px; padding: 14px 24px; display: flex; flex-direction: column }}
.big2 {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 100px; line-height: 0.9; color: {RED} }}
.s3t {{ font-size: 28px; line-height: 1.25 }}
.cards {{ display: flex; gap: 36px }}
.card {{ width: 552px; background: {WASH}; border-radius: 12px; padding: 24px 28px }}
.card h2 {{ font-family: "Alumni Sans", sans-serif; font-weight: 700; font-size: 62px; line-height: 0.9; text-transform: uppercase; color: {RED}; margin: 0 0 6px }}
.cs {{ margin: 0 0 12px; font-size: 26px; color: {SOFT}; font-style: italic }}
.card ul {{ margin: 0; padding-left: 28px; font-size: 27px; line-height: 1.3 }}
.card li {{ margin-bottom: 12px }}
.band {{ margin-top: 28px; background: {RED}; color: #fff; border-radius: 12px; padding: 22px 32px; font-size: 36px; font-weight: 600; line-height: 1.3 }}
.cover {{ background: #990000 url(assets/title_bg.png) center/100% 100% no-repeat; color: #fff; padding: 0 }}
.cover h1 {{ position: absolute; left: 96px; top: 300px; width: 1050px; font-size: 170px; line-height: 0.8; color: #fff }}
.cover .sub {{ position: absolute; left: 96px; top: 760px; width: 1000px; margin: 0; font-size: 36px; line-height: 1.3 }}
.cover .meta {{ position: absolute; left: 96px; top: 860px; margin: 0; font-size: 28px; line-height: 1.4 }}
.logo-white {{ position: absolute; left: 96px; top: 90px; width: 440px }}
'''

HTML = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Recovering a hidden noise schedule</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Alumni+Sans:wght@700&family=Bitter:ital,wght@0,400;0,600;1,400&display=swap">
<style>{CSS}</style></head><body>{"".join(S)}</body></html>'''


def main():
    assert len(S) == len(NOTES) == 12
    OUT.mkdir(exist_ok=True)
    (SLIDES / "pdf").mkdir(exist_ok=True)
    (OUT / "assets").mkdir(exist_ok=True)
    for f in (SLIDES / "assets").glob("*.png"):
        shutil.copy(f, OUT / "assets" / f.name)
    link = SLIDES / "figures"  # the HTML refers to ../figures/; keep that valid from slides/out/
    html = OUT / "talk.html"
    html.write_text(HTML.replace("../figures/", f"{ROOT / 'figures'}/").replace("../presentation_assets/", f"{ROOT / 'presentation_assets'}/"))
    pdf = SLIDES / "pdf" / "cse527_final_talk.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=20000",
                    f"--print-to-pdf={pdf}", f"file://{html}"], check=True, capture_output=True)
    total = sum(s for s, _, _ in NOTES)
    md = [f"# Speaker notes, about {total // 60} min {total % 60} s\n"]
    md += [f"## Slide {i}: {title} (about {sec} s)\n\n{text}\n" for i, (sec, title, text) in enumerate(NOTES, 1)]
    (SLIDES / "speaker_notes.md").write_text("\n".join(md))
    print("wrote", pdf)


if __name__ == "__main__":
    main()
