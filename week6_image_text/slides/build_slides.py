"""Build the Week 6 slide deck: slides/week6_image_text.pptx

    pip install python-pptx
    python slides/build_slides.py

Nothing on a slide is typed in by hand if it can be computed:

  * The SCENES, the HELD-OUT table and the TOKENS come from common.py.
  * The TOKENS section's maths (the patch Conv is a Linear on each patch; nn.Embedding
    is a one-hot times its table) is checked against the real model at build time.
  * SHAPES and PARAMETER COUNTS come from the real MiniCLIP in part1_mini_clip.py
    (a real forward pass, step by step).
  * ATTENTION MAPS, SIMILARITY TABLES and SEARCH RESULTS come from the trained
    checkpoints in checkpoints/.
  * EVIDENCE (training curves, grades) is read from results/<run>/train_log.json
    and eval.json, which part1_mini_clip.py writes. COCO grades come from
    results/photo_search/benchmark.json (demo_photo_search.py --benchmark).
  * Part 2's sizes and MACs come from the downloaded CLIP itself; its search
    results from the numbers the two demos saved in checkpoints/.
  * Code on the code slides is checked against the source file at build time,
    so a slide cannot show a line the code no longer has.
If a file is missing, the slide shows the command that produces it instead.

The slide kit and palette are copied from week 5 so the decks look the same.
Code is set in Consolas: Menlo, week 5's choice, falls back to a proportional
font on Windows.
"""

import glob
import inspect
import json
import math
import os
import sys
import tempfile
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK6 = os.path.dirname(HERE)
if WEEK6 not in sys.path:                      # so this runs from any folder
    sys.path.insert(0, WEEK6)

import part1_mini_clip as P1
from common import (CANVAS, CLS, COLOURS, MAX_LEN, PAD, VOCAB, Scenes, held_out_colour, is_held_out,
                    mentions_held_out, mnist_test_centred, shuffled_captions, split_caption, test_scenes,
                    tokenize, weights_path)

RESULTS = os.path.join(WEEK6, "results")
OUT = os.path.join(HERE, "week6_image_text.pptx")
# part1_mini_clip.py always trains with hard negatives. The *_no_hard_negatives runs are the same code with
# the two lines that add them (extra and torch.cat in clip_loss) left out: the "without" of Results.
RUNS = {"base": "part1_clip_no_hard_negatives", "hard": "part1_clip",
        "base_seed1": "part1_clip_no_hard_negatives_seed1", "hard_seed1": "part1_clip_seed1",
        "wordstd1": "part1_clip_wordstd1"}

# ------------------------------------------------------------------ palette (as weeks 3-5)

INK = RGBColor(0x1C, 0x22, 0x2B)
MUTED = RGBColor(0x6B, 0x75, 0x82)
ACCENT = RGBColor(0xC2, 0x55, 0x1E)
BLUE = RGBColor(0x1F, 0x4E, 0x79)
PAPER = RGBColor(0xFA, 0xF9, 0xF7)
RULE = RGBColor(0xD8, 0xD3, 0xCB)

C_WARM = "#c2551e"      # the new thing / the thing that wins
C_COOL = "#1f4e79"      # the baseline it is being compared against
C_GREY = "#6b7582"      # the oldest/weakest series, always also dashed
C_GRID = "#d8d3cb"
C_DATA = "#9aa3ad"      # data and fixed arithmetic: nothing to learn
C_INK = "#1c222b"
PAPER_HEX = "#faf9f7"

SANS = "Helvetica Neue"
MONO = "Consolas"

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.85)


# ---------------------------------------------------------------- figures

def save(fig, path, pad=0.08):
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=pad, facecolor=PAPER_HEX)
    plt.close(fig)
    return path


def style(ax, xlabel="", ylabel=""):
    ax.set_facecolor(PAPER_HEX)
    ax.grid(True, color=C_GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def box(ax, x, y, w, h, label, color, fs=10, tc="white", alpha=0.92):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="none", alpha=alpha))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, start, end, color=C_GREY, lw=1.6, ls="-", rad=0.0):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(PAPER_HEX)
    ax = fig.add_axes([0, 0, 1, 1])              # data coordinates = the whole figure
    ax.set_facecolor(PAPER_HEX); ax.axis("off")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    return fig, ax


def code_label(ax, x, y, s, fs=8.5):
    """The name a box has in part1_mini_clip.py, in grey monospace above the box."""
    ax.text(x, y, s, ha="center", va="bottom", fontsize=fs, color=C_GREY, family="monospace")


def show_rgb(ax, x, title=None, fs=9.5, color=C_INK):
    """A 3 x H x W tensor in [0, 1], or an H x W x 3 array."""
    img = x.permute(1, 2, 0).cpu().numpy() if isinstance(x, torch.Tensor) else x
    ax.imshow(np.clip(img, 0, 1) if img.dtype != np.uint8 else img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs, color=color)


# ------------------------------------------------------------------- maths
# python-pptx cannot write PowerPoint equations, so each formula is typeset
# with matplotlib mathtext and embedded as a transparent PNG at native size.

MATH_DPI = 300
_math_seq = [0]


def math_png(expr, path, fontsize=30, color=C_INK):
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, expr, fontsize=fontsize, color=color)
    fig.savefig(path, dpi=MATH_DPI, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def math_block(slide, expr, x, y, tmp, fontsize=30, color=C_INK, center=False):
    _math_seq[0] += 1
    path = os.path.join(tmp, f"eq{_math_seq[0]}.png")
    math_png(expr, path, fontsize=fontsize, color=color)
    px_h, px_w = plt.imread(path).shape[:2]
    w = int(px_w / MATH_DPI * 914400)
    h = int(px_h / MATH_DPI * 914400)
    limit = int(W - 2 * M)
    if w > limit:                                # too wide for the slide: shrink to fit
        h = int(h * limit / w)
        w = limit
    left = int((W - w) / 2) if center else x
    slide.shapes.add_picture(path, left, y, width=Emu(w), height=Emu(h))
    return Emu(w), Emu(h)


# ------------------------------------------------------------ slide kit (week 5's)

def blank(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = PAPER
    return s


def text(slide, x, y, w, h, runs_spec, align=PP_ALIGN.LEFT, spacing=1.0):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (s, size, bold, color, font) in enumerate(runs_spec):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(6)
        for seg, seg_bold in (s if isinstance(s, list) else [(s, bold)]):   # a list: [(text, bold), ...]
            r = p.add_run()
            r.text = seg
            r.font.size = Pt(size)
            r.font.bold = seg_bold
            r.font.color.rgb = color
            r.font.name = font
    return tb


def rule(slide, y, x=M, w=None):
    from pptx.enum.shapes import MSO_SHAPE
    w = w or (W - 2 * M)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, Pt(1.2))
    line.fill.solid()
    line.fill.fore_color.rgb = RULE
    line.line.fill.background()
    line.shadow.inherit = False
    return line


def header(slide, kicker, title):
    if kicker:
        text(slide, M, Inches(0.5), W - 2 * M, Inches(0.35), [(kicker.upper(), 12, True, ACCENT, SANS)])
    text(slide, M, Inches(0.85), W - 2 * M, Inches(0.8), [(title, 29, True, BLUE, SANS)])
    rule(slide, Inches(1.62))


def bullets(slide, items, top=Inches(2.0), size=17, width=None, left=M):
    specs = []
    for it in items:
        kind = "body"
        if isinstance(it, tuple):
            it, kind = it
        if kind == "headed":                          # (bold start, rest): one paragraph, two runs
            specs.append(([(it[0], True), (it[1], False)], size, False, INK, SANS))
        elif kind == "mono":
            specs.append((it, 15, False, INK, MONO))
        elif kind == "note":
            specs.append((it, 15, False, MUTED, SANS))
        elif kind == "lead":
            specs.append((it, size + 2, True, INK, SANS))
        else:
            specs.append((it, size, False, INK, SANS))
    return text(slide, left, top, width or (W - 2 * M), H - top - Inches(0.5), specs, spacing=1.15)


def picture(slide, path, top=Inches(1.95), height=Inches(4.3)):
    """Centred, scaled to `height` -- unless that would run off the sides, then width wins."""
    pic = slide.shapes.add_picture(path, Emu(0), top, height=height)
    limit = W - Inches(0.5)
    if pic.width > limit:
        pic.height = int(pic.height * limit / pic.width)
        pic.width = int(limit)
    pic.left = int((W - pic.width) / 2)
    return pic


def caption(slide, s, y=Inches(6.45)):
    text(slide, M, y, W - 2 * M, Inches(0.6), [(s, 14, False, MUTED, SANS)], align=PP_ALIGN.CENTER)


def content_slide(prs, kicker, title, items, top=Inches(2.0), size=17):
    s = blank(prs)
    header(s, kicker, title)
    bullets(s, items, top=top, size=size)
    return s


def in_source(*lines, source="part1_mini_clip.py"):
    """Code quoted outside a code slide is checked the same way: every line must be in the file."""
    with open(os.path.join(WEEK6, source), encoding="utf-8") as f:
        code = f.read()
    for ln in lines:
        if ln.strip() not in code:
            raise SystemExit(f"this line is not in {source}:\n    {ln}")
    return lines


def flow_slide(prs, kicker, title, blocks, tmp, top=Inches(1.95), step=None):
    s = blank(prs)
    header(s, kicker, title)
    if step:
        step_strip(s, step)
    y = top
    for blk in blocks:
        kind = blk[0]
        if kind == "gap":
            y = Emu(int(y) + Inches(blk[1]))
            continue
        if kind == "eq":
            size = blk[2] if len(blk) > 2 else 28
            _, h = math_block(s, blk[1], M + Inches(0.4), y, tmp, fontsize=size)
            y = Emu(int(y) + int(h) + Inches(0.26))
            continue
        size, bold, color = {"lead": (18, True, INK), "text": (17, False, INK),
                             "note": (15, False, MUTED), "code": (15, False, INK)}[kind]
        text(s, M + (Inches(0.4) if kind == "code" else 0), y, W - 2 * M, Inches(0.5),
             [(blk[1], size, bold, color, MONO if kind == "code" else SANS)], spacing=1.15)
        chars_per_line = int((W - 2 * M) / Emu(1) / 914400 * 72 / (size * 0.50))
        lines = max(1, -(-len(blk[1]) // max(1, chars_per_line)))
        y = Emu(int(y) + Inches(lines * size * 1.15 / 72 + 0.16))
    return s


def code_slide(prs, kicker, title, source, lines, note=None, size=14.5, step=None):
    """lines: plain strings, or 1-tuples for the highlighted (orange) ones. Every non-blank
    line must appear in `source` exactly as written, comments included."""
    with open(os.path.join(WEEK6, source), encoding="utf-8") as f:
        code = f.read()
    for ln in lines:
        ln = ln[0] if isinstance(ln, tuple) else ln
        if ln.strip() and ln.rstrip() not in code:
            raise SystemExit(f"code slide '{title}': this line is not in {source}:\n    {ln}")
    s = blank(prs)
    header(s, kicker, title)
    if step:
        step_strip(s, step)
    text(s, M, Inches(1.90), W - 2 * M, Inches(0.32), [(source, 13.5, True, MUTED, MONO)])
    specs = []
    for ln in lines:
        if isinstance(ln, tuple):
            specs.append(("  " + ln[0], size, True, ACCENT, MONO))
        else:
            specs.append(("  " + ln, size, False, INK, MONO))
    text(s, M, Inches(2.32), W - 2 * M, H - Inches(3.0), specs, spacing=1.08)
    if note:
        text(s, M, H - Inches(1.12), W - 2 * M, Inches(0.8), [(note, 14.5, False, MUTED, SANS)], spacing=1.15)
    return s


def table_block(slide, top, headers, rows, widths=None, size=15, row_h=0.46, head_size=13, mono=True,
                left=None, width=None):
    """A table drawn with text boxes. A cell given as a 1-tuple is set in orange. mono: the
    columns after the first in Consolas (for numbers); False keeps them all in the sans font.
    left, width: where it goes (default: the slide's text width). Returns the y where the table ends."""
    widths = widths or [1.0] * len(headers)
    left = M if left is None else left
    width = (W - 2 * M) if width is None else width
    scale = width / sum(widths)
    xs, x = [], int(left)
    for w in widths:
        xs.append((Emu(x), int(w * scale)))
        x += int(w * scale)
    for (x0, w), h in zip(xs, headers):
        text(slide, x0, top, w, Inches(0.4), [(h, head_size, True, MUTED, SANS)])
    rule(slide, Emu(int(top) + Inches(0.45)), x=left, w=width)
    for i, row in enumerate(rows):
        ry = Emu(int(top) + Inches(0.57) + Inches(row_h) * i)
        for j, ((x0, w), cell) in enumerate(zip(xs, row)):
            bold = isinstance(cell, tuple)
            val = cell[0] if bold else cell
            color = ACCENT if bold else INK
            font = MONO if (j > 0 and mono) else SANS
            text(slide, x0, ry, w, Inches(row_h), [(val, size, bold, color, font)], spacing=1.0)
    return Emu(int(top) + Inches(0.57) + Inches(row_h) * len(rows))


def table_slide(prs, kicker, title, headers, rows, note=None, widths=None, top=Inches(2.05), size=15,
                row_h=0.46, mono=True):
    s = blank(prs)
    header(s, kicker, title)
    table_block(s, top, headers, rows, widths=widths, size=size, row_h=row_h, mono=mono)
    if note:
        text(s, M, H - Inches(1.25), W - 2 * M, Inches(0.9), [(note, 14, False, MUTED, SANS)], spacing=1.15)
    return s


def figure_slide(prs, kicker, title, img, cap=None, height=Inches(4.3), top=Inches(1.95), cap_y=Inches(6.45)):
    s = blank(prs)
    header(s, kicker, title)
    picture(s, img, top=top, height=height)
    if cap:
        caption(s, cap, y=cap_y)
    return s


def section_slide(prs, kicker, title, sub=None):
    s = blank(prs)
    text(s, M, Inches(2.6), W - 2 * M, Inches(0.4), [(kicker.upper(), 14, True, ACCENT, SANS)])
    text(s, M, Inches(3.0), W - 2 * M, Inches(1.2), [(title, 40, True, BLUE, SANS)])
    rule(s, Inches(4.3), w=Inches(3.0))
    if sub:
        text(s, M, Inches(4.6), Inches(10.5), Inches(1.6), [(sub, 18, False, MUTED, SANS)], spacing=1.2)
    return s


def picture_and_bullets(prs, kicker, title, img, img_h, items, size=15, img_top=Inches(1.85), step=None):
    s = blank(prs)
    header(s, kicker, title)
    if step:
        step_strip(s, step)
    pic = picture(s, img, top=img_top, height=img_h)
    bullets(s, items, top=Emu(int(pic.top) + int(pic.height) + Inches(0.15)), size=size)
    return s


def step_strip(slide, active, n=7):
    """Seven small boxes at the top right: which of the model's seven steps this slide is about."""
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR
    active = {active} if isinstance(active, int) else set(active)
    bw, bh, gap = Inches(0.34), Inches(0.28), Inches(0.06)
    x0 = int(W - M) - n * int(bw) - (n - 1) * int(gap)
    y = Inches(0.5)
    text(slide, Emu(x0 - Inches(0.8)), Emu(int(y) - Inches(0.03)), Inches(0.72), bh,
         [("step", 12, True, MUTED, SANS)], align=PP_ALIGN.RIGHT)
    for k in range(1, n + 1):
        on = k in active
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x0 + (k - 1) * (int(bw) + int(gap))), y,
                                     bw, bh)
        shp.fill.solid()
        shp.fill.fore_color.rgb = ACCENT if on else RULE
        shp.line.fill.background()
        shp.shadow.inherit = False
        tf = shp.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(k)
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.name = SANS
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if on else MUTED


def not_run_slide(prs, kicker, title, commands, what):
    """The honest placeholder: this slide's evidence does not exist yet."""
    s = blank(prs)
    header(s, kicker, title)
    bullets(s, [(f"Not run yet. {what} comes from:", "lead")]
            + [(c, "mono") for c in commands]
            + [("Then rebuild the deck:  python slides/build_slides.py", "note")])
    return s


# ------------------------------------------------------------------ data

def load_json(run, name):
    path = os.path.join(RESULTS, run, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_model(run):
    path = weights_path(run)
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu")
    model = P1.build(ckpt["config"]).eval()
    model.load_state_dict(ckpt["model"])
    return model


def nll(p):
    """-log p, as a loss: never printed as -0.000."""
    return max(0.0, -math.log(max(float(p), 1e-12)))


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def short_device(name):
    """'NVIDIA RTX 2000 Ada Generation Laptop GPU' -> 'RTX 2000 Ada Laptop GPU'."""
    return str(name).replace("NVIDIA ", "").replace(" Generation", "")


# ------------------------------------------------------------------ equations
# Every symbol is explained in words on the slide that shows it.

EQ_NORM = (r"$\|f\|\ =\ \sqrt{f_1^2 + f_2^2 + \cdots + f_{OUT}^2},\qquad \hat f\ =\ \frac{f}{\|f\|},\qquad"
           r"\|\hat f\|^2\ =\ \sum_k \frac{f_k^2}{\|f\|^2}\ =\ \frac{\|f\|^2}{\|f\|^2}\ =\ 1$")
EQ_COS = (r"$\hat f \cdot \hat g\ =\ \sum_k \frac{f_k}{\|f\|}\,\frac{g_k}{\|g\|}\ =\ \frac{f \cdot g}{\|f\|\,\|g\|}"
          r"\ =\ \cos\theta$")
EQ_NO_T = (r"$p_{\mathrm{own}}\ =\ \frac{e^{z_{\mathrm{own}}}}{\sum_j e^{z_j}}\ \leq\ "
           r"\frac{e^{1}}{e^{1} + (B-1)\,e^{-1}}\ =\ \frac{1}{1 + (B-1)\,e^{-2}}$")
EQ_BOUND = (r"$p_{\mathrm{own}}\ \leq\ \frac{e^{t}}{e^{t} + (B-1)\,e^{-t}}\ =\ \frac{1}{1 + (B-1)\,e^{-2t}}$")
EQ_DLDT = (r"$L\ =\ -t\,c_{\mathrm{own}} + \log\sum_j e^{t\,c_j}\qquad\Rightarrow\qquad"
           r"\frac{dL}{dt}\ =\ \sum_j p_j\,c_j\ -\ c_{\mathrm{own}}$")
EQ_LOSS = (r"$\mathcal{L}\ =\ \frac{1}{2}\left[\ \frac{1}{B}\sum_i -\log\frac{e^{z_{ii}}}{\sum_j e^{z_{ij}}}"
           r"\ +\ \frac{1}{B}\sum_j -\log\frac{e^{z_{jj}}}{\sum_i e^{z_{ij}}}\ \right]$")
EQ_HARD = (r"$\mathrm{row}\ i:\quad -\log\frac{e^{z_{ii}}}{\sum_{j=1}^{B} e^{z_{ij}}\ +\ "
           r"\sum_{m=1}^{M} e^{\,t\ \cos(\mathrm{picture}\ i,\ \tilde c_m)}}$")


# ------------------------------------------------------------------ the model, step by step

@torch.no_grad()
def image_steps(model, x):
    """The image encoder's forward pass, one step at a time, keeping every shape."""
    enc = model.image_encoder
    shapes = {"input": tuple(x.shape[1:])}
    h = enc.patchify(x); shapes["patchify"] = tuple(h.shape[1:])
    h = h.flatten(2).transpose(1, 2); shapes["tokens"] = tuple(h.shape[1:])
    h = torch.cat([enc.cls.expand(len(x), -1, -1), h], dim=1); shapes["cls"] = tuple(h.shape[1:])
    h = h + enc.pos
    for block in enc.blocks:
        h = block(h)
    shapes["blocks"] = tuple(h.shape[1:])
    h = enc.norm(h[:, 0]); shapes["norm"] = tuple(h.shape[1:])
    h = enc.out(h); shapes["out"] = tuple(h.shape[1:])
    assert torch.allclose(h, enc(x), atol=1e-5)           # the steps are the real forward pass
    return shapes


@torch.no_grad()
def text_steps(model, ids):
    enc = model.text_encoder
    keep = ids != PAD
    shapes = {"input": tuple(ids.shape[1:])}
    h = enc.words(ids); shapes["words"] = tuple(h.shape[1:])
    h = h + enc.pos
    for block in enc.blocks:
        h = block(h, keep)
    shapes["blocks"] = tuple(h.shape[1:])
    h = enc.norm(h[:, 0]); shapes["norm"] = tuple(h.shape[1:])
    h = enc.out(h); shapes["out"] = tuple(h.shape[1:])
    assert torch.allclose(h, enc(ids), atol=1e-5)
    return shapes


@torch.no_grad()
def attention_weights(block, h, keep=None):
    """softmax(QK^T / sqrt(d)) for every head, which F.scaled_dot_product_attention does not
    hand back: (B, heads, N, N). Checked against the block's own attention()."""
    B, N, D = h.shape
    a = block.norm1(h)
    q, k, v = block.qkv(a).chunk(3, dim=-1)
    q, k, v = [m.view(B, N, block.heads, D // block.heads).transpose(1, 2) for m in (q, k, v)]
    scores = q @ k.transpose(-2, -1) / math.sqrt(D // block.heads)
    if keep is not None:
        scores = scores.masked_fill(~keep[:, None, None, :], float("-inf"))
    w = scores.softmax(dim=-1)
    out = block.proj((w @ v).transpose(1, 2).reshape(B, N, D))
    assert torch.allclose(out, block.attention(a, keep), atol=1e-4)
    return w


@torch.no_grad()
def image_attention(model, x):
    """Attention weights of every image block: a list of (B, heads, 65, 65)."""
    enc = model.image_encoder
    h = enc.patchify(x).flatten(2).transpose(1, 2)
    h = torch.cat([enc.cls.expand(len(x), -1, -1), h], dim=1) + enc.pos
    weights = []
    for block in enc.blocks:
        weights.append(attention_weights(block, h))
        h = block(h)
    return weights


@torch.no_grad()
def model_walk(model, fresh):
    """Every number the model slides quote, from 4 test pictures (2 with one digit, then 2 with two)
    and their captions, through the trained model and an untrained one."""
    pool, caps, canon = test_scenes(torch.device("cpu"), n=200, seed=6)
    one = [i for i in range(len(caps)) if split_caption(canon[i])[1] is None][:2]
    two = [i for i in range(len(caps)) if split_caption(canon[i])[1] is not None and caps[i] == canon[i]
           and None not in shuffled_captions(canon[i])][:1]
    two += [i for i in range(len(caps)) if split_caption(canon[i])[1] is not None and caps[i] == canon[i]
            and i not in two][:1]
    images, captions_ = pool[one + two], [caps[i] for i in one + two]
    ids = tokenize(captions_)
    raw_i, raw_t = model.image_encoder(images), model.text_encoder(ids)
    img, txt = F.normalize(raw_i, dim=1), F.normalize(raw_t, dim=1)
    assert torch.allclose(img, model.encode_images(images), atol=1e-6)
    assert torch.allclose(txt, model.encode_text(ids), atol=1e-6)
    S = img @ txt.T                                                    # (4, 4): row = picture, column = caption
    assert torch.allclose(S[0, 0], raw_i[0] @ raw_t[0] / (raw_i[0].norm() * raw_t[0].norm()), atol=1e-5)
    scale = float(model.scale())
    target = torch.arange(len(captions_))
    both = lambda L: float((F.cross_entropy(L, target) + F.cross_entropy(L.T, target)) / 2)
    S0 = fresh.encode_images(images) @ fresh.encode_text(ids).T
    w = dict(images=images, captions=captions_, S=S.numpy(), scale=scale,
             lengths=torch.cat([raw_i.norm(dim=1), raw_t.norm(dim=1)]).numpy(),
             raw00=float(raw_i[0] @ raw_t[0]), len_i0=float(raw_i[0].norm()), len_t0=float(raw_t[0].norm()),
             soft=(scale * S[0]).softmax(0).numpy(), soft1=S[0].softmax(0).numpy(), loss=both(scale * S),
             S0=S0.numpy(), scale0=float(fresh.scale()), soft0=(fresh.scale() * S0[0]).softmax(0).numpy(),
             loss0=both(fresh.scale() * S0))
    none = txt[:0]                                                     # (0, 64): no hard negatives, M = 0
    assert abs(both(scale * S) - float(P1.clip_loss(img, txt, model.scale(), none))) < 1e-5     # the code's loss
    # one two-digit picture against its own caption, the same words shuffled, and the other captions
    k = len(one)
    colours, digits = shuffled_captions(captions_[k])
    cands = [(captions_[k], "its own caption", True), (digits, "digits swapped", False),
             (colours, "colours swapped", False)] + [(c, "", False) for j, c in enumerate(captions_) if j != k]
    sc = img[k] @ model.encode_text(tokenize([c for c, _, _ in cands])).T
    w["io_picture"] = images[k]
    w["io"] = sorted([(c, t, float(v), own) for (c, t, own), v in zip(cands, sc)], key=lambda r: -r[2])
    # one plain MNIST test digit against "a white 0" ... "a white 9"
    x, y = mnist_test_centred(torch.device("cpu"))
    w["digit"], w["digit_label"] = x[0], int(y[0])
    w["digit_scores"] = (model.encode_images(x[:1]) @ model.encode_text(
        tokenize([f"a white {d}" for d in range(10)])).T)[0].numpy()
    return w


@torch.no_grad()
def pads_change_nothing(model, caption_):
    """The caption padded to MAX_LEN with the mask gives exactly what the caption alone gives, with no pads
    at all (only its own tokens and their rows of the position table). Returns the number of pads."""
    enc = model.text_encoder
    ids = tokenize([caption_])
    n = int((ids != PAD).sum())
    h = enc.words(ids[:, :n]) + enc.pos[:, :n]
    for block in enc.blocks:
        h = block(h)
    alone = enc.out(enc.norm(h[:, 0]))
    assert torch.allclose(enc(ids), alone, atol=1e-5), "pads changed the output"
    return MAX_LEN - n


def row_gradient(c, t):
    """One row of the table, cosines c (its own caption first), multiplied by t: the softmax, its weighted
    average cosine and dL/dt = average - own. Checked against autograd."""
    c = torch.as_tensor(c, dtype=torch.float32)
    tt = torch.tensor(float(t), requires_grad=True)
    p = (tt * c).softmax(0)
    (-p[0].log()).backward()
    p = p.detach()
    avg = float((p * c).sum())
    assert abs((avg - float(c[0])) - float(tt.grad)) < 1e-4
    return p.detach().numpy(), avg, float(tt.grad)


@torch.no_grad()
def scale_study(model, batch, n_batches=20, seed=123):
    """The trained encoders frozen, only t changed: the mean loss on fresh training batches for every t,
    the same loss the model was trained with (hard negatives built as in part1_mini_clip.py's train()).
    Also how many pictures per batch share their caption's meaning with another picture in it."""
    scenes = Scenes(torch.device("cpu"))
    g = torch.Generator().manual_seed(seed)
    rows, dups = [], []
    for _ in range(n_batches):
        images, captions_, canonical = scenes.sample(batch, generator=g)
        shuffled = [s for c in captions_ if len(c.split()) > 3
                    for s in shuffled_captions(c) if s is not None and not mentions_held_out(s)]
        neg = model.encode_text(tokenize(shuffled))
        rows.append((model.encode_images(images), model.encode_text(tokenize(captions_)), neg))
        dups.append(sum(canonical.count(c) > 1 for c in canonical))
    ts = np.arange(5.0, 100.01, 0.5)
    losses = np.array([np.mean([float(P1.clip_loss(i, c, torch.tensor(t), n)) for i, c, n in rows]) for t in ts])
    return ts, losses, float(np.mean(dups))


def macs_mini(model):
    """Multiply-accumulates for one picture through the image encoder, by hand."""
    enc = model.image_encoder
    D = enc.pos.shape[-1]
    N = enc.pos.shape[1]
    patch = enc.patchify.kernel_size[0]
    heads = enc.blocks[0].heads
    block = N * D * 3 * D + 2 * N * N * D + N * D * D + 2 * N * D * 4 * D
    assert heads * (D // heads) == D
    return (N - 1) * 3 * patch * patch * D + len(enc.blocks) * block + D * enc.out.out_features


def macs_counted(fn, patch_attention=False):
    """MACs counted by PyTorch. Its counter skips F.scaled_dot_product_attention on the CPU,
    so with patch_attention the attention is written out as plain matrix multiplies."""
    from torch.utils.flop_counter import FlopCounterMode

    def plain(q, k, v, attn_mask=None, **_):
        s = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        if attn_mask is not None:
            s = s.masked_fill(~attn_mask, float("-inf"))
        return s.softmax(-1) @ v

    real = P1.F.scaled_dot_product_attention
    if patch_attention:
        P1.F.scaled_dot_product_attention = plain
    try:
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            fn()
    finally:
        P1.F.scaled_dot_product_attention = real
    return fc.get_total_flops() // 2


# ------------------------------------------------------------------ part 1 figures

def fig_scenes(path, n=12, seed=3):
    images, captions, _ = Scenes(torch.device("cpu")).sample(n, generator=torch.Generator().manual_seed(seed))
    fig, axes = plt.subplots(2, n // 2, figsize=(11.6, 4.7))
    fig.patch.set_facecolor(PAPER_HEX)
    for ax, x, c in zip(axes.flat, images, captions):
        lines = textwrap.wrap(c, 22)
        show_rgb(ax, x, "\n".join([" "] * (2 - len(lines)) + lines), fs=11)   # every title 2 lines tall
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01, wspace=0.08, hspace=0.32)
    return save(fig, path)


def fig_held_out(path):
    fig, ax = canvas(12, 3.5, (-2.2, 10.2), (-0.8, 5.6))
    for r, colour in enumerate(COLOURS):
        y = 4 - r
        ax.text(-0.25, y + 0.45, colour, ha="right", va="center", fontsize=12, color=C_INK)
        for d in range(10):
            held = held_out_colour(d) == r
            ax.add_patch(Rectangle((d + 0.04, y + 0.04), 0.92, 0.82, fc=C_WARM if held else "#dfe6ee",
                                   ec="none"))
            ax.text(d + 0.5, y + 0.45, "never" if held else "seen", ha="center", va="center",
                    fontsize=9.5, color="white" if held else C_GREY)
    for d in range(10):
        ax.text(d + 0.5, 5.15, str(d), ha="center", va="center", fontsize=13, color=C_INK, weight="bold")
    ax.text(5, -0.45, "training: 40 seen pairs.   test: all 50 pairs, including the 10 never seen",
            ha="center", va="center", fontsize=11, color=C_GREY)
    return save(fig, path)


# ------------------------------------------------------------------ tokens: picture and caption

@torch.no_grad()
def check_token_maths(model, x):
    """The two claims of the TOKENS slides, checked on the real model:
    the patch Conv is one Linear applied to every patch, and nn.Embedding is a one-hot
    times its table."""
    enc = model.image_encoder
    p, D = enc.patchify.kernel_size[0], enc.pos.shape[-1]
    g = CANVAS // p
    conv = enc.patchify(x).flatten(2).transpose(1, 2)                          # (B, 64, 128)
    cut = x.unfold(2, p, p).unfold(3, p, p)                                    # (B, 3, 8, 8, p, p)
    cut = cut.permute(0, 2, 3, 1, 4, 5).reshape(len(x), g * g, 3 * p * p)     # patches row by row, flattened
    lin = cut @ enc.patchify.weight.reshape(D, -1).T + enc.patchify.bias
    assert torch.allclose(conv, lin, atol=1e-5), "the patch Conv is not the Linear"
    words = model.text_encoder.words
    ids = tokenize(["a red 7 left of a blue 2", "a red 7"])
    assert torch.allclose(F.one_hot(ids, len(VOCAB)).float() @ words.weight, words(ids)), "Embedding != one-hot"


@torch.no_grad()
def cls_drift(model, images):
    """Average cosine between two pictures' [CLS] token: going in, then after each block."""
    enc = model.image_encoder

    def mean_cos(v):
        v = F.normalize(v, dim=1)
        s = v @ v.T
        return float(s[~torch.eye(len(v), dtype=torch.bool)].mean())

    h = enc.patchify(images).flatten(2).transpose(1, 2)
    h = torch.cat([enc.cls.expand(len(images), -1, -1), h], dim=1) + enc.pos
    out = [mean_cos(h[:, 0])]
    for block in enc.blocks:
        h = block(h)
        out.append(mean_cos(h[:, 0]))
    return out


@torch.no_grad()
def position_maps(model):
    """Three position tables for the 8 x 8 patches: (x, y) coordinates, 2D sin/cos (MAE and the
    DiT paper), and the model's learned table. For each, the middle patch's vector dotted with
    every patch's (what attention sees from positions alone), scaled to 0..1. Also the learned
    table's mean cosine to the 8 neighbours vs to every other patch."""
    enc = model.image_encoder
    g = CANVAS // enc.patchify.kernel_size[0]
    D = enc.pos.shape[-1]
    rr, cc = torch.arange(g * g) // g, torch.arange(g * g) % g
    centre = (g // 2 - 1) * g + g // 2                                         # row 3, col 4

    def sincos(pos, d):
        omega = 1.0 / 10000 ** (torch.arange(d // 2).float() / (d // 2))
        a = pos.float()[:, None] * omega[None]
        return torch.cat([a.sin(), a.cos()], dim=1)

    tables = {"coordinates (x, y)": torch.stack([cc / (g - 1), rr / (g - 1), torch.ones(g * g)], dim=1),
              "sin / cos (fixed)": torch.cat([sincos(cc, D // 2), sincos(rr, D // 2)], dim=1),
              "learned table (ours, trained)": enc.pos[0, 1:].detach()}
    maps = {}
    for name, P in tables.items():
        s = P @ P[centre]
        maps[name] = ((s - s.min()) / (s.max() - s.min())).view(g, g)
    coords_map, sincos_map, _ = maps.values()
    assert coords_map.flatten().argmax() != centre and sincos_map.flatten().argmax() == centre
    learned = F.normalize(tables["learned table (ours, trained)"], dim=1)
    cos = learned @ learned.T
    dist = (rr[:, None] - rr[None]).abs().maximum((cc[:, None] - cc[None]).abs())
    return maps, centre, g, (float(cos[dist == 1].mean()), float(cos[dist > 1].mean()))


def fig_patches(path, image, p):
    """Left: the picture cut into patches, numbered row by row. Middle: the patch with the most
    ink, pixel by pixel. Right: its 3 x p x p numbers in a row, one strip per colour."""
    g = CANVAS // p
    ink = image.amax(dim=0).view(g, p, g, p).sum(dim=(1, 3))
    k = int(ink.flatten().argmax())
    r, c = divmod(k, g)
    patch = image[:, r * p:(r + 1) * p, c * p:(c + 1) * p]
    fig = plt.figure(figsize=(13, 4.3))
    fig.patch.set_facecolor(PAPER_HEX)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.62, 1.5], wspace=0.3)

    a = fig.add_subplot(grid[0])
    a.imshow(image.permute(1, 2, 0).numpy(), extent=(0, CANVAS, CANVAS, 0))
    for t in range(1, g):
        a.axvline(t * p, color="white", lw=0.7, alpha=0.5)
        a.axhline(t * p, color="white", lw=0.7, alpha=0.5)
    for i in range(g):
        for j in range(g):
            a.text(j * p + 0.6, i * p + 0.6, str(i * g + j), fontsize=6.5, color="#bdbdbd", ha="left", va="top")
    a.add_patch(Rectangle((c * p, r * p), p, p, fill=False, ec=C_WARM, lw=2.6))
    a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{CANVAS} x {CANVAS} picture: {g} x {g} = {g * g} patches", fontsize=12.5, color=C_INK)

    b = fig.add_subplot(grid[1])
    b.imshow(patch.permute(1, 2, 0).numpy(), extent=(0, p, p, 0))
    for t in range(1, p):
        b.axvline(t, color="#5a5a5a", lw=0.5)
        b.axhline(t, color="#5a5a5a", lw=0.5)
    b.set_xticks([]); b.set_yticks([])
    for sp in b.spines.values():
        sp.set_color(C_WARM); sp.set_linewidth(2.6)
    b.set_title(f"patch {k}: {p} x {p} pixels, 3 colours", fontsize=12.5, color=C_INK)

    s = fig.add_subplot(grid[2])
    s.set_facecolor(PAPER_HEX)
    s.set_xlim(0, p * p); s.set_ylim(3.05, -0.45)
    for ch, (name, col) in enumerate((("red", "#ff4040"), ("green", "#40ff40"), ("blue", "#4d80ff"))):
        cmap = LinearSegmentedColormap.from_list(name, ["black", col])
        s.imshow(patch[ch].reshape(1, -1).numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto",
                 extent=(0, p * p, ch + 0.75, ch + 0.15))
        s.text(0, ch + 0.1, f"{name}: {p * p} numbers, row by row", ha="left", va="bottom", fontsize=11,
               color=C_INK)
    s.set_xticks([]); s.set_yticks([])
    for sp in s.spines.values():
        sp.set_visible(False)
    s.set_title(f"flattened: 3 x {p * p} = {3 * p * p} numbers", fontsize=12.5, color=C_INK)

    for (A, xa), (B, xb) in (((a, (c * p + p, r * p + p / 2)), (b, (0, p / 2))),
                             ((b, (p, p / 2)), (s, (-0.5, 1.45)))):
        fig.add_artist(ConnectionPatch(xyA=xa, coordsA=A.transData, xyB=xb, coordsB=B.transData,
                                       arrowstyle="-|>", color=C_WARM, lw=1.6, mutation_scale=14))
    return save(fig, path)


def fig_patch_linear(path, p, dim):
    """Left: patch -> flatten -> Linear -> token, and the Conv that does all three. Right: a 2 x 2
    kernel with stride 2 on a 4 x 4 picture, written out: each output is one patch times the kernel."""
    n_in = 3 * p * p
    fig, ax = canvas(13.2, 3.5, (0, 26.4), (0, 7.0))
    y, h = 4.3, 1.5
    stages = [(0.0, 2.5, f"one patch\n3 x {p} x {p}", C_DATA, None),
              (3.2, 2.5, f"flatten\n{n_in} numbers", C_DATA, None),
              (6.4, 3.7, f"Linear {n_in} -> {dim}\nW: {dim} x {n_in}, + b", C_COOL, "the same W for every patch"),
              (10.8, 2.5, f"one token\n{dim} numbers", C_WARM, None)]
    for x, w, label, col, code in stages:
        box(ax, x, y, w, h, label, col, fs=12)
        if code:
            code_label(ax, x + w / 2, y + h + 0.1, code, fs=11)
    for (x, w, *_), (nx, *_) in zip(stages, stages[1:]):
        arrow(ax, (x + w, y + h / 2), (nx, y + h / 2), lw=1.4)
    ax.plot([0.0, 0.0, 13.3, 13.3], [y - 0.3, y - 0.6, y - 0.6, y - 0.3], color=C_GREY, lw=1.2)
    ax.text(6.65, y - 0.85, f"self.patchify = nn.Conv2d(3, {dim}, {p}, stride={p})", ha="center", va="top",
            fontsize=12, color=C_INK, family="monospace")
    ax.text(6.65, y - 1.55, "does all three in one step", ha="center", va="top", fontsize=12, color=C_GREY)

    x0, y0, cs = 14.8, 1.0, 1.05
    fills = ["#f3d9cc", "#d5e1ee", "#e1e8cf", "#eadff0"]
    letters = "abcdefghijklmnop"
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((x0 + j * cs, y0 + (3 - i) * cs), cs, cs, fc=fills[(i // 2) * 2 + j // 2],
                                   ec="white", lw=1.5))
            ax.text(x0 + j * cs + cs / 2, y0 + (3 - i) * cs + cs / 2, letters[i * 4 + j], ha="center", va="center",
                    fontsize=14, color=C_INK)
    for wi in range(2):
        for wj in range(2):
            ax.add_patch(Rectangle((x0 + 2 * wj * cs, y0 + (1 - wi) * 2 * cs), 2 * cs, 2 * cs, fill=False,
                                   ec=C_GREY, lw=1.8))
    ax.text(x0 + 2 * cs, y0 + 4 * cs + 0.35, "kernel 2 x 2, stride 2,\non a 4 x 4 picture", ha="center",
            va="bottom", fontsize=11.5, color=C_INK)
    outs = [("top left", "a b e f"), ("top right", "c d g h"), ("bottom left", "i j m n"), ("bottom right", "k l o p")]
    ex = x0 + 4 * cs + 0.6
    for n, (where, px) in enumerate(outs):
        yy = y0 + 4 * cs - 0.5 - n * 0.95
        ax.add_patch(Rectangle((ex, yy - 0.25), 0.5, 0.5, fc=fills[n], ec="none"))
        q = px.split()
        ax.text(ex + 0.75, yy, f"w1·{q[0]} + w2·{q[1]} + w3·{q[2]} + w4·{q[3]} + bias", ha="left", va="center",
                fontsize=12, color=C_INK)
    ax.text(ex, y0 - 0.45, "each output = one patch's 4 numbers · (w1 w2 w3 w4) + bias:\n"
                           "the same Linear(4 -> 1) on every patch", ha="left", va="top", fontsize=11, color=C_GREY)
    return save(fig, path)


def fig_cls_concat(path, n_patch, dim):
    """The 64 patch tokens, then the same with [CLS] put in front: 65."""
    fig, ax = canvas(13, 2.8, (0, 26), (0, 5.6))
    bw, bh, gap = 1.5, 0.95, 0.2
    names = ["0", "1", "2", "3", "...", str(n_patch - 2), str(n_patch - 1)]

    def row(x, y, with_cls):
        items = (["[CLS]"] if with_cls else []) + names
        for i, lab in enumerate(items):
            xx = x + i * (bw + gap)
            if lab == "...":
                ax.text(xx + bw / 2, y + bh / 2, "...", ha="center", va="center", fontsize=16, color=C_GREY)
            else:
                box(ax, xx, y, bw, bh, "[CLS]" if lab == "[CLS]" else f"patch {lab}",
                    C_WARM if lab == "[CLS]" else C_COOL, fs=11)
        return x + len(items) * (bw + gap)

    yt, yb, xt = 3.7, 0.9, 5.0
    box(ax, 0.6, yt, bw, bh, "[CLS]", C_WARM, fs=11)
    code_label(ax, 0.6 + bw / 2, yt + bh + 0.08, f"self.cls  (1, {dim})", fs=10.5)
    end = row(xt, yt, False)
    ax.text(end + 0.1, yt + bh / 2, f"{n_patch} tokens   ({n_patch}, {dim})", ha="left", va="center",
            fontsize=12.5, color=C_INK)
    end = row(xt - (bw + gap), yb, True)
    ax.text(end + 0.1, yb + bh / 2, f"{n_patch + 1} tokens   ({n_patch + 1}, {dim})", ha="left", va="center",
            fontsize=12.5, color=C_INK, weight="bold")
    arrow(ax, (0.6 + bw / 2, yt), (xt - (bw + gap) + bw / 2, yb + bh), color=C_WARM, lw=1.8)
    ax.text(xt, (yt + yb + bh) / 2, "torch.cat([cls, h], dim=1): one more row, in front", ha="left",
            va="center", fontsize=11.5, color=C_INK, family="monospace")
    ax.text(26, 0.15, f"each box: one token, {dim} numbers", ha="right", va="bottom", fontsize=10.5, color=C_GREY)
    return save(fig, path)


def fig_pos_add(path, n_patch, dim):
    """tokens + position table = what the blocks read, row by row."""
    fig, ax = canvas(13, 3.4, (0, 26), (0.9, 7.7))
    rh, top, step = 0.82, 5.3, 0.97
    mid = top - 2 * step + rh / 2

    def column(x, w, items, colours, title):
        for i, (lab, col) in enumerate(zip(items, colours)):
            y = top - i * step
            if lab == "...":
                ax.text(x + w / 2, y + rh / 2, "...", ha="center", va="center", fontsize=16, color=C_GREY)
            else:
                box(ax, x, y, w, rh, lab, col, fs=11)
        ax.text(x + w / 2, top + rh + 0.2, title, ha="center", va="bottom", fontsize=12, color=C_INK)

    last = n_patch - 1
    for i, seat in enumerate(["seat 0", "seat 1", "seat 2", "", f"seat {n_patch}"]):
        ax.text(1.1, top - i * step + rh / 2, seat, ha="right", va="center", fontsize=10.5, color=C_GREY)
    column(1.3, 4.6, ["[CLS]", "patch 0", "patch 1", "...", f"patch {last}"], [C_WARM] + [C_COOL] * 4,
           f"tokens  ({n_patch + 1}, {dim})\nwhat each patch shows")
    ax.text(6.75, mid, "+", ha="center", va="center", fontsize=30, color=C_INK)
    column(7.6, 4.6, ["pos[0]", "pos[1]", "pos[2]", "...", f"pos[{n_patch}]"], [C_GREY] * 5,
           f"self.pos  ({n_patch + 1}, {dim})\nwhere each seat is")
    ax.text(13.05, mid, "=", ha="center", va="center", fontsize=30, color=C_INK)
    column(13.9, 6.4, ["[CLS] + pos[0]", "patch 0 + pos[1]", "patch 1 + pos[2]", "...",
                       f"patch {last} + pos[{n_patch}]"], ["#3d4a5c"] * 5,
           f"into the blocks  ({n_patch + 1}, {dim})\nboth")
    ax.text(20.8, mid, "added number by number:\nthe shape stays\n"
                       f"({n_patch + 1}, {dim})", ha="left", va="center", fontsize=11.5, color=C_GREY)
    return save(fig, path)


def fig_pos_three(path, maps, centre, g):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.05))
    fig.patch.set_facecolor(PAPER_HEX)
    cr, cc = divmod(centre, g)
    for ax, (name, m) in zip(axes, maps.items()):
        ax.imshow(m.numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.add_patch(Rectangle((cc - 0.5, cr - 0.5), 1, 1, fill=False, ec=C_WARM, lw=2.6))
        r, c = divmod(int(m.flatten().argmax()), g)
        ax.text(c, r, "max", ha="center", va="center", fontsize=8.5, color="white", weight="bold")
        where = "itself" if (r, c) == (cr, cc) else f"row {r}, col {c}"
        ax.set_title(f"{name}\nhighest: {where}", fontsize=11.5, color=C_INK)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_GRID)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.02, wspace=0.12)
    return save(fig, path)


def fig_onehot(path, dim):
    """A 4-word toy: one-hot("a") @ W = row 2 of W."""
    words = VOCAB[:4]
    k = VOCAB.index("a")
    toy = [[.1, .5, .2], [.7, .3, .9], [.4, .8, .6], [.2, .1, .3]]
    fig, ax = canvas(13, 3.1, (0, 26), (0.6, 6.8))
    cw, ch = 1.15, 0.8
    ym = 1.4                                                         # bottom of the matrix
    yo = ym + 2 * ch - ch / 2                                        # the vectors sit at its middle
    xo = 0.6
    for j in range(4):
        hot = j == k
        ax.add_patch(Rectangle((xo + j * cw, yo), cw, ch, fc=C_WARM if hot else "#e9e6e1", ec=PAPER_HEX, lw=2))
        ax.text(xo + j * cw + cw / 2, yo + ch / 2, "1" if hot else "0", ha="center", va="center", fontsize=15,
                color="white" if hot else C_INK)
        ax.text(xo + j * cw + cw / 2, yo + ch + 0.12, words[j], ha="center", va="bottom", fontsize=10,
                color=C_GREY, family="monospace")
    ax.text(xo + 2 * cw, yo + ch + 0.75, f'"{words[k]}" is word {k}: its one-hot', ha="center", va="bottom",
            fontsize=12.5, color=C_INK)
    ax.text(xo + 4 * cw + 0.6, yo + ch / 2, "@", ha="center", va="center", fontsize=22, color=C_INK)
    xm = 9.2
    for i in range(4):
        y = ym + (3 - i) * ch
        for j in range(3):
            hot = i == k
            ax.add_patch(Rectangle((xm + j * cw, y), cw, ch, fc=C_WARM if hot else "#dfe6ee", ec=PAPER_HEX, lw=2))
            ax.text(xm + j * cw + cw / 2, y + ch / 2, f"{toy[i][j]:.1f}", ha="center", va="center", fontsize=14,
                    color="white" if hot else C_INK)
        ax.text(xm - 0.2, y + ch / 2, f"row {i}  {words[i]}", ha="right", va="center", fontsize=10.5,
                color=C_GREY, family="monospace")
    ax.text(xm + 1.5 * cw, ym + 4 * ch + 0.2, "W: one row per word", ha="center", va="bottom", fontsize=12.5,
            color=C_INK)
    ax.text(xm + 3 * cw + 0.6, yo + ch / 2, "=", ha="center", va="center", fontsize=22, color=C_INK)
    xr = xm + 3 * cw + 1.3
    for j in range(3):
        ax.add_patch(Rectangle((xr + j * cw, yo), cw, ch, fc=C_WARM, ec=PAPER_HEX, lw=2))
        ax.text(xr + j * cw + cw / 2, yo + ch / 2, f"{toy[k][j]:.1f}", ha="center", va="center", fontsize=14,
                color="white")
    ax.text(xr + 1.5 * cw, yo + ch + 0.75, f"row {k} of W", ha="center", va="bottom", fontsize=12.5, color=C_INK)
    xt = xr + 3 * cw + 0.9
    ax.text(xt, yo + ch + 0.9, "nn.Embedding skips the multiply\nand reads row k directly.", ha="left", va="top",
            fontsize=12.5, color=C_INK)
    ax.text(xt, yo - 0.15, f"self.words: {len(VOCAB)} rows x {dim}", ha="left", va="top", fontsize=12,
            color=C_INK, family="monospace")
    return save(fig, path)


def fig_text_tokens(path, caption_):
    """token j = E[word j's number] + pos[j], written out for one caption."""
    ids = tokenize([caption_])[0].tolist()
    words = [VOCAB[i] for i in ids]
    fig, ax = canvas(13, 3.7, (-2.9, 13.1), (-0.15, 5.1))
    ax.text(3.1, 4.5, "token j  =", ha="right", va="center", fontsize=18, color=C_INK)
    ax.text(5.0, 4.5, "E[ word j's number ]", ha="center", va="center", fontsize=18, color=C_INK)
    ax.text(7.05, 4.5, "+", ha="center", va="center", fontsize=18, color=C_INK)
    ax.text(8.3, 4.5, "pos[ j ]", ha="center", va="center", fontsize=18, color=C_INK)
    ax.text(5.0, 3.95, "self.words: what it is", ha="center", va="center", fontsize=11.5, color=C_GREY,
            family="monospace")
    ax.text(8.6, 3.95, "self.pos: where it is", ha="center", va="center", fontsize=11.5, color=C_GREY,
            family="monospace")
    step, w = 1.45, 1.3
    rows = {"position j": 3.05, "word": 2.25, "its number": 1.45, "token": 0.6}
    for name, y in rows.items():
        ax.text(-0.25, y, name, ha="right", va="center", fontsize=12.5, color=C_INK)
    for j, (word, i) in enumerate(zip(words, ids)):
        x = j * step
        ax.text(x + w / 2, rows["position j"], str(j), ha="center", va="center", fontsize=13, color=C_INK)
        col = C_DATA if i == PAD else (C_WARM if word == "<cls>" else C_COOL)
        box(ax, x, rows["word"] - 0.28, w, 0.56, word, col, fs=12.5)
        ax.text(x + w / 2, rows["its number"], str(i), ha="center", va="center", fontsize=13, color=C_INK,
                family="monospace")
        ax.text(x + w / 2, rows["token"], f"E[{i}]+p{j}", ha="center", va="center", fontsize=11.5,
                color=C_INK, family="monospace")
        if word == "a":
            ax.add_patch(FancyBboxPatch((x - 0.04, 0.25), w + 0.08, 3.15, boxstyle="round,pad=0.02,rounding_size=0.12",
                                        fill=False, ec=C_WARM, lw=2.2))
    return save(fig, path)


def fig_tokens(path):
    """Top: VOCAB, every entry with its number. Below: two captions as tokenize() returns them."""
    examples = ["a red 7 left of a blue 2", "a red 7"]
    fig, ax = canvas(13, 4.8, (-3.6, 11.2), (-0.4, 5.3))
    step, bw, yv = 0.625, 0.58, 4.0
    ax.text(-3.5, yv + 0.75, f"VOCAB (common.py): {len(VOCAB)} entries. A word's number is its place in the list.",
            ha="left", va="bottom", fontsize=12.5, color=C_INK)
    for i, word in enumerate(VOCAB):
        col = C_DATA if i == PAD else (C_WARM if word == "<cls>" else C_COOL)
        box(ax, -3.5 + i * step, yv, bw, 0.55, word, col, fs=8.5)
        ax.text(-3.5 + i * step + bw / 2, yv - 0.2, str(i), ha="center", va="center", fontsize=10, color=C_INK,
                family="monospace")
    for row, caption_ in enumerate(examples):
        y = 2.0 - 1.85 * row
        ids = tokenize([caption_])[0].tolist()
        ax.text(-0.25, y + 0.55, f'"{caption_}"', ha="right", va="center", fontsize=15, color=C_INK)
        for j, i in enumerate(ids):
            word = VOCAB[i]
            col = C_DATA if i == PAD else (C_WARM if word == "<cls>" else C_COOL)
            box(ax, j * 1.05, y + 0.3, 0.95, 0.55, word, col, fs=13.5)
            ax.text(j * 1.05 + 0.475, y + 0.06, str(i), ha="center", va="center", fontsize=14,
                    color=C_INK, family="monospace")
        ax.text(len(ids) * 1.05 + 0.1, y + 0.08, f"= {len(ids)} numbers", ha="left", va="center", fontsize=13,
                color=C_GREY)
        ax.text(-0.25, y + 0.06, "its number", ha="right", va="center", fontsize=12, color=C_GREY)
    return save(fig, path)


def fig_model_map(path, img_shapes, txt_shapes, example):
    """Steps 1 to 7, both sides, every shape from a real forward pass."""
    fig, ax = canvas(13.4, 4.5, (0, 13.4), (-0.2, 4.5))
    s = lambda t: " x ".join(map(str, t))
    D, out = img_shapes["cls"][1], img_shapes["out"][0]
    n_img, n_txt = img_shapes["cls"][0], txt_shapes["words"][0]
    bh, yi, yt = 0.95, 2.85, 0.45
    cols = [(1.45, 1.35), (3.05, 1.75), (5.05, 1.4), (6.7, 1.3), (8.25, 1.15)]          # steps 1 to 5
    rows = [(yi, f"picture\n{s(img_shapes['input'])}",
             [f"tokens\n{n_img} x {D}", f"4 x Block\n{n_img} x {D}", f"LN, keep\ntoken 0: {D}",
              f"Linear\n{D} -> {out}", f"/ length\n{out}"]),
            (yt, f"caption\n\"{example}\"",
             [f"tokens\n{n_txt} x {D}", f"4 x Block\n{n_txt} x {D}, pads off", f"LN, keep\ntoken 0: {D}",
              f"Linear\n{D} -> {out}", f"/ length\n{out}"])]
    for y, first, labels in rows:
        box(ax, 0.0, y, 1.2, bh, first, C_DATA, fs=11)
        arrow(ax, (1.2, y + bh / 2), (cols[0][0], y + bh / 2), lw=1.3)
        for k, ((x, w), label) in enumerate(zip(cols, labels)):
            box(ax, x, y, w, bh, label, "#3d4a5c" if k == 1 else (C_DATA if k == 4 else C_COOL), fs=12.5)
            if k < 4:
                arrow(ax, (x + w, y + bh / 2), (cols[k + 1][0], y + bh / 2), lw=1.3)
    for k, (x, w) in enumerate(cols):
        ax.text(x + w / 2, yi + bh + 0.1, f"step {k + 1}", ha="center", va="bottom", fontsize=13.5,
                color=C_WARM, weight="bold")
    mid = (yi + yt + bh) / 2
    dx = 10.15
    ax.add_patch(plt.Circle((dx, mid), 0.42, color=C_WARM))
    ax.text(dx, mid, "dot\nproduct", ha="center", va="center", fontsize=11.5, color="white")
    ax.text(dx, mid + 0.52, "step 6", ha="center", va="bottom", fontsize=13.5, color=C_WARM, weight="bold")
    end5 = cols[4][0] + cols[4][1]
    arrow(ax, (end5, yi + bh / 2), (dx - 0.2, mid + 0.37), lw=1.3)
    arrow(ax, (end5, yt + bh / 2), (dx - 0.2, mid - 0.37), lw=1.3)
    ax.text(dx, mid - 0.55, "score", ha="center", va="top", fontsize=12.5, color=C_GREY)
    box(ax, 11.25, mid - 0.62, 2.1, 1.24, "a batch: B x B\nscores ->\ncross-entropy", C_WARM, fs=12.5)
    ax.text(12.3, mid + 0.7, "step 7 (training)", ha="center", va="bottom", fontsize=13.5, color=C_WARM,
            weight="bold")
    arrow(ax, (dx + 0.42, mid), (11.25, mid), lw=1.3)
    ax.plot([0.0, 9.5], [mid, mid], color=C_GRID, lw=1.2, ls="--")
    ax.text(4.75, mid + 0.06, "no attention across this line: the two sides never read each other",
            ha="center", va="bottom", fontsize=12, color=C_GREY)
    ax.text(0.0, yi + bh + 0.55, "image encoder", fontsize=13.5, color=C_INK, weight="bold")
    ax.text(0.0, yt - 0.12, "text encoder", fontsize=13.5, color=C_INK, weight="bold", va="top")
    return save(fig, path)


def fig_io(path, picture, scored, digit, digit_scores, own_digit):
    """Left: one picture against a few captions. Right: one plain MNIST digit against "a white 0".."a white 9".
    scored: [(caption, tag, score, is_own)] for the left; digit_scores: 10 scores."""
    fig = plt.figure(figsize=(13, 3.5))
    fig.patch.set_facecolor(PAPER_HEX)
    panels = [(0.0, 0.33, picture, [(f"{c}\n{t}" if t else c, v, own) for c, t, v, own in scored],
               "one picture, 6 captions"),
              (0.56, 0.77, digit, [(f"a white {d}", float(v), d == own_digit) for d, v in enumerate(digit_scores)],
               "one picture, 10 captions")]
    for x_img, x_bar, img, bars, title in panels:
        a = fig.add_axes([x_img, 0.1, 0.12, 0.72])
        show_rgb(a, img)
        b = fig.add_axes([x_bar, 0.1, 0.18, 0.72])
        b.set_facecolor(PAPER_HEX)
        y = np.arange(len(bars))[::-1]
        vals = [v for _, v, _ in bars]
        b.barh(y, vals, color=[C_WARM if own else C_COOL for _, _, own in bars], height=0.65)
        b.set_yticks(y, [lab for lab, _, _ in bars], fontsize=9.5 if len(bars) > 6 else 10)
        for yy, v in zip(y, vals):
            b.text(max(v, 0) + 0.02, yy, f"{v:.2f}", va="center", fontsize=10, color=C_INK)
        b.set_xlim(min(0.0, min(vals)) - 0.05, 1.15)
        b.axvline(0, color=C_GREY, lw=0.8)
        b.set_xticks([])
        b.tick_params(length=0)
        for sp in b.spines.values():
            sp.set_visible(False)
        fig.text(x_img, 0.9, title, fontsize=12, color=C_INK, weight="bold")
    fig.text(0.56 - 0.02, 0.02, "orange: the right caption.  bars: the score.", fontsize=10, color=C_GREY,
             ha="right")
    return save(fig, path)


def fig_scale(path, runs, ts, losses, final):
    """Left: t after every epoch, per run. Right: the loss against t with the trained encoders frozen."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    fig.patch.set_facecolor(PAPER_HEX)
    for name, values, col, ls in runs:
        axes[0].plot(range(1, len(values) + 1), values, color=col, ls=ls, lw=2.2, label=name)
    style(axes[0], "epoch", "t")
    axes[0].legend(frameon=False, fontsize=10.5)
    axes[0].set_ylim(0, None)
    best = ts[int(np.argmin(losses))]
    axes[1].plot(ts, losses, color=C_COOL, lw=2.2)
    axes[1].axvline(final, color=C_WARM, lw=1.6, ls="--")
    axes[1].text(final + 1.5, losses.max() * 0.97, f"t after training: {final:.1f}", color=C_WARM, fontsize=11,
                 va="top")
    axes[1].plot([best], [losses.min()], "o", color=C_INK, ms=6)
    axes[1].text(best + 3, losses.min() - 0.05, f"lowest: t = {best:.1f}", ha="left", va="top", fontsize=11,
                 color=C_INK)
    style(axes[1], "t (encoders frozen)", "loss")
    axes[1].set_ylim(losses.min() - 0.2, min(losses.max(), losses.min() + 1.6))
    fig.tight_layout(w_pad=3)
    return save(fig, path)


def fig_bxb(path, images, captions_, sims, row=0):
    """The B x B table as the code has it: row i = picture i, column j = caption j. One row outlined."""
    n = len(captions_)
    fig, ax = plt.subplots(figsize=(1.25 * n + 1.3, 1.25 * n + 1.1))
    fig.patch.set_facecolor(PAPER_HEX)
    ax.set_facecolor(PAPER_HEX)
    ax.imshow(sims, cmap="Blues", vmin=-0.3, vmax=1.0, extent=(-0.5, n - 0.5, n - 0.5, -0.5))
    for i in range(n):
        ax.imshow(images[i].permute(1, 2, 0).numpy(), extent=(-1.42, -0.58, i + 0.42, i - 0.42))
        ax.text(i, -0.58, "\n".join(textwrap.wrap(captions_[i], 11)), ha="center", va="bottom", fontsize=9.5,
                color=C_INK)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{sims[i, j]:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if sims[i, j] > 0.55 else C_INK, weight="bold" if i == j else None)
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=C_WARM, lw=2.5))
    ax.add_patch(Rectangle((-1.48, row - 0.5), n + 0.96, 1, fill=False, ec=C_INK, lw=1.6, ls="--"))
    ax.set_xlim(-1.5, n - 0.45)
    ax.set_ylim(n - 0.45, -1.75)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return save(fig, path)


def fig_block(path, n_img, n_txt, dim, depth):
    """One block (LN -> attention -> + -> LN -> MLP -> +), with code names."""
    fig, ax = canvas(13, 2.9, (0, 16), (-0.75, 2.9))
    y, h = 0.6, 0.95
    stages = [(0.0, 1.7, f"tokens\n{n_img} x {dim} (picture)\n{n_txt} x {dim} (caption)", C_DATA, None),
              (2.2, 1.0, "LN", C_COOL, "norm1"),
              (3.7, 1.9, "attention", C_COOL, "qkv ... proj"),
              (6.7, 1.0, "LN", C_COOL, "norm2"),
              (8.2, 2.6, f"MLP, each token\n{dim} -> {4 * dim} -> {dim}", C_COOL, "mlp"),
              (14.3, 1.65, "out\nsame shape", C_DATA, None)]
    for x, w, label, col, code in stages:
        box(ax, x, y, w, h, label, col, fs=10.5 if code is None else 12.5)
        if code:
            code_label(ax, x + w / 2, y + h + 0.05, code, fs=11)
    mid = y + h / 2
    for cx, start in ((6.15, 1.95), (11.3, 6.4)):            # (+ circle, where its residual starts)
        ax.add_patch(plt.Circle((cx, mid), 0.28, color=C_GREY))
        ax.text(cx, mid, "+", ha="center", va="center", fontsize=17, color="white")
        ax.plot([start, start, cx], [mid, y + h + 0.6, y + h + 0.6], color=C_GREY, lw=1.3)
        arrow(ax, (cx, y + h + 0.6), (cx, mid + 0.28), lw=1.3)
    arrow(ax, (1.7, mid), (2.2, mid)); arrow(ax, (3.2, mid), (3.7, mid))
    arrow(ax, (5.6, mid), (5.87, mid)); arrow(ax, (6.43, mid), (6.7, mid))
    arrow(ax, (7.7, mid), (8.2, mid)); arrow(ax, (10.8, mid), (11.02, mid))
    arrow(ax, (11.58, mid), (14.3, mid))
    ax.text(12.9, mid + 0.12, f"repeat: {depth} blocks", ha="center", va="bottom", fontsize=11.5, color=C_GREY)
    ax.text(4.65, y - 0.12, "tokens exchange information", ha="center", va="top", fontsize=11, color=C_GREY)
    ax.text(4.65, y - 0.45, "keep: pads switched off (caption only)", ha="center", va="top", fontsize=11,
            color=C_WARM)
    ax.text(9.5, y - 0.12, "each token on its own", ha="center", va="top", fontsize=11, color=C_GREY)
    return save(fig, path)


def fig_keep_project(path, n_img, n_txt, dim, out_dim, caption_):
    """Steps 3 and 4, both sides: keep token 0, LN, then the Linear, with code names."""
    words = [VOCAB[i] for i in tokenize([caption_])[0].tolist()]
    assert len(words) == n_txt
    fig, ax = canvas(12, 2.75, (0, 24), (0.2, 5.7))
    bw, bh, step = 1.4, 0.95, 1.55
    xl, wl, xp, wp, xo, wo = 14.6, 1.5, 16.7, 2.6, 19.9, 2.6             # LN, Linear, the output
    rows = [(4.1, "image encoder", ["[CLS]", "patch 0", "patch 1", "...", f"patch {n_img - 2}"], n_img),
            (1.2, "text encoder", words, n_txt)]
    for y, name, items, n in rows:
        ax.text(0, y + bh + 0.2, f"{name}, after the blocks: {n} tokens, {dim} numbers each", ha="left",
                va="bottom", fontsize=13, color=C_INK)
        for i, lab in enumerate(items):
            if lab == "...":
                ax.text(i * step + bw / 2, y + bh / 2, "...", ha="center", va="center", fontsize=16, color=C_GREY)
            elif i == 0:
                box(ax, 0, y, bw, bh, lab, C_WARM, fs=12)
            else:
                box(ax, i * step, y, bw, bh, lab, C_DATA, fs=12, tc=C_INK, alpha=0.35)
        yl = y - 0.45                                                   # token 0 goes under the row to LN
        ax.plot([bw / 2, bw / 2, xl + wl / 2], [y, yl, yl], color=C_WARM, lw=1.8)
        arrow(ax, (xl + wl / 2, yl), (xl + wl / 2, y), color=C_WARM, lw=1.8)
        ax.text(bw / 2 + 0.3, yl - 0.1, f"keep token 0, h[:, 0]; the other {n - 1} are dropped", ha="left",
                va="top", fontsize=12, color=C_WARM)
        box(ax, xl, y, wl, bh, "LN", C_COOL, fs=13)
        box(ax, xp, y, wp, bh, f"Linear\n{dim} -> {out_dim}", C_COOL, fs=13)
        box(ax, xo, y, wo, bh, f"{out_dim} numbers", C_DATA, fs=13)
        arrow(ax, (xl + wl, y + bh / 2), (xp, y + bh / 2), lw=1.3)
        arrow(ax, (xp + wp, y + bh / 2), (xo, y + bh / 2), lw=1.3)
        code_label(ax, xl + wl / 2, y + bh + 0.05, "self.norm", fs=11.5)
        code_label(ax, xp + wp / 2, y + bh + 0.05, "self.out", fs=11.5)
        ax.text(xo + wo + 0.15, y + bh / 2, "to\nstep 5", ha="left", va="center", fontsize=12, color=C_GREY)
    return save(fig, path)


def fig_cls_attention(path, model, images, blocks):
    """Row 1: the pictures. Then one row per block: how much [CLS] reads from each patch (heads averaged)."""
    weights = image_attention(model, images)
    n = len(images)
    fig, axes = plt.subplots(1 + len(blocks), n, figsize=(2.0 * n, 2.15 * (1 + len(blocks))))
    fig.patch.set_facecolor(PAPER_HEX)
    for j in range(n):
        show_rgb(axes[0, j], images[j])
    axes[0, 0].set_ylabel("picture", fontsize=11)
    for r, block_no in enumerate(blocks, 1):
        w = weights[block_no]                                     # (B, heads, 65, 65)
        cls_row = w[:, :, 0, 1:].mean(dim=1)                      # (B, 64): [CLS] -> each patch
        g = int(cls_row.shape[1] ** 0.5)
        for j in range(n):
            heat = F.interpolate(cls_row[j].view(1, 1, g, g), size=(CANVAS, CANVAS), mode="nearest")[0, 0]
            ax = axes[r, j]
            ax.imshow(images[j].permute(1, 2, 0).numpy() * 0.35)
            ax.imshow(heat.numpy(), cmap="magma", alpha=0.75, vmin=0, vmax=float(cls_row[j].max()))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[r, 0].set_ylabel(f"block {block_no + 1}", fontsize=11)
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    return save(fig, path)


@torch.no_grad()
def cls_on_ink(model, images, threshold=0.1):
    """Per block: (share of patches with any ink, share of [CLS]'s attention that goes to them),
    averaged over the pictures. [CLS]'s attention to itself counts as not-ink."""
    ink = images.amax(dim=1)                                      # (B, 64, 64)
    p = model.image_encoder.patchify.kernel_size[0]
    B = len(images)
    ink = ink.view(B, CANVAS // p, p, CANVAS // p, p).amax(dim=(2, 4)).flatten(1) > threshold   # (B, 64)
    out = []
    for w in image_attention(model, images):
        cls_row = w[:, :, 0, 1:].mean(dim=1)                      # (B, 64)
        out.append((ink.float().mean().item(), (cls_row * ink).sum(dim=1).mean().item()))
    return out


def fig_training(path, logs):
    """(name, log, colour, linestyle) -> loss, batch accuracy, zero-shot MNIST against epoch."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    fig.patch.set_facecolor(PAPER_HEX)
    for name, log, col, ls, lw in logs:
        axes[0].plot(log["epoch"], log["loss"], color=col, ls=ls, lw=lw, label=name)
        axes[1].plot(log["epoch"], [100 * a for a in log["batch_accuracy"]], color=col, ls=ls, lw=lw)
        axes[2].plot(log["epoch"], [100 * a for a in log["zero_shot_mnist"]], color=col, ls=ls, lw=lw)
    style(axes[0], "epoch", "training loss")
    style(axes[1], "epoch", "right caption picked in batch (%)")
    style(axes[2], "epoch", "zero-shot MNIST (%)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=2)
    return save(fig, path)


def fig_scene_search(path, model, images, canonical, queries, k=8):
    """Each query's k best test pictures. Returns the png and, per query, a list of
    'right' / 'same words' (the query's words in another order) / 'other' for the k answers."""
    with torch.no_grad():
        img = P1.embed_images(model, images)
        txt = model.encode_text(tokenize(queries))
    fig, axes = plt.subplots(len(queries), k + 1, figsize=(11.6, 1.2 * len(queries) + 0.1),
                             gridspec_kw={"width_ratios": [2.4] + [1] * k})
    fig.patch.set_facecolor(PAPER_HEX)
    kinds = []
    for r, q in enumerate(queries):
        axes[r, 0].axis("off")
        held = " (never seen in training)" if mentions_held_out(q) else ""
        axes[r, 0].text(1.0, 0.5, "\n".join(textwrap.wrap(f'"{q}"' + held, 22)), ha="right", va="center",
                        fontsize=11, color=C_INK, transform=axes[r, 0].transAxes)
        best = (txt[r] @ img.T).topk(k).indices.tolist()
        row = ["right" if canonical[i] == q else
               "same words" if sorted(canonical[i].split()) == sorted(q.split()) else "other" for i in best]
        kinds.append(row)
        for c, (i, kind) in enumerate(zip(best, row), 1):
            show_rgb(axes[r, c], images[i], {"right": "right", "same words": "order", "other": "wrong"}[kind],
                     fs=9.5, color="#2e7d32" if kind == "right" else C_WARM)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.0, wspace=0.08, hspace=0.28)
    return save(fig, path), kinds


def batch_hard_negative_rate(batches=200, batch=256, seed=0):
    """How often does a training batch contain, for a two-digit caption, a caption with
    exactly the same words that means a different picture?"""
    scenes = Scenes(torch.device("cpu"))
    g = torch.Generator().manual_seed(seed)
    found = total = 0
    for _ in range(batches):
        _, captions_, canonical = scenes.sample(batch, generator=g)
        bags = {}
        for c, k in zip(captions_, canonical):
            bags.setdefault(tuple(sorted(c.split())), set()).add(k)
        for c, k in zip(captions_, canonical):
            if split_caption(k)[1] is None:
                continue
            total += 1
            found += len(bags[tuple(sorted(c.split()))] - {k}) > 0
    return found / total


# ------------------------------------------------------------------ part 2 figures

def fig_search_flow(path, n_photos):
    fig, ax = canvas(13, 3.6, (0, 13), (0, 3.6))
    bh = 0.9
    box(ax, 0.0, 2.2, 1.9, bh, f"{n_photos:,} photos", C_DATA, fs=10.5)
    box(ax, 2.4, 2.2, 2.3, bh, "CLIP image encoder\n(once per photo)", C_COOL, fs=10.5)
    box(ax, 5.2, 2.2, 2.5, bh, f"{n_photos:,} x 512 numbers\nsaved to disk", C_DATA, fs=10.5)
    box(ax, 0.0, 0.45, 1.9, bh, '"a dog sleeping\non a sofa"', C_DATA, fs=10.5)
    box(ax, 2.4, 0.45, 2.3, bh, "CLIP text encoder\n(every search)", C_COOL, fs=10.5)
    box(ax, 5.2, 0.45, 2.5, bh, "1 x 512 numbers", C_DATA, fs=10.5)
    box(ax, 8.4, 1.32, 2.3, bh, f"(1 x 512) @ (512 x {n_photos:,})\n= {n_photos:,} scores", C_WARM, fs=10.5)
    box(ax, 11.2, 1.32, 1.75, bh, "highest 8\n= the answer", C_WARM, fs=10.5)
    for y in (2.2 + bh / 2, 0.45 + bh / 2):
        arrow(ax, (1.9, y), (2.4, y)); arrow(ax, (4.7, y), (5.2, y))
    arrow(ax, (7.7, 2.2 + bh / 2), (8.4, 1.32 + bh * 0.75))
    arrow(ax, (7.7, 0.45 + bh / 2), (8.4, 1.32 + bh * 0.25))
    arrow(ax, (10.7, 1.32 + bh / 2), (11.2, 1.32 + bh / 2))
    ax.text(3.55, 3.3, "step 1: slow, done once", ha="center", fontsize=10.5, color=C_GREY)
    ax.text(3.55, 0.12, "step 2: one sentence, milliseconds", ha="center", fontsize=10.5, color=C_GREY)
    ax.text(9.55, 2.45, "step 3: one matrix multiply", ha="center", fontsize=10.5, color=C_GREY)
    return save(fig, path)


def fig_photos(path, folder, files, scores, k, rows=1, marks=None):
    best = scores.topk(k)
    cols = k // rows
    fig, axes = plt.subplots(rows, cols, figsize=(11.6, 2.75 * rows))
    fig.patch.set_facecolor(PAPER_HEX)
    from PIL import Image
    for n, (ax, s, i) in enumerate(zip(np.atleast_1d(axes).flat, best.values.tolist(), best.indices.tolist())):
        photo = Image.open(os.path.join(folder, files[i])).convert("RGB")
        photo.thumbnail((640, 640))
        title, color = f"#{n + 1}   score {s:.3f}", C_INK
        if marks is not None:
            title += "   " + marks(files[i])[0]
            color = marks(files[i])[1]
        show_rgb(ax, np.asarray(photo), title, fs=11, color=color)
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    return save(fig, path)


def fig_video(path, video, times, scores, picked, clock, frame_at):
    fig = plt.figure(figsize=(13, 5.3))
    fig.patch.set_facecolor(PAPER_HEX)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85], hspace=0.35, wspace=0.05)
    for n, i in enumerate(picked[:3]):
        show_rgb(fig.add_subplot(grid[0, n]), frame_at(video, times[i]),
                 f"#{n + 1}   at {clock(times[i])}   score {scores[i]:.3f}", fs=11)
    ax = fig.add_subplot(grid[1, :])
    ax.plot(times, scores.numpy(), lw=0.9, color=C_COOL)
    groups = []                                       # picks within 30 s of each other share one label
    for n, i in enumerate(picked[:3]):
        ax.plot(times[i], scores[i], "o", color=C_WARM)
        near = next((g for g in groups if abs(times[i] - times[g[0][1]]) < 30), None)
        near.append((n, i)) if near else groups.append([(n, i)])
    for g in groups:
        top = max(g, key=lambda p: float(scores[p[1]]))[1]
        label = " ".join(f"#{n + 1}" for n, i in sorted(g, key=lambda p: times[p[1]]))   # left to right
        ax.annotate(label, (times[top], scores[top]), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9.5, color=C_WARM)
    ticks = list(range(0, int(times[-1]) + 1, 60))
    ax.set_xticks(ticks, [clock(t) for t in ticks])
    ax.set_xlim(0, times[-1])
    style(ax, "time in the film", "score")
    return save(fig, path)


# ------------------------------------------------------------------ deck

def tokens_section(prs, tmp, model, fresh, img_shapes, txt_shapes):
    """How a picture, and then a caption, becomes tokens: rows of numbers the blocks can read."""
    s3 = lambda t: "(" + ", ".join(map(str, t)) + ")"
    enc = fresh.image_encoder
    p = enc.patchify.kernel_size[0]
    g = CANVAS // p
    n_patch, n_in = g * g, 3 * p * p
    dim = img_shapes["cls"][1]
    trained = model if model is not None else fresh
    check_token_maths(trained, test_scenes(torch.device("cpu"), n=4, seed=9)[0])

    # ------------------------------------------------ picture
    section_slide(prs, "PART 1", "An image to a token")
    pool, _, meaning = test_scenes(torch.device("cpu"), n=60, seed=3)
    pic = pool[next(i for i, m in enumerate(meaning)                                # two digits, both in colour
                    if " left of " in m and "white" not in m)]
    picture_and_bullets(prs, "PICTURE TO TOKENS", f"Cut the picture into {n_patch} patches",
                        fig_patches(os.path.join(tmp, "patches.png"), pic, p), Inches(3.1), [
        f"A patch is {p} x {p} pixels in 3 colours: {n_in} numbers. {CANVAS} / {p} = {g} patches a side, "
        f"{n_patch} in all, numbered row by row.",
        "Each patch will become one token. Week 5's transformer did the same with 2 x 2 patches of a "
        "32 x 32 picture: 256 tokens.",
    ], size=16, img_top=Inches(1.8))

    picture_and_bullets(prs, "PICTURE TO TOKENS", f"One patch, one token: a Linear({n_in} -> {dim})",
                        fig_patch_linear(os.path.join(tmp, "patch_linear.png"), p, dim), Inches(3.0), [
        f"Every patch is multiplied by the same W: {dim} x {n_in} = {dim * n_in:,} numbers, plus {dim} biases.",
        f"In code it is one Conv2d with kernel = stride = {p}. Its windows tile the picture with no overlap, so each "
        "window is exactly one patch and the conv IS this Linear (right: the same thing on a 4 x 4 picture). "
        "Checked on the real model when this deck is built: the same numbers.",
        f".flatten(2).transpose(1, 2) then turns {s3(img_shapes['patchify'])} into {s3(img_shapes['tokens'])}: "
        f"{n_patch} tokens of {dim} numbers.",
    ], size=15, img_top=Inches(1.8))

    mlp_w, patch_w, conv3_w = 3 * CANVAS * CANVAS * dim, n_in * dim, 3 * 3 * 3 * dim
    assert mlp_w == n_patch * patch_w
    s = blank(prs)
    header(s, "PICTURE TO TOKENS", "Encoding layer comparison")
    end = table_block(s, Inches(1.95),
                      ["first layer, on our 3 x 64 x 64 pictures", "each output looks at", "the same weights everywhere?",
                       "weights", "gives"], [
        [f"week 2's MLP: Linear({3 * CANVAS * CANVAS:,} -> {dim})", "the whole picture",
         "no: its own weights for every pixel place", f"{mlp_w:,}", "1 vector"],
        [(f"patchify: Linear({n_in} -> {dim})",), (f"one {p} x {p} patch",), (f"yes: one W for all {n_patch} patches",),
         (f"{patch_w:,}",), (f"{n_patch} tokens",)],
        [f"a week 3 conv: Conv2d(3, {dim}, 3)", "a 3 x 3 window", "yes: one kernel for every place",
         f"{conv3_w:,}", f"one per place"],
    ], widths=[2.6, 1.4, 2.2, 0.95, 1.1], size=13.5, row_h=0.62, head_size=12, mono=False)
    bullets(s, [
        f"{mlp_w:,} = {n_patch} x {patch_w:,}. The MLP has a different patch-Linear for each of the {n_patch} "
        f"places and adds their outputs into one vector. patchify has one, shared, and keeps the {n_patch} "
        "results apart.",
        "Week 3: the MLP's weights are tied to places, so a 7 moved a few pixels was a new pattern to it and its "
        "accuracy collapsed. A conv uses one kernel everywhere. patchify shares too, so it sits on the CNN side.",
        (f"Inside one patch it is MLP-like: each of the {p * p} pixel places has its own weights. Between "
         "patches it is a convolution. (Weights: biases not counted.)", "note"),
    ], top=Emu(int(end) + Inches(0.2)), size=15)

    drift = cls_drift(trained, test_scenes(torch.device("cpu"), n=200, seed=8)[0]) if model is not None else None
    drift_line = (f"Going in, every picture's [CLS] is the same: average cosine between two pictures "
                  f"{drift[0]:.2f}. After blocks 1 to {len(drift) - 1}: "
                  + ", ".join(f"{c:.2f}" for c in drift[1:]) + " (trained model, 200 test pictures). Each "
                  "picture gives [CLS] different things to read.") if drift else \
        "Going in, every picture's [CLS] is the same; what it reads makes it differ (run part1_mini_clip.py to measure)."
    picture_and_bullets(prs, "PICTURE TO TOKENS", "[CLS]: an empty seat, put in front",
                        fig_cls_concat(os.path.join(tmp, "cls_cat.png"), n_patch, dim), Inches(2.4), [
        f"[CLS] is {dim} learned numbers (self.cls), starting at 0. It is not a patch and has no pixels. Every "
        "picture gets the same one.",
        f"Why: a transformer gives back as many tokens as it is given ({n_patch + 1}), but a picture needs ONE "
        "vector. Attention lets [CLS] read from every patch; after the last block we keep only its output, h[:, 0].",
        drift_line,
        (f"Other ViTs average the {n_patch} outputs instead (mean pooling); CLIP keeps [CLS]. What it reads "
         "after training: next slide.", "note"),
    ], size=15, img_top=Inches(1.8))

    if model is not None:
        cls_images, _, _ = test_scenes(torch.device("cpu"), n=5, seed=4)
        last = len(model.image_encoder.blocks) - 1
        ink = cls_on_ink(model, test_scenes(torch.device("cpu"), n=1000, seed=6)[0])
        s = blank(prs)
        header(s, "PICTURE TO TOKENS", "[CLS] after training: it reads the digits")
        pic = s.shapes.add_picture(fig_cls_attention(os.path.join(tmp, "cls.png"), model, cls_images, [0, last]),
                                   M, Inches(1.8), height=Inches(4.95))
        right = int(pic.left) + int(pic.width) + Inches(0.35)
        bullets(s, [
            "Every block, [CLS] asks all the patches and takes a weighted average (attention).",
            "Bright = [CLS] reads a lot from that patch (trained model, heads averaged).",
            f"Only {pct(ink[0][0], 0)} of patches have any ink. The share of [CLS]'s attention they get, "
            "block by block: " + ", ".join(pct(share, 0) for _, share in ink) + " (1,000 test pictures). "
            "Nobody told it where the digits are.",
        ], top=Inches(1.85), size=15, left=Emu(right), width=Emu(int(W) - right - Inches(0.6)))
    else:
        not_run_slide(prs, "PICTURE TO TOKENS", "[CLS] after training: it reads the digits",
                      ["python part1_mini_clip.py"], "The trained model")

    picture_and_bullets(prs, "PICTURE TO TOKENS", "The position table: added to every token",
                        fig_pos_add(os.path.join(tmp, "pos_add.png"), n_patch, dim), Inches(2.75), [
        f"Attention compares contents only: shuffle the {n_patch + 1} tokens and its outputs come back shuffled the "
        "same way. The model cannot know where a patch was unless the token itself says so.",
        f"The position table (self.pos) has one row per seat: [CLS], then patches 0 to {n_patch - 1} row by row. "
        "It is learned, starting small (std 0.02), and the same table is added to every picture.",
        "Each token = what its patch shows + where the patch is.",
    ], size=15, img_top=Inches(1.8))

    maps, centre, gg, (near, rest) = position_maps(trained)
    s = blank(prs)
    header(s, "PICTURE TO TOKENS", "Three ways to make a position table")
    picture(s, fig_pos_three(os.path.join(tmp, "pos_three.png"), maps, centre, gg), top=Inches(1.7),
            height=Inches(2.35))
    end = table_block(s, Inches(4.1), ["", "coordinates (x, y)", "sin / cos (fixed)", "learned table (ours)"], [
        ["made of", "2 numbers; a Linear turns them into 128",
         "a formula: sines and cosines at many frequencies, half for x, half for y",
         f"{n_patch + 1} x {dim} = {(n_patch + 1) * dim:,} numbers, all learned"],
        ["nearby alike?", "no: a tilted plane, highest at an edge, never peaked around the patch",
         "built in: the score depends only on the distance",
         f"learned, roughly: cosine to neighbours {near:.2f}, to the rest {rest:.2f}"],
        ["bigger picture", "compute the new rows", "compute the new rows", "no rows for new seats: interpolate"],
        ["used by", "rarely", "the first Transformer (1D); MAE and the DiT paper (2D)", "ViT, CLIP, and us"],
    ], widths=[1.05, 2.0, 2.0, 2.0], size=12, row_h=0.47, head_size=12, mono=False)
    text(s, M, Emu(int(end) + Inches(0.05)), W - 2 * M, Inches(0.7), [(
        f"Maps: the middle patch's position vector (orange box, row {centre // gg}, col {centre % gg}) dotted with "
        "every patch's: what attention sees from positions alone, scaled 0 to 1. Whatever Linear turns (x, y) into "
        "128 numbers, this map stays a tilted plane. ViT tried several kinds and found them about equal, so it kept "
        "the simplest. Week 5's timestep_embedding is this sin/cos, used on t (week 5's code learns its position "
        "table).", 12, False, MUTED, SANS)], spacing=1.05)

    # ------------------------------------------------ caption
    red, green, blue = (VOCAB.index(c) for c in ("red", "green", "blue"))
    assert green - red == blue - green == 1
    nine = VOCAB.index("9")
    section_slide(prs, "PART 1", "A sentence to a token")
    picture_and_bullets(prs, "TEXT TO TOKENS", "Words -> numbers: VOCAB",
                        fig_tokens(os.path.join(tmp, "tokens.png")), Inches(3.3), [
        f"VOCAB is a plain Python list: {len(VOCAB) - 2} words and 2 special tokens. Nothing in it is learned.",
        f"The numbers are names, not amounts: red = {red} and green = {green} does not make red and green alike, "
        "or green bigger.",
        f"<cls> goes first. <pad> fills every caption up to {MAX_LEN} numbers, so a batch of captions is one tensor.",
        ("A word not in the list is an error. Real tokenizers cut text into word pieces so they can spell any "
         f"word; CLIP's has 49,408. With {len(VOCAB)} entries we do not need that.", "note"),
    ], size=15, img_top=Inches(1.75))

    clip_vocab, clip_width = 49_408, 512                      # CLIP ViT-B/32's text side (pretrained_clip.py)
    picture_and_bullets(prs, "TEXT TO TOKENS", "Numbers -> vectors: a Linear on a one-hot",
                        fig_onehot(os.path.join(tmp, "onehot.png"), dim), Inches(2.6), [
        f"Write word k as {len(VOCAB)} numbers, all 0 except a 1 at place k (a one-hot). Times the {len(VOCAB)} x "
        f"{dim} table, that is row k. nn.Embedding skips the multiply and reads row k: the same numbers (checked "
        "when this deck is built), the same gradient.",
        ((f"Why not feed {red} straight into a Linear? ",
          f"Every word would become {red} w + b: all {len(VOCAB)} words on one straight line, green - red = "
          f"blue - green, and \"9\" ({nine}) right next to red ({red})."), "headed"),
        f"Cost per token: one-hot times the table is {len(VOCAB) * dim:,} multiplies here and "
        f"{clip_vocab * clip_width:,} for CLIP's {clip_vocab:,} x {clip_width}. Reading a row: 0.",
        ("Every row starts as its own random numbers: red is no closer to green than to \"above\". Any likeness "
         "must be learned. Week 5's label table, nn.Embedding(11, 176), was the same thing: one row per label.",
         "note"),
    ], size=14.5, img_top=Inches(1.75))

    example = "a red 7 left of a blue 2"
    a_seats = [j for j, i in enumerate(tokenize([example])[0].tolist()) if VOCAB[i] == "a"]
    picture_and_bullets(prs, "TEXT TO TOKENS", "<cls> and position: the same two ideas as the picture",
                        fig_text_tokens(os.path.join(tmp, "text_tokens.png"), example), Inches(2.95), [
        f"\"a\" is at seat {a_seats[0]} and at seat {a_seats[1]}: the same row E[{VOCAB.index('a')}], different "
        "positions, so two different tokens.",
        f"<cls> is entry {CLS} of VOCAB, put first by tokenize(), so its vector is row {CLS} of the word table: no "
        "torch.cat needed. The same job as the picture's [CLS], but a separate parameter.",
        f"The position table is an nn.Embedding({MAX_LEN}, {dim}) read with 0, 1, ..., {MAX_LEN - 1} every time, "
        "so the code adds all of it at once (h = h + self.pos).",
    ], size=15, img_top=Inches(1.75))

    table_slide(prs, "TOKENS", "Two routes, one recipe", ["", "picture", "caption"], [
        ["one token is", f"one {p} x {p} patch ({n_in} numbers)", "one word (one number)"],
        [f"to {dim} numbers", f"Linear {n_in} -> {dim}  (self.patchify)",
         f"read a row  (self.words, {len(VOCAB)} x {dim})"],
        ["seat 0", "[CLS], put in front with torch.cat", "<cls>, put first by tokenize()"],
        ["where it is", f"+ self.pos  ({n_patch + 1} x {dim})", f"+ self.pos  ({MAX_LEN} x {dim})"],
        ["into the blocks", s3(img_shapes["cls"]), s3(txt_shapes["words"])],
    ], widths=[1.3, 2.4, 2.4], size=16, row_h=0.55, mono=False,
        note="From here on a block cannot tell whether a token was pixels or a word. Next: what the model "
             "does with them.")


def model_section(prs, tmp, model, fresh, img_shapes, txt_shapes, logs):
    """What the model does with the tokens: what goes in and out, the seven steps, then each step."""
    sx = lambda t: " x ".join(map(str, t))
    dim, out_dim = img_shapes["cls"][1], img_shapes["out"][0]
    n_img, n_txt = img_shapes["cls"][0], txt_shapes["words"][0]
    depth = len(fresh.image_encoder.blocks)
    img_params = sum(p.numel() for p in fresh.image_encoder.parameters())
    txt_params = sum(p.numel() for p in fresh.text_encoder.parameters())
    blk = sum(p.numel() for p in fresh.image_encoder.blocks.parameters())
    assert blk == sum(p.numel() for p in fresh.text_encoder.blocks.parameters())
    assert not {id(p) for p in fresh.image_encoder.parameters()} & {id(p) for p in fresh.text_encoder.parameters()}
    with open(os.path.join(WEEK6, "part1_mini_clip.py"), encoding="utf-8") as f:
        batch = int(f.read().split('"--batch-size", type=int, default=')[1].split(")")[0])
    w = model_walk(model, fresh) if model is not None else None

    section_slide(prs, "PART 1", "The model")

    # ------------------------------------------------ what goes in, what comes out
    if w:
        wrong_hi = max(v for _, _, v, own in w["io"] if not own)
        picture_and_bullets(prs, "THE MODEL", "What goes in, what comes out",
                                fig_io(os.path.join(tmp, "io.png"), w["io_picture"], w["io"], w["digit"],
                                       w["digit_scores"], w["digit_label"]), Inches(2.75), [
            f"In: one picture ({sx(img_shapes['input'])}) and one caption. Out: one number, the score, "
            "from -1 to 1. Higher = a better match.",
            "Not a yes or no. Training only asks that the right caption beat the others (step 7), so a score "
            f"has no fixed meaning on its own: a wrong caption can score {wrong_hi:.2f}. What counts is the "
            "order of one picture's scores.",
            "So the model is always used the same way: score every candidate, take the highest. Search: one "
            "sentence against 10,000 pictures. Classify: one picture against \"a white 0\" ... \"a white 9\" "
            "(right). Word order: the true caption against its shuffles (left).",
        ], size=15, img_top=Inches(1.8))
    else:
        not_run_slide(prs, "THE MODEL", "What goes in, what comes out", ["python part1_mini_clip.py"],
                      "The trained model")

    # ------------------------------------------------ the seven steps
    picture_and_bullets(prs, "THE MODEL", "Seven steps from a picture and a caption to a score",
                        fig_model_map(os.path.join(tmp, "map.png"), img_shapes, txt_shapes, "a red 7"),
                        Inches(3.25), [
        f"Step 1 is the last two sections. Step 2 is week 5's transformer, {depth} blocks a side: {blk:,} "
        f"parameters each side, {pct(blk / img_params, 0)} of the image encoder and {pct(blk / txt_params, 0)} "
        "of the text encoder.",
        f"A block gives back as many tokens as it gets ({n_img} or {n_txt}). Step 3 keeps one, token 0 ([CLS] or "
        f"<cls>). Step 4, a Linear, brings both sides to the same {out_dim} numbers.",
        "The sides never read each other: no attention between pixels and words. They meet only at step 6. "
        "Step 7, in training only, is what makes a picture and its caption point the same way.",
    ], size=14.5, img_top=Inches(1.75))

    # ------------------------------------------------ step 2
    picture_and_bullets(prs, "THE MODEL", f"Step 2: the transformer, {depth} blocks a side",
                        fig_block(os.path.join(tmp, "block.png"), n_img, n_txt, dim, depth), Inches(2.6), [
        f"Shape in = shape out: {n_img} x {dim} for a picture, {n_txt} x {dim} for a caption. {depth} blocks in a "
        "row, then step 3.",
        f"Attention is the one place tokens read each other: from block 1, [CLS] can read all {n_img - 1} patches. "
        "The MLP then works on each token alone.",
        "The same Block code on both sides, but separate weights: the two encoders share no parameters.",
        "Changed from week 5: no e (no noise level or label comes in from outside), so no scale, shift or gate; "
        "each LayerNorm learns its own. New: keep, which switches the pads off (next slide).",
    ], size=15, img_top=Inches(1.85), step=2)

    cap = "a red 7"
    n_pad = pads_change_nothing(model if model is not None else fresh, cap)
    code = in_source("mask = None if keep is None else keep[:, None, None, :]",
                     "out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)", "keep = ids != PAD")
    ids_ = tokenize([cap])[0].tolist()
    toks = [VOCAB[i] for i in ids_]
    keeps = [str(i != PAD) for i in ids_]
    wcol = max(len(x) for x in toks + keeps) + 2
    flow_slide(prs, "THE MODEL", "Step 2, caption side: switching the pads off", [
        ("text", f"{code[2]} marks the real words. For \"{cap}\":"),
        ("code", "token:  " + "".join(x.ljust(wcol) for x in toks)),
        ("code", "keep:   " + "".join(x.ljust(wcol) for x in keeps)),
        ("gap", 0.15),
        ("text", "PyTorch's attention function has an attn_mask argument. Put keep in, and it masks the pads "
                 "itself: a token marked False gets attention weight 0, so no word reads from a pad."),
        ("code", code[0]),
        ("code", code[1]),
        ("gap", 0.15),
        ("note", f"keep[:, None, None, :] only reshapes (B, {MAX_LEN}) to (B, 1, 1, {MAX_LEN}): the same mask for "
                 "every head and every row. Checked when this deck is built: "
                 f"\"{cap}\" with its {n_pad} pads gives exactly the same {out_dim} numbers as \"{cap}\" alone, "
                 "with no pads."),
    ], tmp, step=2)

    # ------------------------------------------------ steps 3 and 4
    last2 = in_source("h = self.norm(h[:, 0])", "return self.out(h)")
    picture_and_bullets(prs, "THE MODEL", "Steps 3 and 4: keep token 0, then a Linear",
                        fig_keep_project(os.path.join(tmp, "keep.png"), n_img, n_txt, dim, out_dim, cap),
                        Inches(2.55), [
        (("Step 3: ", "steps 5 and 6 need one vector. Keep token 0, [CLS] or <cls>: attention let it read all "
                      "the others. Then one more LayerNorm, as a block's LNs come before attention and the MLP, "
                      "not after."), "headed"),
        (("Step 4: ", f"a Linear({dim} -> {out_dim}) per side, its own weights. Our sides are both {dim} wide, so "
                      "it is not there to make them match: CLIP has it because its sides are 768 and 512 wide, "
                      "and both go to 512."), "headed"),
        ("The last two lines of both encoders:", "note"),
        (last2[0], "mono"),
        (last2[1], "mono"),
    ], size=15, img_top=Inches(1.85), step=(3, 4))

    # ------------------------------------------------ steps 5 and 6
    dot = "\u00a0\u00b7\u00a0"
    blocks = [
        ("text", f"f: a picture's {out_dim} numbers after step 4 (g: a caption's). Step 5 divides all {out_dim} by "
                 "the same number, its length:"),
        ("eq", EQ_NORM.replace("OUT", str(out_dim)), 24),
        ("text", "The direction stays; the length becomes 1. In code: F.normalize(x, dim=-1), which is "
                 "x / x.norm(dim=-1, keepdim=True)."),
        ("text", "Step 6, the dot product of two such vectors:"),
        ("eq", EQ_COS, 24),
        ("text", f"because f{dot}g = ||f|| ||g|| cos \u03b8, \u03b8 being the angle between f and g. So the score "
                 "runs from -1 (opposite) to 1 (same direction). img @ txt.T gives every cosine of the batch at once."),
    ]
    if w:
        blocks.append(("note", f"Trained, picture 0 and its caption \"{w['captions'][0]}\": f{dot}g = {w['raw00']:.1f} "
                               f"and ||f|| ||g|| = {w['len_i0']:.2f} x {w['len_t0']:.2f} = "
                               f"{w['len_i0'] * w['len_t0']:.1f}, so cos \u03b8 = {w['S'][0, 0]:.2f}: the number in "
                               "the table two slides on."))
    flow_slide(prs, "THE MODEL", "Steps 5 and 6: normalize, then the dot product is a cosine", blocks, tmp,
               step=(5, 6))

    # ------------------------------------------------ step 7
    s = blank(prs)
    header(s, "THE MODEL", "Step 7: week 2's cross-entropy, captions as classes")
    step_strip(s, 7)
    scale_txt = f"{w['scale']:.1f}" if w else "scale"
    end = table_block(s, Inches(1.95), ["", "week 2: the MNIST classifier", "week 6: picture i, one row of the table"], [
        ["the question", "which of 10 digits is this?", f"which of the B captions in this batch is mine?"],
        ["the classes", "0 to 9: fixed", f"this batch's B = {batch} captions: new every batch"],
        ["score of class k", "row k of the last Linear(128 -> 10) \u00b7 the picture's 128 numbers, + a bias",
         f"t x the cosine of picture i and caption k (steps 5, 6); t: one learned number, {scale_txt} here"],
        ["the right class", "the label", "caption i, its own: the diagonal"],
        ["loss", "-log softmax(scores)[label]", "-log softmax(row i)[i], and down each column the same way"],
    ], widths=[1.15, 2.3, 2.6], size=14, row_h=0.55, mono=False)
    bullets(s, [
        "Week 2's class vectors were weights, learned once, so there could only ever be 10 classes. Here a "
        "class vector is a caption's output, made by the text encoder for each batch: any sentence can be a "
        "class.",
        f"Nothing here says yes or no: the loss only asks that the right caption beat the other B - 1.",
        ("Why t is there, and how it is learned: right after the 4-picture example.", "note"),
    ], top=Emu(int(end) + Inches(0.25)), size=15)

    if w:
        n = len(w["captions"])
        held = sorted({f"{c} {d}" for cap_ in w["captions"] for c, d in
                       [p for p in split_caption(cap_)[::2] if p] if is_held_out(c, d)})
        s = blank(prs)
        header(s, "THE MODEL", f"Step 7 on {n} pictures: every row, every column")
        step_strip(s, 7)
        pic = s.shapes.add_picture(fig_bxb(os.path.join(tmp, "bxb.png"), w["images"], w["captions"], w["S"]),
                                   M, Inches(1.8), height=Inches(4.75))
        x = Emu(int(pic.left) + int(pic.width) + Inches(0.35))
        wbox = Emu(int(W - M) - int(x))
        text(s, x, Inches(1.85), wbox, Inches(0.4),
             [("Row 0 (dashed): picture 0 asks \"which caption is mine?\"", 15, True, INK, SANS)])
        own = lambda j, v: (v,) if j == 0 else v
        end = table_block(s, Inches(2.3), ["caption", "cosine", f"x {w['scale']:.1f}", "softmax"], [
            [own(j, c), own(j, f"{w['S'][0, j]:.2f}"), own(j, f"{w['scale'] * w['S'][0, j]:.1f}"),
             own(j, f"{w['soft'][j]:.3f}")] for j, c in enumerate(w["captions"])
        ], widths=[2.3, 0.8, 0.8, 0.9], size=13, row_h=0.4, head_size=12, left=x, width=wbox)
        text(s, x, Emu(int(end) + Inches(0.1)), wbox, Inches(0.4), [
            (f"Row 0's loss: -log {w['soft'][0]:.3f} = {nll(w['soft'][0]):.3f}: week 2's cross-entropy, "
             f"{n} classes.", 14, False, INK, SANS)], spacing=1.1)
        text(s, x, Emu(int(end) + Inches(0.6)), wbox, Inches(0.4), [
            (f"Every row asks it; every column asks it the other way round (which picture is mine?). With "
             f"z_ij = {w['scale']:.1f} x the cosine of picture i and caption j, the loss averages all 2B = {2 * n}:",
             14, False, INK, SANS)], spacing=1.1)
        math_block(s, EQ_LOSS, x, Emu(int(end) + Inches(1.45)), tmp, fontsize=15)
        text(s, x, Emu(int(end) + Inches(2.2)), wbox, Inches(0.4), [
            (f"Here: {w['loss']:.3f}." + (f"  Held-out pairs in these captions: {', '.join(held)}: never in "
                                         "training." if held else ""), 12.5, False, MUTED, SANS)], spacing=1.1)

        # why t
        bound = lambda t, B: 1 / (1 + (B - 1) * math.exp(-2 * t))
        t0 = w["scale0"]
        row = lambda v, f: "[" + ", ".join(f.format(x) for x in v) + "]"
        c_row0 = w["S"][0]
        flow_slide(prs, "THE MODEL", "Step 7: cosines stay in [-1, 1], so multiply by t", [
            ("lead", "Without t: every logit z_j = c_j is a cosine, between -1 and 1. Even at best (its own "
                     "caption 1, all others -1):"),
            ("eq", EQ_NO_T, 24),
            ("text", f"B = {batch}: p_own <= {bound(1, batch):.3f}, so the loss -log p_own >= "
                     f"{nll(bound(1, batch)):.2f}, even when the answer is right."),
            ("lead", "With t: z_j = t c_j, between -t and t."),
            ("eq", EQ_BOUND, 24),
            ("text", f"t = {t0:.1f} (where t starts): (B - 1) e^(-2t) = {(batch - 1) * math.exp(-2 * t0):.0e}, "
                     "so p_own can reach 1 and the loss 0."),
            ("lead", "Row 0 of the 4-picture example:"),
            ("code", f"cosine  {row(c_row0, '{:5.2f}')}  -> softmax {row(w['soft1'], '{:.2f}')}  "
                     f"loss {nll(w['soft1'][0]):.2f}"),
            ("code", f"x {w['scale']:.1f}  {row(w['scale'] * c_row0, '{:5.1f}')}  -> softmax "
                     f"{row(w['soft'], '{:.2f}')}  loss {nll(w['soft'][0]):.2f}"),
        ], tmp, step=7)

        # how t is learned
        code = in_source("self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))",
                         "return self.log_scale.exp().clamp(max=100)")
        c_row = w["S"][0]
        s = blank(prs)
        header(s, "THE MODEL", "Step 7: t is learned, like a weight")
        step_strip(s, 7)
        text(s, M + Inches(0.4), Inches(1.9), W - 2 * M, Inches(0.7),
             [(code[0], 15, False, INK, MONO), (code[1], 15, False, INK, MONO)], spacing=1.0)
        text(s, M, Inches(2.65), W - 2 * M, Inches(0.7), [(
            f"t = exp(log_scale): stored as its log so t stays positive. It starts at 1 / 0.07 = {w['scale0']:.1f} "
            "(CLIP's start); clamp(max=100) keeps it at most 100. AdamW changes it every step, from the same loss, like any weight.",
            16, False, INK, SANS)], spacing=1.15)
        text(s, M, Inches(3.35), W - 2 * M, Inches(0.4), [(
            "Which way does the gradient push t? One row; c_j = the cosine with caption j:", 16, True, INK, SANS)])
        math_block(s, EQ_DLDT, M + Inches(0.4), Inches(3.8), tmp, fontsize=22)
        text(s, M, Inches(4.55), W - 2 * M, Inches(0.7), [(
            "Sum of p_j c_j is the softmax-weighted average cosine. If its own caption scores highest, the average "
            "is below it, dL/dt < 0, and gradient descent raises t. Row 0 of the 4-picture table, cosines "
            + ", ".join(f"{c:.2f}" for c in c_row) + " (its own first):", 16, False, INK, SANS)], spacing=1.15)
        grad_rows = []
        for t in (1.0, w["scale0"]):
            p, avg, g = row_gradient(c_row, t)
            g = 0.0 if abs(g) < 5e-4 else g
            grad_rows.append([f"{t:.1f}", ", ".join(f"{x:.2f}" for x in p), f"{avg:.3f}",
                              f"{avg:.3f} - {c_row[0]:.3f} = {g:.3f}"])
        end = table_block(s, Inches(5.3), ["t", "softmax p", "weighted average", "dL/dt = average - own"],
                          grad_rows, widths=[0.7, 2.2, 1.5, 2.6], size=14, row_h=0.38)
        text(s, M, Emu(int(end) + Inches(0.1)), W - 2 * M, Inches(0.6), [(
            "At t = 1 the push is strong; once its own caption has the whole softmax, it stops. A row where a wrong "
            "caption scores higher pushes the other way once t is big enough for that caption to dominate the "
            "average. t settles where the two kinds of rows cancel.", 13.5, False, MUTED, SANS)], spacing=1.1)

        # t during training
        temps = {k: [1 / x for x in logs[k]["temperature"]] for k in logs if logs.get(k) and logs[k].get("temperature")}
        ts, losses, dup = scale_study(model, batch)
        best = float(ts[int(np.argmin(losses))])
        near = ts[losses <= losses.min() + 0.005]
        final = w["scale"]
        assert abs(temps["hard"][-1] - final) < 0.05                # the log and the checkpoint agree
        runs = [("with hard negatives, seed 0", temps["hard"], C_WARM, "-")]
        if "base" in temps:
            runs.append(("without hard negatives, seed 0", temps["base"], C_COOL, "-"))
        finals = [v[-1] for v in temps.values()]
        picture_and_bullets(prs, "THE MODEL", f"Step 7: t during training, {w['scale0']:.1f} -> {final:.1f}",
                            fig_scale(os.path.join(tmp, "scale.png"), runs, ts, losses, final), Inches(2.75), [
            f"Left: t after every epoch (train_log.json). It climbs while the model is getting better at ranking, "
            f"then levels off at {final:.1f}.",
            f"Right: the trained encoders frozen, only t changed, on 20 training batches of {batch} (hard "
            "negatives in, as in training). The loss is "
            f"lowest at t = {best:.1f}, and within 0.005 of that from {near.min():.1f} to {near.max():.1f}. So "
            f"{final:.1f} is at the bottom: it did not stop there only because the learning rate fell to 0.",
            f"Not a magic number: the {len(finals)} runs end between {min(finals):.1f} and {max(finals):.1f}. CLIP "
            f"calls 1 / t the temperature (ours: {1 / final:.3f}).",
            (f"Why the lowest loss is {losses.min():.2f}, not 0: in a batch of {batch}, on average {dup:.0f} "
             "pictures share their caption's meaning with another picture in it, and the loss cannot tell which of "
             "the two columns is meant.", "note"),
        ], size=14.5, img_top=Inches(1.8), step=7)
    else:
        not_run_slide(prs, "THE MODEL", "Step 7 on a few pictures", ["python part1_mini_clip.py"],
                      "The trained model")

    code_slide(prs, "THE MODEL", "Step 7 in code: the loss", "part1_mini_clip.py", [
        "def clip_loss(img, txt, scale, negatives):",
        ("    logits = scale * img @ txt.T                             # (B, B): row i = picture i vs every caption",),
        "    target = torch.arange(len(img), device=img.device)       # picture i's caption is caption i: the diagonal",
        ("    by_col = F.cross_entropy(logits.T, target)               # each caption: which picture?",),
        "    extra = scale * img @ negatives.T                        # (B, M)",
        "    logits = torch.cat([logits, extra], dim=1)               # (B, B + M): the right answer is still column i",
        ("    by_row = F.cross_entropy(logits, target)                 # each picture: which caption?",),
        "    return (by_row + by_col) / 2",
    ], note="img and txt already have length 1 (step 5), so img @ txt.T is every cosine at once (step 6). "
            "extra and torch.cat add the hard negatives, the word-order fix in Results; without those two lines, "
            "this is the formula on the 4-picture slide.", size=13, step=7)

    code_slide(prs, "TRAINING", "One training step", "part1_mini_clip.py", [
        "images, captions, canonical = scenes.sample(args.batch_size, generator=g)",
        "ids = tokenize(captions).to(device)",
        "",
        ("img = model.encode_images(images)                # (B, 64)",),
        ("txt = model.encode_text(ids)                     # (B, 64)",),
        ("loss = clip_loss(img, txt, model.scale(), neg)",),
        "",
        "opt.zero_grad(set_to_none=True)",
        "loss.backward()",
        "opt.step()",
        "sched.step()",
    ], note=f"Batch {batch}, AdamW, learning rate up to 5e-4 then down (OneCycle), 40 epochs of 60,000 "
            "pictures each. neg: the hard negatives (Results).")


ERROR_KINDS = ["right", "the same words in another order", "a digit read wrong", "a colour read wrong",
               "the layout wrong", "something else"]


def error_kind(true, guess):
    """What a two-digit picture's top caption got wrong, as one of ERROR_KINDS."""
    if guess == true:
        return "right"
    (c1, rel, c2), (g1, grel, g2) = split_caption(true), split_caption(guess)
    if grel is None:
        return "something else"
    if sorted(true.split()) == sorted(guess.split()):
        return "the same words in another order"
    if grel == rel and (c1[0], c2[0]) == (g1[0], g2[0]):
        return "a digit read wrong"
    if grel == rel and (c1[1], c2[1]) == (g1[1], g2[1]):
        return "a colour read wrong"
    if grel != rel and {c1, c2} == {g1, g2}:
        return "the layout wrong"
    return "something else"


@torch.no_grad()
def two_digit_errors(model, images, canonical, candidates):
    """Every two-digit test picture against every caption: the share of each error kind and one example of each."""
    guess = (P1.embed_images(model, images) @ P1.embed_text(model, candidates, torch.device("cpu")).T).argmax(1)
    counts, example = {k: 0 for k in ERROR_KINDS}, {}
    for gi, c in zip(guess.tolist(), canonical):
        if split_caption(c)[1] is None:
            continue
        kind = error_kind(c, candidates[gi])
        counts[kind] += 1
        example.setdefault(kind, (c, candidates[gi]))
    n = sum(counts.values())
    return dict(share={k: v / n for k, v in counts.items()}, count=counts, example=example, n=n)


def two_digits_right(ev):
    """The share of two-digit test pictures whose top caption is exactly their own (eval.json's two groups)."""
    sc = ev["scenes"]
    groups = ("two digits, both seen", "two digits, one or two held out")
    return sum(round(sc[g]["accuracy"] * sc[g]["n"]) for g in groups) / sum(sc[g]["n"] for g in groups)


def results_section(prs, tmp, model, hard, logs, evals):
    """Part 1's results as one story: one digit works, even a colour + digit never in training; two digits
    fail on word order, because random batches almost never contrast it; hard negatives put that contrast in."""
    from common import all_captions
    section_slide(prs, "PART 1", "Results",
                  "First trained without hard negatives, to see what goes wrong. Then with them, as "
                  "part1_mini_clip.py does.")
    images_t, _, canonical_t = test_scenes(torch.device("cpu"))
    candidates = all_captions()
    n_one = sum(split_caption(c)[1] is None for c in candidates)
    guessing = pct(1 / len(candidates), 2)

    # ------------------------------------------------ training, and how we grade
    lb, eb = logs["base"], evals["base"]
    if lb and eb:
        curves = [("seed 0", lb, C_COOL, "-", 2.0)]
        if logs["base_seed1"]:
            curves.append(("seed 1", logs["base_seed1"], C_COOL, "--", 1.2))
        s = blank(prs)
        header(s, "RESULTS", "Training, and how we grade")
        bullets(s, [
            f"Each of the {len(canonical_t):,} test pictures (made from the MNIST test digits) is scored against "
            f"every caption there can be: {n_one} with one digit + {len(candidates) - n_one:,} with two = "
            f"{len(candidates):,}. Right = its top caption is exactly its own. Guessing: {guessing}.",
        ], top=Inches(1.85), size=16)
        picture(s, fig_training(os.path.join(tmp, "train.png"), curves), top=Inches(2.95), height=Inches(2.95))
        bullets(s, [
            f"Without hard negatives: {len(lb['epoch'])} epochs, {sum(lb['seconds']) / 60:.0f} min on "
            f"{short_device(lb['device'])}. "
            "Middle: how often a training picture's own caption tops its batch. Right: the plain MNIST test digits "
            f"against \"a white 0\" ... \"a white 9\": {pct(eb['zero_shot_mnist'], 2)}, with no classifier trained.",
        ], top=Inches(6.05), size=14)
    else:
        not_run_slide(prs, "RESULTS", "Training, and how we grade",
                      ["python part1_mini_clip.py --name part1_clip_no_hard_negatives   (extra and torch.cat "
                       "commented out of clip_loss)"],
                      "The training log")

    # ------------------------------------------------ one digit
    if eb:
        sc = eb["scenes"]
        seen, held = sc["one digit, seen pair"], sc["one digit, held-out pair"]
        seen_ex, held_ex = "a green 0", "a red 0"
        assert not mentions_held_out(seen_ex) and mentions_held_out(held_ex)
        s = blank(prs)
        header(s, "RESULTS", "One digit: a colour + digit never in training is still named")
        end = table_block(s, Inches(1.95), ["one digit, without hard negatives", "test pictures", "right"], [
            [f"colour + digit shown in training, e.g. \"{seen_ex}\"", f"{seen['n']:,}", pct(seen["accuracy"])],
            [(f"colour + digit never in training, e.g. \"{held_ex}\"",), (f"{held['n']:,}",),
             (pct(held["accuracy"]),)],
            ["guessing", "", guessing]],
            widths=[3.4, 1.1, 0.9], size=16, row_h=0.5)
        bullets(s, [
            f"\"{held_ex}\" was never in training: not in a picture, not in a caption, not even as a wrong answer. "
            f"The model saw red on other digits and 0 in other colours, and puts \"{held_ex}\" together from them.",
            "Week 5's label table had no row to ask for it.",
        ], top=Emu(int(end) + Inches(0.35)), size=17)

    # ------------------------------------------------ two digits: what goes wrong
    err = {}
    for k, m in (("base", model), ("hard", hard)):
        if m is not None:
            err[k] = two_digit_errors(m, images_t, canonical_t, candidates)
            if evals.get(k):                                      # the same grading as eval.json
                want = round(two_digits_right(evals[k]) * err[k]["n"])
                assert abs(err[k]["count"]["right"] - want) <= 1, (k, err[k]["count"]["right"], want)
    if "base" in err:
        e = err["base"]
        rows = []
        for k in ERROR_KINDS[1:]:
            t, g = e["example"].get(k, ("", ""))
            rows.append([k, pct(e["share"][k]), f"\"{t}\" -> \"{g}\"" if t else "(none)"])
        s = blank(prs)
        header(s, "RESULTS", f"Two digits: right {pct(e['share']['right'], 0)} of the time. What goes wrong:")
        end = table_block(s, Inches(1.95), ["its top caption got ...", "share",
                                            "for example: the picture is -> its top caption"], rows,
                          widths=[2.0, 0.8, 4.0], size=14, row_h=0.5, mono=False)
        bullets(s, [
            f"Share of the {e['n']:,} two-digit test pictures, without hard negatives.",
            "Two errors stand out: a digit read wrong, and the right words in the wrong order. The order can be "
            "fixed: next.",
        ], top=Emu(int(end) + Inches(0.3)), size=16)

    # ------------------------------------------------ why word order is not learned
    rate = batch_hard_negative_rate()
    flow_slide(prs, "RESULTS", "Why word order is not learned", [
        ("lead", "\"a red 7 left of a blue 2\" and \"a blue 2 left of a red 7\": the same words, two different "
                 "pictures."),
        ("text", "The loss asks each picture one question: which caption in this batch is mine? The model learns "
                 "to tell two captions apart only when both are in the same batch."),
        ("text", f"In a random batch that is rare. In 200 training batches of 256, a two-digit caption had the same "
                 f"words in another order in its batch {pct(rate)} of the time. The rest of the time, knowing which "
                 "words appear is enough."),
        ("gap", 0.15),
        ("note", "Real CLIP has the same problem (Yuksekgonul et al., 2023, \"When and why vision-language models "
                 "behave like bags-of-words\")."),
    ], tmp)

    # ------------------------------------------------ the fix
    example = "a red 7 left of a blue 2"
    swaps = shuffled_captions(example)
    flow_slide(prs, "RESULTS", "The fix: hard negatives", [
        ("text", "For every two-digit caption in the batch, make the same words in the other orders and add them "
                 "as extra wrong answers:"),
        ("code", f"shuffled_captions(\"{example}\")"),
        ("code", f"  -> (\"{swaps[0]}\", \"{swaps[1]}\")"),
        ("gap", 0.1),
        ("text", "They become M extra columns in every row of the B x B table:"),
        ("eq", EQ_HARD, 24),
        ("note", "z_ij = t x the cosine, as before. c-tilde_m: the M extra captions. They belong to no picture, so "
                 "they join the rows only. The same idea as NegCLIP, from the same paper (Yuksekgonul et al., 2023)."),
        ("text", "part1_mini_clip.py always does this. To see the problem yourself, comment out the two lines in "
                 "clip_loss that add the extra columns, and train again."),
    ], tmp)

    leak_from = "a blue 3 left of a red 2"
    leak = shuffled_captions(leak_from)[0]
    never = "a {} {}".format(*split_caption(leak)[2])
    assert not mentions_held_out(leak_from) and mentions_held_out(never)
    code_slide(prs, "RESULTS", "The fix in code", "part1_mini_clip.py", [
        "# hard negatives: each two-digit caption, words shuffled (common.py).",
        ("shuffled = [s for c in captions if len(c.split()) > 3",),
        ("            for s in shuffled_captions(c) if s is not None and not mentions_held_out(s)]",),
        ("neg = model.encode_text(tokenize(shuffled).to(device))   # (M, 64), M is about B",),
        "loss = clip_loss(img, txt, model.scale(), neg)",
        "",
        "def clip_loss(img, txt, scale, negatives):",
        "    logits = scale * img @ txt.T                             # (B, B): row i = picture i vs every caption",
        ("    extra = scale * img @ negatives.T                        # (B, M)",),
        ("    logits = torch.cat([logits, extra], dim=1)               # (B, B + M): the right answer is still column i",),
    ], note=f"not mentions_held_out(s): swapping the colours of \"{leak_from}\" gives \"{leak}\", and \"{never}\" "
            "is never shown in training. Left in, the model would learn that it is always wrong.", size=13)

    # ------------------------------------------------ the result
    if "base" in err and "hard" in err:
        b_, h_ = err["base"], err["hard"]
        rows = [[k if k != "right" else ("right",), pct(b_["share"][k]),
                 (pct(h_["share"][k]),) if k == "right" else pct(h_["share"][k])] for k in ERROR_KINDS]
        order, digit = "the same words in another order", "a digit read wrong"
        s = blank(prs)
        header(s, "RESULTS", f"With hard negatives: two digits right {pct(b_['share']['right'], 0)} -> "
                             f"{pct(h_['share']['right'], 0)}")
        end = table_block(s, Inches(1.95), [f"the {b_['n']:,} two-digit test pictures, top caption",
                                            "without", "with"], rows,
                          widths=[2.6, 1.2, 1.4], size=15, row_h=0.42)
        said = [f"Word-order errors almost vanish ({pct(b_['share'][order])} -> {pct(h_['share'][order])}): "
                "that is most of the gain."]
        if evals.get("base_seed1") and evals.get("hard_seed1"):
            said[0] += (f" Seed 1, same code: right {pct(two_digits_right(evals['base_seed1']))} -> "
                        f"{pct(two_digits_right(evals['hard_seed1']))}.")
        said.append(f"What is left: a digit read wrong, {pct(h_['share'][digit])}. Hard negatives do not help "
                    "there: they contrast word order, not digits.")
        if evals.get("wordstd1"):
            said.append((f"It needs the word table to start small (std 0.02, the default). Started at nn.Embedding's "
                         f"default, 1.0, the same run gets {pct(two_digits_right(evals['wordstd1']))} right "
                         "(--word-std 1.0).", "note"))
        bullets(s, said, top=Emu(int(end) + Inches(0.25)), size=15.5)

    # ------------------------------------------------ using it
    m = hard if hard is not None else model
    if m is not None:
        queries = ["a red 0", "a yellow 7", "a yellow 7 above a red 2", "a white 4 left of a green 1"]
        have = [sum(c == q for c in canonical_t) for q in queries]       # test pictures of exactly that sentence
        assert all(mentions_held_out(q) for q in queries) and min(have) > 0
        png, kinds = fig_scene_search(os.path.join(tmp, "search.png"), m, images_t, canonical_t, queries)
        flat = [kd for row in kinds for kd in row]
        can = sum(min(h, len(row)) for h, row in zip(have, kinds))     # a sentence with 6 pictures: at most 6 right
        figure_slide(prs, "RESULTS", "Using it: search the test pictures with a sentence", png,
                     height=Inches(4.5), top=Inches(1.8),
                     cap=f"{'With hard negatives. ' if m is hard else ''}Score all {len(canonical_t):,} test "
                         f"pictures, show the {len(kinds[0])} best. Every sentence names a colour + digit never in "
                         f"training. The test pictures hold {', '.join(map(str, have[:-1]))} and {have[-1]} of these "
                         f"sentences, so at most {can} of the {len(flat)} answers can be right: {flat.count('right')} are.",
                     cap_y=Inches(6.4))

    remember = [
        "Two encoders, one loss: a picture and its own caption close, everyone else's far. The loss is week 2's "
        "cross-entropy, with the batch's captions as the classes and t learned.",
        "Once trained, search is a dot product, and classes are just sentences (\"a white 7\").",
        "Sentences compose: a colour + digit never in training is still named.",
        "The loss only teaches what a batch contrasts. Random batches almost never hold the same words in another "
        "order; hard negatives put them in, and the word-order errors go away.",
    ]
    if "hard" in err:
        remember.append("What is left is reading the digits: hard negatives do not contrast those.")
    content_slide(prs, "PART 1", "What to remember", remember, size=17)


def build():
    tmp = tempfile.mkdtemp()
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    torch.manual_seed(0)

    plain = load_model(RUNS["base"])                          # hard negatives left out: Results' "without"
    hard = load_model(RUNS["hard"])                           # what part1_mini_clip.py trains: every slide before Results
    logs = {k: load_json(v, "train_log.json") for k, v in RUNS.items()}
    evals = {k: load_json(v, "eval.json") for k, v in RUNS.items()}
    fresh = P1.MiniCLIP().eval()                              # for shapes and sizes: no training needed
    x1, _, _ = test_scenes(torch.device("cpu"), n=1, seed=5)
    img_shapes = image_steps(fresh, x1)
    txt_shapes = text_steps(fresh, tokenize(["a red 7 left of a blue 2"]))
    n_params = sum(p.numel() for p in fresh.parameters())
    dim = img_shapes["cls"][1]
    out_dim = img_shapes["out"][0]

    # ---------------------------------------------------------------- opening
    section_slide(prs, "WEEK 6", "Pictures and sentences in one space",
                  "Part 1: build a mini-CLIP from scratch and find out what it learns, and what it does "
                  "not.  Part 2: use the real CLIP, trained on 400 million pairs, to search photos and "
                  "a film by typing a sentence.")

    flow_slide(prs, "THE PROBLEM", "Week 5 could ask for only ten things", [
        ("lead", "Week 5 drew the digit we asked for. How we asked: a lookup table with 10 rows, one per label."),
        ("text", "\"A 7\" was row 7. But a table cannot hold \"a red 7 left of a blue 2\": there is no "
                 "row for it, and there are far too many such sentences to give each one a row."),
        ("text", "What we want: a network that reads any sentence and a network that looks at any picture, "
                 "and a way to tell whether the two describe the same thing."),
        ("gap", 0.2),
        ("lead", "The idea (CLIP, 2021): turn both into points in one space."),
        ("text", f"A picture becomes {out_dim} numbers, and so does a sentence. Train the two networks "
                 "together so that a picture lands next to its own caption and far from everyone else's."),
        ("text", "No labels, no classes: just pictures paired with their captions. Once trained, "
                 "\"which picture matches this sentence?\" is a distance, and searching, classifying "
                 "with words, and (in a later part) drawing from a sentence all follow."),
    ], tmp)

    # ---------------------------------------------------------------- the data
    figure_slide(prs, "THE DATA", "MNIST scenes: every picture comes with an exact caption",
                 fig_scenes(os.path.join(tmp, "scenes.png")), height=Inches(4.3), top=Inches(1.8),
                 cap="One or two MNIST digits on a 64 x 64 canvas, each in one of 5 colours. Two digits sit "
                     "side by side or one above the other, and the caption may say it either way round "
                     "(\"a blue 2 right of a red 7\" = \"a red 7 left of a blue 2\"). Made fresh every batch "
                     "from the 60,000 training digits; the test pictures use the 10,000 test digits.",
                 cap_y=Inches(6.15))

    picture_and_bullets(prs, "THE DATA", "Ten colour-digit pairs never appear in training",
                        fig_held_out(os.path.join(tmp, "held.png")), Inches(2.75), [
        "The model sees red (on 1, 2, 3, ...) and sees 0 (in green, blue, ...), but never a red 0: "
        "not in a picture, not in a caption, not even as a wrong answer.",
        "The test pictures use all 50 pairs. A red 0 in the test is the real test of reading a "
        "sentence: week 5's table had no way to ask for something it never trained on.",
        ("White is never held out, so every white digit (and so every plain MNIST digit) was shown in training.",
         "note"),
    ], size=15.5)

    # ---------------------------------------------------------------- picture -> tokens
    tokens_section(prs, tmp, hard, fresh, img_shapes, txt_shapes)

    # ---------------------------------------------------------------- the model
    model_section(prs, tmp, hard, fresh, img_shapes, txt_shapes, logs)

    # ---------------------------------------------------------------- results
    results_section(prs, tmp, plain, hard, logs, evals)

    part2(prs, tmp, hard, n_params)

    prs.save(OUT)
    print(f"wrote {OUT}  ({len(prs.slides)} slides)")


def part2(prs, tmp, mini, mini_params):
    """Part 2: the ready-made CLIP, and the two demos."""
    try:
        from pretrained_clip import MODEL_NAME, encode_text, get_device, load_clip
        import demo_photo_search as photo
        import demo_video_search as video
    except ImportError as err:
        not_run_slide(prs, "PART 2", "A ready-made CLIP", ["pip install transformers \"huggingface-hub<2\" opencv-python"],
                      f"Part 2 ({err})")
        return

    device = get_device()
    clip, processor = load_clip(device)
    vis, txt = clip.config.vision_config, clip.config.text_config
    grid = vis.image_size // vis.patch_size
    clip_params = sum(p.numel() for p in clip.parameters())

    section_slide(prs, "PART 2", "A ready-made CLIP, the same recipe",
                  "OpenAI's CLIP ViT-B/32 (2021): two encoders and the loss of Part 1, trained on 400 million "
                  "picture-caption pairs from the internet. We download it (600 MB) and use it as it is: "
                  "no training this part.")

    # sizes and cost, both counted
    from transformers import CLIPModel
    eager = CLIPModel.from_pretrained(MODEL_NAME, attn_implementation="eager").eval()
    clip_macs = macs_counted(lambda: eager.get_image_features(pixel_values=torch.rand(1, 3, vis.image_size,
                                                                                         vis.image_size)))
    N, D, L = grid * grid + 1, vis.hidden_size, vis.num_hidden_layers
    hand = (grid * grid * 3 * vis.patch_size ** 2 * D
            + L * (N * D * 3 * D + 2 * N * N * D + N * D * D + 2 * N * D * vis.intermediate_size)
            + D * clip.config.projection_dim)
    assert hand == clip_macs, (hand, clip_macs)
    fresh = P1.MiniCLIP().eval()
    mini_macs = macs_counted(lambda: fresh.encode_images(torch.rand(1, 3, CANVAS, CANVAS)), patch_attention=True)
    assert mini_macs == macs_mini(fresh), (mini_macs, macs_mini(fresh))
    del eager
    log = load_json(RUNS["hard"], "train_log.json")
    pairs_seen = (f"{len(log['epoch']) * (60_000 // 256) * 256 / 1e6:.1f} million made-up pairs seen"
                  if log else "made-up pairs")
    table_slide(prs, "PART 2", "Part 1's mini-CLIP, scaled up",
                ["", "mini-CLIP (Part 1)", "CLIP ViT-B/32"], [
                    ["picture", f"3 x {CANVAS} x {CANVAS}", f"3 x {vis.image_size} x {vis.image_size}"],
                    ["patches", f"8 x 8 of 8 x 8 pixels", f"{grid} x {grid} of {vis.patch_size} x {vis.patch_size} pixels"],
                    ["image tokens x numbers, blocks", f"65 x 128, 4", f"{N} x {D}, {L}"],
                    ["words it knows", f"{len(VOCAB)} whole words", f"{txt.vocab_size:,} word pieces"],
                    ["shared space", "64 numbers", f"{clip.config.projection_dim} numbers"],
                    ["parameters", f"{mini_params:,}", (f"{clip_params:,}",)],
                    ["MACs per picture", f"{mini_macs:,}", (f"{clip_macs:,}",)],
                    ["trained on", pairs_seen, ("400 million real pairs",)],
                ], widths=[1.6, 1.7, 1.9], size=14,
                note=f"MACs: multiply-accumulates for one picture through the image encoder, counted by PyTorch "
                     f"and by hand (they agree): CLIP is {clip_macs / mini_macs:.0f}x the work. The 400 million "
                     "is from the CLIP paper (Radford et al., 2021), whose largest ViT took 12 days on 256 "
                     "GPUs to train. Using it takes a laptop.")

    # ------------------------------------------------ photo search
    caches = sorted(glob.glob(os.path.join(WEEK6, "checkpoints", "photos_val2017_*.pt")))
    if not caches:
        not_run_slide(prs, "PHOTO SEARCH", "Type a sentence, get photos", ["python demo_photo_search.py"],
                      "The encoded COCO photos")
        return
    saved = torch.load(caches[0])
    files, emb = saved["files"], saved["embeddings"]
    folder = photo.COCO_PHOTOS
    figure_slide(prs, "PHOTO SEARCH", "Encode once, search many times",
                 fig_search_flow(os.path.join(tmp, "flow.png"), len(files)), height=Inches(3.4), top=Inches(2.0),
                 cap=f"\"Encode\": run through an encoder and keep the 512 numbers, divided by their length, as in "
                     f"Part 1. Step 1 for COCO's {len(files):,} photos took {saved['seconds']:.0f} s on "
                     f"{short_device(saved['device'])}; after that a search is one sentence and one multiply.",
                 cap_y=Inches(5.75))

    def search(q):
        return (encode_text(clip, processor, [q], device) @ emb.T)[0]

    q = "a dog sleeping on a sofa"
    figure_slide(prs, "PHOTO SEARCH", f"\"{q}\"",
                 fig_photos(os.path.join(tmp, "dog.png"), folder, files, search(q), 8, rows=2),
                 height=Inches(4.4), top=Inches(1.8),
                 cap=f"The 8 best of COCO's {len(files):,} validation photos (cocodataset.org). CLIP never saw "
                     "these photos or their captions. Good matches score only about 0.3, not 0.9 as in Part 1: "
                     "only the ranking matters.", cap_y=Inches(6.35))

    bench = load_json("photo_search", "benchmark.json")
    if bench:
        s2p, p2s = bench["sentence_to_photo"], bench["photo_to_sentence"]
        table_slide(prs, "PHOTO SEARCH", "How good is it? COCO's own captions as the test",
                    ["", "right one first", "in the top 5", "in the top 10"], [
                        [f"sentence -> photo ({bench['captions']:,} captions)", (pct(s2p['1']),), pct(s2p['5']), pct(s2p['10'])],
                        [f"photo -> sentence ({bench['photos']:,} photos)", (pct(p2s['1']),), pct(p2s['5']), pct(p2s['10'])],
                    ], widths=[2.4, 1, 1, 1],
                    note=f"Each COCO photo has 5 captions written by people. Sentence -> photo: is the photo "
                         f"the caption was written for first among all {bench['photos']:,}? A random guess: "
                         f"{100 / bench['photos']:.2f}%. The grade is strict: only that one photo counts, even "
                         "when the photo ranked above it fits the sentence too.")
    else:
        not_run_slide(prs, "PHOTO SEARCH", "How good is it?", ["python demo_photo_search.py --benchmark"],
                      "The COCO grades")

    # where it fails: frisbee (small objects) and the red double-decker
    with open(photo.COCO_CAPTIONS) as f:
        coco = json.load(f)
    name = {im["id"]: im["file_name"] for im in coco["images"]}
    caps = {}
    for a in coco["annotations"]:
        caps.setdefault(name[a["image_id"]], []).append(a["caption"].lower())
    q1, q2 = "two people playing frisbee on a beach", "a red double-decker bus"
    s1 = search(q1)
    order = s1.argsort(descending=True).tolist()
    frisbee = [r for r, i in enumerate(order, 1)
               if any("frisbee" in c for c in caps[files[i]]) and any("beach" in c for c in caps[files[i]])]
    kite = lambda f: ("(kite)", C_WARM) if any("kite" in c for c in caps[f]) else \
        (("(frisbee)", "#2e7d32") if any("frisbee" in c for c in caps[f]) else ("", C_INK))
    deck = lambda f: ("(double-decker)", "#2e7d32") if any("double" in c for c in caps[f]) else ("(single)", C_WARM)
    top_fris = [kite(files[i])[0] for i in s1.topk(4).indices.tolist()]
    s2 = search(q2)
    top_bus = [deck(files[i])[0] for i in s2.topk(4).indices.tolist()]
    first_dd = next((r for r, kd in enumerate(top_bus, 1) if kd == "(double-decker)"), None)
    s = blank(prs)
    header(s, "PHOTO SEARCH", "Where it goes wrong")
    p1 = picture(s, fig_photos(os.path.join(tmp, "fris.png"), folder, files, s1, 4, marks=kite),
                 top=Inches(1.75), height=Inches(2.05))
    text(s, M, Emu(int(p1.top) + int(p1.height)), W - 2 * M, Inches(0.4),
         [(f"\"{q1}\": {top_fris.count('(kite)')} of the best 4 are beaches with kites. COCO has "
           f"{len(frisbee)} frisbee-on-a-beach photos; the best is number {frisbee[0]}. A frisbee is a few "
           f"pixels, and CLIP sees a {vis.image_size} x {vis.image_size} square in {vis.patch_size} x "
           f"{vis.patch_size} patches.", 13, False, MUTED, SANS)], spacing=1.05)
    p2 = picture(s, fig_photos(os.path.join(tmp, "bus.png"), folder, files, s2, 4, marks=deck),
                 top=Inches(4.35), height=Inches(2.05))
    text(s, M, Emu(int(p2.top) + int(p2.height)), W - 2 * M, Inches(0.4),
         [(f"\"{q2}\": {top_bus.count('(single)')} of the best 4 are single-deck buses"
           + (f"; the first double-decker is number {first_dd}" if first_dd else "")
           + ". \"Red\" and \"bus\" count for more than \"double-decker\". Labels from COCO's own captions.",
           13, False, MUTED, SANS)], spacing=1.05)

    # ------------------------------------------------ video search
    vcache = os.path.join(WEEK6, "checkpoints", "video_tears_of_steel_720p_1s.pt")
    if os.path.exists(vcache) and os.path.exists(video.FILM):
        vs = torch.load(vcache)
        times, vemb = vs["times"], vs["embeddings"]
        for q, cap in (("a couple arguing on a bridge",
                        "The film opens with a couple breaking up on a bridge in Amsterdam (0:25-0:40); 5:49 is a "
                        "flashback to it. The line: the score of every frame, one per second, across the whole film."),
                       ("a giant robot", "Every match is a robot, from three different shots: after the best frame, "
                                         "the next pick must be at least 5 s away, or all three would be one shot.")):
            sc = (encode_text(clip, processor, [q], device) @ vemb.T)[0]
            picked = video.best_moments(sc, times, 3, 5.0)
            figure_slide(prs, "VIDEO SEARCH", f"\"{q}\"",
                         fig_video(os.path.join(tmp, f"v_{photo.file_name(q)}.png"), video.FILM, times, sc, picked,
                                   video.clock, video.frame_at),
                         height=Inches(4.35), top=Inches(1.8),
                         cap=cap + f" {video.CREDIT}.", cap_y=Inches(6.3))
        fh, fw = video.frame_at(video.FILM, 0.0).shape[:2]
        content_slide(prs, "VIDEO SEARCH", "A video is a folder of photos with a clock", [
            f"Take one frame per second: the {video.clock(times[-1])} film is {len(times):,} pictures. Encode them "
            f"once ({vs['seconds']:.0f} s on {short_device(vs['device'])}), then every search is one sentence "
            "and one multiply, exactly like the photos.",
            "Then report times instead of file names, and draw the score over time: the peaks are the moments.",
            f"CLIP sees only the middle square of each frame. This film is {fw} x {fh} ({fw / fh:.2f} : 1), so "
            f"that square is the middle {fh / fw:.0%} of the width: the left and right edges are never seen.",
            ("Your own video works the same:  python demo_video_search.py --video my_walk.mp4", "mono"),
        ], size=16)
    else:
        not_run_slide(prs, "VIDEO SEARCH", "Find a moment in a film", ["python demo_video_search.py"],
                      "The encoded film")

    content_slide(prs, "TRY IT", "The demos", [
        ("python demo_photo_search.py", "mono"),
        ("type a sentence, see the 8 best COCO photos (blank line to stop)", "note"),
        ("python demo_photo_search.py --folder \"C:/Users/me/Pictures\"", "mono"),
        ("your own photos, subfolders included", "note"),
        ("python demo_photo_search.py --like some_photo.jpg", "mono"),
        ("photos that look like this one: picture vs picture, the same dot product", "note"),
        ("python demo_video_search.py --video my_walk.mp4", "mono"),
        ("find a moment in your own video", "note"),
        ("First run: pip install transformers \"huggingface-hub<2\" opencv-python, then about 2 GB of downloads "
         "(the model, COCO, the film). Everything after runs offline.", "note"),
    ], size=16)

    content_slide(prs, "NEXT", "Where this goes", [
        "Part 1 and Part 2 compared pictures with sentences. The same text encoder can also steer a "
        "generator: week 5's DiT conditioned on a sentence instead of a row of a 10-row table.",
        "That is how Stable Diffusion (version 1) reads its prompt: with CLIP's text encoder.",
        "The opposite direction, picture -> sentence (captioning), needs a decoder that writes one word at "
        "a time: next-token prediction, the same thing a language model does.",
    ], size=17)


if __name__ == "__main__":
    build()
