"""The 20-minute recorded talk, as an editable PowerPoint deck.

Builds slides/slides.pptx from results/*.json, so the deck can be rebuilt after a rerun.
Text is placed as real text boxes, so the deck stays editable in PowerPoint, Google
Slides, or Keynote. Mathematics is typeset by LaTeX and placed as a transparent image,
and plots are re-rendered at 300 dpi from the panel functions in make_figures.py, so
there is a single source of truth for every figure.

Run from ra_project/:  python scripts/make_deck.py
Needs python-pptx, plus a LaTeX installation with dvipng for the equations.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from PIL import Image                                                # noqa: E402
from pptx import Presentation                                        # noqa: E402
from pptx.dml.color import RGBColor                                  # noqa: E402
from pptx.enum.text import PP_ALIGN                                  # noqa: E402
from pptx.util import Emu, Inches, Pt                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
OUT_DIR = os.path.join(ROOT, 'slides')
ASSETS = os.path.join(OUT_DIR, 'deck_assets')
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import make_figures as mf                                            # noqa: E402

# ---------------------------------------------------------------- look and feel
W, H = 13.3333, 7.5                      # 16:9, in inches
INK = RGBColor(0x0B, 0x0B, 0x0B)
MUTED = RGBColor(0x6B, 0x6B, 0x66)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
AQUA = RGBColor(0x1B, 0xAF, 0x7A)
FONT = 'Calibri'                         # present in PowerPoint and Google Slides
MARGIN = 0.72
TITLE_T = 0.46
BODY_T = 1.52
BODY_H = 5.2

TALK = 'Who Learns What?  |  CSCI 6220 Randomized Algorithms'


def _load(name):
    with open(os.path.join(RES, name), encoding='utf-8') as fh:
        return json.load(fh)


# ---------------------------------------------------------------- math as images
_PREAMBLE = r'\usepackage{amsmath,amssymb}'


def math_png(tex, name, fontsize=24, color='#0B0B0B'):
    """Typeset one LaTeX expression and return (path, width_in, height_in)."""
    path = os.path.join(ASSETS, f'math_{name}.png')
    with plt.rc_context({'text.usetex': True, 'text.latex.preamble': _PREAMBLE,
                         'font.family': 'serif'}):
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=fontsize, color=color,
                 ha='left', va='bottom')
        fig.savefig(path, dpi=400, transparent=True, bbox_inches='tight',
                    pad_inches=0.02)
        plt.close(fig)
    with Image.open(path) as im:
        w, h = im.size
    return path, w / 400.0, h / 400.0


def panel_png(name, fn, size, fs):
    """Re-render one results panel at deck resolution."""
    path = os.path.join(ASSETS, f'fig_{name}.png')
    with plt.rc_context({'font.size': 11, 'axes.labelsize': 11, 'xtick.labelsize': 10,
                         'ytick.labelsize': 10, 'lines.linewidth': 2.0,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03}):
        fig, ax = plt.subplots(figsize=size)
        fn(ax, fs=fs, title=False)
        fig.tight_layout()
        fig.savefig(path, dpi=300, transparent=False)
        plt.close(fig)
    return path


def setup_png():
    """The circuit diagram from the report appendix, compiled on its own."""
    path = os.path.join(ASSETS, 'fig_setup.png')
    src = open(os.path.join(ROOT, 'report', 'report.tex'), encoding='utf-8').read()
    start = src.index(r'\begin{tikzpicture}[', src.index('app:setup'))
    end = src.index(r'\end{tikzpicture}', start) + len(r'\end{tikzpicture}')
    body = src[start:end]
    # At deck scale the 'edges only carry spikes' note lands on the pixel caption;
    # drop it lower for the deck only. The report keeps its own placement.
    body = body.replace('at (4.05,-2.55)', 'at (1.9,-4.35)')
    doc = (r'\documentclass[border=4pt]{standalone}' '\n'
           r'\usepackage{tikz}\usetikzlibrary{arrows.meta}' '\n'
           r'\begin{document}' '\n' + body + '\n' r'\end{document}' '\n')
    with tempfile.TemporaryDirectory() as td:
        tex = os.path.join(td, 'setup.tex')
        open(tex, 'w', encoding='utf-8').write(doc)
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                        '-output-directory', td, tex],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pdftoppm', '-png', '-r', '300', '-singlefile',
                        os.path.join(td, 'setup.pdf'), path[:-4]], check=True)
    return path


# ---------------------------------------------------------------- slide helpers
def textbox(slide, x, y, w, h):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    return tf


def style(run, size, bold=False, color=INK, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = FONT


def new_slide(prs, title, kicker=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tf = textbox(slide, MARGIN, TITLE_T, W - 2 * MARGIN, 0.85)
    p = tf.paragraphs[0]
    style(p.add_run(), 1)                       # placeholder keeps spacing stable
    p.runs[0].text = title
    style(p.runs[0], 28, bold=True)
    if kicker:
        kf = textbox(slide, MARGIN, TITLE_T + 0.78, W - 2 * MARGIN, 0.38)
        kp = kf.paragraphs[0]
        kp.add_run().text = kicker
        style(kp.runs[0], 15, color=MUTED, italic=True)
    # accent rule under the title
    from pptx.enum.shapes import MSO_SHAPE
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN),
                                  Inches(TITLE_T + (1.36 if kicker else 0.84)),
                                  Inches(1.5), Pt(2.6))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()
    rule.shadow.inherit = False
    return slide


def bullets(slide, items, x=MARGIN, y=BODY_T, w=None, h=BODY_H, size=18, gap=11):
    """items: strings, or (text, level) pairs. '**' marks an accented lead-in."""
    w = w if w is not None else W - 2 * MARGIN
    tf = textbox(slide, x, y, w, h)
    first = True
    for item in items:
        text, level = item if isinstance(item, tuple) else (item, 0)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(gap)
        if text == '':
            style(p.add_run(), size // 2)
            p.runs[0].text = ' '
            continue
        bullet = {0: '•  ', 1: '–  '}.get(level, '')
        emit(p, bullet + text, size if level >= 2 else size - level * 2)
    return tf


SUPER = re.compile(r'\^\{([^}]*)\}')


def emit(p, text, size):
    """Write text into a paragraph. '**...**' is emphasis and '^{...}' a superscript;
    both stay ordinary runs, so the text is still editable in PowerPoint."""
    parts = text.split('**')
    if len(parts) % 2 == 0:
        raise ValueError('unbalanced ** in: %r' % text)
    for i, part in enumerate(parts):
        if not part:
            continue
        bold, color = bool(i % 2), (BLUE if i % 2 else INK)
        pos = 0
        for m in SUPER.finditer(part):
            if m.start() > pos:
                r = p.add_run()
                r.text = part[pos:m.start()]
                style(r, size, bold=bold, color=color)
            r = p.add_run()
            r.text = m.group(1)
            style(r, size, bold=bold, color=color)
            r.font._rPr.set('baseline', '30000')
            pos = m.end()
        if pos < len(part):
            r = p.add_run()
            r.text = part[pos:]
            style(r, size, bold=bold, color=color)


def para(slide, text, x=MARGIN, y=BODY_T, w=None, size=18, color=INK,
         bold=False, italic=False, align=PP_ALIGN.LEFT, h=1.0):
    w = w if w is not None else W - 2 * MARGIN
    tf = textbox(slide, x, y, w, h)
    p = tf.paragraphs[0]
    p.alignment = align
    p.add_run().text = text
    style(p.runs[0], size, bold=bold, color=color, italic=italic)
    return tf


def takeaway(slide, text, x=MARGIN, y=6.15, w=None, size=17):
    """One line saying what the slide means, under a blue rule.

    Every analysis slide gets exactly one, so the audience always has a sentence to
    take away even if the algebra above it goes by too fast.
    """
    from pptx.enum.shapes import MSO_SHAPE
    w = w if w is not None else W - 2 * MARGIN
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Pt(2.0))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    bar.shadow.inherit = False
    tf = textbox(slide, x - 0.08, y + 0.08, w + 0.16, 0.62)
    p = tf.paragraphs[0]
    emit(p, text, size)
    return tf


def picture(slide, path, cx, y, max_w, max_h):
    """Place an image centred on cx, scaled to fit the box."""
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    w, h = max_w, max_w / ar
    if h > max_h:
        h, w = max_h, max_h * ar
    slide.shapes.add_picture(path, Inches(cx - w / 2), Inches(y), Inches(w), Inches(h))
    return w, h


def math(slide, tex, name, cx, y, fontsize=24, max_w=None):
    path, w, h = math_png(tex, name, fontsize=fontsize)
    if max_w and w > max_w:
        h *= max_w / w
        w = max_w
    slide.shapes.add_picture(path, Inches(cx - w / 2), Inches(y), Inches(w), Inches(h))
    return h


def table(slide, rows, x, y, w, col_w, size=16, head=True, head_h=0.42):
    """A light table drawn as text boxes, so every cell stays editable."""
    row_h = 0.42
    tops, yy = [], y
    for i in range(len(rows)):
        tops.append(yy)
        yy += head_h if (head and i == 0) else row_h
    for i, row in enumerate(rows):
        cx = x
        hgt = head_h if (head and i == 0) else row_h
        for j, cell in enumerate(row):
            tf = textbox(slide, cx, tops[i], col_w[j], hgt)
            tf.margin_left = tf.margin_right = Emu(0)
            tf.margin_top = tf.margin_bottom = Emu(0)
            p = tf.paragraphs[0]
            if j > 0:
                p.alignment = PP_ALIGN.RIGHT
            p.add_run().text = str(cell)
            style(p.runs[0], size, bold=(head and i == 0),
                  color=INK if (i == 0 or j == 0) else INK)
            cx += col_w[j]
        if head and i == 0:
            from pptx.enum.shapes import MSO_SHAPE
            ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),
                                        Inches(tops[1] - 0.07), Inches(w), Pt(1.0))
            ln.fill.solid()
            ln.fill.fore_color.rgb = MUTED
            ln.line.fill.background()
            ln.shadow.inherit = False
    return yy


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def footer(slide, n):
    tf = textbox(slide, MARGIN, H - 0.56, W - 2 * MARGIN, 0.32)
    p = tf.paragraphs[0]
    p.add_run().text = TALK
    style(p.runs[0], 10, color=MUTED)
    tf2 = textbox(slide, W - MARGIN - 0.8, H - 0.56, 0.8, 0.32)
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    p2.add_run().text = str(n)
    style(p2.runs[0], 10, color=MUTED)


# ---------------------------------------------------------------- the numbers
def nums():
    """Parse the generated macro files, so the deck quotes the same numbers as the report."""
    out = {}
    for fn in ('numbers.tex', 'numbers_rand.tex'):
        path = os.path.join(ROOT, 'report', 'generated', fn)
        for line in open(path, encoding='utf-8'):
            line = line.strip()
            if not line.startswith(r'\newcommand{\num'):
                continue
            key = line[len(r'\newcommand{\num'):line.index('}')]
            val = line[line.index('{', line.index('}')) + 1:line.rindex('}')]
            out[key] = val.replace('{,}', ',').replace(r'\%', '%')
    return out


# ---------------------------------------------------------------- the deck
def build():
    os.makedirs(ASSETS, exist_ok=True)
    n = nums()
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    figs = {
        'sandwich': panel_png('sandwich', mf.panel_sandwich, (5.2, 3.4), 11),
        'tmat': panel_png('tmat', mf.panel_tmat, (5.4, 3.4), 10),
        'collision': panel_png('collision', mf.panel_collision, (5.8, 3.5), 11),
        'capture': panel_png('capture', mf.panel_capture, (5.0, 3.3), 11),
        'lambda': panel_png('lambda', mf.panel_lambda, (5.0, 3.4), 11),
        'setup': setup_png(),
    }

    # ---- 1. title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    para(s, 'Who Learns What?', y=2.35, size=52, bold=True, align=PP_ALIGN.CENTER, h=1.1)
    para(s, 'Random symmetry breaking in a winner-take-all spiking column',
         y=3.45, size=24, color=MUTED, align=PP_ALIGN.CENTER, h=0.6)
    para(s, 'Abhirup Dasgupta', y=4.55, size=20, align=PP_ALIGN.CENTER, h=0.45)
    para(s, 'CSCI 6220 Randomized Algorithms  ·  Rensselaer Polytechnic Institute  ·  Fall 2026',
         y=5.05, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.45)
    notes(s, """
[0:00-0:36]  Title slide.

"Hi, I'm Abhirup. This talk is about a question you can ask of almost any competitive
learning circuit: when a group of near-identical units competes to represent a set of
inputs, who ends up learning what -- and can we say anything rigorous about it?

The short version: the only randomness in our circuit is in the initial weights, and
that turns the whole learning process into a randomized algorithm for assignment. We
can analyse it the way we'd analyse balls into bins."

PAIR TALKS: if you present with a partner, introduce both of you here and say who
takes which half. The natural split is slides 2-9 (setup, Q1) and 10-20 (Q2, Q3).
""")
    footer(s, 1)

    # ---- 2. the problem
    s = new_slide(prs, 'The problem: N identical neurons, four patterns, who learns what?')
    picture(s, figs['setup'], cx=4.35, y=2.0, max_w=7.7, max_h=4.4)
    bullets(s, [
        'Fixed threshold. The **first** neuron to reach it wins and silences the rest.',
        'Only the winner learns.',
        'Four line patterns on a 3\u00d73 grid. **All four use the centre pixel.**',
        'We want four **different** owners. Two patterns on one neuron is a **collision**.',
        'That shared centre pixel is what makes this hard.',
    ], x=8.55, y=2.1, w=4.2, h=4.4, size=16, gap=18)
    notes(s, """
[0:36-1:56]  The setup. Spend time here, everything later depends on it.

Walk the diagram left to right: nine pixels, every pixel wired to every neuron, the
neurons in a column. Edges only carry spikes; each NEURON stores the weight for each of
its inputs. When a pattern is shown its three active pixels spike together, a volley,
and each neuron takes on charge equal to its score.

The first neuron to cross threshold fires, which triggers the inhibitory relay I, which
clears everybody else. Winner-take-all. And only that winner updates its weights.

Then the key structural point, which the whole analysis hangs on: all four patterns go
through the centre pixel. So one weight, a neuron's centre weight, counts towards its
score on all four patterns at once. Flag that now; it comes back on slide 10.
""")
    footer(s, 2)

    # ---- 3. why interesting
    s = new_slide(prs, 'Why this is worth analysing')
    bullets(s, [
        '**1.  Unsupervised competitive learning is hard to get right.**  No labels, no '
        'global error signal, just a local rule and a race. The usual failures are dead '
        'units, or everything collapsing onto one neuron. Normally patched by engineering '
        '(Diehl & Cook\u2019s adaptive thresholds) rather than analysed.',
        '**2.  I built this column over the summer, and it seemed to work.**  Wanted to see '
        'whether it holds up under rigour. Is there a reason behind the behaviour I saw, or '
        'did I get lucky with the seeds?',
        '**3.  If it survives the analysis, it motivates further work on the network itself.**',
    ], y=2.0, size=18, gap=26)
    notes(s, """
[1:56-2:59]  Motivation. Three reasons, and the middle one is the honest one. Say it
plainly, it is the most engaging thing on the slide.

One: getting a circuit to sort itself out with no labels and no global error signal is
genuinely hard. The standard failures are that a few units grab everything and the rest
go dead, or that everything piles onto one unit. The standard fixes are patches that
make the circuit harder to reason about rather than explanations of why it misbehaves.

Two: this column is a prototype I built over the summer, as part of a larger spiking
network project. It looked like it worked. That is exactly the point at which you should
get suspicious, because "it ran and the output looked right" is not evidence.

Three: the payoff either way. If the analysis holds up, it justifies extending the
thing. If it does not, it tells me which part is broken before I build on top of it.
""")
    footer(s, 3)

    # ---- 4. randomized algorithm framing
    s = new_slide(prs, 'Learning a column, read as a randomized algorithm')
    y = 1.62
    h = math(s, r'$W^{(0)}_{ji}=\tfrac{\theta}{4}\,u_{ji},\qquad '
                r'u_{ji}\stackrel{\mathrm{iid}}{\sim}\mathrm{U}(1-\delta,\,1+\delta)$',
             'init', cx=W / 2, y=y, fontsize=26, max_w=9.0)
    para(s, '\u03b8/4 sets where every weight starts.  u is a random nudge, within 4% of 1.  '
            'That nudge, plus the order patterns arrive in, is the only randomness here.',
         y=y + h + 0.12, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.5)
    bullets(s, [
        '**Input:** random starting weights, plus a schedule.',
        '**Output:** which neuron owns each pattern at the end.',
        '**Success:** four patterns, four different owners.',
    ], y=y + h + 0.75, size=18, gap=12)
    yq = y + h + 2.55
    para(s, 'Three questions', y=yq, size=19, bold=True, h=0.4)
    bullets(s, [
        '**Q1.**  How long does a neuron take to commit to one pattern?',
        '**Q2.**  Which neuron wins a pattern, and how often do two patterns clash?',
        '**Q3.**  Does training end with four different owners, and does order matter?',
    ], y=yq + 0.42, size=17, gap=9)
    notes(s, """
[2:59-4:01]  The framing slide. This is what makes it a randomized-algorithms talk
rather than a neuroscience talk.

Every weight starts at theta over four, times a random multiplier within four percent of
one. So the neurons start nearly identical, which is the point. Those multipliers, plus
the order patterns arrive in, are the only random bits in the entire system. Fix them and
everything that follows is decided.

So read the circuit as an algorithm: random input in, an assignment out, and success
means four patterns land on four different neurons. Everything after this is one of the
three questions.
""")
    footer(s, 4)

    # ---- 5. the model
    s = new_slide(prs, 'The model: score, then a local update for the winner only')
    y = 1.58
    h = math(s, r'$s_j(p)=\sum_{i\in A_p} w_{ji}$', 'score', cx=W / 2, y=y, fontsize=25)
    para(s, 'A neuron\u2019s score is just the sum of its own weights on the lit pixels.  '
            'w = a stored weight.  A_p = the three lit pixels.',
         y=y + h + 0.08, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.4)
    y2 = y + h + 0.68
    h2 = math(s, r'$w_{ki}\leftarrow\mathrm{clip}'
                 r'\Bigl(w_{ki}+\eta\,g(I)\,h(w_{ki})\,\varphi_{ki}\,\sigma_i\Bigr)$',
              'rule', cx=W / 2, y=y2, fontsize=25, max_w=9.5)
    para(s, 'Only the winner updates. The losers do not move.',
         y=y2 + h2 + 0.08, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.35)
    bullets(s, [
        '**\u03b7** is the learning rate, the overall step size.',
        '**\u03c3** is +1 on the lit pixels and \u20131 on the rest, so the winner gets '
        'better at this pattern and worse at everything else.',
        '**g** is large when the neuron got a moderate hit, small at either extreme.',
        '**h** is large while a weight is still undecided, small once it has committed.',
        '**\u03c6** is fixed wiring geometry, not noise. It is why diagonals are slower.',
    ], y=y2 + h2 + 0.55, size=16, gap=10)
    notes(s, """
[4:01-5:04]  The model. Do not read the equations symbol by symbol, walk the glossary.

Score first: when a pattern is shown, a neuron's score is the sum of its weights over
that pattern's three lit pixels. Highest score crosses threshold first and wins.

Then the update, and it applies to the winner only. Take the five terms in order, one
breath each. Eta is the step size. Sigma is the sign, so winning a pattern makes you
better at it and worse at the other six pixels. g and h are both throttles between zero
and one: g asks how hard the neuron was hit, h asks how committed the weight already is.
Both are biggest in the middle.

That is the self-limiting part worth landing: the neuron starts at full learning speed
and slows itself down as it specialises. Nothing schedules that.

Phi is fixed geometry from the layout. It scales how fast a weight learns, never how
much charge a spike delivers.
""")
    footer(s, 5)

    # ---- 6. approach
    s = new_slide(prs, 'Approach: condition, then average')
    bullets(s, [
        '**1.  Fix the starting weights.**  The run is then completely decided, so we can '
        'study what different starting points do.',
        '**2.  Average over the randomness.**  Find the typical outcome across all starting '
        'weights and all arrival orders.',
        '**3.  Check against an exact model.**  A NumPy column that matches the original '
        'simulator **bitwise**, so every number here comes from the same circuit.',
    ], y=2.1, size=19, gap=28)
    notes(s, """
[5:04-5:58]  Method. Three moves, one line each.

The move that makes this tractable: fix the starting weights. Once they are fixed there
is no randomness left and the run is decided. So we can make statements that hold for
every starting point, and only then average.

Second, average over the two dice: the starting weights and the arrival order.

Third, and this is the one to dwell on: the fast NumPy column is not an approximation of
the original simulator. It is tested to agree with it bitwise, same winners, same
weights, same charge. That buys a hundred thousand runs in seconds, which is what makes
everything later possible.
""")
    footer(s, 6)

    # ---- 7. roadmap
    s = new_slide(prs, 'Three questions, three answers')
    bullets(s, [
        '**Q1.  How long does a neuron take to commit to a pattern?**',
        ('Predictable, and we can prove limits it never falls outside.', 2),
        '',
        '**Q2.  Which neuron ends up with which pattern?**',
        ('Less fair than it looks. Patterns that share a pixel fight over the same neuron.', 2),
        '',
        '**Q3.  Does training finish with four different owners?**',
        ('Only if you teach them in the right order.', 2),
    ], y=1.95, size=19, gap=4)
    notes(s, """
[5:58-7:09]  Roadmap. Say the shape of the whole talk here so nobody is lost later.

Three questions, and one plain-English answer each. Do not give numbers yet, they come
with each section.

Q1 is essentially settled. How long a neuron takes to commit is predictable, and we can
prove limits it never falls outside.

Q2 is where most of the new work is, and it is the surprising one. Every neuron looks
equally likely to win, but patterns that share a pixel end up fighting over the same
neuron far more often than chance would suggest.

Q3 is where the interesting negative result lives. Whether you end up with four distinct
owners depends almost entirely on the order you teach in, not how much you train.

Say plainly that Q1 and Q2 we can prove things about, and Q3 is where the analysis runs
out. That sets up the last slide.
""")
    footer(s, 7)

    # ---- 8. Q1 sandwich
    s = new_slide(prs, 'Q1: how long until a neuron commits?')
    picture(s, figs['sandwich'], cx=9.95, y=2.05, max_w=5.9, max_h=4.0)
    h = math(s, r'$S_{n+1}-S_n=\eta\,g(S_n)\!\!\sum_{i\in A_p}\!\!\varphi_{ki}\,h(w_{ki})$',
             'recur', cx=3.35, y=2.15, fontsize=20, max_w=5.1)
    para(s, 'S\u2099 = the owner\u2019s score after n wins. How much it gains next depends on '
            'where it already is, so there is no formula to solve.',
         x=MARGIN, y=2.15 + h + 0.12, w=5.4, size=14, color=MUTED, h=0.7)
    bullets(s, [
        'So we trap it between two sequences we **can** solve.',
        'One always grows faster than the truth, one always slower.',
        'The real answer is stuck between them, for **every** starting point.',
        'Halve the learning rate and it takes twice as long.',
    ], x=MARGIN, y=2.15 + h + 0.9, w=5.4, size=17, gap=14)
    para(s, 'Caveat: the step that makes this work is checked numerically, not proved.',
         x=MARGIN, y=6.25, w=5.6, size=14, color=ORANGE, italic=True, h=0.6)
    notes(s, """
[7:09-8:12]  Q1, the technique.

First define what "committed" means here, concretely: the neuron has gone from needing
two volleys to fire down to needing just one. Its own weights can now carry it to
threshold on their own.

The equation on the left is how much its score grows per win. The problem is that the
growth depends on where it currently is, so there is no closed form to solve.

But we do not need one. Build a sequence that always grows faster than the truth, and
one that always grows slower. The real trajectory is trapped between them forever. That
is the whole technique, and the picture is exactly that: two envelopes with the real
thing inside.

Then the scaling: the step size is proportional to the learning rate, so halving the
rate doubles the time.

Be honest about the caveat in orange.
""")
    footer(s, 8)

    # ---- 9. Q1 empirical
    s = new_slide(prs, 'Q1: the limits hold, and the random start barely matters')
    picture(s, figs['tmat'], cx=4.2, y=2.0, max_w=6.4, max_h=4.1)
    bullets(s, [
        f'**Every run landed inside the predicted range.**  {n["TotalInits"]} random '
        f'starts, {n["BracketViolations"]} exceptions.',
        '**Changing the starting weights barely moves the answer.**  Across all those '
        'runs it shifted by only a few wins.',
        '**Changing the learning rate moves it a lot,** and exactly as predicted: double '
        'the rate, halve the time.',
        '**Diagonals are consistently slower than rows.**  That is the fixed wiring, not '
        'randomness.',
    ], x=7.7, y=2.2, w=5.0, h=4.3, size=17, gap=20)
    notes(s, """
[8:12-9:14]  Q1, the evidence. Four claims, and the plot backs the first two.

One: across a hundred and sixty thousand random starts, every single measured time fell
inside the range we proved. Zero exceptions. That is the bar chart against the marked
bounds.

Two: the spread is narrow. Changing the starting weights moves the answer by a handful
of wins, not by a factor.

Three: the learning rate is what actually controls it. We swept it over a sixteenfold
range and the product stayed flat to within one percent, which is exactly what "double
the rate, halve the time" predicts.

Four: diagonals sit consistently higher than rows, and that is the fixed wiring geometry
from slide 5, not noise.

The take-away for the rest of the talk: randomness barely affects HOW LONG. Where it
matters is WHO wins, and that is Q2 and Q3.
""")
    footer(s, 9)

    # ---- 10. Q2 the centre pixel
    s = new_slide(prs, 'Q2: fair chances do not mean independent outcomes')
    bullets(s, [
        'Every neuron is equally likely to win any one pattern. That part really is fair.',
        'But the four winners are **not independent**, and the reason is one pixel.',
    ], y=1.72, size=18, gap=11)
    y = 2.78
    h = math(s, r'$s_j(p)\;=\;\underbrace{c_j}_{\text{centre weight}}'
                r'\;+\;\underbrace{a^p_j}_{\text{its two outer pixels}}$',
             'split', cx=W / 2, y=y, fontsize=25, max_w=8.0)
    bullets(s, [
        'Split a neuron\u2019s score into its **centre** weight and its **other two**.',
        'The centre weight is drawn once, but the centre pixel is in **every** pattern.',
        'So one lucky centre weight is a head start on **all four patterns at once**.',
        'The clash comes from the patterns overlapping, not from the neurons.',
    ], y=y + h + 0.5, size=17, gap=13)
    notes(s, """
[9:14-10:17]  Q2, the intuition. This is the conceptual heart of the talk, go slowly.

Concede the easy half first: every neuron is equally likely to win any given pattern.
If you stopped there you would treat this as balls into bins and predict a clash rate of
one over N, the birthday answer. That prediction is wrong.

Here is why. Split a neuron's score into its centre weight plus its two outer weights
for that pattern. Centre weights are drawn independently across neurons, sure. But the
centre PIXEL is in all four patterns. So one lucky draw on the centre weight lifts that
neuron's score on all four patterns simultaneously.

That is the sentence to land: the correlation does not come from the neurons being
dependent on each other. It comes from the patterns overlapping.
""")
    footer(s, 10)

    # ---- 11. Q2 mixture formulas
    s = new_slide(prs, 'Q2: balls into unequal bins')
    y = 1.58
    h = math(s, r'$q_j(c)=\Pr\!\left[\,\text{neuron }j\text{ wins}\;\Big|\;c\,\right]$',
             'qc', cx=W / 2, y=y, fontsize=25, max_w=7.5)
    para(s, 'Hold the centre weights c fixed and redraw the rest. Then each neuron has its own '
            'fixed chance q of winning, and the four patterns pick independently.',
         y=y + h + 0.14, size=16, color=MUTED, align=PP_ALIGN.CENTER, h=0.6)
    y2 = y + h + 0.95
    h2 = math(s, r'$\Pr[\text{two patterns clash}]\;=\;\mathbb{E}\!\left[\sum_j q_j^2\right]'
                 r'\;\ge\;\frac1N$',
              'mix1', cx=W / 2, y=y2, fontsize=26, max_w=8.0)
    bullets(s, [
        'If every q were equal, this would be exactly 1/N, the birthday answer.',
        'They are never equal, so clashes are **always more likely** than that.',
        'Equal bins are the best case, and we never get equal bins.',
    ], y=y2 + h2 + 0.55, size=18, gap=14)
    notes(s, """
[10:17-11:28]  Q2, the formalism. The conditioning trick again, and keep it light.

Hold the centre weights fixed and redraw only the outer weights. Now each pattern's
outcome depends only on its own outer pixels, which are different for each pattern. So
with the centre weights pinned, every neuron has its own fixed chance q of winning, and
the four patterns choose independently.

That is the model: not balls into equal bins, but balls into UNEQUAL bins whose sizes
are themselves random.

Then the formula. The chance two patterns clash is the expected sum of the squares of
those chances. If every q were equal it would come out to exactly one over N, the
birthday answer. But a sum of squares is always at least that, and bigger whenever the
entries are uneven. Our entries are never even.

So the shared pixel costs you, provably, at every N. Next slide puts numbers on it.
""")
    footer(s, 11)

    # ---- 12. Q2 table
    s = new_slide(prs, 'Q2: the formulas match the simulation')
    rows = [
        ('At N = 8', 'Formula', 'Simulation', 'If it were fair'),
        ('Two patterns clash', n['RPairMixEight'], n['RPairMCEight'], '0.125'),
        ('All four get their own neuron', n['RDistMixEight'], n['RDistMCEight'], n['RDistUnifEight']),
        ('Neurons actually used', n['ROwnMixEight'], n['ROwnMCEight'], n['ROwnUnifEight']),
    ]
    table(s, rows, x=MARGIN, y=2.15, w=W - 2 * MARGIN,
          col_w=[5.3, 2.2, 2.2, 2.2], size=18)
    bullets(s, [
        '**Clashes happen about twice as often as fair chance predicts.**',
        f'**Eight neurons behave like about {n["RNeffEight"]}.**  Most of the column sits idle.',
        '**The maths and the experiment agree,** which tells us the derivation is right.',
    ], y=4.35, size=18, gap=18)
    notes(s, """
[11:28-12:31]  Q2, the numbers. Three takeaways, and they are on the slide.

First: clashes run at about 0.235 against 0.125 if the assignment were fair. Nearly
double. That is the headline.

Second, and this is the reframing people remember: with eight neurons you only get the
clash rate you would expect from about four. More than half the column is doing nothing.

Third, the agreement between the two middle columns. These are computed completely
differently. The simulation draws weights and counts winners. The formula column never
picks a winner at all. They agree to three digits, which checks the algebra and the
code. Say clearly that this is a check, not a second result, because overselling it is
the easy mistake.
""")
    footer(s, 12)

    # ---- 13. Q2 integral
    s = new_slide(prs, 'Q2: an exact formula for the clash rate')
    para(s, 'Instead of tracking weights, track how far each one sits below the best possible '
            'start. After rescaling those are plain uniform random numbers, and the winner is '
            'simply whoever is closest to the top.',
         y=1.6, size=17, color=MUTED, h=0.7)
    y = 2.5
    h = math(s, r'$p_N\;=\;N\!\int\!\!\int f(x,y)\,'
                r'\bigl[1-G(x,y)\bigr]^{N-1}\,dx\,dy$', 'integral',
             cx=W / 2, y=y, fontsize=26, max_w=9.0)
    para(s, 'f = how likely a candidate neuron is to sit at (x, y).   '
            'G = the chance a given rival beats it.',
         y=y + h + 0.12, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.4)
    bullets(s, [
        'A candidate wins both patterns only if **no rival** beats it, hence the power.',
        'This is **exact**, not an approximation. The only error is the integration.',
        f'It gives **{n["RIntExactEight"]}**, against **{n["RIntMCEight"]}** from a '
        f'two-million-run experiment.',
    ], y=y + h + 0.75, size=17, gap=14)
    notes(s, """
[12:31-13:25]  Q2, the exact formula.

First the change of view, which is a small but genuinely useful trick. Instead of
tracking weights, track the shortfall: how far each weight sits below the best possible
start. After rescaling, those are just plain uniform random numbers, and the winner is
whoever is closest to the top. Two benefits: the algebra gets clean, and the spread of
the starting weights drops out of the question entirely.

Then the formula. Pick a candidate neuron and ask where it sits. G is the chance a given
rival beats it. So one minus G is the chance that rival fails, and since the rivals are
independent you raise it to the power of how many there are. Multiply by the number of
candidates and add it all up.

Emphasise: this is exact, not an approximation. The only error is the numerical
integration. And it matches a two-million-run experiment to four digits.
""")
    footer(s, 13)

    # ---- 14. Q2 scaling
    s = new_slide(prs, 'Q2: how clashes fall off as the column grows')
    picture(s, figs['collision'], cx=9.85, y=1.95, max_w=5.9, max_h=3.8)
    bullets(s, [
        'To win **one** pattern a neuron needs three weights to come out high.',
        'To win **two** it needs five, because the centre one is shared.',
        'Needing five instead of six is why clashes fade **much more slowly** than if '
        'the patterns did not overlap.',
        'Adding neurons does help. It just helps far less than you would hope.',
    ], x=MARGIN, y=2.05, w=5.6, size=17, gap=16)
    y = 4.85
    h = math(s, r'$p_N\;\sim\;C_1\,N^{-2/3}$', 'asym', cx=3.4, y=y, fontsize=25, max_w=4.0)
    para(s, 'Good for large columns, about 10% off at N = 8. For eight neurons use the '
            'exact formula instead.',
         x=MARGIN, y=y + h + 0.18, w=5.6, size=14, color=MUTED, h=0.6)
    para(s, 'Dots: experiment. Dashed: the formula.',
         x=7.0, y=5.8, w=5.7, size=13, color=MUTED, h=0.4)
    notes(s, """
[13:25-14:27]  Q2, the scaling. This is a counting argument and you can deliver it in
thirty seconds. Do not put the algebra on the audience.

To win one pattern, a neuron needs its three weights on that pattern to come out high.
To win two patterns it needs five, not six, because the centre weight is shared between
them. That one shared weight is the whole story.

Needing five things to go right instead of six sounds like a small difference. It is
not. It means clashes fade off much more slowly as you add neurons than they would if
the patterns did not overlap. Adding neurons does help, it just helps far less than you
would hope.

The plot shows the three cases: patterns sharing nothing, sharing one pixel, sharing
two. Ours is the middle line.

Then the honest note: this clean formula is a large-column approximation. At eight
neurons it is about ten percent off, so for a real column you would use the exact
formula from the previous slide.
""")
    footer(s, 14)

    # ---- 15. Q2 capacity
    s = new_slide(prs, 'Q2: so how many neurons would it take?')
    para(s, 'If we want the four patterns to start on four different neurons, how big does the '
            'column need to be?',
         y=1.6, size=18, h=0.5)
    rows = [
        ('Chance of a clash at the start', 'Our four patterns', 'If they did not overlap'),
        (n['REpsA'], n['RNepsA'], n['RNepsBdayA']),
        (n['REpsB'], n['RNepsB'], n['RNepsBdayB']),
    ]
    table(s, rows, x=MARGIN, y=2.35, w=W - 2 * MARGIN,
          col_w=[6.0, 3.0, 2.9], size=18, head_h=0.5)
    bullets(s, [
        '**The shared pixel turns 120 neurons into about a thousand.**',
        '**Make it five times more reliable and you pay eleven times the neurons.**',
        '**These are large-column estimates.**  At N = 8 they say nothing useful, so there '
        'we use the exact formula.',
    ], y=4.35, size=18, gap=18)
    notes(s, """
[14:27-15:30]  Q2, the cost question. This is the comparison to a fair baseline.

The question on the slide is the practical one: how big does the column have to be
before the four patterns reliably start on four different neurons.

Read the table. If you want to be safe ninety-five percent of the time and the patterns
did not overlap, a hundred and twenty neurons would do. With our four overlapping
patterns you need about a thousand. Tighten it to ninety-nine percent and it is six
hundred against eleven and a half thousand.

So the second bullet: asking for ten times more reliability costs you roughly thirty
times the neurons. That is what the slow fall-off from the last slide actually means in
practice.

Then the honesty bullet. These are large-column estimates. At eight neurons the bound
comes out above one, which tells you nothing at all, so for small columns we use the
exact formula instead. And all of this is about the START, before any learning.
""")
    footer(s, 15)

    # ---- 16. Q3 capture window
    s = new_slide(prs, 'Q3: learning creates a short window')
    picture(s, figs['capture'], cx=9.4, y=2.0, max_w=5.8, max_h=4.0)
    bullets(s, [
        'Early on, the row\u2019s owner could take the column too. They share the centre.',
        'But every row win **raises** its centre weight and **lowers** the column\u2019s '
        'other two.',
        'So it makes itself worse at the column with every win it gets.',
        f'After about {n["CapWindowMaxEight"]} wins it can no longer take the column at all.',
        'That window is a **deadline**, and it is why order matters.',
    ], x=MARGIN, y=2.1, w=6.0, size=17, gap=16)
    notes(s, """
[15:30-16:19]  Q3, the mechanism. This is the bridge from the frozen picture to the
moving one. Everything so far held the weights still. Now let them move.

Take the row and the column. They share the centre pixel, so early on whichever neuron
owns the row is a real threat to take the column too.

But watch what row training actually does. It pushes up the three weights on the row,
including the centre, and pushes down the other six, which includes two of the column's
three pixels. So the row's owner is actively making itself worse at the column every
time it wins.

Its advantage decays, and after enough wins another neuron beats it there. We measured
this: the chance of taking the column falls off fast, and across twenty thousand probes
it never happened after about sixteen wins.

So there is a window, and the window is a deadline. If the column shows up late it is
safe. If it shows up early it may get swallowed. That is why the schedule matters.
""")
    footer(s, 16)

    # ---- 17. Q3 schedules
    s = new_slide(prs, 'Q3: training order decides the outcome')
    rows = [
        ('How we trained', 'Ended with four different owners'),
        ('One pattern at a time, 16 turns each', n['SeqSixteenEightPct']),
        ('One pattern at a time, 32 turns each', n['SeqThirtyTwoEightPct']),
        (f'Random order, {n["IidK"]} presentations', n['IidFinalEight']),
        (f'Shuffled blocks, {n["BlockK"]} presentations', n['BlockFinalEight']),
    ]
    table(s, rows, x=MARGIN, y=2.2, w=10.2, col_w=[6.6, 3.6], size=18)
    bullets(s, [
        '**Teach one pattern at a time and it works every single run.**',
        '**Shuffle them and it works about a third of the time,** despite far more training.',
        '**Order matters more than amount.**  This is the biggest effect in the project.',
    ], y=4.6, size=18, gap=18)
    notes(s, """
[16:19-17:08]  Q3, the headline result, with baselines.

Four schedules. Teach one pattern thirty-two times in a row before moving on and you get
four distinct owners in every single run. Interleave them at random for four thousand
presentations, which is vastly more total training, and you get thirty-six percent.
Shuffled blocks, thirty-three.

That is an enormous effect and the previous slide explains all of it. Teaching one
pattern at a time spends enough consecutive wins to walk past the capture window before
the next pattern shows up. Random order keeps introducing patterns while every window is
still open.

Caveats worth saying out loud, briefly: these measure whether the four patterns got
different owners, not any downstream accuracy, and the schedules are not matched for
length. And a hundred percent over twenty thousand runs is strong evidence but not a
guarantee for every possible start.
""")
    footer(s, 17)

    # ---- 18. Q3 race
    s = new_slide(prs, 'Q3: a race between arrival and commitment')
    para(s, 'Take just two patterns. Whichever arrives first gets some number of turns before '
            'the other shows up. Each extra turn is another coin flip, so short runs are common '
            'and long ones are rare.',
         y=1.6, size=17, color=MUTED, h=0.7)
    y = 2.5
    h = math(s, r'$\Pr[\text{they clash}]\;=\;\sum_{r\ge1}2^{-r}\,c(r)$',
             'race', cx=W / 2, y=y, fontsize=26, max_w=7.5)
    para(s, 'c(r) = the measured chance of a takeover after r wins, from the previous slide.   '
            '2\u207b\u02b3 = how likely that many turns are.',
         y=y + h + 0.12, size=15, color=MUTED, align=PP_ALIGN.CENTER, h=0.4)
    bullets(s, [
        'So we weigh each possible head start by how likely it is. This part is **exact**.',
        f'It predicts **{n["RRaceEight"]}** and simulation gives **{n["RRaceSimEight"]}**. '
        f'Both well under the untrained {n["RRaceInitEight"]}, so early training really does '
        f'separate owners.',
        '**With all four patterns it breaks down.** The races interfere with each other, '
        'and that is exactly where our analysis stops.',
    ], y=y + h + 0.72, size=17, gap=16)
    notes(s, """
[17:08-18:11]  Q3, the analysis, and the point where it runs out.

Restrict to two patterns, the row and the column. Whichever arrives first gets some
number of consecutive turns before the other appears. Each extra turn is another coin
flip, so one turn is common, five in a row is rare.

So the chance the two end up sharing an owner is just the takeover curve from the last
slide, weighted by how likely each head start is. That sum is exact.

It predicts 0.179 and the direct simulation gives 0.177, which is inside the confidence
interval. And both sit well below the untrained rate of 0.234, so those opening turns
really are doing separating work. Training helps, we can say by how much, and we can
prove it for two patterns.

Then the honest last bullet, and do not rush it. Put all four patterns in together and
the clean story breaks. The six pairwise races interfere, so you cannot just add them up
or treat them as independent. That interference is the main thing standing between us
and a real guarantee, and it is the first item on the last slide.
""")
    footer(s, 18)

    # ---- 19. lambda + cost & guarantees
    s = new_slide(prs, 'Q3: one ratio governs it, and what we can promise')
    picture(s, figs['lambda'], cx=3.5, y=2.0, max_w=5.5, max_h=3.6)
    para(s, 'Success does not depend on the learning rate and the starting spread separately, '
            'only on their ratio. Three different spreads land on one curve. We measured this '
            'but have not derived it.',
         x=MARGIN, y=5.8, w=6.1, size=15, color=MUTED, h=1.0)
    bullets(s, [
        '**Time.**  Halve the learning rate, double the wait.',
        '**Neurons.**  The overlap costs us roughly the 3/2 power of what a fair '
        'assignment would need.',
        '**We can prove:**  the commitment limits, the clash formulas, and the '
        'two-pattern race.',
        '**We assume:**  no leak, one winner per turn, fixed wiring.',
        '**Still open:**  the four-pattern case, and the ratio above.',
    ], x=7.0, y=2.1, w=5.7, h=4.6, size=17, gap=18)
    notes(s, """
[18:11-19:04]  Cost, guarantees, assumptions. This is the rubric slide. If you are over
time this is the one to compress, but do not skip it.

The plot is a nice empirical regularity. Sweep the learning rate and the starting spread
independently, and success does not depend on them separately. It depends only on the
ratio of the two. Three different spreads, and the curves land on top of each other. The
intuition is that early decisions turn on margins set by the spread, while each win
moves things by an amount set by the rate, so only the ratio matters. We have not
derived it, and that is on the slide.

Then run the right-hand column briskly. Time cost, neuron cost, then the three-way
split: what we can prove, what we are assuming, and what is still open. The assumptions
line matters. No leak and one winner per turn are real restrictions, not technicalities.
""")
    footer(s, 19)

    # ---- 20. takeaways
    s = new_slide(prs, 'Four things to take away')
    bullets(s, [
        f'**Overlap, not size, is the problem.**  One shared pixel nearly doubles clashes '
        f'and needs about {n["RNepsA"]} neurons where {n["RNepsBdayA"]} would do.',
        '**Timing is predictable, ownership is not.**  The random start barely changes how '
        'long learning takes, but it decides **who** wins.',
        f'**Order beats volume.**  One pattern at a time works every run. Shuffled gets '
        f'{n["IidFinalEight"]}, with far more training.',
        '**We can prove the start, not the finish.**  The opening assignment and the '
        'two-pattern race are exact. Four at once is open.',
    ], y=2.0, size=19, gap=28)
    para(s, 'Open question: can a purely local mechanism get this to work every time, with no '
            'extra bookkeeping bolted on?',
         y=6.1, size=18, bold=True, color=BLUE, h=0.6)
    notes(s, """
[19:04-19:40]  Close. Four takeaways, one line each. Do not elaborate, just land them.

Walk the four in order and let each stand on its own. They are the whole talk
compressed: overlap is the cost driver; timing is predictable but ownership is not;
order beats volume; and we can prove the start but not the finish.

End on the open question. It is the one that would actually matter if it worked, a
local mechanism that fixes the duplicate-unit problem without the engineering patches
that motivated the whole project in the first place.

"Thanks, happy to take questions."
""")
    footer(s, 20)

    out = os.path.join(OUT_DIR, 'slides.pptx')
    prs.save(out)
    print('wrote', os.path.relpath(out, ROOT),
          '(%d slides)' % len(prs.slides._sldIdLst))
    return out


if __name__ == '__main__':
    build()
