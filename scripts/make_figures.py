"""Figures for the report and slides, from results/*.json (and the deterministic
example trajectory, recomputed here). Writes report/figures/*.pdf.

Run from ra_project/:  python scripts/make_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ra.geometry import ring_phi                                     # noqa: E402
from ra.model import THETA, pattern_matrix, sample_init             # noqa: E402
from ra.theory import exact_trajectory, maturity_bracket            # noqa: E402

FIG = os.path.join(ROOT, 'report', 'figures')
RES = os.path.join(ROOT, 'results')

# Reference categorical palette, slots 1-3 (validated all-pairs, light mode).
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8.5,
    'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'lines.linewidth': 1.4, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})


def _load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def panel_sandwich(ax, fs=7.0, title=True):
    """One realization (N = 8, row) between the comparison sequences of Theorem 1."""
    N, pi = 8, 0
    A = np.nonzero(pattern_matrix()[pi])[0]
    phi = ring_phi(N)
    W0 = sample_init(np.random.default_rng(3), 1, N)[0]
    k = int(W0[:, A].sum(1).argmax())
    S, _ = exact_trajectory(W0[None, k, A], phi[None, k, A], 60)
    S = S[0]
    b = maturity_bracket(S[0], phi[k, A].sum(), phi[k, A].min(), phi[k, A].max())
    T_mat = int(np.argmax(S >= THETA))
    n_show = b['T_hi'] + 3
    n0 = 16                                           # zoom on the approach to theta
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(n0 + 0.5, 1.004, r'$\theta$', fontsize=fs, color=INK2, va='bottom')
    xs, ys = np.array(b['x_path']), np.array(b['y_path'])
    ax.plot(np.arange(len(xs)), xs / THETA, color=ORANGE, lw=1.2, ls=(0, (3, 1.5)))
    ax.plot(np.arange(len(ys)), ys / THETA, color=AQUA, lw=1.2, ls=(0, (3, 1.5)))
    ax.plot(np.arange(n_show), S[:n_show] / THETA, color=BLUE, lw=1.6)
    ax.text(27, xs[27] / THETA + 0.012, r'upper bound $x_n$', color=INK2, fontsize=fs,
            ha='right')
    ax.text(31, S[31] / THETA - 0.004, r'simulated $S_n$', color=INK, fontsize=fs, va='top')
    ax.text(30, ys[30] / THETA - 0.03, r'lower bound $y_n$', color=INK2, fontsize=fs,
            va='top')
    ylo = 0.875
    for t, lab, col, dy in ((b['T_lo'], r'$T_{\mathrm{lo}}$', ORANGE, 0.004),
                            (T_mat, r'$T_{\mathrm{mat}}$', BLUE, 0.03),
                            (b['T_hi'], r'$T_{\mathrm{hi}}$', AQUA, 0.004)):
        ax.plot([t, t], [ylo, 1.0], color=col, lw=0.7, ls=(0, (1, 1.5)))
        ax.text(t, ylo + dy, lab, ha='center', va='bottom', fontsize=fs - 0.5, color=INK2,
                bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
    ax.set_xlim(n0, n_show)
    ax.set_ylim(ylo, 1.035)
    ax.set_xlabel('wins $n$')
    ax.set_ylabel(r'active sum $S_n/\theta$')
    if title:
        ax.set_title(r'(a) Theorem 1 sandwich ($N{=}8$, row)', loc='left', color=INK)


def panel_tmat(ax, fs=6.5, title=True):
    """Distribution of T_mat over random initializations (N = 8) with support bounds."""
    pats = _load('q1_maturity.json')['by_N']['8']['patterns']
    groups = [('rows/cols', ('row 1', 'col 1'), BLUE),
              ('diagonals', ('diag \\', 'diag /'), ORANGE)]
    width = 0.42
    for gi, (lab, names, col) in enumerate(groups):
        counts = {}
        for nm in names:
            for t, c in pats[nm]['T_mat']['hist'].items():
                counts[int(t)] = counts.get(int(t), 0) + c
        ts = np.array(sorted(counts))
        p = np.array([counts[t] for t in ts]) / sum(counts.values())
        ax.bar(ts + (gi - 0.5) * width, p, width=width - 0.06, color=col, lw=0)
        lo = min(pats[nm]['bracket_support']['T_lo'] for nm in names)
        hi = max(pats[nm]['bracket_support']['T_hi'] for nm in names)
        y = 0.635 - 0.085 * gi
        ax.plot([lo, hi], [y, y], color=col, lw=1.2)
        ax.plot([lo, lo], [y - 0.014, y + 0.014], color=col, lw=1.2)
        ax.plot([hi, hi], [y - 0.014, y + 0.014], color=col, lw=1.2)
        ax.text(hi + 0.5, y, f'bound over all inits [{lo}, {hi}]', va='center',
                fontsize=fs, color=INK2)
        peak = ts[np.argmax(p)]
        ax.text(peak + (gi - 0.5) * width, p.max() + 0.012, lab, ha='center', fontsize=fs,
                color=INK)
    ax.set_xlim(35.5, 69)
    ax.set_ylim(0, 0.68)
    ax.set_xlabel(r'$T_{\mathrm{mat}}$ (wins until $S_n \geq \theta$)')
    ax.set_ylabel('fraction of initializations')
    if title:
        ax.set_title(r'(b) $T_{\mathrm{mat}}$ over 40k inits per class, $N{=}8$', loc='left',
                     color=INK)


def panel_collision(ax, fs=6.5, title=True):
    """Collision law on log-log axes: Monte Carlo against C_k N^{-(3-k)/3}."""
    q2 = _load('q2_collisions.json')
    for k, col in (('0', BLUE), ('1', ORANGE), ('2', AQUA)):
        rows = q2['pairwise'][k]
        Ns = np.array([r['N'] for r in rows])
        ps = np.array([r['p'] for r in rows])
        asym = np.array([r['asymptotic'] for r in rows])
        ax.plot(Ns, asym, color=col, lw=0.9, ls=(0, (3, 1.5)))
        ax.plot(Ns, ps, color=col, lw=0, marker='o', ms=3.2, markeredgecolor='white',
                markeredgewidth=0.5)
        slope = {'0': '-1', '1': '-2/3', '2': '-1/3'}[k]
        ax.text(Ns[-1] * 1.3, asym[-1], f'$k={k}$: ${slope}$', va='center', fontsize=fs,
                color=INK2)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlim(1.6, 1024 * 9)
    ax.set_xticks([2, 16, 128, 1024])
    ax.set_xticklabels(['2', '16', '128', '1024'])
    ax.set_xlabel('neurons $N$')
    ax.set_ylabel('P(same first owner)')
    if title:
        ax.set_title('(a) collision law', loc='left', color=INK)


def panel_capture(ax, fs=6.5, title=True):
    """Capture probability after n wins on p, with the largest observed window."""
    q3 = _load('q3_assignment.json')
    for N, col in (('8', BLUE), ('4', ORANGE)):
        c = q3['capture'][N]
        p = np.array(c['p_capture'])
        n = np.arange(len(p))
        ax.plot(n, p, color=col, lw=1.4)
        ax.text(n[1] + 0.6, p[1] + 0.012, f'$N={N}$', fontsize=fs, color=INK)
        ax.axvline(c['window_max'], color=col, lw=0.7, ls=(0, (1, 1.5)))
        ax.text(c['window_max'] + 0.6, 0.33 if N == '8' else 0.2,
                f'max\n{c["window_max"]}', fontsize=fs - 0.5, color=INK2)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel('wins $n$ on $p$ before $q$')
    ax.set_ylabel('P(owner of $p$ wins $q$)')
    if title:
        ax.set_title('(b) capture window', loc='left', color=INK)


def panel_lambda(ax, fs=6.0, title=True):
    """Final one-to-one rate under i.i.d. order against lambda, three jitter levels."""
    lam = _load('q3_lambda.json')
    for delta, col in ((0.02, BLUE), (0.04, ORANGE), (0.08, AQUA)):
        pts = sorted((p for p in lam['points'] if p['N'] == 8 and p['delta'] == delta),
                     key=lambda p: p['lam'])
        x = np.array([p['lam'] for p in pts])
        y = np.array([p['p_final'] for p in pts])
        ax.plot(x, y, color=col, lw=1.2, marker='o', ms=3, markeredgecolor='white',
                markeredgewidth=0.5)
        ax.text(x[-1] * 1.2, y[-1], f'$\\delta={delta}$', fontsize=fs, color=INK2,
                va='center')
    ax.set_xscale('log')
    ax.set_ylim(0, 1)
    ax.set_xlim(None, ax.get_xlim()[1] * 5)
    ax.set_xlabel(r'$\lambda=\eta/(\delta\theta)$')
    ax.set_ylabel('P(one-to-one), i.i.d.')
    if title:
        ax.set_title(r'(c) collapse in $\lambda$', loc='left', color=INK)


def save(fig, out):
    # No creation date, so the PDF is byte-reproducible across runs.
    fig.savefig(out, metadata={'CreationDate': None})
    fig.savefig(out.replace('.pdf', '.png'), dpi=200)
    plt.close(fig)
    print('wrote', os.path.relpath(out, ROOT))


def fig_q1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.05),
                                   gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    panel_sandwich(ax1)
    panel_tmat(ax2)
    fig.tight_layout(w_pad=1.2)
    save(fig, os.path.join(FIG, 'fig_q1.pdf'))


def fig_q2q3():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.5, 1.95),
                                        gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    panel_collision(ax1, fs=5.8)
    panel_capture(ax2)
    panel_lambda(ax3)
    fig.tight_layout(w_pad=0.8)
    save(fig, os.path.join(FIG, 'fig_q2q3.pdf'))


def fig_progress():
    """Progress report: one 2x2 figure (T_mat, collision law, capture, lambda collapse)."""
    fig, axs = plt.subplots(2, 2, figsize=(5.5, 3.3))
    panel_tmat(axs[0, 0], fs=6.0, title=False)
    axs[0, 0].set_title(r'(a) $T_{\mathrm{mat}}$ over 40k inits per class, $N{=}8$',
                        loc='left', color=INK)
    panel_collision(axs[0, 1], fs=6.0, title=False)
    axs[0, 1].set_title('(b) collision law at first contact', loc='left', color=INK)
    panel_capture(axs[1, 0], fs=6.5, title=False)
    axs[1, 0].set_title('(c) capture window', loc='left', color=INK)
    panel_lambda(axs[1, 1], fs=6.0, title=False)
    axs[1, 1].set_title(r'(d) one-to-one rate collapses in $\lambda$', loc='left', color=INK)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    save(fig, os.path.join(FIG, 'fig_progress.pdf'))


def slide_figures():
    """One panel per file at slide size (16:9 deck, larger type), without panel titles."""
    out_dir = os.path.join(ROOT, 'slides', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    # Sized for a 16:9 Beamer frame (about 6.3 in wide) so they are placed at ~1:1 scale.
    with plt.rc_context({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'lines.linewidth': 1.8}):
        for name, fn, size, fs in (('sandwich', panel_sandwich, (3.4, 2.4), 8),
                                   ('tmat', panel_tmat, (3.6, 2.4), 7),
                                   ('collision', panel_collision, (4.4, 2.5), 8),
                                   ('capture', panel_capture, (3.3, 2.3), 8),
                                   ('lambda', panel_lambda, (3.3, 2.4), 8)):
            fig, ax = plt.subplots(figsize=size)
            fn(ax, fs=fs, title=False)
            fig.tight_layout()
            save(fig, os.path.join(out_dir, f'{name}.pdf'))


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    have = lambda n: os.path.exists(os.path.join(RES, n))           # noqa: E731
    fig_q1()
    if have('q2_collisions.json') and have('q3_assignment.json') and have('q3_lambda.json'):
        fig_q2q3()
        fig_progress()
        slide_figures()
