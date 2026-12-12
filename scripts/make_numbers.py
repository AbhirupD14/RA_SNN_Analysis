"""Write report/generated/numbers.tex: one LaTeX macro per number quoted in the
report and slides, read from results/*.json, so no number is ever typed by hand.

Run from ra_project/:  python scripts/make_numbers.py
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'report', 'generated', 'numbers.tex')

WORDS = {4: 'Four', 8: 'Eight'}


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def pct(x, nd=1):
    return f'{100 * x:.{nd}f}\\%'


def main():
    m = {}
    q1 = load('q1_maturity.json')
    if q1:
        m['QoneM'] = f"{q1['config']['M']:,}".replace(',', '{,}')
        for N in (4, 8):
            pats = q1['by_N'][str(N)]['patterns']
            w = WORDS[N]
            for cls, names in (('Line', ('row 1', 'col 1')), ('Diag', ('diag \\', 'diag /'))):
                rs = [pats[n] for n in names]
                m[f'Tmat{cls}Min{w}'] = min(r['T_mat']['min'] for r in rs)
                m[f'Tmat{cls}Max{w}'] = max(r['T_mat']['max'] for r in rs)
                m[f'Tmat{cls}Mean{w}'] = f"{sum(r['T_mat']['mean'] for r in rs) / 2:.1f}"
                m[f'Tcap{cls}Min{w}'] = min(r['T_cap']['min'] for r in rs)
                m[f'Tcap{cls}Max{w}'] = max(r['T_cap']['max'] for r in rs)
                m[f'Tcap{cls}Mean{w}'] = f"{sum(r['T_cap']['mean'] for r in rs) / 2:.0f}"
                m[f'Blo{cls}{w}'] = min(r['bracket_support']['T_lo'] for r in rs)
                m[f'Bhi{cls}{w}'] = max(r['bracket_support']['T_hi'] for r in rs)
                m[f'Bwidth{cls}{w}'] = (
                    f"{sum(r['bracket_subsample']['width_mean'] for r in rs) / 2:.1f}")
                m[f'BloClosed{cls}{w}'] = f"{min(r['bracket_support']['T_lo_closed'] for r in rs):.1f}"
                m[f'BhiClosed{cls}{w}'] = max(r['bracket_support']['T_hi_closed'] for r in rs)
            fw = [f for r in pats.values() for f in r['first_winner_freq']]
            m[f'FirstWinMin{w}'] = f'{min(fw):.3f}'
            m[f'FirstWinMax{w}'] = f'{max(fw):.3f}'
        checks = [r for N in (4, 8) for r in q1['by_N'][str(N)]['patterns'].values()]
        m['BracketChecked'] = sum(r['bracket_subsample']['n'] for r in checks)
        m['BracketViolations'] = sum(r['bracket_subsample']['violations'] for r in checks)
        m['ExactAll'] = 'all' if all(r['exact_recursion_matches'] for r in checks) else 'NOT all'
        m['LagAll'] = 'all' if all(list(r['T_one_minus_T_mat']) == ['2'] for r in checks) \
            else 'NOT all'
        m['TotalInits'] = f"{8 * q1['config']['M']:,}".replace(',', '{,}')
        sw = q1['eta_sweep']
        m['EtaTMin'] = f"{min(s['eta_T_mean'] for s in sw):.1f}"
        m['EtaTMax'] = f"{max(s['eta_T_mean'] for s in sw):.1f}"
        m['EtaMin'] = f"{min(s['eta'] for s in sw):g}"
        m['EtaMax'] = f"{max(s['eta'] for s in sw):g}"
        m['TsymMat'] = q1['symmetric']['T_mat']
        m['CsymOverThreeEta'] = f"{q1['symmetric']['C_over_3eta']:.1f}"
        m['Csym'] = f"{q1['symmetric']['C']:.0f}"

    q2 = load('q2_collisions.json')
    if q2:
        m['Cone'] = f"{q2['C']['1']:.3f}"
        m['Ctwo'] = f"{q2['C']['2']:.3f}"
        for k, kw in (('0', 'Zero'), ('1', 'One'), ('2', 'Two')):
            rows = {r['N']: r for r in q2['pairwise'][k]}
            for N in (4, 8, 1024):
                w = WORDS.get(N, 'Big')
                m[f'Pcoll{kw}{w}'] = f"{rows[N]['p']:.3f}"
                m[f'PcollAsym{kw}{w}'] = f"{rows[N]['asymptotic']:.3f}"
            m[f'PcollRatioBig{kw}'] = f"{rows[1024]['p'] / rows[1024]['asymptotic']:.3f}"
        fd = q2['four_distinct']
        for N in (4, 8):
            m[f'FourDistinct{WORDS[N]}'] = f"{fd[str(N)]['p']:.3f}"
            m[f'FourBirthday{WORDS[N]}'] = f"{fd[str(N)]['birthday_independent']:.3f}"

    q3 = load('q3_assignment.json')
    if q3:
        for N in (4, 8):
            w = WORDS[N]
            c = q3['capture'][str(N)]
            pc = c['p_capture']
            m[f'CapZero{w}'] = f'{pc[0]:.3f}'
            m[f'CapOne{w}'] = f'{pc[1]:.3f}'
            m[f'CapFive{w}'] = f'{pc[5]:.3f}'
            m[f'CapTen{w}'] = f'{pc[10]:.3f}'
            m[f'CapWindowMax{w}'] = c['window_max']
            m[f'CapWindowMean{w}'] = f"{c['window_mean_given_collision']:.1f}"
            m[f'CapPrefixViol{w}'] = c['prefix_violations']
            m[f'CapM{w}'] = f"{c['M']:,}".replace(',', '{,}')
            seq = {s['n_seq']: s for s in q3['sequential'][str(N)]}
            for n, nw in ((1, 'One'), (8, 'Eight'), (16, 'Sixteen'), (32, 'ThirtyTwo'),
                          (64, 'SixtyFour')):
                m[f'Seq{nw}{w}'] = f"{seq[n]['p']:.3f}"
                m[f'Seq{nw}{w}Pct'] = pct(seq[n]['p'])
            for r in q3['random'][str(N)]:
                kind = 'Iid' if r['kind'] == 'iid' else 'Block'
                m[f'{kind}First{w}'] = pct(r['p_first'])
                m[f'{kind}Final{w}'] = pct(r['p_final'])
                m[f'{kind}FinalLo{w}'] = pct(r['ci_final'][0])
                m[f'{kind}FinalHi{w}'] = pct(r['ci_final'][1])
                m[f'{kind}Repaired{w}'] = pct(r['repaired'])
                m[f'{kind}Broken{w}'] = pct(r['broken'])
                m[f'{kind}Stable{w}'] = pct(r['stable_last_20pct'])
                m[f'{kind}K'] = r['K']
                m[f'{kind}M'] = f"{r['M']:,}".replace(',', '{,}')

    lam = load('q3_lambda.json')
    if lam:
        for N in (4, 8):
            w = WORDS[N]
            pts = [p for p in lam['points'] if p['N'] == N]
            groups = {}
            for p in pts:
                groups.setdefault(round(p['lam'], 6), []).append(p['p_final'])
            shared = {k: v for k, v in groups.items() if len(v) > 1}
            m[f'LamMaxSpread{w}'] = f"{max(max(v) - min(v) for v in shared.values()):.3f}"
            lo = min(pts, key=lambda p: p['lam'])
            hi = max(pts, key=lambda p: p['lam'])
            m[f'LamFinalLow{w}'] = f"{lo['p_final']:.3f}"
            m[f'LamFinalHigh{w}'] = f"{hi['p_final']:.3f}"
            m['LamLow'] = f"{lo['lam']:.4g}"
            m['LamHigh'] = f"{hi['lam']:.4g}"

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        fh.write('% Generated by scripts/make_numbers.py from results/*.json. Do not edit.\n')
        for k in sorted(m):
            if not k.isalpha():
                raise ValueError(f'macro name must be letters only: {k}')
            fh.write(f'\\newcommand{{\\num{k}}}{{{m[k]}}}\n')
    print(f'wrote {os.path.relpath(OUT, ROOT)} ({len(m)} macros)')


if __name__ == '__main__':
    main()
