"""Q3 first contact under random order: a race against the capture window.

Restricted to two patterns p, q sharing the centre, an i.i.d. uniform schedule is a fair
coin. The first pattern X is presented R >= 1 times before the other, P(R = r) = 2^-r,
and X's first owner wins all R (Lemma 1, absorption). The other pattern then goes to
X's owner with probability c(r), the capture curve of q3_assignment.py. Because the
capture set is always an initial interval {0, ..., n*} (0 violations measured),
c(r) = P(n* >= r) and

    P(p and q share their first-contact owner) = sum_{r>=1} 2^-r c(r) = E[1 - 2^-n*]

(n* := 0 when there is no capture at all). This is exact in a two-pattern world; with
all four lines interleaved, other neurons' wins also move the scores, so the formula is
checked there too.

Writes results/q3_race.json. Run from ra_project/:  python scripts/q3_race.py
(needs results/q3_assignment.json; about 3 minutes).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ra.geometry import ring_phi                                     # noqa: E402
from ra.model import ColumnModel, pattern_matrix, sample_init        # noqa: E402
from ra.protocols import iid_schedule, run_presentations             # noqa: E402

X = pattern_matrix()


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def first_contact(sched, win, n_pat):
    rows = np.arange(sched.shape[0])
    if not all((sched == p).any(1).all() for p in range(n_pat)):
        raise AssertionError('a pattern was never presented')
    return np.stack([win[rows, np.argmax(sched == p, 1)] for p in range(n_pat)], 1)


def main():
    with open(os.path.join(ROOT, 'results', 'q3_assignment.json')) as fh:
        capture = json.load(fh)['capture']
    out = {}
    M, K = 20000, 200
    for N in (8, 4):
        cap = capture[str(N)]
        c = np.array(cap['p_capture'])
        r = np.arange(len(c))
        formula = float((2.0 ** -r[1:] * c[1:]).sum())
        # the same number from the window histogram: E[1 - 2^-n*]
        hist = {int(k): v for k, v in cap['window_hist'].items()}
        n_star = np.array([max(k, 0) for k, v in hist.items() for _ in range(v)])
        from_window = float((1 - 2.0 ** -n_star).mean())
        rng = np.random.default_rng(40 + N)
        # two-pattern world: row and column only
        col = ColumnModel(sample_init(rng, M, N), ring_phi(N))
        sched = rng.integers(0, 2, size=(M, K))
        win, _ = run_presentations(col, sched, X=X[:2])
        f2 = first_contact(sched, win, 2)
        two = float((f2[:, 0] == f2[:, 1]).mean())
        # four-pattern world, every pair
        col = ColumnModel(sample_init(rng, M, N), ring_phi(N))
        sched = iid_schedule(rng, M, K, 4)
        win, _ = run_presentations(col, sched)
        f4 = first_contact(sched, win, 4)
        pairs = [float((f4[:, a] == f4[:, b]).mean())
                 for a, b in itertools.combinations(range(4), 2)]
        out[N] = dict(N=N, M=M, K=K, formula=formula, from_window=from_window,
                      init_collision=float(c[0]),
                      two_pattern=two, two_pattern_ci=wilson(two, M),
                      four_pattern_pairs=pairs, four_pattern_mean=float(np.mean(pairs)))
        print(f'N={N}: E[1-2^-n*] = {formula:.4f} (window hist {from_window:.4f}); '
              f'two-pattern sim {two:.4f} {wilson(two, M)}; four-pattern pairs '
              f'{np.round(pairs, 4)} mean {np.mean(pairs):.4f}; init {c[0]:.4f}', flush=True)
    path = os.path.join(ROOT, 'results', 'q3_race.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
