"""Q3: does uniqueness depend on eta and delta only through lambda = eta / (delta * theta)?

Early decisions (first contact, capture) happen within a few wins, while every weight is
still near theta/4. There, score margins between neurons scale with the jitter delta*theta
and per-win score changes scale with eta, so to first order only their ratio should
matter. This sweep runs the i.i.d. random-order schedule over a grid of (delta, eta) and
records the first-contact and final one-to-one rates against lambda.

Writes results/q3_lambda.json. Run from ra_project/:  python scripts/q3_lambda.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ra.geometry import ring_phi                                     # noqa: E402
from ra.model import THETA, ColumnModel, sample_init                 # noqa: E402
from ra.protocols import iid_schedule, run_presentations             # noqa: E402

DELTAS = (0.02, 0.04, 0.08)
ETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def one_to_one(assign):
    s = np.sort(assign, 1)
    return (np.diff(s, axis=1) != 0).all(1)


def run_point(N, delta, eta, M, seed):
    rng = np.random.default_rng(seed)
    col = ColumnModel(sample_init(rng, M, N, jitter=delta), ring_phi(N), eta=eta)
    # enough presentations for ~250 wins per pattern beyond maturity at this eta
    K = int(4 * (250 + 2 * 170 / eta))
    sched = iid_schedule(rng, M, K, 4)
    win, _ = run_presentations(col, sched)
    rows = np.arange(M)
    first = np.stack([win[rows, np.argmax(sched == p, 1)] for p in range(4)], 1)
    final = np.stack([win[rows, K - 1 - np.argmax((sched == p)[:, ::-1], 1)]
                      for p in range(4)], 1)
    f, g = one_to_one(first).mean(), one_to_one(final).mean()
    return dict(N=N, delta=delta, eta=eta, lam=eta / (delta * THETA), M=M, K=K,
                p_first=float(f), ci_first=wilson(f, M),
                p_final=float(g), ci_final=wilson(g, M))


def main(M):
    out = dict(points=[])
    for N in (8, 4):
        for delta in DELTAS:
            for eta in ETAS:
                t0 = time.time()
                r = run_point(N, delta, eta, M, seed=int(1000 * delta) * 100 + int(eta * 10))
                out['points'].append(r)
                print(f'N={N} delta={delta:.2f} eta={eta:5.1f} lambda={r["lam"]:.4f}  '
                      f'first {r["p_first"]:.3f}  final {r["p_final"]:.3f}  '
                      f'({time.time() - t0:.0f}s)', flush=True)
    path = os.path.join(os.path.dirname(HERE), 'results', 'q3_lambda.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', os.path.relpath(path, os.path.dirname(HERE)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--M', type=int, default=5000)
    main(ap.parse_args().M)
