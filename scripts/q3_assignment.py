"""Q3 (preliminary): when is the pattern -> neuron assignment one-to-one?

(a) capture curve. The owner k of pattern p is trained for n wins on p alone; then a
    second pattern q (sharing the centre pixel) is presented once, with the protocol's
    exact timing. P(k captures q | n), and each realization's capture window
    n* = max{n : k captures q}, are measured by probing copies of the state.
(b) sequential teaching: each pattern n_seq times in a row (random pattern order),
    then one test presentation per pattern; one-to-one rate vs n_seq.
(c) random order: i.i.d. uniform presentations and shuffled blocks, K presentations.
    Final assignment pi(p) = winner of p's last presentation; first-contact assignment =
    winner of p's first presentation. One-to-one rates with Wilson intervals, and
    collisions at first contact split into repaired and permanent.

Writes results/q3_assignment.json. Run from ra_project/:  python scripts/q3_assignment.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ra.geometry import ring_phi                                     # noqa: E402
from ra.model import ColumnModel, pattern_matrix, sample_init        # noqa: E402
from ra.protocols import (block_schedule, iid_schedule,              # noqa: E402
                          run_presentations)

X = pattern_matrix()
P_IDX, Q_IDX = 0, 1                     # row 1 -> col 1 (share the centre pixel)


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def first_win_after(col, x, max_b=8):
    """Step ``col`` with input x until every run has fired once; return the winners."""
    win = np.full(col.M, -1)
    for _ in range(max_b):
        w = col.step(x)
        new = (win < 0) & (w >= 0)
        win[new] = w[new]
        if (win >= 0).all():
            return win
    raise RuntimeError('probe did not fire')


def capture_curve(N, M, n_max, seed):
    rng = np.random.default_rng(seed)
    W0 = sample_init(rng, M, N)
    col = ColumnModel(W0, ring_phi(N))
    owner = W0[:, :, X[P_IDX]].sum(2).argmax(1)
    q_init = W0[:, :, X[Q_IDX]].sum(2).argmax(1)
    captured = np.zeros((M, n_max + 1), dtype=bool)
    # n = 0: q presented first (no p training): k wins q iff it is q's init argmax
    captured[:, 0] = owner == q_init
    nw = np.zeros(M, dtype=np.int64)
    while nw.min() < n_max:
        pend = col.pending_winner()
        due = (pend >= 0) & (nw < n_max)
        if due.any():
            # win nw+1 happens on this boundary for these runs: the protocol would
            # switch to q now; probe a copy (other rows' probe results are ignored)
            probe = copy.deepcopy(col)
            probe.step(X[Q_IDX])           # this boundary: the p win, emitting q
            got = first_win_after(probe, X[Q_IDX]) == owner
            r = np.nonzero(due)[0]
            captured[r, nw[r] + 1] = got[r]
            nw[r] += 1
        col.step(X[P_IDX])
    p_cap = captured.mean(0)
    # capture window per realization and monotonicity (captured set is a prefix)
    last = np.where(captured.any(1), n_max - np.argmax(captured[:, ::-1], 1), -1)
    prefix = np.array([captured[m, :last[m] + 1].all() if last[m] >= 0 else True
                       for m in range(M)])
    hist = np.bincount(last + 1, minlength=n_max + 2)
    return dict(N=N, M=M, p_capture=p_cap.tolist(),
                ci=[wilson(p, M) for p in p_cap],
                p_init_collision=float(captured[:, 0].mean()),
                window_max=int(last.max()), window_mean_given_collision=float(
                    last[captured[:, 0]].mean()) if captured[:, 0].any() else None,
                window_hist={int(i - 1): int(c) for i, c in enumerate(hist) if c},
                prefix_violations=int((~prefix).sum()))


def one_to_one(assign):
    s = np.sort(assign, 1)
    return (np.diff(s, axis=1) != 0).all(1)


def sequential(N, M, n_seq, seed):
    rng = np.random.default_rng(seed)
    col = ColumnModel(sample_init(rng, M, N), ring_phi(N))
    order = rng.permuted(np.tile(np.arange(4), (M, 1)), axis=1)
    sched = np.concatenate([np.repeat(order, n_seq, axis=1), order], axis=1)
    win, _ = run_presentations(col, sched)
    test = win[:, -4:]
    assign = np.empty((M, 4), dtype=np.int64)
    assign[np.arange(M)[:, None], order] = test
    ok = one_to_one(assign)
    return dict(N=N, M=M, n_seq=n_seq, p=float(ok.mean()), ci=wilson(ok.mean(), M))


def random_order(N, M, K, kind, seed):
    rng = np.random.default_rng(seed)
    col = ColumnModel(sample_init(rng, M, N), ring_phi(N))
    sched = (iid_schedule(rng, M, K, 4) if kind == 'iid'
             else block_schedule(rng, M, K // 4, 4))
    t0 = time.time()
    win, _ = run_presentations(col, sched)
    rows = np.arange(M)
    first = np.empty((M, 4), dtype=np.int64)
    final = np.empty((M, 4), dtype=np.int64)
    late = np.empty((M, 4), dtype=np.int64)           # winner at ~80% of the run
    for p in range(4):
        hit = sched == p
        fi = np.argmax(hit, 1)
        la = K - 1 - np.argmax(hit[:, ::-1], 1)
        cut = np.where(hit[:, :int(0.8 * K)].any(1),
                       int(0.8 * K) - 1 - np.argmax(hit[:, :int(0.8 * K)][:, ::-1], 1), fi)
        if not hit.any(1).all():
            raise AssertionError('a pattern never presented')
        first[:, p] = win[rows, fi]
        final[:, p] = win[rows, la]
        late[:, p] = win[rows, cut]
    ok_first, ok_final = one_to_one(first), one_to_one(final)
    stable = (late == final).all(1)
    n_owned = np.array([len(set(r)) for r in final])
    return dict(N=N, M=M, K=K, kind=kind, seconds=time.time() - t0,
                p_first=float(ok_first.mean()), ci_first=wilson(ok_first.mean(), M),
                p_final=float(ok_final.mean()), ci_final=wilson(ok_final.mean(), M),
                repaired=float((~ok_first & ok_final).mean()),
                broken=float((ok_first & ~ok_final).mean()),
                permanent=float((~ok_first & ~ok_final).mean()),
                stable_last_20pct=float(stable.mean()),
                distinct_owners_hist={int(v): int(c) for v, c in
                                      zip(*np.unique(n_owned, return_counts=True))})


def main(quick):
    M = 2000 if quick else 20000
    out = dict(capture={}, sequential={}, random={})
    for N in (8, 4):
        r = capture_curve(N, M, 100, seed=31 + N)
        out['capture'][N] = r
        print(f'N={N} capture: P(init coll)={r["p_init_collision"]:.3f} '
              f'P(n=1)={r["p_capture"][1]:.3f} P(n=10)={r["p_capture"][10]:.3f} '
              f'P(n=30)={r["p_capture"][30]:.4f} window max={r["window_max"]} '
              f'prefix viol={r["prefix_violations"]}', flush=True)
        out['sequential'][N] = []
        for n_seq in (1, 2, 4, 8, 16, 32, 64, 128):
            s = sequential(N, M, n_seq, seed=100 + n_seq)
            out['sequential'][N].append(s)
            print(f'N={N} sequential n_seq={n_seq:3d}  one-to-one {s["p"]:.4f}', flush=True)
        out['random'][N] = []
        for kind in ('iid', 'block'):
            r = random_order(N, M, 2000 if quick else 4000, kind, seed=7 + N)
            out['random'][N].append(r)
            print(f'N={N} {kind:5s} first-contact 1:1 {r["p_first"]:.4f}  final 1:1 '
                  f'{r["p_final"]:.4f} {r["ci_final"]}  repaired {r["repaired"]:.4f} '
                  f'broken {r["broken"]:.4f}  stable {r["stable_last_20pct"]:.4f}  '
                  f'({r["seconds"]:.0f}s)', flush=True)
    path = os.path.join(os.path.dirname(HERE), 'results',
                        'q3_assignment_quick.json' if quick else 'q3_assignment.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', os.path.relpath(path, os.path.dirname(HERE)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    main(ap.parse_args().quick)
