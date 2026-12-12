"""Q1 / Q2: specialization time and first-winner distribution under one repeated pattern.

For each column size N and pattern, M random initializations are simulated with the
reduced model (bitwise equal to the engine; tests/test_differential.py). Measured:

* first winner (Q2): frequency of each neuron, and the absorption check (the first
  winner wins every presentation of its pattern);
* T_mat: wins until the owner's active sum reaches theta;
* T_one: the win at which the owner first fires on a single volley (= T_mat + 2);
* T_cap: wins until every active weight sits at the theta/2 cap;
* the Theorem 1 bracket per realization (checked on a subsample) and over the whole
  support of the initialization;
* the learning-rate scaling T_mat * eta for an eta sweep.

Writes results/q1_maturity.json. Run from ra_project/:  python scripts/q1_maturity.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ra.geometry import ring_phi                                     # noqa: E402
from ra.model import (DEFAULT_PARAMS, PATTERN_NAMES, THETA, ColumnModel,  # noqa: E402
                      pattern_matrix, sample_init)
from ra.theory import (closed_form_C, exact_trajectory, first_index,  # noqa: E402
                       maturity_bracket)

X = pattern_matrix()
CAP = DEFAULT_PARAMS['cap']


def simulate_single_pattern(N, pi, M, K, seed, params=None):
    """Hold pattern ``pi``; return owner, S (M, K+1) and the single-volley flags."""
    params = params or {}
    phi = ring_phi(N)
    A = np.nonzero(X[pi])[0]
    rng = np.random.default_rng(seed)
    W0 = sample_init(rng, M, N)
    col = ColumnModel(W0, phi, **params)
    owner = W0[:, :, A].sum(2).argmax(1)                  # predicted first winner
    rows = np.arange(M)
    S = np.full((M, K + 1), np.nan)
    S[:, 0] = col.W[rows, owner][:, A].sum(1)
    full = np.zeros((M, K), dtype=bool)                    # all active weights at cap
    single = np.zeros((M, K), dtype=bool)
    nw = np.zeros(M, dtype=np.int64)
    last = np.full(M, -10)
    t = 0
    while nw.min() < K:
        win = col.step(X[pi])
        t += 1
        f = win >= 0
        if not (win[f] == owner[f]).all():
            raise AssertionError('absorption violated: a non-owner won')
        r = np.nonzero(f & (nw < K))[0]
        single[r, nw[r]] = (t - last[r]) == 1
        w_act = col.W[r, owner[r]][:, A]
        full[r, nw[r]] = (w_act >= CAP).all(1)
        nw[r] += 1
        last[r] = t
        S[r, nw[r]] = w_act.sum(1)
    if not (col.wins.sum(1) == col.wins[rows, owner]).all():
        raise AssertionError('absorption violated')
    return dict(W0=W0, owner=owner, S=S, single=single, full=full, phi=phi, A=A)


def hist(values):
    v, c = np.unique(values, return_counts=True)
    return {int(a): int(b) for a, b in zip(v, c)}


def summarize(values):
    values = np.asarray(values)
    return dict(min=int(values.min()), max=int(values.max()),
                mean=float(values.mean()), sd=float(values.std(ddof=1)),
                hist=hist(values))


def run(M, K, n_check, out):
    res = dict(config=dict(M=M, K=K, params=DEFAULT_PARAMS, patterns=PATTERN_NAMES,
                           init='theta/4 * U(0.96, 1.04)'), by_N={})
    for N in (4, 8):
        phi = ring_phi(N)
        res['by_N'][N] = dict(phi=phi.round(6).tolist(), patterns={})
        for pi, name in enumerate(PATTERN_NAMES):
            t0 = time.time()
            sim = simulate_single_pattern(N, pi, M, K, seed=1000 * N + pi)
            A, owner, S = sim['A'], sim['owner'], sim['S']
            T_mat = first_index(S >= THETA)
            T_one = first_index(sim['single']) + 1
            T_cap = first_index(sim['full']) + 1
            assert (T_mat > 0).all() and (T_cap > 0).all()
            # exact recursion reproduces every trajectory
            Se, _ = exact_trajectory(sim['W0'][np.arange(M), owner][:, A],
                                     phi[owner][:, A], K)
            exact_ok = bool(np.array_equal(Se, S))
            # Theorem 1 per realization on a subsample
            idx = np.linspace(0, M - 1, n_check).astype(int)
            lo, hi, viol = [], [], 0
            for r in idx:
                ph = phi[owner[r], A]
                b = maturity_bracket(S[r, 0], ph.sum(), ph.min(), ph.max())
                lo.append(b['T_lo'])
                hi.append(b['T_hi'])
                viol += not (b['T_lo'] <= T_mat[r] <= b['T_hi'])
            # support-wide bracket: every owner, worst initial sum
            s_lo, s_hi = 3 * 0.96 * THETA / 4, 3 * 1.04 * THETA / 4
            glob = []
            for k in range(N):
                ph = phi[k, A]
                b_fast = maturity_bracket(s_hi, ph.sum(), ph.min(), ph.max())
                b_slow = maturity_bracket(s_lo, ph.sum(), ph.min(), ph.max())
                glob.append((b_fast['T_lo'], b_slow['T_hi'], b_fast['T_lo_closed'],
                             b_slow['T_hi_closed']))
            glob = np.array(glob)
            res['by_N'][N]['patterns'][name] = dict(
                first_winner_freq=(np.bincount(owner, minlength=N) / M).tolist(),
                T_mat=summarize(T_mat),
                T_mat_by_owner=[float(T_mat[owner == k].mean()) for k in range(N)],
                T_one_minus_T_mat=hist(T_one - T_mat),
                T_cap=summarize(T_cap),
                S0=dict(min=float(S[:, 0].min()), max=float(S[:, 0].max()),
                        mean=float(S[:, 0].mean())),
                exact_recursion_matches=exact_ok,
                bracket_subsample=dict(n=int(n_check), violations=int(viol),
                                       T_lo_mean=float(np.mean(lo)),
                                       T_hi_mean=float(np.mean(hi)),
                                       width_mean=float(np.mean(np.array(hi) - lo))),
                bracket_support=dict(T_lo=int(glob[:, 0].min()), T_hi=int(glob[:, 1].max()),
                                     T_lo_closed=float(glob[:, 2].min()),
                                     T_hi_closed=int(glob[:, 3].max())),
            )
            print(f'N={N} {name:7s} T_mat [{T_mat.min()},{T_mat.max()}] '
                  f'mean {T_mat.mean():.2f}  support bracket [{int(glob[:, 0].min())},'
                  f'{int(glob[:, 1].max())}]  T_cap mean {T_cap.mean():.0f}  exact={exact_ok} '
                  f'viol={viol}  ({time.time() - t0:.0f}s)', flush=True)

    # eta scaling (N = 8, row 1)
    sweep = []
    for eta in (1.0, 2.0, 4.0, 8.0, 16.0):
        Kc = int(np.ceil(60 * 4.0 / eta)) + 10
        sim = simulate_single_pattern(8, 0, 2000, Kc, seed=77, params=dict(eta=eta))
        T_mat = first_index(sim['S'] >= THETA)
        assert (T_mat > 0).all()
        sweep.append(dict(eta=eta, T_mat_mean=float(T_mat.mean()),
                          T_mat_min=int(T_mat.min()), T_mat_max=int(T_mat.max()),
                          eta_T_mean=float(eta * T_mat.mean())))
        print(f'eta={eta:5.1f}  T_mat mean {T_mat.mean():7.2f}  eta*T {eta * T_mat.mean():.1f}',
              flush=True)
    res['eta_sweep'] = sweep
    # symmetric idealization: phi = 1, all three weights theta/4
    S_sym, _ = exact_trajectory(np.full((1, 3), THETA / 4), np.ones((1, 3)), 200)
    res['symmetric'] = dict(T_mat=int(first_index(S_sym[0] >= THETA)),
                            C_over_3eta=float(closed_form_C(0.75 * THETA) / (3 * 4.0)),
                            C=float(closed_form_C(0.75 * THETA)))
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('wrote', os.path.relpath(out, os.path.dirname(HERE)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--M', type=int, default=20000)
    ap.add_argument('--K', type=int, default=1000)
    ap.add_argument('--check', type=int, default=200)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.quick:
        a.M, a.K, a.check = 500, 1000, 20
    out = os.path.join(os.path.dirname(HERE), 'results',
                       'q1_maturity_quick.json' if a.quick else 'q1_maturity.json')
    run(a.M, a.K, a.check, out)
