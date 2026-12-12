"""Q2: which neuron wins first, and how often two patterns collide at initialization.

The first winner of a pattern is the neuron with the largest active-weight sum
(Lemma 1). With i.i.d. continuous weights the neurons are exchangeable, so each wins
with probability exactly 1/N. Two patterns sharing k of their 3 pixels pick the same
first winner with probability P_k(N); an extreme-value argument at the top corner of the
uniform cube gives

    P_k(N) ~ C_k * N^{-(3-k)/3},
    C_k = int_0^inf int_0^inf f_k(x, y) exp(-(x^3 + y^3)/6) dx dy,
    f_k(x, y) = int_0^{min(x,y)} s^{k-1}/(k-1)! * (x-s)^{2-k}/(2-k)! * (y-s)^{2-k}/(2-k)! ds

(k = 1, 2; C_0 = 1 gives exactly the independent 1/N). This script measures P_k(N) by
Monte Carlo, computes C_k by quadrature, and measures the probability that all four line
patterns (every pair shares the centre pixel) get distinct first winners.

Writes results/q2_collisions.json. Run from ra_project/:  python scripts/q2_collisions.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ra.model import pattern_matrix                                 # noqa: E402

NS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def corner_density(k, x, y):
    """f_k(x, y) on arrays, by quadrature over the shared deficit s."""
    m = np.minimum(x, y)
    s = m[..., None] * np.linspace(0.0, 1.0, 401)[None, None, :]
    fac = lambda n: math.factorial(n)                                  # noqa: E731
    shared = s ** (k - 1) / fac(k - 1)
    own_x = (x[..., None] - s) ** (2 - k) / fac(2 - k)
    own_y = (y[..., None] - s) ** (2 - k) / fac(2 - k)
    return np.trapezoid(shared * own_x * own_y, s, axis=-1)


def corner_constant(k, L=6.0, n=600):
    g = np.linspace(0.0, L, n)
    x, y = np.meshgrid(g, g, indexing='ij')
    integrand = corner_density(k, x, y) * np.exp(-(x ** 3 + y ** 3) / 6.0)
    return float(np.trapezoid(np.trapezoid(integrand, g, axis=1), g))


def same_winner_mc(rng, N, k, M):
    """P(argmax over N of two 3-sums sharing k of their uniforms coincide)."""
    hits = 0
    done = 0
    while done < M:
        m = min(max(1000, int(2e7 // (3 * N))), M - done)
        shared = rng.random((m, N, k)).sum(-1) if k else 0.0
        a = shared + rng.random((m, N, 3 - k)).sum(-1)
        b = shared + rng.random((m, N, 3 - k)).sum(-1)
        hits += int((a.argmax(1) == b.argmax(1)).sum())
        done += m
    return hits / M


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def main():
    rng = np.random.default_rng(2026)
    out = dict(C={}, pairwise={}, four_distinct={})
    for k in (1, 2):
        out['C'][k] = corner_constant(k)
        print(f'C_{k} = {out["C"][k]:.4f}', flush=True)
    for k in (0, 1, 2):
        rows = []
        for N in NS:
            M = int(min(2_000_000, 4e8 / (N * 3)))
            p = same_winner_mc(rng, N, k, M)
            pred = 1.0 / N if k == 0 else out['C'][k] * N ** (-(3 - k) / 3)
            rows.append(dict(N=N, M=M, p=p, ci=wilson(p, M), asymptotic=pred))
            print(f'k={k} N={N:5d} P={p:.5f}  asym={pred:.5f}  ratio={p / pred:.3f}',
                  flush=True)
        out['pairwise'][k] = rows
    # all four line patterns distinct at init (each pair shares the centre pixel)
    X = pattern_matrix()
    for N in (4, 5, 6, 8, 12, 16, 32, 64):
        M = 400000
        W = rng.random((M, N, 9))
        win = np.stack([W[:, :, X[p]].sum(-1).argmax(1) for p in range(4)], 1)
        s = np.sort(win, 1)
        distinct = float((np.diff(s, axis=1) != 0).all(1).mean())
        birthday = math.prod((N - i) / N for i in range(4))
        p1 = out['C'][1] * N ** (-2 / 3)
        out['four_distinct'][N] = dict(M=M, p=distinct, ci=wilson(distinct, M),
                                       birthday_independent=birthday,
                                       union_bound=max(0.0, 1 - 6 * p1))
        print(f'N={N:3d} all-4-distinct={distinct:.4f}  independent birthday={birthday:.4f}',
              flush=True)
    path = os.path.join(os.path.dirname(HERE), 'results', 'q2_collisions.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', os.path.relpath(path, os.path.dirname(HERE)))


if __name__ == '__main__':
    main()
