"""Q2 as a randomized algorithm: a birthday problem in a random environment.

Work in deficits d = (1 + delta - u) / (2 delta) ~ U(0, 1), so a pattern's first owner is
the neuron with the smallest deficit sum (Lemma 1; the affine change of variables does
not move the argmax). The four lines share only the centre pixel and their private
pixel pairs are disjoint, so

    given the centre deficits c = (c_1..c_N), the four first owners are i.i.d. ~ q(c),
    q_j(c) = P(c_j + A_j < min_{l != j} c_l + A_l),   A = U + U (triangular on [0, 2]).

This script checks the three consequences used in the report:

(a) mixture identities: P(pair shares owner) = E||q||^2, P(all four distinct) =
    4! E e_4(q), E[#first owners] = N - E sum_j (1 - q_j)^4, P(triple) = E sum q^3,
    each against direct Monte Carlo and the uniform (independent birthday) value;
(b) the exact pair-collision integral N int f (1 - G)^(N-1), its Poissonized version
    N int f exp(-N G), and the limit C_1 N^(-2/3);
(c) the union bound and two lower bounds (Bonferroni and second moment) on
    P(four first owners not distinct) as N grows.

Writes results/q2_environment.json. Run from ra_project/:  python scripts/q2_environment.py
(about 10 minutes on a laptop CPU).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ra.model import pattern_matrix                                 # noqa: E402

LINES = [np.nonzero(r)[0] for r in pattern_matrix()]
CENTRE = 4
PAIRS = list(itertools.combinations(range(4), 2))


def FA(t):
    """CDF of A = U + U."""
    t = np.clip(t, 0.0, 2.0)
    return np.where(t <= 1.0, t * t / 2.0, 1.0 - (2.0 - t) ** 2 / 2.0)


def fA(t):
    return np.where((t >= 0) & (t <= 1), t, np.where((t > 1) & (t <= 2), 2.0 - t, 0.0))


def irwin_hall3(x):
    """CDF of a sum of three U(0, 1)."""
    x = np.clip(x, 0.0, 3.0)
    return np.where(x <= 1, x ** 3 / 6,
                    np.where(x <= 2, (-2 * x ** 3 + 9 * x ** 2 - 9 * x + 3) / 6,
                             1 - (3 - x) ** 3 / 6))


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


# ---------------------------------------------------------------- (a) mixture identities
T_GRID = np.linspace(0.0, 2.0, 2001)


def q_of_c(c):
    """Owner law q(c) of one line given the centre deficits c (N,), by quadrature."""
    N = len(c)
    surv = 1.0 - FA(c[:, None, None] + T_GRID[None, None, :] - c[None, :, None])
    surv[np.arange(N), np.arange(N)] = 1.0                 # l = j excluded
    return np.trapezoid(fA(T_GRID) * surv.prod(axis=1), T_GRID, axis=1)


def esym(q, m):
    return sum(math.prod(q[list(S)]) for S in itertools.combinations(range(len(q)), m))


def owners_mc(rng, M, N):
    """(M, 4) first owners of the four lines from full 9-pixel deficits."""
    D = rng.random((M, N, 9))
    return np.stack([D[:, :, L].sum(-1).argmin(1) for L in LINES], 1)


def mixture(rng, N, R=4000, M=400000):
    qs = np.array([q_of_c(rng.random(N)) for _ in range(R)])
    own = owners_mc(rng, M, N)
    s = np.sort(own, 1)
    pair = float((own[:, 0] == own[:, 1]).mean())
    distinct = float((np.diff(s, axis=1) != 0).all(1).mean())
    triple = float(((own[:, 0] == own[:, 1]) & (own[:, 1] == own[:, 2])).mean())
    n_owners = float(((np.diff(s, axis=1) != 0).sum(1) + 1).mean())
    return dict(
        N=N, R=R, M=M,
        q_sum_max_err=float(abs(qs.sum(1) - 1).max()),
        pair=dict(mixture=float((qs ** 2).sum(1).mean()), mc=pair, ci=wilson(pair, M),
                  uniform=1 / N),
        distinct=dict(mixture=float(24 * np.mean([esym(q, 4) for q in qs])), mc=distinct,
                      ci=wilson(distinct, M),
                      uniform=math.prod((N - i) / N for i in range(4))),
        triple=dict(mixture=float((qs ** 3).sum(1).mean()), mc=triple, uniform=1 / N ** 2),
        n_owners=dict(mixture=float((N - ((1 - qs) ** 4).sum(1)).mean()), mc=n_owners,
                      uniform=N * (1 - (1 - 1 / N) ** 4)),
        # effective number of bins: the uniform birthday problem with the same pair rate
        n_eff=float(1 / (qs ** 2).sum(1).mean()))


# ------------------------------------------------- (b) exact, Poissonized, asymptotic
C_GRID = np.linspace(0.0, 1.0, 401)


def one_neuron(x, y):
    """For one neuron with Dp = c + A, Dq = c + B: joint density f(x, y) and
    G(x, y) = P(Dp < x or Dq < y)."""
    cx = x[..., None] - C_GRID
    cy = y[..., None] - C_GRID
    f = np.trapezoid(fA(cx) * fA(cy), C_GRID, axis=-1)
    both = np.trapezoid(FA(cx) * FA(cy), C_GRID, axis=-1)
    return f, irwin_hall3(x) + irwin_hall3(y) - both


def corner_constant(L=6.0, n=600):
    """C_1 = int int f_1(X, Y) exp(-(X^3 + Y^3)/6), f_1(X, Y) = int_0^min (X-s)(Y-s) ds."""
    g = np.linspace(0.0, L, n)
    X, Y = np.meshgrid(g, g, indexing='ij')
    m = np.minimum(X, Y)
    f1 = (X * Y * m - (X + Y) * m ** 2 / 2 + m ** 3 / 3)
    return float(np.trapezoid(np.trapezoid(f1 * np.exp(-(X ** 3 + Y ** 3) / 6), g, axis=1), g))


def pair_integrals(N, n=700):
    L = min(3.0, 7.0 * N ** (-1 / 3))                    # integrand negligible beyond
    g = np.linspace(0.0, L, n)
    x, y = np.meshgrid(g, g, indexing='ij')
    f, G = one_neuron(x, y)
    integ = lambda w: float(np.trapezoid(np.trapezoid(N * f * w, g, axis=1), g))  # noqa
    return integ((1.0 - G) ** (N - 1)), integ(np.exp(-N * G))


# ---------------------------------------------------- (c) union and second-moment bounds
def four_line_scaling(rng, N):
    M_tot = max(40000, int(min(400000, 3e9 / (N * 9))))
    acc = np.zeros(6)
    done = 0
    while done < M_tot:
        m = min(M_tot - done, max(1000, int(2e8 // (N * 9))))
        c = rng.random((m, N, 1))
        A = rng.random((m, N, 4)) + rng.random((m, N, 4))
        o = (c + A).argmin(1)
        I = np.stack([o[:, a] == o[:, b] for a, b in PAIRS], 1)
        X = I.sum(1)
        acc += [(X > 0).sum(), X.sum(), (X ** 2).sum(),
                (I[:, 0] & I[:, 1]).sum(),                # pairs {01},{02}: a triple
                (I[:, 0] & I[:, 5]).sum(),                # pairs {01},{23}: disjoint
                0]
        done += m
    p_fail, EX, EX2, P3, P22, _ = acc / M_tot
    return dict(N=N, M=M_tot, p_not_distinct=p_fail, union_bound=EX,
                bonferroni_lb=EX - 12 * P3 - 3 * P22,      # 12 overlapping, 3 disjoint
                second_moment_lb=EX ** 2 / EX2, P3=P3, P22=P22)


def main():
    rng = np.random.default_rng(6220)
    out = dict(mixture={}, integrals=[], scaling=[])
    for N in (4, 8):
        r = mixture(rng, N)
        out['mixture'][N] = r
        print(f"N={N} pair {r['pair']['mixture']:.4f}/{r['pair']['mc']:.4f} "
              f"distinct {r['distinct']['mixture']:.4f}/{r['distinct']['mc']:.4f} "
              f"(uniform {r['distinct']['uniform']:.4f})  owners "
              f"{r['n_owners']['mixture']:.3f}/{r['n_owners']['mc']:.3f}  "
              f"N_eff {r['n_eff']:.2f}", flush=True)
    C1 = corner_constant()
    out['C1'] = C1
    print(f'C_1 = {C1:.4f}', flush=True)
    for N in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
        exact, pois = pair_integrals(N)
        asym = C1 * N ** (-2 / 3)
        out['integrals'].append(dict(N=N, exact=exact, poissonized=pois, asymptotic=asym))
        print(f'N={N:5d} exact {exact:.5f} poissonized {pois:.5f} asym {asym:.5f} '
              f'ratio {exact / asym:.3f}', flush=True)
    for N in (8, 32, 128, 512, 2048):
        r = four_line_scaling(rng, N)
        out['scaling'].append(r)
        print(f"N={N:5d} P(not distinct) {r['p_not_distinct']:.5f} in "
              f"[{max(r['bonferroni_lb'], r['second_moment_lb']):.5f}, "
              f"{r['union_bound']:.5f}]  6C1N^-2/3 {6 * C1 * N ** (-2 / 3):.5f}", flush=True)
    path = os.path.join(os.path.dirname(HERE), 'results', 'q2_environment.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', os.path.relpath(path, os.path.dirname(HERE)))


if __name__ == '__main__':
    main()
