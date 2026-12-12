"""Deterministic analysis of specialization under a single repeated pattern (Q1).

Fix the owner k of a pattern with active set A (|A| = a). Write S_n for the owner's
active-weight sum after n wins, Phi = sum_{i in A} phi_{k,i}, g(S) = FE(S) and
h(w) = FES(w). While S < theta (immature), a presentation takes two volleys and the
second carries the CURRENT weights, so

    w_i <- w_i + eta * g(S_n) * h(w_i) * phi_i            (i in A)             (U)

and S_{n+1} = S_n + eta * g(S_n) * sum_i phi_i h(w_i). The functions here give:

* ``exact_trajectory``  -- (U) iterated per weight, including the engine's one-update
  staleness after maturity and the theta/2 cap: reproduces the simulator exactly;
* ``closed_form_C``     -- C(S0) = int_{S0}^{theta} dS / g(S), in closed form;
* ``maturity_bracket``  -- rigorous lower/upper bounds on T_mat from comparison
  sequences (Theorem 1 of the report) and their closed-form relaxations.
"""

from __future__ import annotations

import math

import numpy as np

from .model import DEFAULT_PARAMS, fe, fes


def _p(params):
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    return p


# ---------------------------------------------------------------- exact iteration
def exact_trajectory(w0, phi, n_wins, params=None):
    """Owner's active weights under one repeated pattern, iterated per weight.

    ``w0``, ``phi``: (..., a) initial active weights and their phi. Returns
    ``S`` (..., n_wins + 1) with S[..., n] the active sum after n wins, and
    ``single`` (..., n_wins) bool: whether win n+1 came from a single volley.

    Timing (see model.py): the first volley of the presentation after win n was emitted
    before win n's update, so it carries S_{n-1}; the presentation is single-volley iff
    S_{n-1} >= theta and then Iaccq = S_{n-1}; otherwise the second volley carries S_n
    and Iaccq = S_n. Before the first win, S_{-1} = S_0.
    """
    p = _p(params)
    th = p['theta']
    w = np.array(w0, dtype=float, copy=True)
    phi = np.asarray(phi, dtype=float)
    S = np.empty(w.shape[:-1] + (n_wins + 1,))
    single = np.empty(w.shape[:-1] + (n_wins,), dtype=bool)
    prev = cur = _seq_sum(w)
    S[..., 0] = cur
    for n in range(n_wins):
        one = prev >= th
        iaccq = np.where(one, prev, cur)
        f_node = fe(iaccq, th, p['e'], p['B'])[..., None]
        raw = p['eta'] * f_node * fes(w, th, p['wte'], p['B']) * 1.0 * phi
        w = np.minimum(np.maximum(w + raw, p['wte']), p['cap'])
        prev, cur = cur, _seq_sum(w)
        S[..., n + 1] = cur
        single[..., n] = one
    return S, single


def _seq_sum(w):
    """Sum over the last axis in index order (the engine's packet summation)."""
    out = np.zeros(w.shape[:-1])
    for i in range(w.shape[-1]):
        out = out + w[..., i]
    return out


def first_index(mask, axis=-1):
    """Index of the first True along ``axis`` (-1 where none)."""
    idx = np.argmax(mask, axis=axis)
    return np.where(mask.any(axis=axis), idx, -1)


# ---------------------------------------------------------------- closed form
def closed_form_C(S0, params=None, S1=None):
    """C = int_{S0}^{S1} dS / g(S), S1 = theta by default. With x = S/theta - 1/2,

        1/g = (1 + B x^2) / (1 + e B x^2) = 1/e + (1 - 1/e) / (1 + e B x^2),

    so C = theta * [G(x1) - G(x0)], G(x) = x/e + (1 - 1/e) atan(sqrt(eB) x)/sqrt(eB).
    For e -> 0 this is theta * [x + B x^3 / 3] between the limits."""
    p = _p(params)
    th, e, B = p['theta'], p['e'], p['B']
    S1 = th if S1 is None else S1
    a = math.sqrt(e * B)

    def G(x):
        return x / e + (1.0 - 1.0 / e) * np.arctan(a * x) / a
    return th * (G(np.asarray(S1) / th - 0.5) - G(np.asarray(S0) / th - 0.5))


# ---------------------------------------------------------------- Theorem 1
def max_weight_bound(S, rho, w_lo, gap, a=3):
    """Upper bound on the largest active weight when the active sum is S (Lemma 2).

    Any two active weights satisfy w_i <= w_j + (rho - 1)(w_j - w_lo) + gap, with
    rho = (phi_max/phi_min) / h(w_lo) and gap = max(w_hi - w_lo, eta * phi_max) (the
    initial spread, or the one-step overshoot when the order of two weights flips).
    Eliminating the other a-1 weights from S = M + sum_j w_j gives
    M <= (rho S + (a-1)[gap - (rho - 1) w_lo]) / (rho + a - 1)."""
    return (rho * S + (a - 1) * (gap - (rho - 1.0) * w_lo)) / (rho + a - 1.0)


def comparison_path(S0, rate, theta, max_steps=100000):
    """Path of x_{n+1} = x_n + rate(x_n) from S0 until it reaches theta (rate > 0);
    its length minus one is the number of steps."""
    path = [float(S0)]
    while path[-1] < theta:
        path.append(path[-1] + rate(path[-1]))
        if len(path) > max_steps:
            raise RuntimeError('comparison sequence did not reach theta')
    return path


def maturity_bracket(S0, Phi, phi_min, phi_max, params=None, w_lo=None, w_hi=None, a=3):
    """Rigorous bracket T_lo <= T_mat <= T_hi for one realization (Theorem 1).

    Upper rate (FES <= 1):   f_+(S) = eta * Phi * g(S)
    Lower rate:              f_-(S) = eta * Phi * g(S) * h_low(S),
                             h_low(S) = min(h(w_lo), h(M(S))),  M from max_weight_bound.
    Both x + f(x) are nondecreasing on [S0, theta] (checked numerically), so S_n is
    sandwiched between the two comparison sequences. Also returns the closed-form
    relaxations  C/(eta Phi kappa) <= T_lo  and  T_hi <= floor(C/(eta Phi h_*)) + 1.
    """
    p = _p(params)
    th, eta = p['theta'], p['eta']
    w_lo = 0.96 * th / 4 if w_lo is None else w_lo
    w_hi = 1.04 * th / 4 if w_hi is None else w_hi

    def g(S):
        return float(fe(S, th, p['e'], p['B']))

    def h(w):
        return float(fes(w, th, p['wte'], p['B']))
    rho = (phi_max / phi_min) / h(w_lo)
    gap = max(w_hi - w_lo, eta * phi_max)

    def h_low(S):
        M = max_weight_bound(S, rho, w_lo, gap, a)
        return min(h(w_lo), h(max(M, th / 4)))

    def f_plus(S):
        return eta * Phi * g(S)

    def f_minus(S):
        return eta * Phi * g(S) * h_low(S)
    for f in (f_plus, f_minus):                       # monotone comparison maps
        xs = np.linspace(S0, th, 400)
        ys = np.array([x + f(x) for x in xs])
        if not np.all(np.diff(ys) >= 0):
            raise AssertionError('comparison map not monotone')
    x_path = comparison_path(S0, f_plus, th)
    y_path = comparison_path(S0, f_minus, th)
    T_lo, T_hi = len(x_path) - 1, len(y_path) - 1
    C = float(closed_form_C(S0, p))
    # kappa = max f(x)/f(x + f(x)) over the range: per-step integral overshoot of f_+
    xs = np.linspace(S0, th, 2000)
    kappa = max(f_plus(x) / f_plus(x + f_plus(x)) for x in xs)
    h_star = h_low(th)
    return dict(T_lo=T_lo, T_hi=T_hi, x_path=x_path, y_path=y_path, C=C, kappa=kappa, h_star=h_star, rho=rho,
                T_lo_closed=C / (eta * Phi * kappa),
                T_hi_closed=math.floor(C / (eta * Phi * h_star)) + 1)
