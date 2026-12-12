"""Adapter that drives the real ``SimulationEngine`` through the same interface as
``ColumnModel`` (M = 1), so protocols and the differential test run unchanged on both.

N = 4 is the built-in ``rg_direct_cc4`` preset; any other N installs
``rg_direct_cc4_spec(n_e=N)`` via ``apply_topology`` (same mechanics, N competitors on a
ring around the relay). Parameters are the live dashboard contract with the topology
swapped, i.e. exactly what the dashboard runs for "3x3 Direct CC".
"""

from __future__ import annotations

import os
import sys

import numpy as np

def _engine_repo():
    """Locate the original SNN repository, i.e. the directory that holds ``backend/``.

    Inside the SNN monorepo this project sits one level below it. A standalone checkout
    has no engine, so point at one with the ``SNN_ENGINE_REPO`` environment variable;
    without it, importing this module (and only this module) fails.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    env = os.environ.get('SNN_ENGINE_REPO')
    if env:
        candidates.append(os.path.abspath(os.path.expanduser(env)))
    candidates.append(os.path.dirname(os.path.dirname(here)))
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, 'backend')):
            return cand
    raise ImportError(
        'the original SNN engine was not found. ra.engine_bridge needs the SNN '
        'repository: run inside it, or set SNN_ENGINE_REPO to a checkout of it. '
        'Everything else in this project runs without it.')


_REPO = _engine_repo()
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from backend.dashboard_config import DASHBOARD_OVERRIDES          # noqa: E402
from backend.network_spec import rg_direct_cc4_spec                # noqa: E402
from backend.simulation import SimulationEngine                    # noqa: E402

from .model import DEFAULT_PARAMS, first_crossing                  # noqa: E402


def build_engine(seed, N=4, **overrides):
    ov = dict(DASHBOARD_OVERRIDES)
    ov['topology'] = 'rg_direct_cc4'
    ov.update(overrides)
    eng = SimulationEngine(seed=int(seed), **ov)
    if N != 4:
        eng.apply_topology(rg_direct_cc4_spec(n_e=int(N)))
    if len(eng.latency_competitors) != N:
        raise RuntimeError(f'expected {N} competitors, got {len(eng.latency_competitors)}')
    return eng


def _pixel_index(cell):
    return np.array([int(s[3:]) for s in cell.ff_src])               # 'RGC<i>' -> i


def engine_params(eng):
    """The learning/threshold parameters the engine's competitors actually use, in
    ``ColumnModel`` keyword form (asserts they are uniform across competitors)."""
    cs = eng.latency_competitors
    c = cs[0]
    out = dict(theta=c.threshold, eta=c.eta, B=c.dual_B, e=c.dual_e, wte=c.dual_wte,
               cap=c.w_cap, tol=float(eng.params['crossing_time_tolerance']))
    for o in cs[1:]:
        assert (o.threshold, o.eta, o.dual_B, o.dual_e, o.dual_wte, o.w_cap) == \
            (c.threshold, c.eta, c.dual_B, c.dual_e, c.dual_wte, c.w_cap)
    assert c.update_mode == 'dual_fe_fes' and c.leak_rate == 0.0 and c.refractory_steps == 0
    assert set(out) == set(DEFAULT_PARAMS)
    return out


class EngineColumn:
    """``ColumnModel``-compatible view of one engine run (all arrays have M = 1)."""

    def __init__(self, eng):
        self.eng = eng
        self.cells = list(eng.latency_competitors)
        order = [n for n in eng.order if n in eng.exc]
        assert [c.id for c in self.cells] == [n for n in order if n in {c.id for c in self.cells}]
        self.N = len(self.cells)
        self.P = eng.n_pix
        self.M = 1
        self._pix = [_pixel_index(c) for c in self.cells]
        self.params = engine_params(eng)
        self.theta = self.params['theta']
        self.wins = np.zeros((1, self.N), dtype=np.int64)
        self.t = 0

    def _by_pixel(self, c, k, arr):
        out = np.empty(self.P)
        out[self._pix[k]] = arr
        return out

    @property
    def W(self):
        return np.stack([self._by_pixel(c, k, c.acc_weights)
                         for k, c in enumerate(self.cells)])[None]

    @property
    def phi(self):
        return np.stack([self._by_pixel(c, k, c.acc_distance_factor)
                         for k, c in enumerate(self.cells)])[None]

    @property
    def V(self):
        return np.array([[c.V for c in self.cells]])

    @property
    def drive(self):
        return np.array([[self.eng._exc_next.get(c.id, 0.0) for c in self.cells]])

    def pending_winner(self):
        return first_crossing(self.V, self.drive, self.theta, self.params['tol'])

    def step(self, x):
        x = np.asarray(x, dtype=bool).reshape(-1)[-self.P:]
        self.eng.input_vec = x.astype(float)
        self.eng.advance()
        fired = [k for k, c in enumerate(self.cells) if c.spiked]
        if len(fired) > 1:
            raise AssertionError(f'WTA violated: {fired} fired in one boundary')
        win = fired[0] if fired else -1
        if win >= 0:
            self.wins[0, win] += 1
        self.t += 1
        return np.array([win])

    def active_sum(self, pattern_mask):
        return (self.W * np.asarray(pattern_mask, dtype=float)).sum(axis=2)
