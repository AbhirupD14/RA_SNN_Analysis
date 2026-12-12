"""Differential test: the reduced ``ColumnModel`` reproduces ``SimulationEngine`` exactly.

Both are started from the engine's own seeded initial weights and distance factors and
driven with the same input. Required: identical winner on every boundary, and bitwise
identical weights and membranes throughout.
"""

import numpy as np
import pytest

pytest.importorskip('backend.simulation', reason='needs the original SNN engine (parent repo)')

from ra.engine_bridge import EngineColumn, build_engine                    # noqa: E402
from ra.model import ColumnModel, pattern_matrix                           # noqa: E402
from ra.protocols import (block_schedule, iid_schedule, run_presentations,  # noqa: E402
                          sequential_schedule)

X = pattern_matrix()


def _pair(seed, N):
    eng = EngineColumn(build_engine(seed, N=N))
    model = ColumnModel(eng.W, eng.phi[0], **eng.params)
    np.testing.assert_array_equal(model.W, eng.W)
    return eng, model


def _random_inputs(rng, T, P=9):
    """Held patterns of random dwell, blanks, and random pixel subsets."""
    xs = []
    while len(xs) < T:
        kind = rng.integers(3)
        dwell = int(rng.integers(1, 40))
        if kind == 0:
            x = X[rng.integers(len(X))]
        elif kind == 1:
            x = np.zeros(P, dtype=bool)
        else:
            x = rng.random(P) < rng.uniform(0.1, 0.7)
        xs.extend([x] * dwell)
    return xs[:T]


def _assert_same_state(eng, model, where):
    np.testing.assert_array_equal(model.W, eng.W, err_msg=f'weights differ {where}')
    np.testing.assert_array_equal(model.V, eng.V, err_msg=f'membranes differ {where}')
    np.testing.assert_array_equal(model.drive, eng.drive, err_msg=f'packets differ {where}')


@pytest.mark.parametrize('N', [4, 8])
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_arbitrary_input_sequence(seed, N):
    eng, model = _pair(seed, N)
    rng = np.random.default_rng(1000 + seed)
    n_wins = 0
    for t, x in enumerate(_random_inputs(rng, 2500)):
        assert eng.pending_winner()[0] == model.pending_winner()[0], f'pending t={t}'
        we, wm = eng.step(x), model.step(x)
        assert we[0] == wm[0], f'winner differs at boundary {t}: engine {we} model {wm}'
        n_wins += we[0] >= 0
        if t % 50 == 0:
            _assert_same_state(eng, model, f'at boundary {t}')
    _assert_same_state(eng, model, 'at the end')
    assert n_wins > 300                       # the sequence actually exercised learning


@pytest.mark.parametrize('N', [4, 8])
@pytest.mark.parametrize('seed', [1, 7])
@pytest.mark.parametrize('kind', ['sequential', 'iid', 'block'])
def test_presentation_protocol(seed, N, kind):
    eng, model = _pair(seed, N)
    rng = np.random.default_rng(seed)
    if kind == 'sequential':
        sched = sequential_schedule(4, 150, order=rng.permutation(4))[None]
    elif kind == 'iid':
        sched = iid_schedule(rng, 1, 600, 4)
    else:
        sched = block_schedule(rng, 1, 150, 4)
    w_e, b_e = run_presentations(eng, sched)
    w_m, b_m = run_presentations(model, sched)
    np.testing.assert_array_equal(w_e, w_m)
    np.testing.assert_array_equal(b_e, b_m)
    _assert_same_state(eng, model, 'after the protocol')
    assert (w_e >= 0).all()


@pytest.mark.parametrize('N', [2, 4, 8, 12])
def test_geometry_phi_matches_engine(N):
    from ra.geometry import ring_phi
    np.testing.assert_allclose(ring_phi(N), EngineColumn(build_engine(1, N=N)).phi[0],
                               rtol=0, atol=1e-15)
