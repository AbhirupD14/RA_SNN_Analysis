"""Differential check against frozen engine data, so it runs with no engine present.

``tests/data/engine_reference.npz`` holds the original SNN ``SimulationEngine``'s own
initial weights, distance factors, parameters, inputs and trajectories, recorded by
``scripts/export_engine_reference.py``. Here the reduced ``ColumnModel`` replays them and
must agree bitwise: same winner on every boundary, and identical weights, membranes and
pending packets at the end.

``tests/test_engine_differential.py`` makes the same comparison against a live engine;
this file is the version a clone of this repository can run.
"""

import json
import os

import numpy as np
import pytest

from ra.geometry import ring_phi
from ra.model import ColumnModel
from ra.protocols import run_presentations

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                    'engine_reference.npz')


@pytest.fixture(scope='module')
def ref():
    if not os.path.exists(DATA):
        pytest.skip(f'missing {DATA}; regenerate with scripts/export_engine_reference.py')
    with np.load(DATA, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != 'manifest'}
        manifest = json.loads(str(z['manifest']))
    return manifest, arrays


def _case(ref, name):
    manifest, arrays = ref
    meta = manifest['cases'][name]
    data = {k.split('/', 1)[1]: v for k, v in arrays.items() if k.startswith(name + '/')}
    model = ColumnModel(data['W0'], data['phi'][0], **meta['params'])
    np.testing.assert_array_equal(model.W, data['W0'])
    return meta, data, model


def _assert_final_state(model, data, where):
    np.testing.assert_array_equal(model.W, data['W'], err_msg=f'weights differ {where}')
    np.testing.assert_array_equal(model.V, data['V'], err_msg=f'membranes differ {where}')
    np.testing.assert_array_equal(model.drive, data['drive'],
                                  err_msg=f'packets differ {where}')


def test_reference_data_is_complete(ref):
    manifest, _ = ref
    assert set(manifest['cases']) == {'arbitrary_N4_s1', 'arbitrary_N8_s2',
                                      'sequential_N4_s1', 'iid_N8_s1', 'block_N8_s7'}


@pytest.mark.parametrize('name', ['arbitrary_N4_s1', 'arbitrary_N8_s2'])
def test_arbitrary_input_sequence(ref, name):
    meta, data, model = _case(ref, name)
    for t, x in enumerate(data['inputs']):
        assert model.pending_winner()[0] == data['pending'][t], f'pending t={t}'
        win = model.step(x)[0]
        assert win == data['winners'][t], f'winner differs at boundary {t}'
    _assert_final_state(model, data, f'at the end of {name}')
    assert (data['winners'] >= 0).sum() > 300    # the sequence exercised learning


@pytest.mark.parametrize('name', ['sequential_N4_s1', 'iid_N8_s1', 'block_N8_s7'])
def test_presentation_protocol(ref, name):
    meta, data, model = _case(ref, name)
    winners, boundaries = run_presentations(model, data['schedule'])
    np.testing.assert_array_equal(winners, data['winners'])
    np.testing.assert_array_equal(boundaries, data['boundaries'])
    _assert_final_state(model, data, f'after {name}')
    assert (data['winners'] >= 0).all()


def test_geometry_phi_matches_engine(ref):
    manifest, arrays = ref
    for N in manifest['phi_sizes']:
        np.testing.assert_allclose(ring_phi(int(N)), arrays[f'phi/{N}'], rtol=0,
                                   atol=1e-15)
