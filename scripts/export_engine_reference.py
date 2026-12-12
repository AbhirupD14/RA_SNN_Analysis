"""Freeze engine trajectories so the differential check runs without the engine.

``tests/test_engine_differential.py`` compares ``ColumnModel`` against the original SNN
``SimulationEngine`` and is skipped wherever that engine is absent, which is every clone
of this repository. This script records the engine's own initial weights, distance
factors, parameters, inputs and resulting trajectories into
``tests/data/engine_reference.npz``, which ``tests/test_engine_reference.py`` then
replays with no engine present: the same bitwise comparison against frozen data.

Needs the original SNN engine, so run it inside that repository, or with
``SNN_ENGINE_REPO`` pointing at a checkout of it. Rerun only when the engine or the
reduced model changes; the committed file is what the public test uses.

Run from the project root:  python scripts/export_engine_reference.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ra.engine_bridge import EngineColumn, build_engine                      # noqa: E402
from ra.geometry import ring_phi                                             # noqa: E402
from ra.model import pattern_matrix                                          # noqa: E402
from ra.protocols import (block_schedule, iid_schedule, run_presentations,   # noqa: E402
                          sequential_schedule)

OUT = os.path.join(ROOT, 'tests', 'data', 'engine_reference.npz')
X = pattern_matrix()
T_ARB = 2500
PHI_SIZES = (2, 4, 8, 12)


def random_inputs(rng, T, P=9):
    """Held patterns of random dwell, blanks, and random pixel subsets.

    Same generator as ``tests/test_engine_differential.py``; the drawn sequence is
    stored, so the test replays it without redrawing.
    """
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
    return np.array(xs[:T], dtype=bool)


def arbitrary_case(seed, N):
    """Boundary-by-boundary replay of an arbitrary input sequence."""
    eng = EngineColumn(build_engine(seed, N=N))
    case = dict(kind='arbitrary', N=N, seed=seed, params=eng.params,
                W0=eng.W.copy(), phi=eng.phi.copy())
    xs = random_inputs(np.random.default_rng(1000 + seed), T_ARB, P=eng.P)
    pending, winners = [], []
    for x in xs:
        pending.append(int(eng.pending_winner()[0]))
        winners.append(int(eng.step(x)[0]))
    case.update(inputs=xs, pending=np.array(pending), winners=np.array(winners),
                W=eng.W.copy(), V=eng.V.copy(), drive=eng.drive.copy())
    return case


def protocol_case(kind, seed, N):
    """A full presentation protocol: schedule in, winners and boundaries out."""
    eng = EngineColumn(build_engine(seed, N=N))
    case = dict(kind=kind, N=N, seed=seed, params=eng.params,
                W0=eng.W.copy(), phi=eng.phi.copy())
    rng = np.random.default_rng(seed)
    if kind == 'sequential':
        sched = sequential_schedule(len(X), 150, order=rng.permutation(len(X)))[None]
    elif kind == 'iid':
        sched = iid_schedule(rng, 1, 600, len(X))
    elif kind == 'block':
        sched = block_schedule(rng, 1, 150, len(X))
    else:
        raise ValueError(kind)
    winners, boundaries = run_presentations(eng, sched)
    case.update(schedule=np.asarray(sched), winners=np.asarray(winners),
                boundaries=np.asarray(boundaries),
                W=eng.W.copy(), V=eng.V.copy(), drive=eng.drive.copy())
    return case


def main():
    cases = {
        'arbitrary_N4_s1': arbitrary_case(1, 4),
        'arbitrary_N8_s2': arbitrary_case(2, 8),
        'sequential_N4_s1': protocol_case('sequential', 1, 4),
        'iid_N8_s1': protocol_case('iid', 1, 8),
        'block_N8_s7': protocol_case('block', 7, 8),
    }
    arrays, manifest = {}, {}
    for name, case in cases.items():
        meta = {k: v for k, v in case.items() if not isinstance(v, np.ndarray)}
        manifest[name] = meta
        for key, value in case.items():
            if isinstance(value, np.ndarray):
                arrays[f'{name}/{key}'] = value
        print(f'{name}: N={case["N"]} wins={int((case["winners"] >= 0).sum())}')

    # phi comes from the engine's own distance factors, checked against ra.geometry.
    phi = {}
    for N in PHI_SIZES:
        engine_phi = EngineColumn(build_engine(1, N=N)).phi[0]
        np.testing.assert_allclose(ring_phi(N), engine_phi, rtol=0, atol=1e-15)
        arrays[f'phi/{N}'] = engine_phi
        phi[str(N)] = list(engine_phi.shape)

    meta = dict(cases=manifest, phi_sizes=list(PHI_SIZES), phi_shapes=phi)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, manifest=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    size = os.path.getsize(OUT) / 1024
    print(f'wrote {os.path.relpath(OUT, ROOT)} '
          f'({len(cases)} cases, {len(PHI_SIZES)} phi sizes, {size:.0f} KiB)')


if __name__ == '__main__':
    main()
