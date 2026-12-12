"""Per-synapse learning-rate factors phi for the N-competitor column, computed from the
column's fixed geometry so the project runs without the SNN engine.

Mirrors ``backend/network_spec.py::_rg_direct_cc4_positions`` and the engine's distance
rule (``backend/simulation.py``): pixels on a 3x3 grid of pitch 3.8 at z = 0, the N
competitors on a ring of radius 1.6 at z = 8, and

    phi[k, i] = (d_ref / max(d[k, i], d_ref)) ** 2,    d_ref = min over all (k, i) of d.

The centre pixel is equidistant from every competitor and is the closest, so
phi[k, centre] = 1 for all k. phi scales learning only, never delivered charge.
"""

from __future__ import annotations

import math

import numpy as np

GRID_PITCH = 3.8
RING_RADIUS = 1.6
COLUMN_Z = 8.0
DISTANCE_POWER = 2.0


def pixel_positions(n_pix=9):
    width = int(math.ceil(math.sqrt(n_pix)))
    out = np.zeros((n_pix, 3))
    for i in range(n_pix):
        row, col = divmod(i, width)
        out[i] = [(col - (width - 1) / 2.0) * GRID_PITCH,
                  ((width - 1) / 2.0 - row) * GRID_PITCH, 0.0]
    return out


def competitor_positions(N):
    ang = 2.0 * math.pi * np.arange(N) / N
    return np.stack([RING_RADIUS * np.cos(ang), RING_RADIUS * np.sin(ang),
                     np.full(N, COLUMN_Z)], axis=1)


def ring_phi(N, n_pix=9):
    """(N, n_pix) learning-rate factors of the ring column."""
    d = np.linalg.norm(competitor_positions(N)[:, None, :] - pixel_positions(n_pix)[None],
                       axis=2)
    d_ref = d[d > 0].min()
    return (d_ref / np.maximum(d, d_ref)) ** DISTANCE_POWER
