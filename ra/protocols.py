"""Presentation protocols, written once against the ``ColumnModel`` interface
(``pending_winner()``, ``step(x)``, ``M``, ``P``) so they run identically on the reduced
model and on the real engine (``EngineColumn``).

A *presentation* holds one pattern until the column fires. Because every projection
costs one boundary, the volley a boundary emits lands on the next one; the protocol
therefore switches the input on exactly the boundary whose winner is already determined
(``pending_winner() >= 0``), so the next pattern's first volley lands on membranes the
WTA reset has just zeroed. No charge is ever carried from one pattern into another.
"""

from __future__ import annotations

import numpy as np

from .model import pattern_matrix


def run_presentations(col, schedule, X=None, max_boundaries=None):
    """Present ``schedule`` (M, K) pattern indices, one presentation at a time per run.

    Returns ``(winners, boundaries)``: ``winners`` (M, K) is the neuron whose spike
    ended presentation j, and ``boundaries`` (M,) the outer boundaries used. Runs
    advance in lockstep; a run that has finished its schedule receives blank input and
    must not fire again.
    """
    X = pattern_matrix() if X is None else np.asarray(X, dtype=bool)
    schedule = np.asarray(schedule)
    if schedule.ndim == 1:
        schedule = np.broadcast_to(schedule, (col.M, schedule.size))
    M, K = schedule.shape
    if M != col.M:
        raise ValueError('schedule rows must match the batch size')
    blank = np.zeros(X.shape[1], dtype=bool)
    X_ext = np.vstack([X, blank])                       # index len(X) = blank
    j = np.zeros(M, dtype=np.int64)                     # index of the current presentation
    winners = np.full((M, K), -1, dtype=np.int8 if col.N < 127 else np.int64)
    boundaries = np.zeros(M, dtype=np.int64)
    cap = max_boundaries if max_boundaries is not None else 16 * K + 16
    rows = np.arange(M)
    for _ in range(cap):
        if (j >= K).all():
            break
        pend = col.pending_winner()
        ends = (pend >= 0) & (j < K)
        if (pend[j >= K] >= 0).any():
            raise AssertionError('a finished run fired on blank input')
        # input for THIS boundary: the next pattern if the current one ends now
        nxt = np.where(ends, j + 1, j)
        idx = np.where(nxt < K, schedule[rows, np.minimum(nxt, K - 1)], len(X))
        win = col.step(X_ext[idx])
        if not np.array_equal(win, pend):
            raise AssertionError('pending_winner disagreed with the boundary result')
        winners[rows[ends], j[ends]] = win[ends]
        boundaries += (j < K)
        j = nxt
    else:
        if (j < K).any():
            raise RuntimeError('max_boundaries exhausted before the schedule finished')
    return winners, boundaries


def sequential_schedule(n_patterns, per_pattern, order=None):
    """Each pattern ``per_pattern`` times in a row, patterns in ``order``."""
    order = range(n_patterns) if order is None else order
    return np.repeat(np.asarray(list(order)), per_pattern)


def iid_schedule(rng, M, K, n_patterns):
    """Each presentation an independent uniform pattern."""
    return rng.integers(0, n_patterns, size=(M, K))


def block_schedule(rng, M, n_blocks, n_patterns):
    """Every pattern once per block, blocks in independent uniform random order."""
    return np.concatenate([rng.permuted(np.tile(np.arange(n_patterns), (M, 1)), axis=1)
                           for _ in range(n_blocks)], axis=1)
