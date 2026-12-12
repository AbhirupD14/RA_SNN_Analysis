"""Standalone tests of the reduced model and the Q1 theory (no SNN engine needed)."""

import numpy as np

from ra.geometry import ring_phi
from ra.model import THETA, ColumnModel, pattern_matrix, sample_init
from ra.protocols import iid_schedule, run_presentations
from ra.theory import exact_trajectory, first_index, maturity_bracket

X = pattern_matrix()


def test_batch_equals_single_runs():
    """A batch of M runs equals the same M runs simulated one at a time."""
    rng = np.random.default_rng(5)
    W0 = sample_init(rng, 6, 8)
    phi = ring_phi(8)
    sched = iid_schedule(rng, 6, 300, 4)
    batch = ColumnModel(W0, phi)
    wb, _ = run_presentations(batch, sched)
    for m in range(6):
        one = ColumnModel(W0[m:m + 1], phi)
        w1, _ = run_presentations(one, sched[m:m + 1])
        np.testing.assert_array_equal(w1[0], wb[m])
        np.testing.assert_array_equal(one.W[0], batch.W[m])


def test_phi_geometry():
    for N in (4, 8):
        phi = ring_phi(N)
        assert phi.shape == (N, 9)
        np.testing.assert_allclose(phi[:, 4], 1.0)          # centre pixel
        assert (phi > 0.5).all() and (phi <= 1.0).all()


def test_exact_recursion_and_theorem1():
    """Lemma 2 (absorption), the exact recursion, Theorem 1 and T_one = T_mat + 2."""
    N, M, K = 8, 300, 80
    rng = np.random.default_rng(11)
    W0 = sample_init(rng, M, N)
    phi = ring_phi(N)
    for p in range(4):
        A = np.nonzero(X[p])[0]
        col = ColumnModel(W0, phi)
        owner = W0[:, :, A].sum(2).argmax(1)
        rows = np.arange(M)
        S = np.full((M, K + 1), np.nan)
        S[:, 0] = W0[rows, owner][:, A].sum(1)
        nw = np.zeros(M, dtype=int)
        while nw.min() < K:
            win = col.step(X[p])
            f = win >= 0
            assert (win[f] == owner[f]).all()
            r = np.nonzero(f & (nw < K))[0]
            nw[r] += 1
            S[r, nw[r]] = col.W[r, owner[r]][:, A].sum(1)
        Se, single = exact_trajectory(W0[rows, owner][:, A], phi[owner][:, A], K)
        np.testing.assert_array_equal(Se, S)
        T_mat = first_index(S >= THETA)
        np.testing.assert_array_equal(first_index(single) + 1, T_mat + 2)
        for r in range(0, M, 30):
            ph = phi[owner[r], A]
            b = maturity_bracket(S[r, 0], ph.sum(), ph.min(), ph.max())
            assert b['T_lo'] <= T_mat[r] <= b['T_hi']
            assert b['T_lo_closed'] <= b['T_lo'] and b['T_hi'] <= b['T_hi_closed']
