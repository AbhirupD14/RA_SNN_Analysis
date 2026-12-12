"""Reduced, batched model of one competitive column (the formal model of the report).

The column is ``rg_direct_cc4`` generalized to N competitors: P = 9 binary input pixels
densely feed N pure-integrator excitatory neurons (leak 0, refractory 0), and one
inhibitory relay hard-resets all N the instant the first of them crosses threshold.
Only the winner learns, with the dual FE/FES rule and the theta/2 per-synapse ceiling.

State per run (batched over M independent runs, axis 0):

    W      (M, N, P)  feedforward weights
    V      (M, N)     membrane potentials (persist across boundaries; leak = 0)
    drive  (M, N)     charge packet delivered at the NEXT boundary
    part   (M, P)     pixels whose volley is in that packet (the causal participation)

One outer boundary t, in exactly the engine's order (backend/simulation.py
``_advance_event``):

    1. the pending packet ``drive`` (emitted at t-1) arrives; the input sources fire on
       x_t and emit the NEXT packet W_t x_t from the weights *before* this boundary's
       learning (one-update staleness, faithful to the engine);
    2. crossing time per neuron tau_k = (theta - V_k) / drive_k, valid if <= 1; the
       earliest wins (ties within ``tol`` -> lowest index = engine node order);
    3. the winner learns from its own packet: Iaccq = drive_k*, participation = part;
       every membrane is then reset to 0 (winner by firing, the rest by the relay);
       with no winner every membrane integrates its packet: V <- V + drive.

The arithmetic mirrors ``snn/neurons.py`` operation-for-operation (sequential packet
summation in pixel order, same factor ordering in the update) so that the differential
test against ``SimulationEngine`` can demand bitwise-equal weights.
"""

from __future__ import annotations

import numpy as np

THETA = 1000.0

# The live dashboard contract (backend/dashboard_config.py) for an ordinary detector.
DEFAULT_PARAMS = dict(theta=THETA, eta=4.0, B=5.0, e=0.001, wte=0.001, cap=0.5 * THETA,
                      tol=1e-12)

PATTERNS = {                                  # backend/simulation.py PATTERNS, same order
    'row 1': (3, 4, 5),
    'col 1': (1, 4, 7),
    'diag \\': (0, 4, 8),
    'diag /': (2, 4, 6),
}
PATTERN_NAMES = tuple(PATTERNS)
N_PIX = 9


def pattern_matrix(names=PATTERN_NAMES, n_pix=N_PIX):
    """(len(names), n_pix) boolean matrix of the named 3-pixel line patterns."""
    X = np.zeros((len(names), n_pix), dtype=bool)
    for r, name in enumerate(names):
        X[r, list(PATTERNS[name])] = True
    return X


def fe(iaccq, theta, e, B):
    """Node factor (snn/neurons.py ``dual_fe``)."""
    ratio = iaccq / theta
    return e + (1.0 - e) / (1.0 + B * (ratio - 0.5) ** 2)


def fes(w, theta, wte, B):
    """Per-synapse factor (snn/neurons.py ``dual_fes``)."""
    ratio = (2.0 * w / theta) - 0.5
    return wte + (1.0 - wte) / (1.0 + B * ratio * ratio)


def sample_init(rng, M, N, n_pix=N_PIX, theta=THETA, jitter=0.04, wte=0.001):
    """Initial weights theta/4 * U(1-jitter, 1+jitter), i.i.d., floored at wte
    (the engine's ``dual_row``). Shape (M, N, n_pix)."""
    u = rng.uniform(1.0 - jitter, 1.0 + jitter, size=(M, N, n_pix))
    return np.maximum(0.25 * theta * u, wte)


def first_crossing(V, drive, theta, tol):
    """Winner of one boundary from membranes ``V`` and frozen packets ``drive`` (both
    (M, N)): the earliest crossing time tau_k = (theta - V_k)/drive_k within [0, 1]
    (``crossing_time``), ties within ``tol`` to the lowest index (scan-scheduler node
    order). Returns (M,) indices, -1 where no neuron crosses."""
    with np.errstate(divide='ignore', invalid='ignore'):
        dtau = np.where(drive > 0.0, (theta - V) / drive, np.inf)
    dtau = np.where(dtau < 0.0, 0.0, dtau)
    dtau = np.where(V >= theta, 0.0, dtau)
    tau = np.where(dtau <= 1.0, dtau, np.inf)
    mn = tau.min(axis=1)
    tied = tau <= (mn + tol)[:, None]
    return np.where(np.isfinite(mn), np.argmax(tied, axis=1), -1)


class ColumnModel:
    """Batched reduced column. ``W0``: (M, N, P); ``phi``: (N, P) or (M, N, P)."""

    def __init__(self, W0, phi, **params):
        p = dict(DEFAULT_PARAMS)
        unknown = set(params) - set(p)
        if unknown:
            raise TypeError(f'unknown params {sorted(unknown)}')
        p.update(params)
        self.params = p
        self.theta = float(p['theta'])
        self.W = np.array(W0, dtype=float, copy=True)
        if self.W.ndim != 3:
            raise ValueError('W0 must be (M, N, P)')
        self.M, self.N, self.P = self.W.shape
        phi = np.asarray(phi, dtype=float)
        self.phi = np.broadcast_to(phi, self.W.shape)
        np.minimum(self.W, p['cap'], out=self.W)            # init respects the cap
        self.V = np.zeros((self.M, self.N))
        self.drive = np.zeros((self.M, self.N))
        self.part = np.zeros((self.M, self.P), dtype=bool)
        self.t = 0
        self.wins = np.zeros((self.M, self.N), dtype=np.int64)

    # ------------------------------------------------------------------ dynamics
    def pending_winner(self):
        """Winner index of the boundary about to run (-1 if no neuron fires). Depends
        only on (V, drive), so a protocol may query it before choosing x_t."""
        return first_crossing(self.V, self.drive, self.theta, self.params['tol'])

    def step(self, x):
        """Run one boundary with input ``x`` (M, P) bool (or (P,), broadcast).
        Returns the winner per run (-1 = no spike)."""
        p = self.params
        x = np.broadcast_to(np.asarray(x, dtype=bool), (self.M, self.P))
        win = self.pending_winner()

        # 1. emit the next packet from pre-learning weights, summed in pixel order.
        new_drive = np.zeros((self.M, self.N))
        for i in range(self.P):
            new_drive = new_drive + np.where(x[:, i, None], self.W[:, :, i], 0.0)

        # 3. winner learning, then reset; integrate where nobody fired.
        fired = win >= 0
        if fired.any():
            m = np.nonzero(fired)[0]
            k = win[m]
            w = self.W[m, k, :]
            iaccq = self.drive[m, k]
            f_node = fe(iaccq, self.theta, p['e'], p['B'])[:, None]
            f_syn = fes(w, self.theta, p['wte'], p['B'])
            signal = np.where(self.part[m], 1.0, -1.0)
            raw = p['eta'] * f_node * f_syn * signal * self.phi[m, k, :]
            w = np.maximum(w + raw, p['wte'])
            w = np.minimum(w, p['cap'])
            self.W[m, k, :] = w
            self.wins[m, k] += 1
            self.V[m] = 0.0
        quiet = ~fired
        self.V[quiet] = self.V[quiet] + self.drive[quiet] * 1.0

        self.drive = new_drive
        self.part = x.copy()
        self.t += 1
        return win

    # ------------------------------------------------------------------ readouts
    def active_sum(self, pattern_mask):
        """(M, N) sum of each neuron's weights over a pattern's active pixels."""
        return (self.W * np.asarray(pattern_mask, dtype=float)).sum(axis=2)
