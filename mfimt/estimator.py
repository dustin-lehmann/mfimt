"""Window-based heading-offset estimation for one kinematic pair (Sec. IV-C).

For every estimation instant t_w = w·T_est, the consolidated cost (Eq. 17)

    L(δ; t_k) = k_joint(t_k) · C_d(δ; t_k)² + k_acc(t_k) · C_acc(δ; t_k)²

is summed over the samples of a window of length T_w (centered on t_w by
default, or fully causal — see ``EstimatorSettings.window_alignment``) and
minimized with respect to δ together with a quadratic regularization towards
the drift-predicted previous estimate δ̃_w = δ̂_{w-1,filt} + b_{w-1} (Eq. 19):

    δ̂_w = argmin_δ [ c · N_w · k̄_w · (δ − δ̃_w)² + Σ_m L(δ; t(w,m)) ] ,

with k̄_w the mean of the combined constraint weights over the window.

The minimization is performed by a dense grid search over one full revolution
centered at the previous estimate, followed by a bounded scalar refinement.
This is a robust drop-in replacement for the Gauss-Newton iterations used in
the paper: the cost is a function of a single scalar variable, and the grid
handles the non-smooth RoM penalty and multiple local minima directly, while
the refinement recovers sub-grid accuracy.

Each window additionally receives the rating (Eq. 20)

    r_w = sqrt( 1/N_w Σ_m min(1, k_joint + k_acc)² ) ,

which drives the nested :class:`mfimt.filtering.HeadingFilter`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from .constraints import Constraint, PairData
from .filtering import HeadingFilter
from .quaternion import heading_quat, qconj, qmult, rotate


@dataclass
class EstimatorSettings:
    """Tuning parameters of the window-based heading-offset estimation."""

    #: Window length T_w [s] (paper: 8 s, i.e. N_w = 800 at 100 Hz).
    window_time: float = 8.0
    #: Estimation period T_est [s] (paper: 1 s).
    est_period: float = 1.0
    #: Maximum number of samples used per window; longer windows are strided.
    #: (The MATLAB reference downsamples the window to 5 Hz for the same
    #: reason: neighboring samples carry nearly identical information.)
    max_window_samples: int = 100
    #: Regularization constant c of the (δ − δ̃_w)² term in Eq. (19) (paper: 1/π).
    reg_c: float = 1.0 / np.pi
    #: Exponent of the regularization term. The default 2 is the quadratic
    #: penalty of Eq. (19); power 1 reproduces the L1 formulation of earlier
    #: manuscript versions (with c = 1/π it creates a sticky deadband of
    #: ≈ c/(2·k̄) around the previous estimate).
    reg_power: int = 2
    #: Grid resolution of the global δ search [rad].
    grid_step: float = np.deg2rad(1.0)
    #: Refine the grid minimum with a bounded scalar minimization.
    refine: bool = True
    #: Minimum window duration [s] before the first estimate is produced.
    min_window_time: float = 1.0
    #: Heading filter: smoothing time constant [s].
    tau_delta: float = 2.0
    #: Heading filter: drift-estimation time constant [s].
    tau_bias: float = 2.0
    #: Heading filter: rating threshold below which the filter ignores the
    #: raw estimate and extrapolates the identified drift. The filter gains
    #: already scale continuously with the rating, so this cutoff should only
    #: catch (near-)singular windows.
    min_rating: float = 0.15
    #: Window alignment relative to the estimation instant t_w.
    #: ``'center'`` (default, as in the reference MATLAB implementation) uses
    #: samples from both sides of t_w, so each estimate refers to t_w itself
    #: (acausal by T_w/2 — fine for offline processing; in a real-time setting
    #: it corresponds to a fixed known delay of T_w/2).
    #: ``'backward'`` uses only past samples (fully causal, as in the paper's
    #: pseudocode); the estimate then refers to the window center T_w/2 ago,
    #: and the filter compensates this group delay by extrapolating the
    #: identified drift (see ``compensate_lag``).
    window_alignment: str = "center"
    #: 'backward' alignment only: compensate the window group delay (T_w/2)
    #: in the filter output using the identified drift.
    compensate_lag: bool = True


@dataclass
class HeadingResult:
    """Result of the heading-offset estimation for one kinematic pair."""

    #: Estimation instants t_w [s].
    t_est: np.ndarray
    #: Raw window estimates δ̂_w [rad] (unwrapped).
    delta: np.ndarray
    #: Filtered/extrapolated estimates δ̂_w,filt [rad].
    delta_filt: np.ndarray
    #: Window ratings r_w ∈ [0, 1].
    rating: np.ndarray
    #: Mean joint-constraint weight per window.
    k_joint: np.ndarray
    #: Mean connection-constraint weight per window.
    k_acc: np.ndarray
    #: Full-rate time vector [s].
    t: np.ndarray
    #: Filtered estimate interpolated to the full sampling rate [rad].
    delta_full: np.ndarray

    def relative_orientation(self, quat1: np.ndarray, quat2: np.ndarray) -> np.ndarray:
        """Reconstruct q̂_B1B2(t) from the 6D estimates via Eq. (9)."""
        return qmult(qconj(quat1), qmult(heading_quat(self.delta_full), quat2))


class PairHeadingEstimator:
    """Heading-offset estimator for one kinematic pair.

    Parameters
    ----------
    constraints : list of Constraint
        The constraints entering the consolidated cost function. Typically
        one DoF-specific joint constraint (:class:`~mfimt.constraints.HingeConstraint`,
        :class:`~mfimt.constraints.CardanConstraint` or
        :class:`~mfimt.constraints.RomConstraint`) plus the
        :class:`~mfimt.constraints.ConnectionConstraint`.
    settings : EstimatorSettings, optional
    filter_factory : callable, optional
        ``filter_factory(dt, lag, settings) -> filter`` returning the nested
        heading filter to use (default: :class:`~mfimt.filtering.HeadingFilter`).
        The filter must provide ``update(delta, rating, regressor=None)`` and
        ``predict_next(regressor=None)``. The regressor passed by the
        estimator is the integrated vertical-projection vector
        ``h_w = ∫ [u₁(t); −u₂(t)] dt`` over the current estimation step, with
        ``uᵢ(t) = R(q̂ᵢ)ᵀ e_z`` the global vertical expressed in segment
        coordinates (computable from inclination alone) — model-based drift
        filters can use it to relate the heading drift to per-axis gyroscope
        biases.
    """

    def __init__(
        self,
        constraints: List[Constraint],
        settings: Optional[EstimatorSettings] = None,
        filter_factory=None,
    ):
        if not constraints:
            raise ValueError("at least one constraint is required")
        self.constraints = list(constraints)
        self.settings = settings if settings is not None else EstimatorSettings()
        self.filter_factory = filter_factory

    def process(self, data: PairData) -> HeadingResult:
        """Run the window-based estimation over a full recording."""
        s = self.settings
        for c in self.constraints:
            c.prepare(data)

        fs = data.fs
        K = len(data)
        n_win = max(2, int(round(s.window_time * fs)))
        step = max(1, int(round(s.est_period * fs)))
        first = max(2, int(round(s.min_window_time * fs)))
        est_idx = np.arange(first, K, step)
        if est_idx.size == 0:
            raise ValueError("recording shorter than min_window_time")

        stride = max(1, n_win // s.max_window_samples)
        grid_offsets = np.arange(-np.pi, np.pi, s.grid_step)

        if s.window_alignment not in ("center", "backward"):
            raise ValueError("window_alignment must be 'center' or 'backward'")
        centered = s.window_alignment == "center"
        lag = 0.5 * s.window_time if (s.compensate_lag and not centered) else 0.0
        if self.filter_factory is not None:
            hfilter = self.filter_factory(s.est_period, lag, s)
        else:
            hfilter = HeadingFilter(
                dt=s.est_period,
                tau_delta=s.tau_delta,
                tau_bias=s.tau_bias,
                min_rating=s.min_rating,
                lag_compensation=lag,
            )

        # vertical direction in segment coordinates (heading-invariant, so it
        # only depends on the estimated inclination); used to build the
        # drift-model regressor per estimation step
        ez = np.array([0.0, 0.0, 1.0])
        u1 = rotate(qconj(data.quat1), ez)
        u2 = rotate(qconj(data.quat2), ez)

        t_est = data.t[est_idx]
        delta = np.zeros(est_idx.size)
        delta_filt = np.zeros(est_idx.size)
        rating = np.zeros(est_idx.size)
        k_joint_mean = np.zeros(est_idx.size)
        k_acc_mean = np.zeros(est_idx.size)

        prev = None
        for w, k_end in enumerate(est_idx):
            if centered:
                start = k_end - n_win // 2
                stop = min(K - 1, start + n_win - 1)
            else:
                start = k_end - n_win + 1
                stop = k_end
            idx = np.arange(max(0, start), stop + 1, stride)
            n_used = idx.size

            weights = [np.clip(c.weight(idx), 0.0, 1.0) for c in self.constraints]

            kj = np.zeros(n_used)
            ka = np.zeros(n_used)
            for c, wgt in zip(self.constraints, weights):
                if c.is_joint_constraint:
                    kj = np.maximum(kj, wgt)
                else:
                    ka = np.maximum(ka, wgt)
            # mean effective constraint weight of the window; scales the
            # regularization so that it stays proportional to the constraint
            # curvature (otherwise it would dominate whenever the constraints
            # are weakly observable, dragging the estimate behind the truth)
            k_eff = float(np.mean(np.clip(kj + ka, 0.0, 1.0)))

            def cost(dl, _idx=idx, _weights=weights, _n=n_used, _prev=prev, _k=k_eff):
                val = 0.0
                for c, wgt in zip(self.constraints, _weights):
                    err = c.error(dl, _idx)
                    val = val + np.sum(wgt * err**2, axis=-1)
                if _prev is not None:
                    val = val + s.reg_c * _n * _k * np.abs(np.asarray(dl) - _prev) ** s.reg_power
                return val

            center = 0.0 if prev is None else prev
            candidates = center + grid_offsets
            costs = cost(candidates)
            best = candidates[int(np.argmin(costs))]

            if s.refine:
                res = minimize_scalar(
                    cost,
                    bounds=(best - s.grid_step, best + s.grid_step),
                    method="bounded",
                    options={"xatol": 1e-4},
                )
                if res.fun <= np.min(costs):
                    best = float(res.x)

            delta[w] = best

            rating[w] = np.sqrt(np.mean(np.clip(kj + ka, 0.0, 1.0) ** 2))
            k_joint_mean[w] = np.mean(kj)
            k_acc_mean[w] = np.mean(ka)

            # integrated drift-model regressor over the current estimation
            # step: h_w = ∫ [u1(t); -u2(t)] dt from the previous to the
            # current estimation instant
            seg_start = est_idx[w - 1] + 1 if w > 0 else 0
            h_w = (
                np.concatenate(
                    [
                        u1[seg_start : k_end + 1].sum(axis=0),
                        -u2[seg_start : k_end + 1].sum(axis=0),
                    ]
                )
                / fs
            )

            delta_filt[w] = hfilter.update(best, rating[w], regressor=h_w)
            # regularize/center the next window at the drift-predicted filter
            # state: the filter state shares the timing of the raw window
            # estimates (window center), and the prediction extrapolates it
            # to the next window with the identified drift. Without the
            # prediction the regularization would systematically drag the
            # estimate behind a drifting heading offset.
            prev = hfilter.predict_next(h_w)

        delta_full = np.interp(data.t, t_est, delta_filt)
        return HeadingResult(
            t_est=t_est,
            delta=delta,
            delta_filt=delta_filt,
            rating=rating,
            k_joint=k_joint_mean,
            k_acc=k_acc_mean,
            t=data.t,
            delta_full=delta_full,
        )
