"""Bias-projection Kalman filter for heading-offset tracking (outlook).

The nested heading filter of the published method models the heading-offset
drift as a *constant scalar rate*. Physically, however, the drift rate is the
projection of the two segments' residual body-frame gyroscope biases onto the
global vertical axis:

    δ̇(t) = u₁(t)ᵀ b₁ − u₂(t)ᵀ b₂ ,      uᵢ(t) = R(q̂_EiBi(t))ᵀ e_z ,

i.e. a linear combination of the per-axis biases whose coefficients (the
direction cosines of the vertical in segment coordinates) change whenever a
segment reorients. Crucially, uᵢ(t) is invariant to the unknown reference
heading (e_zᵀ R_z(ψ) = e_zᵀ), so it is computable from the 6D estimate's
*inclination alone* — at all times, including phases in which δ itself is
unobservable.

This filter therefore estimates the six underlying bias components instead of
one scalar rate, with a small linear Kalman filter:

    state   x = [δ, b₁ᵀ, b₂ᵀ]ᵀ ∈ ℝ⁷
    predict δ ← δ + h_wᵀ β        with  h_w = ∫ [u₁(t); −u₂(t)] dt  (per step)
            β ← β                  (slow random walk)
    update  z_w = δ̂_w (raw window estimate), R ∝ 1/r_w², gated by the rating

During singular phases the filter extrapolates along the *measured*
inclination trajectory — the learned bias components transfer across
orientation changes, whereas a scalar rate is pose-specific and goes stale.
With constant attitude only the current projection h_wᵀβ is observable; the
covariance tracks this automatically, so the filter gracefully degrades to
the scalar behavior and is never worse.

Use with the estimator via::

    est = PairHeadingEstimator(constraints, settings,
                               filter_factory=BiasProjectionFilter.factory())
"""

from __future__ import annotations

import numpy as np

from mfimt.quaternion import wrap_to_pi


class BiasProjectionFilter:
    """7-state Kalman filter: heading offset plus two 3-axis gyro biases.

    Implements the filter interface expected by
    :class:`mfimt.estimator.PairHeadingEstimator`
    (``update(delta, rating, regressor)`` / ``predict_next(regressor)``).

    Parameters
    ----------
    dt : float
        Estimation period T_est [s].
    min_rating : float
        Ratings below this threshold skip the measurement update (pure
        model-based extrapolation).
    sigma_meas : float
        Measurement standard deviation of a fully rated window estimate
        [rad]; scaled with 1/rating for weaker windows.
    sigma_delta : float
        Process noise of the heading offset per step [rad] (unmodeled drift,
        e.g. second-order effects).
    sigma_bias : float
        Random-walk noise of each bias component per step [rad/s] (bias
        instability; increase when the 6D fusion runs its own online bias
        estimation, which makes the residual bias time-varying).
    prior_bias_std : float
        Prior standard deviation of each bias component [rad/s].
    max_bias : float
        Physical clamp per bias component [rad/s].
    jump_threshold, jump_count :
        Innovation outlier gate and re-anchoring (as in the scalar filter):
        an innovation above the threshold is rejected; after ``jump_count``
        consecutive rejections with sufficient rating, the heading state is
        re-anchored to the raw estimate.
    """

    def __init__(
        self,
        dt: float,
        lag: float = 0.0,
        min_rating: float = 0.15,
        sigma_meas: float = np.deg2rad(1.0),
        sigma_delta: float = np.deg2rad(0.05),
        sigma_bias: float = np.deg2rad(0.01),
        prior_bias_std: float = np.deg2rad(0.5),
        max_bias: float = np.deg2rad(2.0),
        jump_threshold: float = np.deg2rad(20.0),
        jump_count: int = 3,
    ):
        if lag != 0.0:
            raise NotImplementedError(
                "BiasProjectionFilter currently supports window_alignment='center' only"
            )
        self.min_rating = float(min_rating)
        self.sigma_meas = float(sigma_meas)
        self.max_bias = float(max_bias)
        self.jump_threshold = float(jump_threshold)
        self.jump_count = int(jump_count)
        self.x = np.zeros(7)
        self.P = np.diag([np.pi**2] + [prior_bias_std**2] * 6)
        self.Q = np.diag([sigma_delta**2] + [sigma_bias**2] * 6)
        self._i = 0
        self._jumps = 0
        self._last_h = np.zeros(6)

    @classmethod
    def factory(cls, **kwargs):
        """Factory suitable for ``PairHeadingEstimator(filter_factory=...)``."""

        def make(dt, lag, settings):
            return cls(dt=dt, lag=lag, min_rating=settings.min_rating, **kwargs)

        return make

    def update(self, delta: float, rating: float, regressor=None) -> float:
        h = self._last_h if regressor is None else np.asarray(regressor, dtype=float)
        self._i += 1
        r = 0.0 if rating < self.min_rating else min(float(rating), 1.0)
        if self._i == 1:
            self.x[0] = float(delta)
            self._last_h = h
            return self.x[0]

        # --- prediction: δ advances by the projected bias drift -----------
        F = np.eye(7)
        F[0, 1:] = h
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        self._last_h = h

        # --- measurement update (rating-gated, outlier-protected) ---------
        if r > 0.0:
            e = wrap_to_pi(delta - self.x[0])
            if abs(e) > self.jump_threshold:
                self._jumps += 1
                if self._jumps >= self.jump_count:
                    # persistent, well-rated disagreement: re-anchor δ
                    self.x[0] = float(delta)
                    self.P[0, :] = 0.0
                    self.P[:, 0] = 0.0
                    self.P[0, 0] = np.deg2rad(30.0) ** 2
                    self._jumps = 0
            else:
                self._jumps = 0
                R = (self.sigma_meas / r) ** 2
                S = self.P[0, 0] + R
                K = self.P[:, 0] / S
                self.x = self.x + K * e
                self.P = self.P - np.outer(K, self.P[0, :])
                self.P = 0.5 * (self.P + self.P.T)
                self.x[1:] = np.clip(self.x[1:], -self.max_bias, self.max_bias)
        return self.x[0]

    def predict_next(self, regressor=None) -> float:
        h = self._last_h if regressor is None else np.asarray(regressor, dtype=float)
        return float(self.x[0] + h @ self.x[1:])

    @property
    def state(self) -> float:
        return float(self.x[0])

    @property
    def bias1(self) -> np.ndarray:
        """Estimated residual gyroscope bias of segment 1 [rad/s]."""
        return self.x[1:4].copy()

    @property
    def bias2(self) -> np.ndarray:
        """Estimated residual gyroscope bias of segment 2 [rad/s]."""
        return self.x[4:7].copy()
