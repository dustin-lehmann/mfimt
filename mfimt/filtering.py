"""Rating-gated adaptive heading-offset filter.

Nested filter in the spirit of Laidig, Lehmann, Bégin, Seel (EMBC 2019): it
smooths the window-wise heading-offset estimates δ̂_w and extrapolates the
identified drift when the window rating indicates that the heading offset is
unobservable (Sec. IV-C of the paper).

The filter tracks two states: a per-step bias (the slope of δ, caused by the
difference of the gyroscope biases around the vertical axis) and the filtered
offset itself. Both corrections are scaled with the window rating r_w ∈ [0, 1];
for r_w below ``min_rating`` the filter performs pure extrapolation with the
previously identified drift.

Unlike the original EMBC formulation, which updates the bias from
rating-weighted *first differences* of the raw estimates, both states are
updated from the same *innovation* (α-β / g-h filter structure), as described
by Eqs. (21)-(22) of the manuscript. This makes the loop a type-2 tracker
with exactly zero steady-state error for a linearly drifting heading offset,
and avoids a systematic drift underestimation that the difference-based
update exhibits when the raw-estimate noise is correlated with the rating
(which it is, through the sample weights).
"""

from __future__ import annotations

import numpy as np

from .quaternion import wrap_to_pi


class HeadingFilter:
    """Stateful filter for the window-wise heading-offset estimates.

    Parameters
    ----------
    dt : float
        Time between estimates (the estimation period T_est) [s].
    tau_delta : float
        Time constant of the offset smoothing [s].
    tau_bias : float
        Time constant of the drift (bias) estimation [s].
    min_rating : float
        Ratings below this threshold are treated as zero (pure extrapolation).
    lag_compensation : float
        Group delay of the window estimate to compensate [s]; for a causal
        (backward) window of length T_w the estimate refers to the window
        center, so ``T_w / 2`` is the natural choice.
    max_drift_rate : float
        Physical bound on the heading drift [rad/s]; the drift state is
        clamped to this rate so that a single outlier or branch jump of the
        raw estimate can never be absorbed as "drift".
    jump_threshold : float
        Innovation magnitude [rad] considered a branch jump rather than a
        gradual deviation.
    jump_count : int
        Number of consecutive well-rated windows that must agree on a
        far-away estimate before the filter re-anchors its state there
        (recovery from a wrong constraint branch chosen during a singular
        phase, e.g. at rest).
    """

    def __init__(
        self,
        dt: float,
        tau_delta: float = 2.0,
        tau_bias: float = 2.0,
        min_rating: float = 0.15,
        lag_compensation: float = 0.0,
        max_drift_rate: float = np.deg2rad(2.0),
        jump_threshold: float = np.deg2rad(20.0),
        jump_count: int = 3,
    ):
        self.k_delta = 1.0 - np.exp(-dt * np.log(2.0) / tau_delta)
        self.k_bias = 1.0 - np.exp(-dt * np.log(2.0) / tau_bias)
        self.min_rating = float(min_rating)
        self.lag_steps = lag_compensation / dt
        self.max_bias = max_drift_rate * dt
        self.jump_threshold = float(jump_threshold)
        self.jump_count = int(jump_count)
        self._i = 0
        self._bias = 0.0
        self._out = 0.0
        self._jumps = 0

    def update(self, delta: float, rating: float, regressor=None) -> float:
        """Process one window estimate; returns the filtered heading offset.

        ``regressor`` (the integrated vertical-projection regressor provided
        by the estimator) is accepted for interface compatibility with
        model-based drift filters and ignored by this scalar filter.
        """
        self._i += 1
        r = 0.0 if rating < self.min_rating else min(float(rating), 1.0)
        if self._i == 1:
            self._out = float(delta)
            return self._out + self.lag_steps * self._bias
        # gains fall back to running averages during startup (1/i > k)
        kb = max(self.k_bias, 1.0 / self._i)
        kd = max(self.k_delta, 1.0 / self._i)
        deviation = wrap_to_pi(delta - self._out)
        if r > 0.0:
            if abs(deviation) > self.jump_threshold:
                self._jumps += 1
                if self._jumps >= self.jump_count:
                    # persistent, well-rated disagreement: re-anchor
                    self._out = float(delta)
                    self._jumps = 0
                    return self._out + self.lag_steps * self._bias
            else:
                self._jumps = 0
        # α-β structure: both states corrected by the same innovation
        # (measurement vs. drift-predicted state)
        innovation = deviation - self._bias
        self._bias += r * kd * kb * innovation
        self._bias = float(np.clip(self._bias, -self.max_bias, self.max_bias))
        self._out += self._bias + r * kd * innovation
        return self._out + self.lag_steps * self._bias

    def predict_next(self, regressor=None) -> float:
        """Predicted heading offset for the next estimation step (state plus
        one step of the identified drift); used by the estimator as the
        regularization/grid center of the next window."""
        return self._out + self._bias

    @property
    def drift_per_step(self) -> float:
        """Currently identified heading drift per estimation step [rad]."""
        return self._bias

    @property
    def state(self) -> float:
        """Filter state without lag compensation.

        This tracks the raw window estimates (which refer to the window
        center) and is therefore the appropriate regularization center for
        the next window's optimization; the return value of :meth:`update`
        additionally extrapolates the identified drift over the window group
        delay.
        """
        return self._out
