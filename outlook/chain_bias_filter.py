"""Chain-level shared-bias heading estimation (outlook).

The per-pair estimators treat the kinematic pairs independently, so each pair
must learn its own drift model. Physically, however, the drift of pair
p = (i, i+1) is

    δ̇_p(t) = u_i(t)ᵀ b_i − u_{i+1}(t)ᵀ b_{i+1} ,

and the *middle* segments' biases b_{i+1} appear in two pairs. A chain-level
Kalman filter with the stacked state

    x = [δ_1 … δ_{N-1}, b_1ᵀ … b_Nᵀ]ᵀ  ∈ ℝ^{(N-1) + 3N}

shares those biases: while one pair is kinematically observable it refines
the biases of its two segments, which immediately improves the drift
prediction (extrapolation and regularization center) of the neighboring pair
— including phases in which that neighbor is unobservable.

:class:`ChainBiasEstimator` re-implements the window-based optimization loop
of :class:`mfimt.estimator.PairHeadingEstimator` (centered windows only),
interleaved in time across all pairs, with a single chain-level KF replacing
the per-pair nested filters. Per estimation step:

1. KF prediction with the per-segment integrated vertical projections
   g_i = ∫ u_i(t) dt (heading-invariant, from inclination only);
2. per pair: grid + refinement minimization of the consolidated constraint
   cost, regularized towards the KF-predicted δ_p;
3. sequential rating-gated measurement updates δ̂_p → KF (with the same
   outlier gate / re-anchoring / bias clamp as the per-pair filters).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from mfimt import EstimatorSettings, KinematicChain, PairData
from mfimt.quaternion import qconj, rotate, wrap_to_pi


class ChainBiasEstimator:
    """Chain-level heading-offset estimator with shared gyro-bias states.

    Parameters
    ----------
    chain : KinematicChain
    settings : EstimatorSettings, optional
        Window/optimization settings (``window_alignment`` must be 'center').
    sigma_meas, sigma_delta, sigma_bias, prior_bias_std, max_bias,
    jump_threshold, jump_count :
        Kalman-filter tuning, identical in meaning to
        ``outlook.bias_projection_filter.BiasProjectionFilter``.
    """

    def __init__(
        self,
        chain: KinematicChain,
        settings: Optional[EstimatorSettings] = None,
        sigma_meas: float = np.deg2rad(1.0),
        sigma_delta: float = np.deg2rad(0.05),
        sigma_bias: float = np.deg2rad(0.01),
        prior_bias_std: float = np.deg2rad(0.5),
        max_bias: float = np.deg2rad(2.0),
        jump_threshold: float = np.deg2rad(20.0),
        jump_count: int = 3,
    ):
        self.chain = chain
        self.settings = settings if settings is not None else EstimatorSettings()
        if self.settings.window_alignment != "center":
            raise NotImplementedError("ChainBiasEstimator supports centered windows only")
        self.sigma_meas = sigma_meas
        self.sigma_delta = sigma_delta
        self.sigma_bias = sigma_bias
        self.prior_bias_std = prior_bias_std
        self.max_bias = max_bias
        self.jump_threshold = jump_threshold
        self.jump_count = int(jump_count)

    def process(self, t, gyr, acc, quat6d):
        s = self.settings
        chain = self.chain
        n_seg = chain.n_segments
        n_pair = n_seg - 1
        t = np.asarray(t, dtype=float)
        fs = 1.0 / float(np.median(np.diff(t)))
        K = t.shape[0]

        # per-pair constraint sets, prepared on the full recording
        pair_constraints: List[list] = []
        for p, joint in enumerate(chain.joints):
            data = PairData(
                t=t, quat1=quat6d[p], quat2=quat6d[p + 1],
                gyr1=gyr[p], gyr2=gyr[p + 1], acc1=acc[p], acc2=acc[p + 1],
            )
            cs = joint.constraints()
            for c in cs:
                c.prepare(data)
            pair_constraints.append(cs)

        # per-segment vertical directions in body coordinates
        ez = np.array([0.0, 0.0, 1.0])
        u = np.stack([rotate(qconj(quat6d[i]), ez) for i in range(n_seg)])

        n_win = max(2, int(round(s.window_time * fs)))
        step = max(1, int(round(s.est_period * fs)))
        first = max(2, int(round(s.min_window_time * fs)))
        est_idx = np.arange(first, K, step)
        stride = max(1, n_win // s.max_window_samples)
        grid_offsets = np.arange(-np.pi, np.pi, s.grid_step)

        # ---- chain KF state ------------------------------------------------
        nx = n_pair + 3 * n_seg
        x = np.zeros(nx)
        P = np.zeros((nx, nx))
        P[:n_pair, :n_pair] = np.eye(n_pair) * np.pi**2
        P[n_pair:, n_pair:] = np.eye(3 * n_seg) * self.prior_bias_std**2
        Q = np.zeros((nx, nx))
        Q[:n_pair, :n_pair] = np.eye(n_pair) * self.sigma_delta**2
        Q[n_pair:, n_pair:] = np.eye(3 * n_seg) * self.sigma_bias**2
        jumps = np.zeros(n_pair, dtype=int)
        initialized = np.zeros(n_pair, dtype=bool)

        def bias_slice(i):
            return slice(n_pair + 3 * i, n_pair + 3 * (i + 1))

        t_est = t[est_idx]
        W = est_idx.size
        delta_raw = np.zeros((n_pair, W))
        delta_filt = np.zeros((n_pair, W))
        rating = np.zeros((n_pair, W))

        for w, k_end in enumerate(est_idx):
            # ---- KF prediction with per-segment regressors -----------------
            seg_start = est_idx[w - 1] + 1 if w > 0 else 0
            g = u[:, seg_start : k_end + 1].sum(axis=1) / fs  # (n_seg, 3)
            F = np.eye(nx)
            for p in range(n_pair):
                F[p, bias_slice(p)] = g[p]
                F[p, bias_slice(p + 1)] = -g[p + 1]
            x = F @ x
            P = F @ P @ F.T + Q

            # ---- per-pair window optimization ------------------------------
            start = k_end - n_win // 2
            stop = min(K - 1, start + n_win - 1)
            idx = np.arange(max(0, start), stop + 1, stride)
            n_used = idx.size

            for p in range(n_pair):
                cs = pair_constraints[p]
                weights = [np.clip(c.weight(idx), 0.0, 1.0) for c in cs]
                kj = np.zeros(n_used)
                ka = np.zeros(n_used)
                for c, wgt in zip(cs, weights):
                    if c.is_joint_constraint:
                        kj = np.maximum(kj, wgt)
                    else:
                        ka = np.maximum(ka, wgt)
                k_eff = float(np.mean(np.clip(kj + ka, 0.0, 1.0)))
                prev = x[p] if initialized[p] else None

                def cost(dl, _w=weights, _cs=cs, _n=n_used, _prev=prev, _k=k_eff):
                    val = 0.0
                    for c, wgt in zip(_cs, _w):
                        err = c.error(dl, idx)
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
                        cost, bounds=(best - s.grid_step, best + s.grid_step),
                        method="bounded", options={"xatol": 1e-4},
                    )
                    if res.fun <= np.min(costs):
                        best = float(res.x)
                delta_raw[p, w] = best
                rating[p, w] = np.sqrt(np.mean(np.clip(kj + ka, 0.0, 1.0) ** 2))

            # ---- sequential rating-gated measurement updates ---------------
            for p in range(n_pair):
                r = rating[p, w]
                if r < s.min_rating:
                    continue
                r = min(r, 1.0)
                z = delta_raw[p, w]
                if not initialized[p]:
                    x[p] = z
                    P[p, :] = 0.0
                    P[:, p] = 0.0
                    P[p, p] = np.deg2rad(30.0) ** 2
                    initialized[p] = True
                    continue
                e = wrap_to_pi(z - x[p])
                if abs(e) > self.jump_threshold:
                    jumps[p] += 1
                    if jumps[p] >= self.jump_count:
                        x[p] = z
                        P[p, :] = 0.0
                        P[:, p] = 0.0
                        P[p, p] = np.deg2rad(30.0) ** 2
                        jumps[p] = 0
                    continue
                jumps[p] = 0
                R = (self.sigma_meas / r) ** 2
                S = P[p, p] + R
                Kk = P[:, p] / S
                x = x + Kk * e
                P = P - np.outer(Kk, P[p, :])
                P = 0.5 * (P + P.T)
                x[n_pair:] = np.clip(x[n_pair:], -self.max_bias, self.max_bias)

            delta_filt[:, w] = x[:n_pair]

        return {
            "t_est": t_est,
            "delta": delta_raw,
            "delta_filt": delta_filt,
            "rating": rating,
            "delta_full": np.stack(
                [np.interp(t, t_est, delta_filt[p]) for p in range(n_pair)]
            ),
            "bias": x[n_pair:].reshape(n_seg, 3).copy(),
        }
