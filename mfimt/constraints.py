"""Kinematic constraints for heading-offset estimation (Sec. IV-B of the paper).

Each constraint is formulated as a function of the heading offset δ of one
kinematic pair (B_i, B_j):

    C(δ(t_k), q̂_E1B1(t_k), q̂_E2B2(t_k), ...) = 0

where ``q̂_E1B1`` / ``q̂_E2B2`` are the magnetometer-free 6D orientation
estimates of the two segments in their own (drifting) reference frames, and
the reconstruction of the relative orientation is (Eq. 9)

    q̂_B1B2(δ) = q̂_E1B1* ⊗ q_E1E2(δ) ⊗ q̂_E2B2 ,

with ``q_E1E2(δ) = [cos(δ/2), 0, 0, sin(δ/2)]``.

Every constraint provides a per-sample residual ``error(delta, idx)``
(vectorized over candidate δ values) and a per-sample observability weight
``weight(idx)`` in [0, 1] (Appendix A of the paper). The consolidated cost
(Eq. 17) is assembled in :mod:`mfimt.estimator`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .quaternion import (
    euler_angles,
    heading_quat,
    qconj,
    qmult,
    quat_between,
    rotate,
    wrap_to_pi,
)


@dataclass
class PairData:
    """Synchronized measurements and 6D estimates of one kinematic pair.

    Attributes
    ----------
    t : array (K,)
        Time [s], equidistant.
    quat1, quat2 : array (K, 4)
        6D orientation estimates ``q̂_E1B1`` and ``q̂_E2B2``.
    gyr1, gyr2 : array (K, 3), optional
        Angular velocities [rad/s] in segment coordinates (required by the
        connection constraint).
    acc1, acc2 : array (K, 3), optional
        Specific forces [m/s²] in segment coordinates (required by the
        connection constraint).
    """

    t: np.ndarray
    quat1: np.ndarray
    quat2: np.ndarray
    gyr1: Optional[np.ndarray] = None
    gyr2: Optional[np.ndarray] = None
    acc1: Optional[np.ndarray] = None
    acc2: Optional[np.ndarray] = None
    fs: float = field(init=False)

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        self.quat1 = np.asarray(self.quat1, dtype=float)
        self.quat2 = np.asarray(self.quat2, dtype=float)
        for name in ("gyr1", "gyr2", "acc1", "acc2"):
            val = getattr(self, name)
            if val is not None:
                setattr(self, name, np.asarray(val, dtype=float))
        self.fs = 1.0 / float(np.median(np.diff(self.t)))

    def __len__(self):
        return self.t.shape[0]


class Constraint:
    """Base class for heading-offset constraints of one kinematic pair."""

    #: True for the DoF-specific joint constraints (C_1, C_2, C_3), False for
    #: the acceleration-based connection constraint (C_acc). Used to split the
    #: weights into k_joint and k_acc for the window rating (Eq. 20).
    is_joint_constraint: bool = True

    #: Optional scaling factor applied to the residual. The paper's
    #: consolidated cost (Eq. 17) sums the squared constraints without
    #: normalization; this factor allows rebalancing residuals of different
    #: physical units if needed.
    scale: float = 1.0

    def prepare(self, data: PairData) -> None:
        """Precompute per-sample quantities for the full recording."""
        raise NotImplementedError

    def error(self, delta, idx) -> np.ndarray:
        """Residual per sample.

        Parameters
        ----------
        delta : scalar or array (D,)
            Candidate heading offset(s) [rad].
        idx : index array
            Samples (window) to evaluate.

        Returns
        -------
        err : array (n,) or (D, n)
        """
        raise NotImplementedError

    def weight(self, idx) -> np.ndarray:
        """Observability weight per sample, in [0, 1]."""
        raise NotImplementedError


def _horizontal_norm(v: np.ndarray) -> np.ndarray:
    """Length of the horizontal projection ‖H(v)‖₂."""
    return np.linalg.norm(v[..., :2], axis=-1)


def _rotate_z(delta: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (..., n, 3) about the z-axis by angle(s) ``delta``.

    ``delta`` has shape (...,) or (..., 1); result broadcasts to (..., n, 3).
    """
    c = np.cos(delta)[..., None, None]
    s = np.sin(delta)[..., None, None]
    x = v[..., 0:1]
    y = v[..., 1:2]
    z = np.broadcast_to(v[..., 2:3], np.broadcast_shapes(v[..., 2:3].shape, c.shape))
    return np.concatenate([c * x - s * y, s * x + c * y, z], axis=-1)


class HingeConstraint(Constraint):
    """1D joint constraint C₁ (Eq. 12, Laidig et al. 2017).

    Both segments' representations of the common hinge axis, rotated into
    their reference frames, must have the same horizontal direction once the
    heading offset δ is applied:

        C₁(δ) = wrap_π( A(H(R(j⁽ʲ⁾, q̂_E2B2))) + δ − A(H(R(j⁽ⁱ⁾, q̂_E1B1))) )

    Weight (App. A): product of the horizontal projection lengths of the axis
    in both frames (the paper states the length for segment i only; since both
    describe the same physical axis the values are nearly identical, and the
    product is the symmetric, slightly more conservative choice also used in
    the original MATLAB/qmt implementations). The constraint is singular when
    the joint axis is (close to) vertical.

    Parameters
    ----------
    axis1 : array (3,)
        Joint axis j⁽ⁱ⁾ in B₁ (segment i) coordinates.
    axis2 : array (3,)
        Joint axis j⁽ʲ⁾ in B₂ (segment j) coordinates.
    """

    def __init__(self, axis1, axis2):
        self.axis1 = np.asarray(axis1, dtype=float) / np.linalg.norm(axis1)
        self.axis2 = np.asarray(axis2, dtype=float) / np.linalg.norm(axis2)

    def prepare(self, data: PairData) -> None:
        v1 = rotate(data.quat1, self.axis1)
        v2 = rotate(data.quat2, self.axis2)
        self._angle_diff = np.arctan2(v2[:, 1], v2[:, 0]) - np.arctan2(v1[:, 1], v1[:, 0])
        self._w = _horizontal_norm(v1) * _horizontal_norm(v2)

    def error(self, delta, idx) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        return self.scale * wrap_to_pi(self._angle_diff[idx] + delta[..., None])

    def weight(self, idx) -> np.ndarray:
        return self._w[idx]


class CardanConstraint(Constraint):
    """2D joint constraint C₂ (Eq. 13, Laidig et al. 2019).

    The relative orientation reconstructed with the candidate δ is decomposed
    into intrinsic Euler angles about (j₁⁽ⁱ⁾, j₁×j₂, j₂⁽ʲ⁾). The middle angle β
    must stay at the construction-defined constant β₀ (0 for orthogonal axes):

        C₂(δ) = β(δ) − β₀

    Implementation: both body frames are pre-rotated such that j₁ maps to the
    z-axis and j₂ to the y-axis; the middle angle of the intrinsic z-x'-y''
    decomposition is then β = asin(2(q_w q_x + q_y q_z)).

    Weight (App. A): product of the horizontal projection lengths of both
    joint axes; singular when either axis is (close to) vertical.

    Parameters
    ----------
    axis1 : array (3,)
        First joint axis j₁⁽ⁱ⁾ in B₁ coordinates.
    axis2 : array (3,)
        Second joint axis j₂⁽ʲ⁾ in B₂ coordinates.
    beta0 : float
        Constant middle angle defined by the joint construction [rad].
    """

    def __init__(self, axis1, axis2, beta0: float = 0.0):
        self.axis1 = np.asarray(axis1, dtype=float) / np.linalg.norm(axis1)
        self.axis2 = np.asarray(axis2, dtype=float) / np.linalg.norm(axis2)
        self.beta0 = float(beta0)

    def prepare(self, data: PairData) -> None:
        a1 = quat_between(self.axis1, [0.0, 0.0, 1.0])
        a2 = quat_between(self.axis2, [0.0, 1.0, 0.0])
        # q'(δ) = A1 ⊗ q̂_B1B2(δ) ⊗ A2* = (A1 ⊗ q1*) ⊗ q_δ ⊗ (q2 ⊗ A2*)
        self._left = qmult(a1, qconj(data.quat1))
        self._right = qmult(data.quat2, qconj(a2))
        v1 = rotate(data.quat1, self.axis1)
        v2 = rotate(data.quat2, self.axis2)
        self._w = _horizontal_norm(v1) * _horizontal_norm(v2)

    def error(self, delta, idx) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        qd = heading_quat(delta)  # (..., 4)
        q = qmult(qd[..., None, :], self._right[idx])
        q = qmult(self._left[idx], q)
        s = 2.0 * (q[..., 0] * q[..., 1] + q[..., 2] * q[..., 3])
        beta = np.arcsin(np.clip(s, -1.0, 1.0))
        return self.scale * (beta - self.beta0)

    def weight(self, idx) -> np.ndarray:
        return self._w[idx]


class RomConstraint(Constraint):
    """Range-of-motion constraint C₃ (Eq. 14, Lehmann et al. 2020).

    The relative orientation reconstructed with the candidate δ must lie in
    the permissible set P, approximated as an interval box on intrinsic Euler
    angles of the relative orientation.

    ``mode='binary'`` implements the paper's binary penalty (0 inside P, 1
    outside). ``mode='margin'`` returns the continuous out-of-range angle sum
    instead, which gives the optimizer gradient information near the RoM
    limits (cf. the Gauss-Newton RoM prototype in the MATLAB lib).

    Parameters
    ----------
    ranges : array (3, 2)
        Permissible [min, max] per Euler angle [rad].
    convention : str
        Intrinsic Euler axis sequence, e.g. ``'zxy'``.
    mode : {'binary', 'margin'}
    """

    def __init__(self, ranges, convention: str = "zxy", mode: str = "binary"):
        self.ranges = np.asarray(ranges, dtype=float).reshape(3, 2)
        self.convention = convention
        if mode not in ("binary", "margin"):
            raise ValueError("mode must be 'binary' or 'margin'")
        self.mode = mode

    def prepare(self, data: PairData) -> None:
        self._q1c = qconj(data.quat1)
        self._q2 = data.quat2

    def violation(self, delta, idx) -> np.ndarray:
        """Continuous out-of-range angle sum [rad] per sample."""
        delta = np.asarray(delta, dtype=float)
        qd = heading_quat(delta)
        q = qmult(self._q1c[idx], qmult(qd[..., None, :], self._q2[idx]))
        ang = euler_angles(q, self.convention)
        low = self.ranges[:, 0]
        high = self.ranges[:, 1]
        viol = np.maximum(low - ang, 0.0) + np.maximum(ang - high, 0.0)
        return viol.sum(axis=-1)

    def error(self, delta, idx) -> np.ndarray:
        viol = self.violation(delta, idx)
        if self.mode == "binary":
            return self.scale * (viol > 1e-9).astype(float)
        return self.scale * viol

    def weight(self, idx) -> np.ndarray:
        idx = np.atleast_1d(np.arange(len(self._q2))[idx])
        return np.ones(idx.shape[0])


class ConnectionConstraint(Constraint):
    """Acceleration-based connection constraint C_acc (Eq. 16, Kok et al. 2022).

    Both segments stay connected at the joint center, so the specific force of
    the joint center approximated from either segment's IMU must coincide in a
    common reference frame:

        f_jc⁽ᵇ⁾ = a_b + Γ_b,   Γ_b = ω_b × (ω_b × o_b) + ω̇_b × o_b
        C_acc(δ) = ‖ R(f_jc⁽¹⁾, q̂_E1B1) − R_z(δ) R(f_jc⁽²⁾, q̂_E2B2) ‖₂

    with o_b the vector from the IMU (segment frame origin) to the joint
    center in segment coordinates; the ``+ Γ`` sign follows from rigid-body
    point transport ``a_P = a_O + ω̇×o + ω×(ω×o)`` for o pointing from the
    sensor towards the joint center.

    Weight (App. A): ``k_acc = min(1, ‖Γ₁‖‖Γ₂‖ / a_th²)`` with the threshold
    acceleration ``a_th`` (default 2 m/s²); singular when the joint center
    undergoes no significant rotation-induced acceleration.

    Parameters
    ----------
    o1 : array (3,)
        Vector from IMU 1 to the joint center in B₁ coordinates [m].
    o2 : array (3,)
        Vector from IMU 2 to the joint center in B₂ coordinates [m].
    acc_threshold : float
        Full-reliability acceleration a_th [m/s²].
    lowpass : float or None
        Optional cutoff [Hz] of a moving-average pre-filter applied to the
        joint-center specific forces to suppress differentiation noise
        (None disables filtering).
    """

    is_joint_constraint = False

    def __init__(self, o1, o2, acc_threshold: float = 2.0, lowpass: Optional[float] = 10.0):
        self.o1 = np.asarray(o1, dtype=float)
        self.o2 = np.asarray(o2, dtype=float)
        self.acc_threshold = float(acc_threshold)
        self.lowpass = lowpass

    def prepare(self, data: PairData) -> None:
        if data.gyr1 is None or data.gyr2 is None or data.acc1 is None or data.acc2 is None:
            raise ValueError("ConnectionConstraint requires gyr1/gyr2/acc1/acc2 in PairData")
        gd1 = np.gradient(data.gyr1, axis=0) * data.fs
        gd2 = np.gradient(data.gyr2, axis=0) * data.fs
        gamma1 = np.cross(data.gyr1, np.cross(data.gyr1, self.o1)) + np.cross(gd1, self.o1)
        gamma2 = np.cross(data.gyr2, np.cross(data.gyr2, self.o2)) + np.cross(gd2, self.o2)
        f1 = rotate(data.quat1, data.acc1 + gamma1)
        f2 = rotate(data.quat2, data.acc2 + gamma2)
        if self.lowpass is not None:
            n = max(1, int(round(data.fs / self.lowpass)))
            if n > 1:
                kernel = np.ones(n) / n
                f1 = np.column_stack([np.convolve(f1[:, i], kernel, mode="same") for i in range(3)])
                f2 = np.column_stack([np.convolve(f2[:, i], kernel, mode="same") for i in range(3)])
        self._f1 = f1
        self._f2 = f2
        a_jc = np.linalg.norm(gamma1, axis=-1) * np.linalg.norm(gamma2, axis=-1) / self.acc_threshold**2
        self._w = np.clip(a_jc, 0.0, 1.0)

    def error(self, delta, idx) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        f2r = _rotate_z(delta, self._f2[idx])
        return self.scale * np.linalg.norm(self._f1[idx] - f2r, axis=-1)

    def weight(self, idx) -> np.ndarray:
        return self._w[idx]
