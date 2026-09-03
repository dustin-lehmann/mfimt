"""Quaternion math utilities.

Conventions
-----------
* Quaternions are unit quaternions in Hamilton convention, stored scalar-first
  as ``[w, x, y, z]``.
* ``q_EB`` denotes the orientation of a body frame B with respect to a
  reference frame E, i.e. ``rotate(q_EB, v_B) = v_E``.
* All functions broadcast over leading dimensions; the last axis holds the
  quaternion (4) or vector (3) components.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.transform import Rotation


def qmult(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product ``q1 ⊗ q2``, broadcasting over leading dimensions."""
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def qconj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate (= inverse for unit quaternions)."""
    q = np.asarray(q, dtype=float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


qinv = qconj


def normalized(q: np.ndarray) -> np.ndarray:
    """Normalize quaternions (or vectors) along the last axis."""
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) ``v`` by quaternion(s) ``q``: returns ``R(q) v``.

    For ``q = q_EB`` and ``v`` in B-coordinates the result is in E-coordinates.
    """
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_from_angle_axis(angle, axis) -> np.ndarray:
    """Quaternion for a rotation of ``angle`` [rad] about ``axis``.

    ``angle`` may be an array; ``axis`` is broadcast accordingly and gets
    normalized.
    """
    angle = np.asarray(angle, dtype=float)
    axis = normalized(np.asarray(axis, dtype=float))
    half = 0.5 * angle[..., None]
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def heading_quat(delta) -> np.ndarray:
    """Heading-offset quaternion: rotation by ``delta`` about the global z-axis.

    Corresponds to Eq. (7) of the paper:
    ``q = [cos(δ/2), 0, 0, sin(δ/2)]``.
    """
    delta = np.asarray(delta, dtype=float)
    half = 0.5 * delta[..., None]
    zeros = np.zeros_like(half)
    return np.concatenate([np.cos(half), zeros, zeros, np.sin(half)], axis=-1)


def quat_between(v1, v2) -> np.ndarray:
    """Shortest-arc quaternion ``q`` with ``rotate(q, v1) ∥ v2``."""
    v1 = normalized(np.asarray(v1, dtype=float))
    v2 = normalized(np.asarray(v2, dtype=float))
    w = 1.0 + np.sum(v1 * v2, axis=-1)
    xyz = np.cross(v1, v2)
    q = np.concatenate([np.atleast_1d(w)[..., None], np.atleast_2d(xyz)], axis=-1)
    # Handle (anti-)parallel vectors: rotate 180° about any orthogonal axis.
    norm = np.linalg.norm(q, axis=-1)
    if np.any(norm < 1e-9):
        q = np.atleast_2d(q)
        for i in np.argwhere(np.atleast_1d(norm) < 1e-9)[:, 0]:
            v = np.atleast_2d(v1)[i]
            ortho = np.cross(v, [1.0, 0.0, 0.0])
            if np.linalg.norm(ortho) < 1e-6:
                ortho = np.cross(v, [0.0, 1.0, 0.0])
            ortho = ortho / np.linalg.norm(ortho)
            q[i] = np.concatenate([[0.0], ortho])
    q = normalized(q)
    return q.reshape(np.shape(v1)[:-1] + (4,)) if np.ndim(v1) > 1 else q.reshape(4)


def rotation_angle(q: np.ndarray) -> np.ndarray:
    """Smallest rotation angle [rad] of quaternion(s), in [0, π]."""
    q = np.asarray(q, dtype=float)
    return 2.0 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def quat_distance(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Smallest angle of rotation between two orientations [rad]."""
    return rotation_angle(qmult(qconj(q1), q2))


def closest_heading(q: np.ndarray) -> np.ndarray:
    """Angle δ of the z-rotation closest to ``q`` (argmin of the residual angle).

    Solves ``argmin_δ A(heading_quat(δ)* ⊗ q)`` in closed form:
    ``δ = 2 atan2(q_z, q_w)``.
    """
    q = np.asarray(q, dtype=float)
    return 2.0 * np.arctan2(q[..., 3], q[..., 0])


def wrap_to_pi(angle) -> np.ndarray:
    """Wrap angle(s) to the interval [-π, π)."""
    angle = np.asarray(angle, dtype=float)
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def wrap_to_2pi(angle) -> np.ndarray:
    """Wrap angle(s) to the interval [0, 2π)."""
    angle = np.asarray(angle, dtype=float)
    return angle % (2.0 * np.pi)


def _to_scipy(q: np.ndarray) -> Rotation:
    q = np.asarray(q, dtype=float)
    return Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])


def euler_angles(q: np.ndarray, convention: str, intrinsic: bool = True) -> np.ndarray:
    """Euler angles [rad] of quaternion(s) for a 3-letter axis convention.

    Parameters
    ----------
    q : array (..., 4)
    convention : str
        Axis sequence such as ``'zxy'`` or ``'zyx'`` (also proper Euler
        sequences like ``'zxz'``).
    intrinsic : bool
        Intrinsic (rotating-axes) decomposition if True (default), extrinsic
        otherwise.
    """
    q = np.asarray(q, dtype=float)
    seq = convention.upper() if intrinsic else convention.lower()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock")
        ang = _to_scipy(q).as_euler(seq)
    return ang.reshape(q.shape[:-1] + (3,))


def quat_from_euler(angles: np.ndarray, convention: str, intrinsic: bool = True) -> np.ndarray:
    """Quaternion(s) from Euler angles [rad] (inverse of :func:`euler_angles`)."""
    angles = np.asarray(angles, dtype=float)
    seq = convention.upper() if intrinsic else convention.lower()
    r = Rotation.from_euler(seq, angles.reshape(-1, 3))
    q = r.as_quat()[:, [3, 0, 1, 2]]
    return q.reshape(angles.shape[:-1] + (4,))


def quat_to_gyr(quat: np.ndarray, fs: float) -> np.ndarray:
    """Body-frame angular velocity [rad/s] from an orientation trajectory.

    Uses central differences of the quaternion increment
    ``q_k* ⊗ q_{k+1} = Exp(ω T_s)`` (forward/backward differences at the ends).

    Parameters
    ----------
    quat : array (K, 4) of ``q_EB`` over time.
    fs : sampling rate [Hz].
    """
    quat = np.asarray(quat, dtype=float)
    K = quat.shape[0]
    gyr = np.zeros((K, 3))

    def _log_rate(qa, qb, dt):
        dq = qmult(qconj(qa), qb)
        # ensure shortest path
        sign = np.where(dq[..., :1] < 0.0, -1.0, 1.0)
        dq = dq * sign
        vnorm = np.linalg.norm(dq[..., 1:], axis=-1)
        angle = 2.0 * np.arctan2(vnorm, dq[..., 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            axis = dq[..., 1:] / vnorm[..., None]
        axis = np.where(vnorm[..., None] > 1e-12, axis, 0.0)
        return angle[..., None] * axis / dt

    dt = 1.0 / fs
    gyr[1:-1] = _log_rate(quat[:-2], quat[2:], 2.0 * dt)
    gyr[0] = _log_rate(quat[0], quat[1], dt)
    gyr[-1] = _log_rate(quat[-2], quat[-1], dt)
    return gyr


def quat_integrate(gyr: np.ndarray, fs: float, q0=None) -> np.ndarray:
    """Gyroscope strapdown integration ``q_{k+1} = q_k ⊗ Exp(ω_k T_s)``.

    Parameters
    ----------
    gyr : array (K, 3), body-frame angular velocity [rad/s].
    fs : sampling rate [Hz].
    q0 : initial orientation (default: identity).
    """
    gyr = np.asarray(gyr, dtype=float)
    K = gyr.shape[0]
    quat = np.empty((K, 4))
    q = np.array([1.0, 0.0, 0.0, 0.0]) if q0 is None else np.asarray(q0, dtype=float)
    dt = 1.0 / fs
    quat[0] = q
    for k in range(1, K):
        w = 0.5 * (gyr[k - 1] + gyr[k])
        angle = np.linalg.norm(w) * dt
        if angle > 1e-12:
            q = qmult(q, quat_from_angle_axis(angle, w))
        quat[k] = q / np.linalg.norm(q)
        q = quat[k]
    return quat
