"""Magnetometer-free (6D) orientation estimation.

Wraps the VQF sensor fusion algorithm (Laidig & Seel 2023) if the ``vqf``
package is installed, with a simple built-in complementary filter as fallback.

Both methods share the key property required by the MFIMT approach: the
accelerometer-based inclination correction never changes the heading component
of the estimate, so the reference frame of each segment only drifts slowly
about the global vertical axis (Sec. IV-A of the paper).
"""

from __future__ import annotations

import numpy as np

from .quaternion import qmult, quat_from_angle_axis

try:
    from vqf import VQF as _VQF

    HAS_VQF = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_VQF = False


def estimate_quat6d(
    gyr: np.ndarray, acc: np.ndarray, fs: float, method: str = "auto", **params
) -> np.ndarray:
    """Estimate the 6D orientation ``q_EiBi`` of one IMU over time.

    Parameters
    ----------
    gyr : array (K, 3)
        Angular velocity [rad/s] in sensor coordinates.
    acc : array (K, 3)
        Specific force [m/s²] in sensor coordinates.
    fs : float
        Sampling rate [Hz].
    method : {'auto', 'vqf', 'complementary'}
        ``'auto'`` uses VQF when available.
    **params
        Forwarded to the VQF constructor (see ``VQFParams``), e.g.
        ``tauAcc=3.0`` or ``motionBiasEstEnabled=False,
        restBiasEstEnabled=False`` to disable the online gyroscope-bias
        estimation. The complementary fallback only supports ``tau``.

    Returns
    -------
    quat : array (K, 4)
        6D orientation estimates (scalar-first, Hamilton convention). The
        reference frame has a true vertical z-axis but arbitrary, slowly
        drifting heading.
    """
    gyr = np.ascontiguousarray(gyr, dtype=float)
    acc = np.ascontiguousarray(acc, dtype=float)
    if method == "auto":
        method = "vqf" if HAS_VQF else "complementary"
    if method == "vqf":
        if not HAS_VQF:
            raise ImportError("vqf is not installed; use method='complementary'")
        vqf = _VQF(1.0 / fs, **params)
        out = vqf.updateBatch(gyr, acc)
        return np.asarray(out["quat6D"], dtype=float)
    if method == "complementary":
        return _complementary_6d(gyr, acc, fs, **params)
    raise ValueError(f"unknown method {method!r}")


def _complementary_6d(gyr: np.ndarray, acc: np.ndarray, fs: float, tau: float = 2.0) -> np.ndarray:
    """Minimal 6D complementary filter (gyro strapdown + inclination correction).

    The correction rotates about a horizontal axis in the reference frame, so
    it never affects the heading component -- the property the heading-offset
    formulation relies on. Intended as a dependency-free fallback for VQF.
    """
    K = gyr.shape[0]
    dt = 1.0 / fs
    quat = np.empty((K, 4))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    # initialize inclination from the first accelerometer sample
    a0 = acc[0]
    if np.linalg.norm(a0) > 1e-8:
        a0 = a0 / np.linalg.norm(a0)
        axis = np.cross(a0, [0.0, 0.0, 1.0])
        n = np.linalg.norm(axis)
        if n > 1e-8:
            angle = np.arctan2(n, a0[2])
            q = quat_from_angle_axis(angle, axis / n)
    gain = dt / (tau + dt)
    ez = np.array([0.0, 0.0, 1.0])
    for k in range(K):
        # strapdown prediction
        angle = np.linalg.norm(gyr[k]) * dt
        if angle > 1e-12:
            q = qmult(q, quat_from_angle_axis(angle, gyr[k]))
        # inclination correction about a horizontal axis (heading-preserving)
        a_norm = np.linalg.norm(acc[k])
        if a_norm > 1e-8:
            a_e = _rotate_single(q, acc[k] / a_norm)
            axis = np.cross(a_e, ez)
            n = np.linalg.norm(axis)
            if n > 1e-8:
                tilt_err = np.arctan2(n, a_e[2])
                corr = quat_from_angle_axis(gain * tilt_err, axis / n)
                q = qmult(corr, q)
        q = q / np.linalg.norm(q)
        quat[k] = q
    return quat


def _rotate_single(q, v):
    w = q[0]
    u = q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def estimate_quat9d(gyr: np.ndarray, acc: np.ndarray, mag: np.ndarray, fs: float, **params) -> np.ndarray:
    """Conventional magnetometer-aided (9D) orientation estimation with VQF.

    Used only as a baseline for comparison (the proposed method does not use
    magnetometers). ``mag`` may be in any consistent unit.
    """
    if not HAS_VQF:
        raise ImportError("vqf is required for 9D estimation")
    gyr = np.ascontiguousarray(gyr, dtype=float)
    acc = np.ascontiguousarray(acc, dtype=float)
    mag = np.ascontiguousarray(mag, dtype=float)
    vqf = _VQF(1.0 / fs, **params)
    out = vqf.updateBatch(gyr, acc, mag)
    return np.asarray(out["quat9D"], dtype=float)


def reference_delta(
    quat1: np.ndarray,
    quat2: np.ndarray,
    qrel_true: np.ndarray,
    valid: np.ndarray = None,
) -> np.ndarray:
    """Ground-truth heading offset from true relative orientations.

    Given the 6D estimates ``quat1 = q_E1B1``, ``quat2 = q_E2B2`` and the true
    relative orientation ``qrel_true = q_B1B2`` (e.g. from optical motion
    capture or simulation), computes the heading offset δ(t) that best explains
    the reconstruction Eq. (9) of the paper, unwrapped over time.

    Parameters
    ----------
    valid : bool array (K,), optional
        Per-sample validity of the reference data (e.g. from
        :meth:`mfimt.datasets.ChainExperiment.optical_valid`). Invalid samples
        are bridged by interpolation before unwrapping, so that brief
        reference glitches cannot corrupt the unwrapped trajectory.
    """
    from .quaternion import closest_heading, qconj

    q = qmult(quat1, qmult(qrel_true, qconj(quat2)))
    delta = np.atleast_1d(closest_heading(q))
    if valid is not None:
        idx = np.where(np.asarray(valid, dtype=bool))[0]
        if idx.size < 2:
            raise ValueError("valid mask leaves fewer than two samples")
        unwrapped = np.unwrap(delta[idx])
        return np.interp(np.arange(delta.shape[0]), idx, unwrapped)
    return np.unwrap(delta)
