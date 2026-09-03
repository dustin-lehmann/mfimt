"""Tests of the quaternion primitives, cross-checked against scipy (and qmt
if installed)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mfimt.quaternion import (
    closest_heading,
    euler_angles,
    heading_quat,
    qconj,
    qmult,
    quat_between,
    quat_from_angle_axis,
    quat_from_euler,
    quat_integrate,
    quat_to_gyr,
    rotate,
    rotation_angle,
    wrap_to_pi,
)

RNG = np.random.default_rng(42)


def random_quat(n=None):
    q = RNG.normal(size=(4,) if n is None else (n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def to_scipy(q):
    return Rotation.from_quat(np.atleast_2d(q)[:, [1, 2, 3, 0]])


def test_qmult_matches_scipy():
    q1 = random_quat(50)
    q2 = random_quat(50)
    ours = qmult(q1, q2)
    ref = (to_scipy(q1) * to_scipy(q2)).as_quat()[:, [3, 0, 1, 2]]
    # scipy may flip the sign; compare up to sign
    sign = np.sign(np.sum(ours * ref, axis=-1, keepdims=True))
    np.testing.assert_allclose(ours, sign * ref, atol=1e-12)


def test_rotate_matches_scipy():
    q = random_quat(50)
    v = RNG.normal(size=(50, 3))
    np.testing.assert_allclose(rotate(q, v), to_scipy(q).apply(v), atol=1e-12)


def test_conjugate_inverts():
    q = random_quat(20)
    identity = qmult(q, qconj(q))
    np.testing.assert_allclose(identity[:, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(identity[:, 1:], 0.0, atol=1e-12)


def test_quat_from_angle_axis():
    angle = RNG.uniform(-np.pi, np.pi, size=30)
    axis = RNG.normal(size=(30, 3))
    ours = quat_from_angle_axis(angle, axis)
    axis_n = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    ref = Rotation.from_rotvec(angle[:, None] * axis_n).as_quat()[:, [3, 0, 1, 2]]
    sign = np.sign(np.sum(ours * ref, axis=-1, keepdims=True))
    np.testing.assert_allclose(ours, sign * ref, atol=1e-12)


def test_heading_quat_rotates_about_z():
    delta = RNG.uniform(-np.pi, np.pi, size=10)
    q = heading_quat(delta)
    v = rotate(q, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(np.arctan2(v[:, 1], v[:, 0]), delta, atol=1e-12)
    # z-axis is invariant
    np.testing.assert_allclose(rotate(q, [0.0, 0.0, 1.0]), np.tile([0, 0, 1.0], (10, 1)), atol=1e-12)


def test_quat_between():
    v1 = RNG.normal(size=(20, 3))
    v2 = RNG.normal(size=(20, 3))
    for a, b in zip(v1, v2):
        q = quat_between(a, b)
        rotated = rotate(q, a / np.linalg.norm(a))
        np.testing.assert_allclose(rotated, b / np.linalg.norm(b), atol=1e-10)


def test_quat_between_antiparallel():
    q = quat_between([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    np.testing.assert_allclose(rotate(q, [0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], atol=1e-10)


def test_closest_heading():
    delta = RNG.uniform(-np.pi, np.pi, size=20)
    # heading quaternion composed with a small tilt: closest heading recovers delta
    tilt = quat_from_angle_axis(0.2, [1.0, 0.0, 0.0])
    q = qmult(heading_quat(delta), tilt)
    np.testing.assert_allclose(wrap_to_pi(closest_heading(q) - delta), 0.0, atol=1e-9)


def test_euler_round_trip():
    for convention in ("zxy", "zyx", "xyz", "yxz"):
        angles = np.column_stack(
            [
                RNG.uniform(-2.0, 2.0, 25),
                RNG.uniform(-1.0, 1.0, 25),
                RNG.uniform(-2.0, 2.0, 25),
            ]
        )
        q = quat_from_euler(angles, convention)
        back = euler_angles(q, convention)
        np.testing.assert_allclose(back, angles, atol=1e-9)


def test_rotation_angle():
    angle = RNG.uniform(0.0, np.pi, size=20)
    axis = RNG.normal(size=(20, 3))
    q = quat_from_angle_axis(angle, axis)
    np.testing.assert_allclose(rotation_angle(q), angle, atol=1e-10)


def test_gyr_round_trip():
    """quat_to_gyr and quat_integrate are consistent inverses."""
    fs = 100.0
    t = np.arange(0, 20, 1 / fs)
    angles = np.column_stack(
        [np.sin(0.7 * t), 0.5 * np.sin(1.3 * t + 1.0), 0.8 * np.sin(0.4 * t + 2.0)]
    )
    quat = quat_from_euler(angles, "zxy")
    gyr = quat_to_gyr(quat, fs)
    quat_re = quat_integrate(gyr, fs, q0=quat[0])
    err = rotation_angle(qmult(qconj(quat), quat_re))
    assert np.max(err) < np.deg2rad(0.5)


def test_wrap_to_pi():
    np.testing.assert_allclose(wrap_to_pi(np.pi + 0.1), -np.pi + 0.1, atol=1e-12)
    np.testing.assert_allclose(wrap_to_pi(-np.pi - 0.1), np.pi - 0.1, atol=1e-12)
    np.testing.assert_allclose(wrap_to_pi(0.3), 0.3, atol=1e-12)


def test_against_qmt_if_available():
    qmt = pytest.importorskip("qmt")
    q1 = random_quat(30)
    q2 = random_quat(30)
    np.testing.assert_allclose(qmult(q1, q2), qmt.qmult(q1, q2), atol=1e-12)
    v = RNG.normal(size=(30, 3))
    np.testing.assert_allclose(rotate(q1, v), qmt.rotate(q1, v), atol=1e-12)
    ours = euler_angles(q1, "zxy", intrinsic=True)
    ref = qmt.eulerAngles(q1, axes="zxy", intrinsic=True)
    np.testing.assert_allclose(ours, ref, atol=1e-9)
