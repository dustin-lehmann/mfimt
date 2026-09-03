"""Consistency checks of the IMU simulation."""

import numpy as np

from mfimt import Joint, KinematicChain, simulate_chain, simulate_pair
from mfimt.quaternion import (
    qconj,
    qmult,
    quat_integrate,
    rotate,
    rotation_angle,
)
from mfimt.simulation import GRAVITY


def _hinge_joint():
    return Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])


def test_gyro_consistent_with_orientation():
    sim = simulate_pair(_hinge_joint(), duration=30.0, seed=1)
    for i in range(sim.n_segments):
        quat_re = quat_integrate(sim.gyr[i], sim.fs, q0=sim.quat[i, 0])
        err = rotation_angle(qmult(qconj(sim.quat[i]), quat_re))
        assert np.max(err) < np.deg2rad(1.0)


def test_accelerometer_at_rest():
    """During the initial rest phase the specific force equals gravity."""
    sim = simulate_pair(_hinge_joint(), duration=20.0, seed=2, rest_phases=[(0.0, 3.0)])
    rest = sim.t < 2.5
    for i in range(sim.n_segments):
        f_e = rotate(sim.quat[i, rest], sim.acc[i, rest])
        np.testing.assert_allclose(f_e[:, 2], GRAVITY, atol=0.05)
        np.testing.assert_allclose(f_e[:, :2], 0.0, atol=0.05)
        # gyroscope silent during rest
        assert np.max(np.abs(sim.gyr[i][rest])) < np.deg2rad(0.5)


def test_joint_center_specific_forces_coincide():
    """Validates the rigid-body transport term Γ used by the connection
    constraint: the joint-center specific force computed from either segment
    must be identical (in the common frame) on ideal data."""
    sim = simulate_pair(_hinge_joint(), duration=30.0, seed=3)
    o1, o2 = sim.joint_offsets[0]
    fs = sim.fs
    f_jc = []
    for i, o in ((0, o1), (1, o2)):
        gyr = sim.gyr[i]
        gd = np.gradient(gyr, axis=0) * fs
        gamma = np.cross(gyr, np.cross(gyr, o)) + np.cross(gd, o)
        f_jc.append(rotate(sim.quat[i], sim.acc[i] + gamma))
    diff = np.linalg.norm(f_jc[0] - f_jc[1], axis=-1)
    # numerical differentiation leaves small residuals; exclude the borders
    assert np.sqrt(np.mean(diff[5:-5] ** 2)) < 0.1


def test_positions_stay_connected():
    """Joint center computed from both adjacent segments coincides."""
    joint = _hinge_joint()
    sim = simulate_chain(KinematicChain([joint, _hinge_joint()]), duration=15.0, seed=4)
    for j_idx, (o1, o2) in enumerate(sim.joint_offsets):
        c_from_1 = sim.pos[j_idx] + rotate(sim.quat[j_idx], o1)
        c_from_2 = sim.pos[j_idx + 1] + rotate(sim.quat[j_idx + 1], o2)
        np.testing.assert_allclose(c_from_1, c_from_2, atol=1e-9)


def test_hinge_relative_rotation_about_axis():
    """For a 1D joint the relative orientation is a pure rotation about the
    hinge axis with the generated joint angle."""
    joint = _hinge_joint()
    sim = simulate_pair(joint, duration=15.0, seed=5)
    qrel = sim.qrel_true(0, 1)
    angle = 2.0 * np.arctan2(qrel[:, 1:] @ joint.axis1, qrel[:, 0])
    from mfimt.quaternion import wrap_to_pi

    np.testing.assert_allclose(wrap_to_pi(angle - sim.joint_angles[0][:, 0]), 0.0, atol=1e-9)
    # no rotation about any other axis
    np.testing.assert_allclose(qrel[:, 1], 0.0, atol=1e-9)
    np.testing.assert_allclose(qrel[:, 2], 0.0, atol=1e-9)


def test_drifting_frames_ground_truth():
    """The emulated 6D estimates and delta_true satisfy the reconstruction
    equation exactly."""
    from mfimt.quaternion import heading_quat

    sim = simulate_pair(_hinge_joint(), duration=10.0, seed=6)
    drift = sim.drifting_frames(seed=7)
    delta = drift.delta_true(0, 1)
    q_rec = qmult(
        qconj(drift.quat6d[0]), qmult(heading_quat(delta), drift.quat6d[1])
    )
    err = rotation_angle(qmult(qconj(sim.qrel_true(0, 1)), q_rec))
    assert np.max(err) < 1e-9


def test_rom_respected():
    rom = np.deg2rad([[-40, 40], [-30, 30], [-50, 50]])
    joint = Joint(dof=3, rom=rom, rom_convention="zxy")
    sim = simulate_pair(joint, duration=20.0, seed=8)
    from mfimt.quaternion import euler_angles

    ang = euler_angles(sim.qrel_true(0, 1), "zxy")
    assert np.all(ang >= rom[:, 0] - 1e-6)
    assert np.all(ang <= rom[:, 1] + 1e-6)
