"""Tests of the individual kinematic constraints.

Strategy: simulate a kinematic pair with ideal data, emulate drifting 6D
reference frames with exactly known heading offset δ_true, and verify that
each constraint's residual vanishes at δ_true and is significantly nonzero
away from it (outside its singular conditions).
"""

import numpy as np
import pytest

from mfimt import (
    CardanConstraint,
    ConnectionConstraint,
    HingeConstraint,
    Joint,
    PairData,
    RomConstraint,
    simulate_pair,
)
from mfimt.quaternion import euler_angles, heading_quat, qmult, quat_from_euler, rotate


def make_pair_data(sim, drift_seed=10):
    drift = sim.drifting_frames(seed=drift_seed)
    data = PairData(
        t=sim.t,
        quat1=drift.quat6d[0],
        quat2=drift.quat6d[1],
        gyr1=sim.gyr[0],
        gyr2=sim.gyr[1],
        acc1=sim.acc[0],
        acc2=sim.acc[1],
    )
    return data, drift.delta_true(0, 1)


def test_hinge_constraint_zero_at_truth():
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1])
    sim = simulate_pair(joint, duration=20.0, seed=11)
    data, delta_true = make_pair_data(sim)
    c = HingeConstraint(joint.axis1, joint.axis2)
    c.prepare(data)
    idx = np.arange(len(data))
    # per-sample evaluation at the (time-varying) true offset
    err_true = np.array([c.error(delta_true[k], np.array([k]))[0] for k in idx[::50]])
    assert np.max(np.abs(err_true)) < 1e-8
    err_off = c.error(np.mean(delta_true) + 0.5, idx)
    assert np.sqrt(np.mean(err_off**2)) > 0.3


def test_hinge_weight_vanishes_for_vertical_axis():
    """When the hinge axis is vertical in the reference frame, the weight → 0."""
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1])
    K = 100
    t = np.arange(K) / 100.0
    # segment orientations = identity → body z-axis is vertical
    quat = np.tile([1.0, 0, 0, 0], (K, 1))
    data = PairData(t=t, quat1=quat, quat2=quat)
    c = HingeConstraint(joint.axis1, joint.axis2)
    c.prepare(data)
    assert np.max(c.weight(np.arange(K))) < 1e-9

    # horizontal axis → weight 1
    c2 = HingeConstraint([1, 0, 0], [1, 0, 0])
    c2.prepare(data)
    np.testing.assert_allclose(c2.weight(np.arange(K)), 1.0, atol=1e-9)


def test_cardan_constraint_zero_at_truth():
    joint = Joint(dof=2, axis1=[0, 0, 1], axis2=[0, 1, 0])
    sim = simulate_pair(joint, duration=20.0, seed=12)
    data, delta_true = make_pair_data(sim)
    c = CardanConstraint(joint.axis1, joint.axis2)
    c.prepare(data)
    idx = np.arange(0, len(data), 50)
    err_true = np.array([c.error(delta_true[k], np.array([k]))[0] for k in idx])
    assert np.max(np.abs(err_true)) < 1e-8
    err_off = c.error(np.mean(delta_true) + 0.6, np.arange(len(data)))
    assert np.sqrt(np.mean(err_off**2)) > 0.1


def test_cardan_constraint_nontrivial_axes():
    """Also holds for joint axes that are not coordinate axes."""
    a1 = np.array([1.0, 1.0, 0.3])
    a2 = np.array([0.2, -1.0, 1.0])
    a2 -= a1 * (a1 @ a2) / (a1 @ a1)  # orthogonalize
    joint = Joint(dof=2, axis1=a1 / np.linalg.norm(a1), axis2=a2 / np.linalg.norm(a2))
    sim = simulate_pair(joint, duration=20.0, seed=13)
    data, delta_true = make_pair_data(sim)
    c = CardanConstraint(joint.axis1, joint.axis2)
    c.prepare(data)
    idx = np.arange(0, len(data), 50)
    err_true = np.array([c.error(delta_true[k], np.array([k]))[0] for k in idx])
    assert np.max(np.abs(err_true)) < 1e-8


def test_cardan_beta_matches_scipy_euler():
    """The asin expression equals the middle intrinsic z-x-y Euler angle."""
    rng = np.random.default_rng(0)
    angles = np.column_stack(
        [rng.uniform(-2, 2, 50), rng.uniform(-1.2, 1.2, 50), rng.uniform(-2, 2, 50)]
    )
    q = quat_from_euler(angles, "zxy")
    beta = np.arcsin(np.clip(2 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]), -1, 1))
    np.testing.assert_allclose(beta, angles[:, 1], atol=1e-9)


def test_rom_constraint():
    rom = np.deg2rad([[-45, 45], [-35, 35], [-55, 55]])
    joint = Joint(dof=3, rom=rom, rom_convention="zxy")
    sim = simulate_pair(joint, duration=20.0, seed=14)
    data, delta_true = make_pair_data(sim)
    c = RomConstraint(rom, convention="zxy", mode="binary")
    c.prepare(data)
    idx = np.arange(0, len(data), 20)
    err_true = np.array([c.error(delta_true[k], np.array([k]))[0] for k in idx])
    np.testing.assert_allclose(err_true, 0.0)
    # a large heading offset error must produce violations for most samples
    err_off = c.error(np.mean(delta_true) + np.pi, np.arange(len(data)))
    assert np.mean(err_off) > 0.5


def test_connection_constraint_zero_at_truth():
    joint = Joint(dof=3, rom=np.deg2rad([[-60, 60]] * 3), o1=[0.2, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=30.0, seed=15)
    data, delta_true = make_pair_data(sim)
    c = ConnectionConstraint(*sim.joint_offsets[0])
    c.prepare(data)
    idx = np.arange(20, len(data) - 20)
    err_true = np.array([c.error(delta_true[k], np.array([k]))[0] for k in idx[::25]])
    err_off = c.error(np.mean(delta_true) + 1.0, idx)
    assert np.sqrt(np.mean(err_true**2)) < 0.15
    assert np.sqrt(np.mean(err_off**2)) > 5 * np.sqrt(np.mean(err_true**2))


def test_connection_weight_zero_at_rest():
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(
        joint, duration=20.0, seed=16, rest_phases=[(0.0, 5.0)], keypoint_interval=(0.4, 1.0)
    )
    data, _ = make_pair_data(sim)
    c = ConnectionConstraint(*sim.joint_offsets[0])
    c.prepare(data)
    rest_idx = np.where((sim.t > 1.0) & (sim.t < 4.0))[0]
    move_idx = np.where(sim.t > 8.0)[0]
    assert np.max(c.weight(rest_idx)) < 0.01
    assert np.mean(c.weight(move_idx)) > 0.05


def test_vectorized_delta_evaluation():
    """error() broadcasts over arrays of candidate δ values."""
    joint = Joint(dof=1, axis1=[0, 1, 0], axis2=[0, 1, 0])
    sim = simulate_pair(joint, duration=10.0, seed=17)
    data, _ = make_pair_data(sim)
    idx = np.arange(0, 500)
    deltas = np.linspace(-np.pi, np.pi, 7)
    for c in (
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(*sim.joint_offsets[0]),
    ):
        c.prepare(data)
        batch = c.error(deltas, idx)
        assert batch.shape == (7, idx.size)
        for i, d in enumerate(deltas):
            np.testing.assert_allclose(batch[i], c.error(d, idx), atol=1e-12)
