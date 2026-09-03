"""End-to-end tests of the window-based heading-offset estimation for the
different joint types, on simulated data with known ground truth."""

import numpy as np
import pytest

from mfimt import (
    CardanConstraint,
    ConnectionConstraint,
    EstimatorSettings,
    HeadingFilter,
    HingeConstraint,
    Joint,
    PairData,
    PairHeadingEstimator,
    RomConstraint,
    simulate_pair,
)
from mfimt.quaternion import qconj, qmult, rotation_angle, wrap_to_pi


def run_pair(joint, constraints, duration=60.0, seed=0, drift_seed=1, settings=None, **sim_kwargs):
    sim = simulate_pair(joint, duration=duration, seed=seed, **sim_kwargs)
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
    est = PairHeadingEstimator(constraints, settings)
    result = est.process(data)
    delta_true = drift.delta_true(0, 1)
    return sim, data, result, delta_true


def rms_deg(err):
    return np.rad2deg(np.sqrt(np.mean(np.asarray(err) ** 2)))


def heading_error_after_convergence(result, delta_true, t, t_conv=15.0):
    conv = t >= t_conv
    return wrap_to_pi(result.delta_full[conv] - delta_true[conv])


def test_1d_joint_tracking():
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    constraints = [
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    sim, data, result, delta_true = run_pair(joint, constraints, seed=20, drift_seed=21)
    err = heading_error_after_convergence(result, delta_true, sim.t)
    assert rms_deg(err) < 2.0, f"1D heading RMSE {rms_deg(err):.2f}° too large"

    # reconstructed relative orientation close to ground truth
    q_rel = result.relative_orientation(data.quat1, data.quat2)
    ori_err = rotation_angle(qmult(qconj(sim.qrel_true(0, 1)), q_rel))
    assert rms_deg(ori_err[sim.t >= 15.0]) < 2.0


def test_1d_joint_hinge_only():
    """The orientation-based hinge constraint alone suffices for a
    non-vertical axis."""
    joint = Joint(dof=1, axis1=[1, 0, 0], axis2=[1, 0, 0])
    constraints = [HingeConstraint(joint.axis1, joint.axis2)]
    sim, data, result, delta_true = run_pair(joint, constraints, seed=22, drift_seed=23)
    err = heading_error_after_convergence(result, delta_true, sim.t)
    assert rms_deg(err) < 2.0


def test_2d_joint_tracking():
    joint = Joint(dof=2, axis1=[0, 0, 1], axis2=[0, 1, 0], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    constraints = [
        CardanConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    sim, data, result, delta_true = run_pair(joint, constraints, seed=24, drift_seed=25)
    err = heading_error_after_convergence(result, delta_true, sim.t)
    assert rms_deg(err) < 3.0, f"2D heading RMSE {rms_deg(err):.2f}° too large"


def test_3d_joint_rom_and_connection():
    rom = np.deg2rad([[-45, 45], [-35, 35], [-55, 55]])
    joint = Joint(dof=3, rom=rom, o1=[0.2, 0, 0], o2=[-0.2, 0, 0])
    constraints = [
        RomConstraint(rom, convention=joint.rom_convention),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    sim, data, result, delta_true = run_pair(joint, constraints, seed=26, drift_seed=27)
    err = heading_error_after_convergence(result, delta_true, sim.t)
    assert rms_deg(err) < 6.0, f"3D heading RMSE {rms_deg(err):.2f}° too large"


def test_convergence_from_large_initial_offset():
    """The grid search finds the true offset regardless of initialization."""
    joint = Joint(dof=1, axis1=[0, 1, 0], axis2=[0, 1, 0])
    constraints = [HingeConstraint(joint.axis1, joint.axis2)]
    # drift seeds produce different random initial offsets in (-π, π]
    for drift_seed in (31, 32, 33):
        sim, data, result, delta_true = run_pair(
            joint, constraints, duration=30.0, seed=30, drift_seed=drift_seed
        )
        err = heading_error_after_convergence(result, delta_true, sim.t, t_conv=10.0)
        assert rms_deg(err) < 2.5


def test_estimation_with_noisy_measurements():
    """Constraints evaluated on noisy gyr/acc still yield accurate estimates
    (the 6D estimates themselves are emulated and remain ideal here)."""
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=60.0, seed=34)
    gyr, acc = sim.measurements(seed=35)
    drift = sim.drifting_frames(seed=36)
    data = PairData(
        t=sim.t,
        quat1=drift.quat6d[0],
        quat2=drift.quat6d[1],
        gyr1=gyr[0],
        gyr2=gyr[1],
        acc1=acc[0],
        acc2=acc[1],
    )
    constraints = [
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    result = PairHeadingEstimator(constraints).process(data)
    delta_true = drift.delta_true(0, 1)
    err = wrap_to_pi(result.delta_full[sim.t >= 15.0] - delta_true[sim.t >= 15.0])
    assert rms_deg(err) < 2.5


def test_full_pipeline_with_vqf():
    """Complete pipeline: noisy measurements → 6D sensor fusion → heading
    estimation → relative orientation, compared against simulation ground
    truth."""
    pytest.importorskip("vqf")
    from mfimt.orientation import estimate_quat6d, reference_delta

    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=90.0, seed=37, rest_phases=[(0.0, 3.0)])
    gyr, acc = sim.measurements(seed=38)
    quat1 = estimate_quat6d(gyr[0], acc[0], sim.fs)
    quat2 = estimate_quat6d(gyr[1], acc[1], sim.fs)
    data = PairData(
        t=sim.t, quat1=quat1, quat2=quat2, gyr1=gyr[0], gyr2=gyr[1], acc1=acc[0], acc2=acc[1]
    )
    constraints = [
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    result = PairHeadingEstimator(constraints).process(data)

    delta_ref = reference_delta(quat1, quat2, sim.qrel_true(0, 1))
    conv = sim.t >= 20.0
    err_delta = wrap_to_pi(result.delta_full[conv] - delta_ref[conv])
    assert rms_deg(err_delta) < 3.0

    q_rel = result.relative_orientation(quat1, quat2)
    ori_err = rotation_angle(qmult(qconj(sim.qrel_true(0, 1)), q_rel))
    assert rms_deg(ori_err[conv]) < 3.5


def test_rating_reflects_observability():
    """During rest, the connection constraint weight (and for a vertical
    hinge axis also the joint weight) drops; the rating reports this."""
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    constraints = [
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    sim, data, result, delta_true = run_pair(
        joint,
        constraints,
        duration=40.0,
        seed=39,
        drift_seed=40,
        base_rotation="static",
        rest_phases=[(0.0, 2.0), (18.0, 30.0)],
    )
    # windows (length 8 s) that lie entirely inside the rest phase
    during_rest = (result.t_est > 26.5) & (result.t_est < 29.9)
    assert np.all(result.k_acc[during_rest] < 0.1)


def test_perfect_conditions_static_offset():
    """Under perfect conditions (ideal measurements, exact 6D estimates,
    constant heading offset) the estimate is exact up to the optimizer's
    refinement tolerance."""
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=60.0, seed=42)
    drift = sim.drifting_frames(max_drift_rate=0.0, seed=43)  # constant offset
    data = PairData(
        t=sim.t, quat1=drift.quat6d[0], quat2=drift.quat6d[1],
        gyr1=sim.gyr[0], gyr2=sim.gyr[1], acc1=sim.acc[0], acc2=sim.acc[1],
    )
    constraints = [
        HingeConstraint(joint.axis1, joint.axis2),
        ConnectionConstraint(joint.o1, joint.o2),
    ]
    result = PairHeadingEstimator(constraints).process(data)
    err = wrap_to_pi(result.delta_full - drift.delta_true(0, 1))
    conv = sim.t >= 10.0
    assert np.rad2deg(np.max(np.abs(err[conv]))) < 0.1
    assert rms_deg(err[conv]) < 0.05


def test_perfect_conditions_constant_drift():
    """Under perfect conditions with a linearly drifting heading offset the
    α-β filter identifies the drift and tracks with (near) zero steady-state
    error."""
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=180.0, seed=5)
    for drift_seed in (7, 8, 10):
        drift = sim.drifting_frames(seed=drift_seed)  # up to ±0.3 °/s per frame
        data = PairData(
            t=sim.t, quat1=drift.quat6d[0], quat2=drift.quat6d[1],
            gyr1=sim.gyr[0], gyr2=sim.gyr[1], acc1=sim.acc[0], acc2=sim.acc[1],
        )
        constraints = [
            HingeConstraint(joint.axis1, joint.axis2),
            ConnectionConstraint(joint.o1, joint.o2),
        ]
        result = PairHeadingEstimator(constraints).process(data)
        err = wrap_to_pi(result.delta_full - drift.delta_true(0, 1))
        settled = sim.t >= 60.0
        assert rms_deg(err[settled]) < 0.35, f"seed {drift_seed}: {rms_deg(err[settled]):.3f}°"
        assert np.rad2deg(np.max(np.abs(err[settled]))) < 0.8


def test_heading_filter_extrapolates_drift():
    """With zero rating the filter extrapolates the previously identified
    drift instead of following the (unobservable) raw estimates."""
    hf = HeadingFilter(dt=1.0, tau_delta=2.0, tau_bias=5.0, min_rating=0.4)
    drift = 0.01  # rad per step
    out = 0.0
    # observable phase: ramp with slope `drift`
    for i in range(100):
        out = hf.update(drift * i, 1.0)
    assert abs(out - drift * 99) < 0.005
    assert abs(hf.drift_per_step - drift) < 0.002
    # unobservable phase: raw estimates are garbage, rating 0
    for i in range(100, 130):
        out = hf.update(12345.0, 0.0)
    assert abs(out - drift * 129) < 0.02
