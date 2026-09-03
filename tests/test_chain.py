"""Full-chain tracking test: 4 segments connected by 1D, 2D and 3D joints
(the configuration of the experimental validation in the paper)."""

import numpy as np
import pytest

from mfimt import ChainTracker, EstimatorSettings, Joint, KinematicChain, simulate_chain
from mfimt.quaternion import qconj, qmult, rotation_angle, wrap_to_pi


def build_chain():
    rom = np.deg2rad([[-45, 45], [-35, 35], [-55, 55]])
    return KinematicChain(
        [
            Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="1D"),
            Joint(dof=2, axis1=[0, 0, 1], axis2=[0, 1, 0], o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="2D"),
            Joint(dof=3, rom=rom, o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="3D"),
        ]
    )


def rms_deg(err):
    return np.rad2deg(np.sqrt(np.mean(np.asarray(err) ** 2)))


def test_chain_tracking_with_emulated_6d():
    chain = build_chain()
    sim = simulate_chain(chain, duration=60.0, seed=50)
    drift = sim.drifting_frames(seed=51)

    tracker = ChainTracker(chain)
    result = tracker.process(sim.t, sim.gyr, sim.acc, quat6d=drift.quat6d)

    conv = sim.t >= 15.0
    # each consecutive pair
    limits = {(0, 1): 2.5, (1, 2): 3.5, (2, 3): 6.0}
    for (i, j), limit in limits.items():
        delta_true = drift.delta_true(i, j)
        err = wrap_to_pi(result.pairs[(i, j)].delta_full[conv] - delta_true[conv])
        assert rms_deg(err) < limit, f"pair {(i, j)}: heading RMSE {rms_deg(err):.2f}°"

    # non-adjacent pair via additivity of heading offsets (Eq. 10)
    delta_03_true = drift.delta_true(0, 3)
    err03 = wrap_to_pi(result.heading_offset(0, 3)[conv] - delta_03_true[conv])
    assert rms_deg(err03) < 8.0

    # reconstructed end-to-end relative orientation
    q_rel = result.relative_orientation(0, 3)
    ori_err = rotation_angle(qmult(qconj(sim.qrel_true(0, 3)), q_rel))
    assert rms_deg(ori_err[conv]) < 8.0


def test_chain_requires_matching_shapes():
    chain = build_chain()
    sim = simulate_chain(chain, duration=5.0, seed=52)
    tracker = ChainTracker(chain)
    with pytest.raises(ValueError):
        tracker.process(sim.t, sim.gyr[:2], sim.acc[:2])
