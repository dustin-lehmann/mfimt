"""Regression test on the packaged real chain recording (trial D_01).

Runs the complete pipeline on the paper's multi-joint experiment and checks
the accuracy against the optical ground truth. The tolerances are set from
the observed performance (heading RMSE ≈ 0.8°/2.6°/1.7° for the 1D/2D/3D
pairs) with some margin; the paper's Table II reports 0.9°/1.2°/2.1° as
means over all (mostly single-joint) experiments.
"""

import numpy as np
import pytest

from mfimt import ChainTracker, load_chain_experiment
from mfimt.orientation import estimate_quat6d, reference_delta
from mfimt.quaternion import qconj, qmult, rotation_angle, wrap_to_pi

pytest.importorskip("vqf")


@pytest.fixture(scope="module")
def processed():
    data = load_chain_experiment()
    quat6d = np.stack(
        [estimate_quat6d(data.gyr[i], data.acc[i], data.fs) for i in range(data.n_segments)]
    )
    result = ChainTracker(data.chain).process(data.t, data.gyr, data.acc, quat6d=quat6d)
    return data, quat6d, result


def rms_deg(x):
    return np.rad2deg(np.sqrt(np.mean(np.asarray(x) ** 2)))


@pytest.mark.parametrize(
    "pair,t_conv,delta_limit,ori_limit",
    [
        ((0, 1), 60.0, 1.3, 1.8),  # 1D joint
        ((1, 2), 60.0, 3.5, 3.8),  # 2D joint
        ((2, 3), 120.0, 2.5, 2.8),  # 3D joint (observable after first excitation)
    ],
)
def test_real_chain_accuracy(processed, pair, t_conv, delta_limit, ori_limit):
    data, quat6d, result = processed
    i, j = pair
    valid = data.optical_valid()
    pair_valid = valid[i] & valid[j]
    m = pair_valid & (data.t >= t_conv)

    qrel_ref = data.qrel_ref(i, j)
    delta_ref = reference_delta(quat6d[i], quat6d[j], qrel_ref, valid=pair_valid)
    delta_err = wrap_to_pi(result.pairs[pair].delta_full - delta_ref)[m]
    ori_err = rotation_angle(qmult(qconj(qrel_ref), result.relative_orientation(i, j)))[m]

    assert rms_deg(delta_err) < delta_limit, f"heading RMSE {rms_deg(delta_err):.2f}°"
    assert rms_deg(ori_err) < ori_limit, f"orientation RMSE {rms_deg(ori_err):.2f}°"


def test_rom_bounds_unobservable_start(processed):
    """During the initial phase the 3D pair is unobservable; the RoM
    constraint must keep the estimate within bounded error."""
    data, quat6d, result = processed
    valid = data.optical_valid()
    pair_valid = valid[2] & valid[3]
    delta_ref = reference_delta(quat6d[2], quat6d[3], data.qrel_ref(2, 3), valid=pair_valid)
    early = pair_valid & (data.t < 120.0)
    err = wrap_to_pi(result.pairs[(2, 3)].delta_full - delta_ref)[early]
    assert np.rad2deg(np.max(np.abs(err))) < 90.0
