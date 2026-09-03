"""Example 3: 2D joint with a vertical-axis singularity.

Reproduces the scenario of Fig. 9 of the paper: during a phase in which the
first joint axis is (close to) vertical, the orientation-based 2D constraint
C₂ provides no heading information (k_joint → 0). Using only C₂ the estimate
diverges; the consolidated cost automatically shifts to the acceleration-based
connection constraint C_acc and keeps tracking.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from mfimt import (
    CardanConstraint,
    ConnectionConstraint,
    Joint,
    PairData,
    PairHeadingEstimator,
    simulate_pair,
)
from mfimt.quaternion import qmult, quat_from_angle_axis, wrap_to_pi
from mfimt.simulation import random_angle_profile

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

DURATION = 180.0
FS = 100.0


def base_orientation(t):
    """Motion of segment 1: continuous random yaw (rotation about the global
    vertical), plus a tilt about the global y-axis that goes to zero during
    [60 s, 120 s]. With zero tilt the body z-axis (= first joint axis) is
    vertical, so the orientation-based 2D constraint is singular — but the
    chain keeps moving, so the connection constraint stays informative."""
    knots_t = [0.0, 50.0, 60.0, 120.0, 130.0, DURATION]
    knots_tilt = np.deg2rad([40.0, 40.0, 0.0, 0.0, 40.0, 40.0])
    tilt = PchipInterpolator(knots_t, knots_tilt)(t)
    rng = np.random.default_rng(77)
    yaw = random_angle_profile(rng, t, -np.pi / 2, np.pi / 2, keypoint_interval=(0.5, 1.2))
    return qmult(quat_from_angle_axis(yaw, [0.0, 0.0, 1.0]), quat_from_angle_axis(tilt, [0.0, 1.0, 0.0]))


def main():
    joint = Joint(dof=2, axis1=[0, 0, 1], axis2=[0, 1, 0], o1=[0.2, 0, 0], o2=[-0.2, 0, 0])
    t = np.arange(0.0, DURATION, 1.0 / FS)
    sim = simulate_pair(
        joint,
        duration=DURATION,
        fs=FS,
        seed=8,
        base_rotation=base_orientation(t),
        keypoint_interval=(0.5, 1.2),  # brisk joint motion → good acc observability
        rest_phases=[(0.0, 2.0)],
    )
    # non-linear heading drift (bias instability): cannot be bridged by pure
    # extrapolation, so the singular phase genuinely requires the acc constraint
    drift = sim.drifting_frames(seed=9, wander=np.deg2rad(12.0), wander_interval=(20.0, 40.0))
    delta_true = drift.delta_true(0, 1)

    data = PairData(
        t=sim.t,
        quat1=drift.quat6d[0],
        quat2=drift.quat6d[1],
        gyr1=sim.gyr[0],
        gyr2=sim.gyr[1],
        acc1=sim.acc[0],
        acc2=sim.acc[1],
    )

    # combined constraints (proposed) vs. joint constraint only (previous methods)
    combined = PairHeadingEstimator(
        [CardanConstraint(joint.axis1, joint.axis2), ConnectionConstraint(joint.o1, joint.o2)]
    ).process(data)
    joint_only = PairHeadingEstimator(
        [CardanConstraint(joint.axis1, joint.axis2)]
    ).process(data)

    err_comb = wrap_to_pi(combined.delta_full - delta_true)
    err_single = wrap_to_pi(joint_only.delta_full - delta_true)
    sing = (sim.t > 65) & (sim.t < 120)
    print(f"combined:   RMSE during singular phase = {np.rad2deg(np.sqrt(np.mean(err_comb[sing] ** 2))):.2f}°")
    print(f"joint-only: RMSE during singular phase = {np.rad2deg(np.sqrt(np.mean(err_single[sing] ** 2))):.2f}°")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].axvspan(60, 120, color="0.92")
    axes[0].plot(sim.t, np.rad2deg(delta_true), "k--", label=r"$\delta$ (true)")
    axes[0].plot(sim.t, np.rad2deg(joint_only.delta_full), color="0.5", label="2D constraint only")
    axes[0].plot(sim.t, np.rad2deg(combined.delta_full), "r", label="combined (proposed)")
    axes[0].set_ylabel(r"$\delta$ [°]")
    axes[0].legend()
    axes[0].set_title("2D joint: vertical joint axis during [60 s, 120 s] (shaded)")

    axes[1].axvspan(60, 120, color="0.92")
    axes[1].plot(sim.t, np.rad2deg(np.abs(err_single)), color="0.5", label="2D constraint only")
    axes[1].plot(sim.t, np.rad2deg(np.abs(err_comb)), "r", label="combined (proposed)")
    axes[1].set_ylabel(r"$|\delta - \hat\delta|$ [°]")
    axes[1].set_ylim(0, 30)
    axes[1].legend()

    axes[2].axvspan(60, 120, color="0.92")
    axes[2].plot(combined.t_est, combined.k_joint, label=r"$k_\mathrm{joint}$")
    axes[2].plot(combined.t_est, combined.k_acc, label=r"$k_\mathrm{acc}$")
    axes[2].set_ylabel("mean sample weights")
    axes[2].set_xlabel("time [s]")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(OUT / "03_2d_joint_singularity.png", dpi=150)
    print(f"saved {OUT / '03_2d_joint_singularity.png'}")
    plt.show()


if __name__ == "__main__":
    main()
