"""Example 2: Heading-offset tracking for a 1D (hinge) joint.

Two segments connected by a hinge. The 6D orientation estimates are emulated
by rotating the ground-truth orientations into drifting reference frames, so
the true heading offset δ(t) is known exactly. The estimator combines the
hinge constraint C₁ with the acceleration-based connection constraint C_acc.

Two scenarios are processed:

* **perfect conditions** — noise-free measurements, exact 6D estimates,
  linearly drifting heading offset: after the short convergence phase, the
  estimate is essentially exact (the α-β heading filter identifies the drift
  and tracks with zero steady-state error; residuals stay well below 0.5°).
* **realistic conditions** — gyroscope bias + noise on the measurements and a
  nonlinearly wandering heading drift: accuracy in the 1-2° range, comparable
  to the experimental results reported in the paper.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from mfimt import (
    ConnectionConstraint,
    HingeConstraint,
    Joint,
    PairData,
    PairHeadingEstimator,
    simulate_pair,
)
from mfimt.quaternion import qconj, qmult, rotation_angle, wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def track(sim, joint, drift, gyr, acc):
    data = PairData(
        t=sim.t,
        quat1=drift.quat6d[0],
        quat2=drift.quat6d[1],
        gyr1=gyr[0],
        gyr2=gyr[1],
        acc1=acc[0],
        acc2=acc[1],
    )
    estimator = PairHeadingEstimator(
        [HingeConstraint(joint.axis1, joint.axis2), ConnectionConstraint(joint.o1, joint.o2)]
    )
    return data, estimator.process(data)


def main():
    joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
    sim = simulate_pair(joint, duration=120.0, seed=5)

    # --- perfect conditions: ideal signals, linear drift -----------------
    drift_ideal = sim.drifting_frames(seed=6)
    data_i, res_i = track(sim, joint, drift_ideal, sim.gyr, sim.acc)
    err_i = wrap_to_pi(res_i.delta_full - drift_ideal.delta_true(0, 1))

    # --- realistic conditions: noisy signals, wandering drift ------------
    drift_real = sim.drifting_frames(seed=6, wander=np.deg2rad(5.0))
    gyr, acc = sim.measurements(seed=7)
    data_r, res_r = track(sim, joint, drift_real, gyr, acc)
    err_r = wrap_to_pi(res_r.delta_full - drift_real.delta_true(0, 1))

    conv = sim.t >= 15.0
    rms = lambda e: np.rad2deg(np.sqrt(np.mean(e[conv] ** 2)))
    print(f"perfect conditions:   heading RMSE (t>15s) = {rms(err_i):6.3f}°  "
          f"(max {np.rad2deg(np.max(np.abs(err_i[conv]))):.3f}°)")
    print(f"realistic conditions: heading RMSE (t>15s) = {rms(err_r):6.3f}°  "
          f"(max {np.rad2deg(np.max(np.abs(err_r[conv]))):.3f}°)")

    q_rel = res_r.relative_orientation(data_r.quat1, data_r.quat2)
    ori_err = rotation_angle(qmult(qconj(sim.qrel_true(0, 1)), q_rel))
    print(f"realistic conditions: orientation RMSE (t>15s) = {rms(ori_err):.3f}°")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(sim.t, np.rad2deg(drift_real.delta_true(0, 1)), "k--", label=r"$\delta$ (true)")
    axes[0].plot(res_r.t_est, np.rad2deg(res_r.delta), color="0.7", lw=0.8, label=r"$\hat\delta_w$ (raw windows)")
    axes[0].plot(sim.t, np.rad2deg(res_r.delta_full), "r", label=r"$\hat\delta$ (filtered)")
    axes[0].set_ylabel(r"heading offset $\delta$ [°]")
    axes[0].legend()
    axes[0].set_title("1D joint (realistic conditions): heading-offset tracking")

    axes[1].plot(sim.t, np.rad2deg(np.abs(err_r)), "r", label="realistic (noise + wandering drift)")
    axes[1].plot(sim.t, np.rad2deg(np.abs(err_i)), "b", label="perfect conditions")
    axes[1].set_ylabel(r"$|\delta - \hat\delta|$ [°]")
    axes[1].set_ylim(0, 8)
    axes[1].legend()

    axes[2].plot(res_r.t_est, res_r.k_joint, label=r"$k_\mathrm{joint}$ (mean)")
    axes[2].plot(res_r.t_est, res_r.k_acc, label=r"$k_\mathrm{acc}$ (mean)")
    axes[2].plot(res_r.t_est, res_r.rating, "k:", label=r"rating $r_w$")
    axes[2].set_ylabel("weights / rating")
    axes[2].set_xlabel("time [s]")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(OUT / "02_hinge_joint.png", dpi=150)
    print(f"saved {OUT / '02_hinge_joint.png'}")
    plt.show()


if __name__ == "__main__":
    main()
