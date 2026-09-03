"""Simulation study: scalar drift filter vs. bias-projection Kalman filter.

Scenario built to separate the two drift models. A 3D joint tracked with the
connection constraint only:

* phase A (0-65 s): brisk motion at varied orientations — δ observable
  (k_acc high), the filters learn the drift / the biases;
* phase B (75-145 s): gentle motion with LARGE inclination changes — the
  joint center barely accelerates (k_acc ≈ 0, δ unobservable), but the
  segments reorient, so the true drift rate δ̇ = u₁ᵀb₁ − u₂ᵀb₂ changes;
* phase C (155-210 s): brisk again — re-convergence.

The scalar filter extrapolates phase B with the last learned rate (valid for
the *old* orientation); the projection filter extrapolates along the measured
inclination trajectory with the learned per-axis biases.

Sensors carry constant body-frame gyroscope biases; the 6D fusion runs with
online bias estimation disabled, so the residual biases match the model.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bias_projection_filter import BiasProjectionFilter
from mfimt import (
    ConnectionConstraint,
    Joint,
    KinematicChain,
    PairData,
    PairHeadingEstimator,
    simulate_chain,
)
from mfimt.orientation import estimate_quat6d, reference_delta
from mfimt.quaternion import quat_from_euler, wrap_to_pi
from mfimt.simulation import random_angle_profile

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

FS = 100.0
DURATION = 210.0
PHASE_B = (75.0, 145.0)


def build_scenario(seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, DURATION, 1.0 / FS)

    # motion envelope: 1 = brisk (observable), 0 = gentle (unobservable)
    env = np.interp(t, [0, 65, 75, 145, 155, DURATION], [1, 1, 0, 0, 1, 1])
    kernel = np.hanning(203)[1:-1]
    kernel /= kernel.sum()
    env = np.convolve(np.pad(env, 100, mode="edge"), kernel, mode="valid")

    def profile(lo_slow, hi_slow, lo_fast, hi_fast):
        slow = random_angle_profile(rng, t, lo_slow, hi_slow, keypoint_interval=(25.0, 40.0))
        fast = random_angle_profile(
            rng, t, lo_fast, hi_fast, keypoint_interval=(0.25, 0.6), smooth_time=0.12
        )
        return slow + env * fast

    base_angles = np.column_stack(
        [
            profile(-np.pi / 2, np.pi / 2, -0.35, 0.35),  # z
            profile(-0.7, 0.7, -0.35, 0.35),  # x (inclination!)
            profile(-0.7, 0.7, -0.35, 0.35),  # y (inclination!)
        ]
    )
    base_quat = quat_from_euler(base_angles, "zxy")
    joint_angles = np.column_stack(
        [profile(-0.6, 0.6, -0.35, 0.35) for _ in range(3)]
    )

    joint = Joint(dof=3, o1=[0.2, 0, 0], o2=[-0.2, 0, 0], rom_convention="xyz")
    sim = simulate_chain(
        KinematicChain([joint]),
        duration=DURATION,
        fs=FS,
        seed=seed,
        base_rotation=base_quat,
        joint_angles=[joint_angles],
        rest_phases=[],
    )

    # constant body-frame gyroscope biases (turn-on bias)
    bias = np.deg2rad(
        [
            [0.30, -0.20, 0.40],
            [-0.25, 0.30, -0.35],
        ]
    )
    gyr = sim.gyr + bias[:, None, :]

    # 6D fusion with online bias estimation disabled → residual bias = bias
    kw = dict(motionBiasEstEnabled=False, restBiasEstEnabled=False)
    q6d = np.stack([estimate_quat6d(gyr[i], sim.acc[i], FS, **kw) for i in range(2)])
    delta_true = reference_delta(q6d[0], q6d[1], sim.qrel_true(0, 1))
    return sim, gyr, q6d, delta_true, bias, joint, env


def run(sim, gyr, q6d, joint, filter_factory=None):
    data = PairData(
        t=sim.t, quat1=q6d[0], quat2=q6d[1],
        gyr1=gyr[0], gyr2=gyr[1], acc1=sim.acc[0], acc2=sim.acc[1],
    )
    est = PairHeadingEstimator(
        [ConnectionConstraint(joint.o1, joint.o2)], filter_factory=filter_factory
    )
    return est.process(data)


def main():
    sim, gyr, q6d, delta_true, bias, joint, env = build_scenario(seed=1)

    res_ab = run(sim, gyr, q6d, joint)  # published scalar α-β filter

    captured = {}

    def factory(dt, lag, settings):
        f = BiasProjectionFilter(dt=dt, lag=lag, min_rating=settings.min_rating)
        captured["filter"] = f
        return f

    res_kf = run(sim, gyr, q6d, joint, filter_factory=factory)

    err_ab = wrap_to_pi(res_ab.delta_full - delta_true)
    err_kf = wrap_to_pi(res_kf.delta_full - delta_true)

    def report(name, lo, hi):
        m = (sim.t >= lo) & (sim.t < hi)
        print(f"  {name:<28} [{lo:5.0f},{hi:5.0f}) s:  "
              f"alpha-beta RMS {np.rad2deg(np.sqrt(np.mean(err_ab[m]**2))):6.2f}° "
              f"(max {np.rad2deg(np.max(np.abs(err_ab[m]))):6.2f}°)   "
              f"projection KF RMS {np.rad2deg(np.sqrt(np.mean(err_kf[m]**2))):6.2f}° "
              f"(max {np.rad2deg(np.max(np.abs(err_kf[m]))):6.2f}°)")

    print("heading-offset error, scalar α-β filter vs. bias-projection KF:")
    report("phase A (observable)", 30.0, PHASE_B[0])
    report("phase B (unobservable)", *PHASE_B)
    report("phase C (recovery)", PHASE_B[1], DURATION)

    kf = captured["filter"]
    print("\nidentified biases [°/s] (true → estimated):")
    for i, b_est in enumerate([kf.bias1, kf.bias2]):
        print(f"  segment {i + 1}: {np.round(np.rad2deg(bias[i]), 2)} → "
              f"{np.round(np.rad2deg(b_est), 2)}")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    axes[0].axvspan(*PHASE_B, color="0.92")
    axes[0].plot(sim.t, np.rad2deg(delta_true), "k--", label=r"$\delta$ (true)")
    axes[0].plot(sim.t, np.rad2deg(res_ab.delta_full), color="0.45", label=r"scalar $\alpha$-$\beta$ filter")
    axes[0].plot(sim.t, np.rad2deg(res_kf.delta_full), "r", label="bias-projection KF")
    axes[0].set_ylabel(r"$\delta$ [°]")
    axes[0].legend()
    axes[0].set_title(
        "Unobservable phase (shaded) with changing inclination: "
        "constant-rate vs. projected-bias extrapolation"
    )

    axes[1].axvspan(*PHASE_B, color="0.92")
    axes[1].plot(sim.t, np.rad2deg(np.abs(err_ab)), color="0.45", label=r"scalar $\alpha$-$\beta$ filter")
    axes[1].plot(sim.t, np.rad2deg(np.abs(err_kf)), "r", label="bias-projection KF")
    axes[1].set_ylabel(r"$|\delta - \hat\delta|$ [°]")
    axes[1].legend()

    axes[2].axvspan(*PHASE_B, color="0.92")
    axes[2].plot(res_ab.t_est, res_ab.k_acc, label=r"$k_\mathrm{acc}$ (mean)")
    axes[2].plot(res_ab.t_est, res_ab.rating, "k:", label=r"rating $r_w$")
    axes[2].set_ylabel("weight / rating")
    axes[2].set_xlabel("time [s]")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(OUT / "simulation_study.png", dpi=150)
    print(f"\nsaved {OUT / 'simulation_study.png'}")
    plt.show()


if __name__ == "__main__":
    main()
