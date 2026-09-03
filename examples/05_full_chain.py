"""Example 5: Complete pipeline for a 4-segment kinematic chain.

Runs the full magnetometer-free pipeline on simulated noisy IMU data:

    noisy gyr/acc → 6D sensor fusion (VQF) → per-pair heading-offset
    estimation → reconstruction of all relative orientations.

Compared against a 6D-only baseline that knows the true initial heading
offset but applies no constraint-based correction (heading drift accumulates,
cf. ε_6D in Table II of the paper).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from mfimt import ChainTracker, Joint, KinematicChain, simulate_chain
from mfimt.orientation import reference_delta
from mfimt.quaternion import heading_quat, qconj, qmult, rotation_angle, wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def main():
    rom = np.deg2rad([[-45, 45], [-35, 35], [-55, 55]])
    chain = KinematicChain(
        [
            Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="1D"),
            Joint(dof=2, axis1=[0, 0, 1], axis2=[0, 1, 0], o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="2D"),
            Joint(dof=3, rom=rom, o1=[0.15, 0, 0], o2=[-0.15, 0, 0], name="3D"),
        ]
    )
    sim = simulate_chain(chain, duration=240.0, seed=15, rest_phases=[(0.0, 3.0)])
    gyr, acc = sim.measurements(seed=16)

    # VQF's online gyroscope-bias estimation is disabled so that the simulated
    # (constant) gyroscope bias causes realistic heading drift of the 6D
    # reference frames — the situation the constraint-based method corrects.
    tracker = ChainTracker(
        chain, quat6d_params={"motionBiasEstEnabled": False, "restBiasEstEnabled": False}
    )
    result = tracker.process(sim.t, gyr, acc)  # runs VQF internally

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    print("heading RMSE after convergence (t > 20 s):")
    conv = sim.t >= 20.0
    for i, joint in enumerate(chain.joints):
        j = i + 1
        delta_ref = reference_delta(result.quat6d[i], result.quat6d[j], sim.qrel_true(i, j))
        err = wrap_to_pi(result.pairs[(i, j)].delta_full - delta_ref)
        rmse = np.rad2deg(np.sqrt(np.mean(err[conv] ** 2)))
        print(f"  pair ({i + 1},{j + 1}) [{joint.name}]: {rmse:5.2f}°")
        axes[0].plot(sim.t, np.rad2deg(np.abs(err)), label=f"pair ({i + 1},{j + 1}) [{joint.name}]")
    axes[0].set_ylabel(r"$|\delta - \hat\delta|$ [°]")
    axes[0].set_ylim(0, 25)
    axes[0].legend()
    axes[0].set_title("4-segment chain, full pipeline (VQF + constraint-based heading estimation)")

    # end-to-end relative orientation (segments 1..4) vs. the 6D baseline with
    # known initial heading offset but no constraint-based correction
    q_rel_est = result.relative_orientation(0, 3)
    ori_err = rotation_angle(qmult(qconj(sim.qrel_true(0, 3)), q_rel_est))

    delta_ref_03 = reference_delta(result.quat6d[0], result.quat6d[3], sim.qrel_true(0, 3))
    delta_frozen = np.full_like(sim.t, delta_ref_03[0])
    q_rel_6d = qmult(
        qconj(result.quat6d[0]), qmult(heading_quat(delta_frozen), result.quat6d[3])
    )
    ori_err_6d = rotation_angle(qmult(qconj(sim.qrel_true(0, 3)), q_rel_6d))

    print(f"orientation RMSE seg1↔seg4 (proposed):        {np.rad2deg(np.sqrt(np.mean(ori_err[conv] ** 2))):5.2f}°")
    print(f"orientation RMSE seg1↔seg4 (6D, known init):  {np.rad2deg(np.sqrt(np.mean(ori_err_6d[conv] ** 2))):5.2f}°")

    axes[1].plot(sim.t, np.rad2deg(ori_err_6d), "g--", lw=1.0, label=r"$\varepsilon_{6D}$ (known init, no constraints)")
    axes[1].plot(sim.t, np.rad2deg(ori_err), "r", label=r"$\varepsilon$ (proposed)")
    axes[1].set_ylabel(r"orientation error seg 1↔4 [°]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUT / "05_full_chain.png", dpi=150)
    print(f"saved {OUT / '05_full_chain.png'}")
    plt.show()


if __name__ == "__main__":
    main()
