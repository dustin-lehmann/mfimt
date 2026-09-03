"""Example 1: Simulate IMU data of a kinematic chain.

Simulates a 4-segment chain with a 1D, a 2D and a 3D joint (the configuration
of the paper's experimental validation), and plots the generated joint
angles, gyroscope, and accelerometer signals of each segment.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from mfimt import Joint, KinematicChain, simulate_chain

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
    sim = simulate_chain(chain, duration=30.0, fs=100.0, seed=1, rest_phases=[(0.0, 3.0)])
    gyr_meas, acc_meas = sim.measurements(seed=2)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for j_idx, ang in enumerate(sim.joint_angles):
        for d in range(ang.shape[1]):
            axes[0].plot(sim.t, np.rad2deg(ang[:, d]), label=f"joint {j_idx + 1} ({chain.joints[j_idx].name}), angle {d + 1}")
    axes[0].set_ylabel("joint angle [°]")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title("Simulated kinematic chain (4 segments: 1D, 2D, 3D joints)")

    for i in range(sim.n_segments):
        axes[1].plot(sim.t, np.rad2deg(np.linalg.norm(gyr_meas[i], axis=1)), label=f"segment {i + 1}")
    axes[1].set_ylabel("|gyr| [°/s]")
    axes[1].legend(fontsize=8, ncol=2)

    for i in range(sim.n_segments):
        axes[2].plot(sim.t, np.linalg.norm(acc_meas[i], axis=1), label=f"segment {i + 1}")
    axes[2].axhline(9.81, color="k", ls=":", lw=0.8)
    axes[2].set_ylabel("|acc| [m/s²]")
    axes[2].set_xlabel("time [s]")

    fig.tight_layout()
    fig.savefig(OUT / "01_simulated_imu_data.png", dpi=150)
    print(f"saved {OUT / '01_simulated_imu_data.png'}")
    plt.show()


if __name__ == "__main__":
    main()
