"""Example 4: 3D (spherical) joint with range-of-motion + connection constraint.

Reproduces the scenario of Fig. 10 of the paper: for a 3D joint, the heading
offset is only observable from the connection constraint while the chain
moves. During extended rest phases the RoM constraint keeps the estimate
within physically feasible values and the nested filter extrapolates the
identified drift, so the estimate stays close to the truth and re-converges
quickly at the first movement.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from mfimt import (
    ConnectionConstraint,
    Joint,
    PairData,
    PairHeadingEstimator,
    RomConstraint,
    simulate_pair,
)
from mfimt.quaternion import wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def main():
    rom = np.deg2rad([[-40, 40], [-30, 30], [-50, 50]])
    joint = Joint(dof=3, rom=rom, o1=[0.2, 0, 0], o2=[-0.2, 0, 0])
    rest_phases = [(0.0, 30.0), (120.0, 160.0)]
    sim = simulate_pair(
        joint,
        duration=240.0,
        seed=12,
        rest_phases=rest_phases,
        keypoint_interval=(0.5, 1.2),
    )
    drift = sim.drifting_frames(seed=13)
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
    rom_constraint = RomConstraint(rom, convention=joint.rom_convention, mode="binary")
    estimator = PairHeadingEstimator(
        [rom_constraint, ConnectionConstraint(joint.o1, joint.o2)]
    )
    result = estimator.process(data)

    err = wrap_to_pi(result.delta_full - delta_true)
    initial_rest = sim.t < 30.0
    conv = sim.t >= 40.0
    print(
        "During the initial rest the heading offset is unobservable; the RoM "
        "constraint keeps the estimate feasible:"
    )
    print(f"  max heading error during initial rest: {np.rad2deg(np.max(np.abs(err[initial_rest]))):.1f}°")
    print(f"  heading RMSE after first movement (t>40s): {np.rad2deg(np.sqrt(np.mean(err[conv] ** 2))):.2f}°")

    # feasibility map: which δ values are RoM-compatible over time (cf. Fig. 9)
    delta_grid = np.deg2rad(np.arange(-180.0, 180.0, 2.0))
    sub = np.arange(0, len(sim.t), 100)
    feasible = np.empty((delta_grid.size, sub.size))
    for col, k in enumerate(sub):
        feasible[:, col] = 1.0 - rom_constraint.error(delta_grid, np.array([k]))[:, 0]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].pcolormesh(
        sim.t[sub],
        np.rad2deg(delta_grid),
        feasible,
        cmap="Blues",
        alpha=0.6,
        shading="nearest",
    )
    axes[0].plot(sim.t, np.rad2deg(delta_true), "k--", label=r"$\delta$ (true)")
    axes[0].plot(sim.t, np.rad2deg(result.delta_full), "r", label=r"$\hat\delta$ (estimate)")
    for t0, t1 in rest_phases:
        axes[0].axvspan(t0, t1, color="0.85", alpha=0.5)
    axes[0].set_ylabel(r"$\delta$ [°]")
    axes[0].set_ylim(-180, 180)
    axes[0].legend(loc="upper right")
    axes[0].set_title("3D joint: RoM-feasible δ values (blue) — rest phases shaded gray")

    axes[1].plot(result.t_est, result.k_acc, label=r"$k_\mathrm{acc}$ (mean)")
    axes[1].plot(result.t_est, result.rating, "k:", label=r"rating $r_w$")
    for t0, t1 in rest_phases:
        axes[1].axvspan(t0, t1, color="0.85", alpha=0.5)
    axes[1].set_ylabel("weight / rating")
    axes[1].set_xlabel("time [s]")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUT / "04_3d_rom_joint.png", dpi=150)
    print(f"saved {OUT / '04_3d_rom_joint.png'}")
    plt.show()


if __name__ == "__main__":
    main()
