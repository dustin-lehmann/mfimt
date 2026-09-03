"""Example 6: Real multi-joint chain experiment (dataset from the paper).

Processes the packaged recording of the paper's 4-segment kinematic chain
(seg4 -(1D)- seg1 -(2D)- seg5 -(3D)- seg2, Xsens MTw IMUs at 100 Hz, ~475 s,
OptiTrack ground truth) with the complete magnetometer-free pipeline and
compares against:

* the optical ground truth (heading-offset error ε_δ and orientation error ε),
* conventional magnetometer-aided 9D sensor fusion (ε_9D, VQF with mag).

Expected result (cf. Table II of the paper, which aggregates over all
experiments): heading RMSE of roughly 1-3° per kinematic pair after
convergence, clearly outperforming the 9D baseline in the magnetically
disturbed indoor environment. The 3D joint converges once the first
significant excitation occurs (~120 s in this trial) — before that, the RoM
constraint keeps the estimate within physically feasible bounds.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from mfimt import ChainTracker, load_chain_experiment
from mfimt.orientation import estimate_quat6d, estimate_quat9d, reference_delta
from mfimt.quaternion import qconj, qmult, rotation_angle, wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def rms_deg(x):
    return np.rad2deg(np.sqrt(np.mean(np.asarray(x) ** 2)))


def main():
    data = load_chain_experiment()  # includes static gyro bias calibration
    print(f"loaded chain trial: {data.n_segments} segments "
          f"({' - '.join(data.segment_names)}), {data.t[-1]:.0f} s at {data.fs:.0f} Hz")

    # --- proposed magnetometer-free pipeline -----------------------------
    quat6d = np.stack([estimate_quat6d(data.gyr[i], data.acc[i], data.fs)
                       for i in range(data.n_segments)])
    result = ChainTracker(data.chain).process(data.t, data.gyr, data.acc, quat6d=quat6d)

    # --- conventional 9D baseline (uses the magnetometer) ----------------
    quat9d = np.stack([estimate_quat9d(data.gyr[i], data.acc[i], data.mag[i], data.fs)
                       for i in range(data.n_segments)])

    valid = data.optical_valid()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    print(f"\n{'pair':<10} {'eps_delta':>10} {'eps':>10} {'eps_9D':>10}   (RMSE after convergence)")
    for k, ((i, j), joint) in enumerate(zip([(0, 1), (1, 2), (2, 3)], data.chain.joints)):
        pair_valid = valid[i] & valid[j]
        qrel_ref = data.qrel_ref(i, j)
        delta_ref = reference_delta(quat6d[i], quat6d[j], qrel_ref, valid=pair_valid)

        # convergence: the 3D pair only becomes observable at the first
        # significant excitation of this trial (~120 s); 1D/2D converge fast
        t_conv = 120.0 if joint.dof == 3 else 60.0
        m = pair_valid & (data.t >= t_conv)

        delta_err = wrap_to_pi(result.pairs[(i, j)].delta_full - delta_ref)
        ori_err = rotation_angle(qmult(qconj(qrel_ref), result.relative_orientation(i, j)))
        ori_err_9d = rotation_angle(
            qmult(qconj(qrel_ref), qmult(qconj(quat9d[i]), quat9d[j]))
        )
        name = f"{data.segment_names[i]}-{data.segment_names[j]}"
        print(f"{joint.name} {name:<7} {rms_deg(delta_err[m]):9.2f}° {rms_deg(ori_err[m]):9.2f}° "
              f"{rms_deg(ori_err_9d[m]):9.2f}°")

        ax = axes[k]
        ax.plot(data.t, np.rad2deg(np.where(pair_valid, ori_err_9d, np.nan)),
                color="tab:blue", lw=0.7, alpha=0.7, label=r"$\varepsilon_{9D}$ (VQF with mag)")
        ax.plot(data.t, np.rad2deg(np.where(pair_valid, ori_err, np.nan)),
                color="tab:red", lw=0.9, label=r"$\varepsilon$ (proposed)")
        ax.axvspan(0, t_conv, color="0.93")
        ax.set_ylabel(f"{joint.name} joint\nerror [°]")
        ax.set_ylim(0, 25)
        if k == 0:
            ax.legend(loc="upper right")
            ax.set_title("Real 4-segment chain trial: relative orientation errors "
                         "(shaded: convergence phase)")
    axes[-1].set_xlabel("time [s]")

    fig.tight_layout()
    fig.savefig(OUT / "06_real_chain_errors.png", dpi=150)
    print(f"\nsaved {OUT / '06_real_chain_errors.png'}")

    # --- heading-offset tracking detail for the 3D pair (cf. Fig. 10) ----
    i, j = 2, 3
    pair_valid = valid[i] & valid[j]
    delta_ref = reference_delta(quat6d[i], quat6d[j], data.qrel_ref(i, j), valid=pair_valid)
    r = result.pairs[(i, j)]
    fig2, axes2 = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes2[0].plot(data.t, np.rad2deg(delta_ref), "k--", label=r"$\delta$ (optical reference)")
    axes2[0].plot(data.t, np.rad2deg(r.delta_full), "r", label=r"$\hat\delta$ (proposed)")
    axes2[0].set_ylabel(r"3D joint $\delta$ [°]")
    axes2[0].legend()
    axes2[0].set_title("3D joint: heading offset — unobservable until the first excitation")
    axes2[1].plot(r.t_est, r.k_acc, label=r"$k_\mathrm{acc}$ (mean)")
    axes2[1].plot(r.t_est, r.rating, "k:", label=r"rating $r_w$")
    axes2[1].set_ylabel("weight / rating")
    axes2[1].set_xlabel("time [s]")
    axes2[1].legend()
    fig2.tight_layout()
    fig2.savefig(OUT / "06_real_chain_3d_delta.png", dpi=150)
    print(f"saved {OUT / '06_real_chain_3d_delta.png'}")
    plt.show()


if __name__ == "__main__":
    main()
