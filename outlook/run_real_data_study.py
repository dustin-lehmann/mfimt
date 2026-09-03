"""Real-data study: scalar drift filter vs. bias-projection Kalman filter.

Runs both nested filters on the packaged multi-joint chain recording
(trial D_01) in two configurations of the 6D sensor fusion:

* **standard**: 15 s static gyroscope bias calibration (the paper's
  protocol) plus VQF with online bias estimation — the residual constant
  bias is tiny, and the remaining reference-frame drift is largely
  motion-induced (scale/misalignment errors), which neither drift model
  captures;
* **uncalibrated**: no static calibration and VQF bias estimation disabled —
  the full turn-on biases (~0.3-0.6 °/s per axis) remain, i.e. exactly the
  constant body-frame bias that the projection model describes. This is also
  practically relevant: a filter that handles it makes the 20 s calibration
  rest phase unnecessary.

Reported: heading-offset RMSE ε_δ per kinematic pair after convergence
(optical glitches masked).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bias_projection_filter import BiasProjectionFilter
from mfimt import PairData, PairHeadingEstimator, load_chain_experiment
from mfimt.orientation import estimate_quat6d, reference_delta
from mfimt.quaternion import wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

T_CONV = {0: 60.0, 1: 60.0, 2: 120.0}  # per pair index


def run_config(data, quat6d, filter_factory=None):
    results = {}
    for p_idx, joint in enumerate(data.chain.joints):
        i, j = p_idx, p_idx + 1
        pair_data = PairData(
            t=data.t, quat1=quat6d[i], quat2=quat6d[j],
            gyr1=data.gyr[i], gyr2=data.gyr[j], acc1=data.acc[i], acc2=data.acc[j],
        )
        est = PairHeadingEstimator(joint.constraints(), filter_factory=filter_factory)
        results[p_idx] = est.process(pair_data)
    return results


def evaluate(data, quat6d, results):
    valid = data.optical_valid()
    out = {}
    for p_idx in range(3):
        i, j = p_idx, p_idx + 1
        pair_valid = valid[i] & valid[j]
        dref = reference_delta(quat6d[i], quat6d[j], data.qrel_ref(i, j), valid=pair_valid)
        m = pair_valid & (data.t >= T_CONV[p_idx])
        err = wrap_to_pi(results[p_idx].delta_full - dref)[m]
        out[p_idx] = (
            np.rad2deg(np.sqrt(np.mean(err**2))),
            np.rad2deg(np.max(np.abs(err))),
        )
    return out


def main():
    kf_factory = BiasProjectionFilter.factory()

    configs = {
        "standard (static calib. + VQF bias est.)": (15.0, {}),
        "uncalibrated (no calib., VQF bias est. off)": (
            0.0,
            dict(motionBiasEstEnabled=False, restBiasEstEnabled=False),
        ),
    }

    all_results = {}
    for cfg_name, (calib, vqf_kw) in configs.items():
        data = load_chain_experiment(gyro_bias_calibration=calib)
        quat6d = np.stack(
            [estimate_quat6d(data.gyr[i], data.acc[i], data.fs, **vqf_kw)
             for i in range(data.n_segments)]
        )
        res_ab = run_config(data, quat6d)
        res_kf = run_config(data, quat6d, filter_factory=kf_factory)
        ev_ab = evaluate(data, quat6d, res_ab)
        ev_kf = evaluate(data, quat6d, res_kf)
        all_results[cfg_name] = (data, quat6d, res_ab, res_kf, ev_ab, ev_kf)

        print(f"\n{cfg_name} — heading RMSE (max) after convergence:")
        print(f"  {'pair':<6} {'alpha-beta':>18} {'projection KF':>18}")
        for p_idx, joint in enumerate(data.chain.joints):
            a, k = ev_ab[p_idx], ev_kf[p_idx]
            print(f"  {joint.name:<6} {a[0]:8.2f}° ({a[1]:6.2f}°) {k[0]:8.2f}° ({k[1]:6.2f}°)")

    # figure: 3D pair under the uncalibrated configuration (largest drift)
    cfg = "uncalibrated (no calib., VQF bias est. off)"
    data, quat6d, res_ab, res_kf, _, _ = all_results[cfg]
    valid = data.optical_valid()
    p_idx, (i, j) = 2, (2, 3)
    pair_valid = valid[i] & valid[j]
    dref = reference_delta(quat6d[i], quat6d[j], data.qrel_ref(i, j), valid=pair_valid)
    err_ab = np.rad2deg(np.abs(wrap_to_pi(res_ab[p_idx].delta_full - dref)))
    err_kf = np.rad2deg(np.abs(wrap_to_pi(res_kf[p_idx].delta_full - dref)))

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(data.t, np.where(pair_valid, err_ab, np.nan), color="0.45",
                 lw=0.9, label=r"scalar $\alpha$-$\beta$ filter")
    axes[0].plot(data.t, np.where(pair_valid, err_kf, np.nan), "r", lw=0.9,
                 label="bias-projection KF")
    axes[0].set_ylabel(r"3D pair $|\delta-\hat\delta|$ [°]")
    axes[0].set_ylim(0, 30)
    axes[0].legend()
    axes[0].set_title(f"Real chain trial, {cfg}: 3D kinematic pair")
    r = res_ab[p_idx]
    axes[1].plot(r.t_est, r.k_acc, label=r"$k_\mathrm{acc}$ (mean)")
    axes[1].plot(r.t_est, r.rating, "k:", label=r"rating $r_w$")
    axes[1].set_ylabel("weight / rating")
    axes[1].set_xlabel("time [s]")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "real_data_study.png", dpi=150)
    print(f"\nsaved {OUT / 'real_data_study.png'}")
    plt.show()


if __name__ == "__main__":
    main()
