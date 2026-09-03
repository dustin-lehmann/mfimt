"""Real-data study: chain-level shared-bias filter (trial D_01).

Compares three drift-handling schemes on the recorded 4-segment chain:

* per-pair scalar α-β filter (the published method),
* per-pair 7-state bias-projection KF (independent pairs),
* chain-level KF with shared per-segment bias states (this study).

Both 6D-fusion configurations of ``run_real_data_study.py`` are evaluated
(standard: static calibration + VQF bias estimation; uncalibrated: neither).
Reported per pair: heading RMSE (max) after convergence; additionally the
end-to-end heading offset δ_{1,4} (the sum over all three pairs) and the
early, kinematically unobservable phase of the 3D pair — the situations in
which cross-pair information sharing can pay off.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bias_projection_filter import BiasProjectionFilter
from chain_bias_filter import ChainBiasEstimator
from mfimt import PairData, PairHeadingEstimator, load_chain_experiment
from mfimt.orientation import estimate_quat6d, reference_delta
from mfimt.quaternion import wrap_to_pi

OUT = pathlib.Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

T_CONV = {0: 60.0, 1: 60.0, 2: 120.0}
EARLY = (10.0, 120.0)


def run_per_pair(data, quat6d, filter_factory=None):
    out = {}
    for p, joint in enumerate(data.chain.joints):
        pair_data = PairData(
            t=data.t, quat1=quat6d[p], quat2=quat6d[p + 1],
            gyr1=data.gyr[p], gyr2=data.gyr[p + 1], acc1=data.acc[p], acc2=data.acc[p + 1],
        )
        res = PairHeadingEstimator(joint.constraints(), filter_factory=filter_factory).process(pair_data)
        out[p] = res.delta_full
    return out


def main():
    configs = {
        "standard (static calib. + VQF bias est.)": (15.0, {}),
        "uncalibrated (no calib., VQF bias est. off)": (
            0.0, dict(motionBiasEstEnabled=False, restBiasEstEnabled=False),
        ),
    }

    for cfg_name, (calib, vqf_kw) in configs.items():
        data = load_chain_experiment(gyro_bias_calibration=calib)
        quat6d = np.stack(
            [estimate_quat6d(data.gyr[i], data.acc[i], data.fs, **vqf_kw)
             for i in range(data.n_segments)]
        )
        valid = data.optical_valid()

        methods = {
            "per-pair alpha-beta": run_per_pair(data, quat6d),
            "per-pair KF": run_per_pair(
                data, quat6d, filter_factory=BiasProjectionFilter.factory()
            ),
            "chain KF (shared bias)": ChainBiasEstimator(data.chain).process(
                data.t, data.gyr, data.acc, quat6d
            )["delta_full"],
        }

        drefs, masks = {}, {}
        for p in range(3):
            pair_valid = valid[p] & valid[p + 1]
            drefs[p] = reference_delta(
                quat6d[p], quat6d[p + 1], data.qrel_ref(p, p + 1), valid=pair_valid
            )
            masks[p] = pair_valid & (data.t >= T_CONV[p])

        print(f"\n{cfg_name} — heading RMSE (max) after convergence:")
        header = f"  {'pair':<8}" + "".join(f"{m:>26}" for m in methods)
        print(header)
        for p, joint in enumerate(data.chain.joints):
            line = f"  {joint.name:<8}"
            for name, deltas in methods.items():
                err = wrap_to_pi(deltas[p] - drefs[p])[masks[p]]
                line += f"   {np.rad2deg(np.sqrt(np.mean(err**2))):7.2f}° ({np.rad2deg(np.max(np.abs(err))):6.2f}°)"
            print(line)

        # end-to-end heading offset (seg 1 ↔ seg 4): sum over the three pairs
        all_valid = valid.all(axis=0)
        dref_e2e = sum(drefs[p] for p in range(3))
        m = all_valid & (data.t >= 120.0)
        line = f"  {'seg1<->4':<8}"
        for name, deltas in methods.items():
            err = wrap_to_pi(sum(deltas[p] for p in range(3)) - dref_e2e)[m]
            line += f"   {np.rad2deg(np.sqrt(np.mean(err**2))):7.2f}° ({np.rad2deg(np.max(np.abs(err))):6.2f}°)"
        print(line + "   [end-to-end]")

        # early, kinematically unobservable phase of the 3D pair
        m = (valid[2] & valid[3]) & (data.t >= EARLY[0]) & (data.t < EARLY[1])
        line = f"  {'3D early':<8}"
        for name, deltas in methods.items():
            err = wrap_to_pi(deltas[2] - drefs[2])[m]
            line += f"   {np.rad2deg(np.sqrt(np.mean(err**2))):7.2f}° ({np.rad2deg(np.max(np.abs(err))):6.2f}°)"
        print(line + f"   [t in [{EARLY[0]:.0f},{EARLY[1]:.0f}) s]")

        if cfg_name.startswith("standard"):
            # figure: the 2D pair, where cross-pair sharing pays off most
            pv = valid[1] & valid[2]
            fig, ax = plt.subplots(figsize=(11, 4))
            for name, color, lw in [("per-pair alpha-beta", "0.45", 0.9),
                                    ("chain KF (shared bias)", "r", 0.9)]:
                err = np.rad2deg(np.abs(wrap_to_pi(methods[name][1] - drefs[1])))
                ax.plot(data.t, np.where(pv, err, np.nan), color=color, lw=lw, label=name)
            ax.set_ylim(0, 20)
            ax.set_xlabel("time [s]")
            ax.set_ylabel(r"2D pair $|\delta-\hat\delta|$ [°]")
            ax.legend()
            ax.set_title("Real chain trial (standard config): 2D pair — "
                         "chain-level bias sharing vs. independent per-pair filter")
            fig.tight_layout()
            fig.savefig(OUT / "chain_filter_study.png", dpi=150)
            print(f"  saved {OUT / 'chain_filter_study.png'}")


if __name__ == "__main__":
    main()
