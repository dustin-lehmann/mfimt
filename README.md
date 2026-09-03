# mfimt — Magnetometer-free Inertial Motion Tracking of Kinematic Chains

> **Status: under development.** This library and the accompanying manuscript
> are work in progress; the paper has **not yet been submitted**. API, method
> details, and reported results may still change.

Python implementation of the method described in

> D. Lehmann, D. Laidig, S. Bachhuber, T. Seel, I. Weygers, D.O.M. Weber,
> *"Magnetometer-free Inertial Motion Tracking of Kinematic Chains"*,
> manuscript in preparation for the IEEE Sensors Journal.

The method estimates all relative orientations of a kinematic chain (robotic
arms, exoskeletons, human limbs, connected mechanical linkages) from
gyroscope and accelerometer measurements only — **no magnetometers, no known
initial pose, no alignment poses** — making inertial motion tracking robust
in magnetically disturbed indoor environments.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kinematic_chain_dark.png">
    <img src="docs/kinematic_chain.png" width="85%"
         alt="Kinematic chain of segments connected by rotational joints, with body-fixed coordinate frames and IMU-to-joint-center offset vectors">
  </picture>
</p>

*A kinematic chain of segments `B_i` connected by rotational joints `J_{i,j}`.
Each segment carries one IMU defining its body frame; the vectors `o` are the
IMU-to-joint-center offsets that enter the chain description
(`Joint(o1=..., o2=...)`).*

**How it works:**

1. **6D sensor fusion** (VQF) estimates each segment's orientation in its own
   reference frame, whose heading slowly drifts (paper Sec. IV-A).
2. For each consecutive kinematic pair, the missing heading information is
   reduced to a single **heading offset δ**, estimated by a window-based
   optimization of a **consolidated cost of kinematic constraints**
   (Sec. IV-B/C):
   - `C₁` — 1D (hinge) joint-axis constraint (Eq. 12),
   - `C₂` — 2D joint Euler-angle constraint (Eq. 13),
   - `C₃` — 3D range-of-motion constraint (Eq. 14),
   - `C_acc` — acceleration-based connection constraint (Eq. 16),

   with time-variant observability weights `k_joint`, `k_acc` (Appendix A),
   a window rating `r_w` (Eq. 20), and a nested adaptive filter
   (Eqs. 21–22) that extrapolates through singular phases.
3. **Chain assembly**: heading offsets are additive (Eq. 10), so `N−1`
   estimated offsets reconstruct all `N(N−1)/2` relative orientations (Eq. 9).

The package includes the full estimation pipeline, an IMU simulator for
kinematic chains with exact ground truth, a real recorded multi-joint
experiment with optical reference, runnable examples reproducing the paper's
figures, and an extensive test suite.

## Installation

```bash
pip install -e .              # runtime dependencies: numpy, scipy
pip install -e ".[dev]"       # + vqf, matplotlib, pytest
```

Requires Python ≥ 3.10. The [`vqf`](https://github.com/dlaidig/vqf) package
is optional but strongly recommended (a simple built-in complementary filter
serves as fallback for the 6D sensor fusion).

## Quick start

```python
import numpy as np
from mfimt import Joint, KinematicChain, ChainTracker

# describe the chain: axes/RoM in segment coordinates, offsets IMU → joint center
chain = KinematicChain([
    Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1],
          o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
    Joint(dof=3, rom=np.deg2rad([[-45, 45], [-35, 35], [-55, 55]]),
          o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
])

tracker = ChainTracker(chain)
result = tracker.process(t, gyr, acc)     # gyr/acc: (n_segments, K, 3), rad/s and m/s²

q_rel_12 = result.relative_orientation(0, 1)   # (K, 4) quaternions
q_rel_13 = result.relative_orientation(0, 2)   # non-adjacent pairs work too
delta_12 = result.pairs[(0, 1)].delta_full     # heading offset [rad]
rating   = result.pairs[(0, 1)].rating         # observability rating per window
```

Single kinematic pairs can be processed directly with
`PairHeadingEstimator` and an explicit constraint list — see
`examples/02_hinge_joint.py`.

## Data conventions & sanity checks

The pipeline fails *quietly* when units or conventions are wrong — nothing
raises, tracking is just bad. The conventions are:

| quantity | convention |
| --- | --- |
| time `t` | seconds, equidistant, shape (K,) |
| gyroscope `gyr` | **rad/s**, shape (n_segments, K, 3), segment coordinates |
| accelerometer `acc` | **m/s²** specific force (gravity included), shape (n_segments, K, 3) |
| quaternions | Hamilton, scalar-first `[w, x, y, z]`; `q_EB` rotates body → reference coordinates |
| joint axes `axis1`/`axis2` | in the respective segment's coordinates (length is normalized) |
| joint offsets `o1`/`o2` | **meters**, from the IMU to the joint center, segment coordinates |
| RoM box | **radians**, intrinsic Euler angles of the relative orientation in `rom_convention` |
| sensor mounting | sensor frames aligned with segment frames (sensor-to-segment alignment done) |

`mfimt.validate` checks a chain + recording against all of this before you
run the tracker — unit heuristics, timestamp regularity, NaNs, offset/RoM
plausibility, an initial-rest gyroscope-bias report, and a per-pair
constraint-observability summary on your actual data:

```python
from mfimt import validate

report = validate(chain, t, gyr, acc)   # prints findings
assert report.ok                        # False on error-level findings
```

A pair whose summary says "rarely observable" usually indicates a wrong
axis/offset/RoM specification rather than bad data.

## Package overview

| Module | Contents |
| --- | --- |
| `mfimt.chain` | `Joint`, `KinematicChain`, `ChainTracker` — chain description and full pipeline |
| `mfimt.constraints` | `HingeConstraint` (C₁), `CardanConstraint` (C₂), `RomConstraint` (C₃), `ConnectionConstraint` (C_acc) with observability weights |
| `mfimt.estimator` | `PairHeadingEstimator`, `EstimatorSettings` — window-based δ-optimization, rating, causal/acausal alignment |
| `mfimt.filtering` | `HeadingFilter` — rating-gated α-β filter with drift extrapolation |
| `mfimt.orientation` | `estimate_quat6d` / `estimate_quat9d` (VQF wrappers), `reference_delta` |
| `mfimt.simulation` | `simulate_chain`, `simulate_pair` — IMU simulation with exact ground truth |
| `mfimt.datasets` | `load_chain_experiment` — packaged real recording, `identify_rom` |
| `mfimt.validate` | `validate` — input sanity checks (units, conventions, observability) |
| `mfimt.quaternion` | Vectorized quaternion math (Hamilton, scalar-first `[w, x, y, z]`) |

## Simulation

`mfimt.simulation` generates IMU data for arbitrary chains with ground truth:

```python
from mfimt import simulate_chain

sim = simulate_chain(chain, duration=60.0, fs=100.0, seed=0)
gyr, acc = sim.measurements(seed=1)            # add gyro bias + noise
drift = sim.drifting_frames(seed=2)            # emulate drifting 6D frames
delta_true = drift.delta_true(0, 1)            # exact ground-truth δ
```

`drifting_frames` rotates the true orientations into randomly drifting
reference frames, giving *exactly* known heading offsets — ideal for testing
the constraint-based estimation in isolation from the sensor fusion.

## Real experimental data

The package ships the multi-joint trial of the paper's experimental
validation (`mfimt/data/chain_experiment_d01.npz`, ~9 MB): a 3D-printed
4-segment chain `seg4 -(1D)- seg1 -(2D)- seg5 -(3D)- seg2`, ~475 s at
100 Hz (Xsens MTw Awinda IMUs), with optical ground truth (OptiTrack) and
magnetometer readings for 9D-baseline comparisons:

```python
from mfimt import ChainTracker, load_chain_experiment

data = load_chain_experiment()          # includes static gyro bias calibration
result = ChainTracker(data.chain).process(data.t, data.gyr, data.acc)
valid = data.optical_valid()            # masks brief optical glitches
```

Running the full pipeline on this recording
(`examples/06_real_chain_experiment.py`) reproduces the paper's findings —
heading RMSE after convergence vs. the magnetometer-aided 9D baseline:

| pair | ε_δ (proposed) | ε (proposed) | ε_9D (VQF with mag) |
| --- | --- | --- | --- |
| 1D (seg4-seg1) | 0.82° | 1.22° | 7.81° |
| 2D (seg1-seg5) | 2.64° | 2.88° | 12.99° |
| 3D (seg5-seg2) | 1.74° | 1.97° | 4.75° |

(cf. Table II of the paper: ε_δ = 0.9°/1.2°/2.1° and ε_9D ≈ 5.3° as means
over all experiments; this single trial purposefully includes near-singular
motion phases). The accuracy is pinned by `tests/test_real_data.py`.

## Examples

| Script | Shows |
| --- | --- |
| `examples/01_simulate_imu_data.py` | IMU data simulation for a 4-segment chain |
| `examples/02_hinge_joint.py` | 1D joint: δ tracking with C₁ + C_acc, perfect vs. realistic conditions |
| `examples/03_2d_joint_singularity.py` | 2D joint with a vertical-axis phase: constraint weighting overcomes the singularity (paper Fig. 9) |
| `examples/04_3d_rom_joint.py` | 3D joint: RoM constraint bounds δ during rest, connection constraint tracks during motion (paper Fig. 10) |
| `examples/05_full_chain.py` | Full pipeline (VQF + heading estimation) for a 4-segment chain vs. a drifting 6D baseline |
| `examples/06_real_chain_experiment.py` | Real recorded chain trial: proposed method vs. optical ground truth and 9D baseline |

Run them from the repository root, e.g. `python examples/06_real_chain_experiment.py`
(figures are shown and saved to `examples/output/`).

## Tests

```bash
python -m pytest
```

The tests verify the quaternion primitives against scipy (and
[qmt](https://github.com/dlaidig/qmt), if installed), the internal
consistency of the simulation (gyroscope ↔ orientation, connection
constraint on ideal data), that every constraint vanishes at the true
heading offset, exact tracking under perfect conditions, the tracking
accuracy for 1D/2D/3D joints and full chains on simulated data, and the
reproduction of the paper's results on the packaged real recording.

## Implementation notes

Noteworthy choices (each verified by a dedicated test):

- **Optimizer**: instead of Gauss-Newton with numerical Jacobians, each
  window's scalar cost is minimized by a dense grid search over one full
  revolution followed by a bounded refinement. For a single scalar unknown
  this is equally cheap, finds the global minimum (relevant for the binary
  RoM penalty and the 2D constraint's second branch), and needs no
  multi-start logic.
- **Regularization** (Eq. 19): quadratic, scaled with the window's mean
  constraint weight, and centered at the drift-predicted previous estimate.
  `EstimatorSettings(reg_power=1)` reproduces the L1 form of earlier
  manuscript versions; note that with `c = 1/π` it creates a sticky deadband
  of ≈ `c/(2k̄)` around the previous estimate.
- **Connection constraint**: the joint-center specific force uses the
  rigid-body transport `a_b + Γ_b` (with `o_b` pointing from the IMU to the
  joint center), validated against simulation in
  `tests/test_simulation.py::test_joint_center_specific_forces_coincide`.
- **1D weight**: the product of the horizontal projection norms of the axis
  in *both* frames is used (as in earlier reference implementations);
  Appendix A states the norm for segment *i* only.
- **Window alignment**: `window_alignment='center'` (default) is the acausal
  offline variant used in the experimental evaluation; `'backward'` is the
  fully causal real-time variant, whose T_w/2 group delay is compensated by
  forward extrapolation with the identified drift (Sec. IV-C).
- **Filter** (Eqs. 21–22): the α-β structure (both states corrected by the
  same innovation) gives exactly zero steady-state error for a linearly
  drifting heading offset — verified in
  `tests/test_estimator.py::test_perfect_conditions_constant_drift`. A
  first-difference drift update (as in the original EMBC 2019 filter)
  systematically underestimates the drift, because the window-estimate
  errors are correlated with the rating.

## Related software

- [**qmt**](https://github.com/dlaidig/qmt) — Quaternion-based Inertial
  Motion Tracking Toolbox; contains the earlier *joint-specific*
  magnetometer-free heading-correction methods (`qmt.headingCorrection`).
  This package implements the *consolidated* method of the paper, including
  the acceleration-based connection constraint and the constraint weighting,
  which are not part of qmt.
- [**vqf**](https://github.com/dlaidig/vqf) — the 6D/9D orientation
  estimation algorithm used as the sensor-fusion front end.

## Citation

The accompanying paper is **not yet submitted**; this entry is a placeholder
and will be updated upon publication:

```bibtex
@unpublished{lehmann2026mfimt,
  author = {Lehmann, Dustin and Laidig, Daniel and Bachhuber, Simon and
            Seel, Thomas and Weygers, Ive and Weber, Daniel O. M.},
  title  = {Magnetometer-free Inertial Motion Tracking of Kinematic Chains},
  note   = {manuscript in preparation},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
