# Outlook: bias-projection drift model for the nested heading filter

Exploratory extension beyond the published method — **not part of the `mfimt`
package API**. It replaces the scalar drift model of the nested heading
filter with a physical model of *where the drift comes from*.

## Motivation

The published nested filter (paper Eqs. 21–22) tracks the heading-offset
drift as a **constant scalar rate** and extrapolates with it through singular
phases. Physically, however, the drift rate is the projection of the two
segments' residual body-frame gyroscope biases onto the global vertical:

```
δ̇(t) = u₁(t)ᵀ b₁ − u₂(t)ᵀ b₂ ,     uᵢ(t) = R(q̂_EiBi(t))ᵀ e_z
```

— a linear combination of the per-axis biases whose coefficients (the
direction cosines of the vertical in segment coordinates) change whenever a
segment reorients. A constant scalar rate therefore implicitly assumes
constant inclination: the learned rate is *pose-specific* and goes stale as
soon as the chain reorients.

The key enabling observation: since `e_zᵀ R_z(ψ) = e_zᵀ`, the regressors
`uᵢ(t)` are invariant to the unknown reference heading — they are computable
from the 6D estimates' **inclination alone**, at all times, *including phases
in which δ itself is unobservable*. So the six bias components can be learned
while δ is observable and then used to extrapolate along the *measured*
inclination trajectory while it is not.

Model validation on simulation (constant body-frame biases of 0.3–0.5 °/s,
changing inclination): the true δ̇ varies between −1.1 and +2.4 °/s;
extrapolating 120 s with a constant rate accumulates **15.1°**, the
projection model with known biases stays within **0.7°** (residual =
second-order effects).

## Implementation

`bias_projection_filter.py` implements a 7-state linear Kalman filter

```
x = [δ, b₁ᵀ, b₂ᵀ]ᵀ ∈ ℝ⁷
predict:  δ ← δ + h_wᵀ β ,   h_w = ∫ [u₁(t); −u₂(t)] dt  (per estimation step)
          β ← β              (slow random walk)
update:   z_w = δ̂_w  (raw window estimate),  R ∝ 1/r_w²,  gated by the rating
```

with the same robustness mechanisms as the published filter (innovation
outlier gate, re-anchoring after persistent well-rated disagreement, physical
bias clamp). The scalar α-β filter is exactly the special case of constant
regressor. Observability degrades gracefully: at constant attitude only the
current projection `h_wᵀβ` is identifiable, the covariance tracks this, and
the filter behaves like the scalar one — it is never worse by construction.
(In practice, mostly the *difference-like* bias combinations get excited,
since adjacent segments often share similar orientations; that partial
identification is exactly what the prediction needs.)

It plugs into the unchanged estimator via the `filter_factory` hook:

```python
est = PairHeadingEstimator(constraints, settings,
                           filter_factory=BiasProjectionFilter.factory())
```

The estimator supplies the integrated regressor `h_w` per estimation step
(computed from the 6D estimates; the scalar `HeadingFilter` ignores it).

## Results

### Simulation (`run_simulation_study.py`)

3D joint tracked with the connection constraint only; constant body-frame
biases; phase A (0–65 s) brisk motion (δ observable, biases learned),
phase B (75–145 s) gentle motion with large inclination changes (k_acc ≈ 0,
δ unobservable), phase C brisk again:

| phase | scalar α-β RMS (max) | projection KF RMS (max) |
| --- | --- | --- |
| A — observable | 1.63° (3.5°) | 1.71° (3.5°) |
| B — unobservable, reorienting | **19.33° (39.8°)** | **5.40° (7.1°)** |
| C — recovery | 10.76° (41.4°) | 1.27° (3.0°) |

The scalar filter extrapolates phase B with the stale pose-specific rate and
needs a re-anchor jump afterwards; the KF follows the curved true trajectory.

![simulation study](output/simulation_study.png)

### Real recording, trial D_01 (`run_real_data_study.py`)

Heading RMSE (max) after convergence, optical glitches masked:

| config | pair | scalar α-β | projection KF |
| --- | --- | --- | --- |
| standard (static calib. + VQF bias est.) | 1D | 0.82° (5.3°) | 0.74° (5.1°) |
| | 2D | 2.64° (16.1°) | 2.90° (13.1°) |
| | 3D | 1.74° (8.1°) | **1.17° (5.5°)** |
| uncalibrated (no calib., VQF bias est. off) | 1D | 1.16° (4.8°) | 0.88° (4.9°) |
| | 2D | 2.18° (10.8°) | **1.64° (7.2°)** |
| | 3D | 1.73° (6.7°) | 1.40° (6.2°) |

Interpretation:

- In the **standard** configuration the constant residual bias is almost
  removed by the static calibration; the remaining real-world drift is
  largely *motion-induced* (scale-factor/misalignment errors, up to ~1 °/s
  during fast motion), which neither drift model captures. Gains therefore
  concentrate on the pair with long weakly observable phases (3D: −33 % RMS,
  −32 % max); the 2D RMS is marginally worse but its worst case improves.
- In the **uncalibrated** configuration the full turn-on biases remain —
  exactly the constant-bias situation the model describes — and the KF wins
  on all three pairs. Notably, the *uncalibrated* KF roughly matches the
  *calibrated* scalar filter, suggesting the model could make the 20 s
  static-calibration rest phase unnecessary — a further step towards
  plug-and-play operation.

## Caveats / next steps

- The model owns the constant-bias part; VQF's own online bias estimation
  makes the residual bias time-varying (handled only via the random-walk
  process noise). The cleaner architecture disables VQF bias estimation and
  lets this filter own the bias entirely.
- Motion-induced drift (gyroscope scale factor and misalignment, drift
  ∝ ω) dominates the real recordings after static calibration and is not
  modeled; adding per-axis scale states with regressor `∫ uᵢᵀ diag(ωᵢ) dt`
  would be the natural next extension.
- A middle segment's bias appears in two kinematic pairs; the chain-level
  filter below shares that information across pairs.
- This is the concrete form of the "probabilistic estimation framework"
  sketched in the paper's outlook section; if adopted, the per-pair KF would
  replace Eqs. (21)–(22) and the constant-drift assumption.

## Chain-level shared-bias filter (`chain_bias_filter.py`)

One step further: instead of independent per-pair filters, a single
chain-level KF with the stacked state ``x = [δ_1 … δ_{N-1}, b_1 … b_N]``
(3 + 12 = 15 states for the 4-segment chain). The middle segments' biases
couple neighboring pairs, so a kinematically observable pair continuously
refines the drift model of its neighbors — including phases in which those
neighbors are unobservable. ``ChainBiasEstimator`` interleaves the
(unchanged) per-pair window optimizations in time and replaces the nested
filters with one KF (`run_chain_filter_study.py`).

**Real recording D_01** — heading RMSE (max) after convergence:

| config | pair | per-pair α-β | per-pair KF | chain KF |
| --- | --- | --- | --- | --- |
| standard | 1D | 0.82° (5.3°) | 0.74° (5.1°) | **0.69° (5.5°)** |
| | 2D | 2.64° (16.1°) | 2.90° (13.1°) | **1.17° (6.7°)** |
| | 3D | 1.74° (8.1°) | 1.17° (5.5°) | 1.25° (5.7°) |
| | seg1↔4 (end-to-end) | 1.76° (7.6°) | 1.33° (5.2°) | 1.39° (5.5°) |
| uncalibrated | 1D | 1.16° (4.8°) | 0.88° (4.9°) | 0.91° (5.0°) |
| | 2D | 2.18° (10.8°) | 1.64° (7.2°) | **1.59° (6.6°)** |
| | 3D | 1.73° (6.7°) | 1.40° (6.2°) | **1.26° (5.5°)** |
| | seg1↔4 (end-to-end) | 2.36° (9.6°) | 1.51° (7.4°) | **1.38° (6.5°)** |

Where the gains come from (standard config):

- The 2D pair's headline improvement (2.64° → 1.17°, worst case halved) is
  a *convergence/robustness* effect: the independent filter suffers a
  16–20° excursion during a weakly observable stretch around t ≈ 40–110 s,
  which the chain filter avoids entirely — its prediction is anchored by
  seg1's bias (learned through the 1D pair) and seg5's (through the 3D
  pair).
- In steady state (t ≥ 150 s) the chain filter is equal or better on every
  pair, most visibly for the 3D pair: 1.79° → 1.24° RMS, maximum error
  8.1° → 4.1°.
- What it *cannot* do: create observability for a pair's initial offset —
  the early unobservable phase of the 3D pair (bounded by the RoM
  constraint) is unchanged, since shared biases predict the *change* of δ,
  not its value.

The chain filter also repairs the per-pair KF's one regression (2D pair,
standard config) and gives the best end-to-end heading offset in the
uncalibrated configuration. Cost: a 15-state KF per chain instead of three
7-state filters — negligible.

## Running

```bash
python outlook/run_simulation_study.py
python outlook/run_real_data_study.py
python outlook/run_chain_filter_study.py
```
