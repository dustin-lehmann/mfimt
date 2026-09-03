"""Input validation and sanity checks for chain tracking.

The tracking pipeline fails *quietly* when units or conventions are wrong
(gyroscope in °/s instead of rad/s, accelerometer in g, joint offsets in the
wrong direction, RoM boxes in degrees, …) — nothing raises, tracking is just
bad. :func:`validate` catches the common mistakes up front:

* array shapes, NaNs, timestamp regularity,
* unit heuristics for gyroscope and accelerometer signals,
* chain description checks (axes, offset vectors, RoM boxes),
* an initial-rest / gyroscope-bias report,
* a per-pair constraint-observability summary on the actual data.

Usage::

    from mfimt import validate
    report = validate(chain, t, gyr, acc)   # prints findings, returns report
    if not report.ok:
        raise SystemExit("fix input problems first")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .chain import KinematicChain
from .constraints import PairData


@dataclass
class ValidationReport:
    """Collected findings; ``ok`` is False if any error-level finding exists."""

    messages: List[Tuple[str, str]] = field(default_factory=list)

    def add(self, level: str, text: str) -> None:
        self.messages.append((level, text))

    @property
    def errors(self) -> List[str]:
        return [t for lv, t in self.messages if lv == "error"]

    @property
    def warnings(self) -> List[str]:
        return [t for lv, t in self.messages if lv == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        tag = {"error": "[ERROR]", "warning": "[WARN ]", "info": "[info ]"}
        lines = [f"{tag[lv]} {t}" for lv, t in self.messages]
        n_e, n_w = len(self.errors), len(self.warnings)
        if n_e:
            lines.append(f"validation FAILED: {n_e} error(s), {n_w} warning(s)")
        else:
            lines.append(f"validation passed with {n_w} warning(s)")
        return "\n".join(lines)


def validate(
    chain: KinematicChain,
    t: np.ndarray,
    gyr: np.ndarray,
    acc: np.ndarray,
    quat6d: Optional[np.ndarray] = None,
    min_rating: float = 0.15,
    verbose: bool = True,
) -> ValidationReport:
    """Check chain description and measurement data for common mistakes.

    Parameters mirror :meth:`mfimt.chain.ChainTracker.process`. Returns a
    :class:`ValidationReport`; with ``verbose=True`` (default) the report is
    also printed. Error-level findings mean the pipeline cannot work as
    intended; warnings flag likely (unit/convention) mistakes that would not
    raise anywhere but silently degrade tracking.
    """
    rep = ValidationReport()
    t = np.asarray(t, dtype=float)
    gyr = np.asarray(gyr, dtype=float)
    acc = np.asarray(acc, dtype=float)
    n_seg = chain.n_segments

    # ---- shapes and basic sanity ----------------------------------------
    if t.ndim != 1 or t.size < 10:
        rep.add("error", f"t must be a 1-D time vector with at least 10 samples (got shape {t.shape})")
    K = t.size
    for name, arr in (("gyr", gyr), ("acc", acc)):
        if arr.shape != (n_seg, K, 3):
            rep.add(
                "error",
                f"{name} must have shape (n_segments, K, 3) = ({n_seg}, {K}, 3), got {arr.shape}",
            )
        elif not np.isfinite(arr).all():
            rep.add("error", f"{name} contains NaN/Inf values")
    if rep.errors:
        if verbose:
            print(rep)
        return rep

    dt = np.diff(t)
    fs = 1.0 / float(np.median(dt))
    duration = t[-1] - t[0]
    rep.add("info", f"{n_seg} segments, {K} samples at {fs:.1f} Hz ({duration:.1f} s)")
    if np.any(dt <= 0):
        rep.add("error", "t is not strictly increasing")
    elif np.max(np.abs(dt - np.median(dt))) > 0.05 * np.median(dt):
        rep.add("warning", "timestamps are not equidistant (jitter > 5% of the sample time); resample first")
    if duration < 2.0 * 8.0:
        rep.add("warning", f"recording is short ({duration:.1f} s); the default 8 s windows leave little data after convergence")

    # ---- unit heuristics -------------------------------------------------
    for i in range(n_seg):
        p99 = np.percentile(np.linalg.norm(gyr[i], axis=1), 99)
        if p99 > 30.0:
            rep.add(
                "warning",
                f"gyr[{i}]: 99th-percentile rate is {p99:.0f} rad/s (= {np.rad2deg(p99):.0f} deg/s) — "
                "gyroscope data is probably in deg/s; convert to rad/s",
            )
    acc_med = np.array([np.median(np.linalg.norm(acc[i], axis=1)) for i in range(n_seg)])
    for i, m in enumerate(acc_med):
        if 0.8 <= m <= 1.2:
            rep.add("warning", f"acc[{i}]: median norm {m:.2f} — accelerometer data is probably in g; convert to m/s²")
        elif m < 0.8:
            rep.add(
                "warning",
                f"acc[{i}]: median norm {m:.2f} m/s² — gravity seems removed; the pipeline needs specific force "
                "(accelerometer output including gravity), not free/linear acceleration",
            )
        elif not 8.0 <= m <= 12.0:
            rep.add("warning", f"acc[{i}]: median norm {m:.2f} m/s² is unusual (expected ≈ 9.81 at moderate motion)")

    # ---- chain description -----------------------------------------------
    for p, joint in enumerate(chain.joints):
        label = f"joint {p + 1}" + (f" ({joint.name})" if joint.name else "")
        for attr in ("axis1", "axis2"):
            ax = getattr(joint, attr)
            if ax is not None and np.linalg.norm(ax) < 1e-9:
                rep.add("error", f"{label}: {attr} is (near) zero")
        for attr in ("o1", "o2"):
            o = getattr(joint, attr)
            if o is not None and np.linalg.norm(o) > 1.5:
                rep.add(
                    "warning",
                    f"{label}: |{attr}| = {np.linalg.norm(o):.2f} m is unusually large — offsets are "
                    "IMU→joint-center vectors in meters (mm values must be divided by 1000)",
                )
        if joint.o1 is not None and joint.o2 is not None:
            if np.linalg.norm(joint.o1) < 1e-6 and np.linalg.norm(joint.o2) < 1e-6:
                rep.add("warning", f"{label}: both offset vectors are zero — the connection constraint carries no heading information")
        if joint.rom is not None:
            if np.any(joint.rom[:, 0] >= joint.rom[:, 1]):
                rep.add("error", f"{label}: RoM has min >= max in at least one angle")
            if np.any(np.abs(joint.rom) > np.pi + 1e-6):
                rep.add(
                    "warning",
                    f"{label}: RoM bounds exceed ±π — the box is probably specified in degrees; use np.deg2rad(...)",
                )
            if set(joint.rom_convention.lower()) - set("xyz") or len(joint.rom_convention) != 3:
                rep.add("error", f"{label}: rom_convention {joint.rom_convention!r} is not a 3-letter xyz sequence")

    # ---- initial rest / gyroscope bias ------------------------------------
    n_rest = int(round(min(2.0, duration / 4) * fs))
    rest_rates = np.linalg.norm(gyr[:, :n_rest], axis=2)
    if np.percentile(rest_rates, 95) < np.deg2rad(3.0):
        bias = np.rad2deg(gyr[:, :n_rest].mean(axis=1))
        worst = np.abs(bias).max()
        rep.add(
            "info",
            f"initial rest detected; gyroscope bias up to {worst:.2f} deg/s "
            "(subtract it, or rely on the 6D fusion's bias estimation)",
        )
        if worst > 1.0:
            rep.add("warning", f"large turn-on gyroscope bias ({worst:.2f} deg/s) — a static calibration is strongly recommended")
    else:
        rep.add("info", "no initial rest phase detected; gyroscope bias must be handled by the 6D fusion")

    if quat6d is not None:
        quat6d = np.asarray(quat6d, dtype=float)
        if quat6d.shape != (n_seg, K, 4):
            rep.add("error", f"quat6d must have shape ({n_seg}, {K}, 4), got {quat6d.shape}")
        elif np.max(np.abs(np.linalg.norm(quat6d, axis=2) - 1.0)) > 1e-3:
            rep.add("error", "quat6d contains non-unit quaternions")

    # ---- per-pair constraint observability --------------------------------
    unit_suspect = any("probably in" in w or "gravity seems removed" in w for w in rep.warnings)
    if rep.errors or unit_suspect:
        rep.add("info", "constraint-observability summary skipped (fix the findings above first)")
    else:
        if quat6d is None:
            from .orientation import estimate_quat6d

            quat6d = np.stack([estimate_quat6d(gyr[i], acc[i], fs) for i in range(n_seg)])
        for p, joint in enumerate(chain.joints):
            data = PairData(
                t=t, quat1=quat6d[p], quat2=quat6d[p + 1],
                gyr1=gyr[p], gyr2=gyr[p + 1], acc1=acc[p], acc2=acc[p + 1],
            )
            kj = np.zeros(K)
            ka = np.zeros(K)
            idx = np.arange(K)
            for c in joint.constraints():
                c.prepare(data)
                w = np.clip(c.weight(idx), 0.0, 1.0)
                if c.is_joint_constraint:
                    kj = np.maximum(kj, w)
                else:
                    ka = np.maximum(ka, w)
            observable = float(np.mean(np.clip(kj + ka, 0.0, 1.0) >= min_rating))
            label = f"pair {p + 1}" + (f" ({joint.name})" if joint.name else "")
            rep.add(
                "info",
                f"{label}: mean k_joint {kj.mean():.2f}, mean k_acc {ka.mean():.2f}, "
                f"observable in {observable * 100:.0f}% of samples",
            )
            if observable < 0.2:
                rep.add(
                    "warning",
                    f"{label}: heading offset rarely observable (<20% of samples) — check axes/offsets/RoM "
                    "and the excitation of the recording",
                )

    if verbose:
        print(rep)
    return rep
