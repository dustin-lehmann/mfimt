"""Simulation of IMU data for kinematic chains.

Generates random (or prescribed) joint-angle trajectories, computes the
forward kinematics of the chain, and synthesizes ideal gyroscope and
accelerometer measurements per segment. Utilities add realistic sensor
imperfections (gyroscope bias and noise) and emulate the drifting
magnetometer-free reference frames of the 6D sensor fusion with exactly known
ground-truth heading offsets — ideal for testing the constraint-based
heading-offset estimation in isolation.

Modeling assumptions
--------------------
* Each segment is a rigid body; its IMU defines the segment frame B_i.
* Segment i's IMU sits ``o_dist`` before the distal joint and segment i+1's
  IMU sits ``-o_prox`` after it, all in body coordinates (defaults: rods of
  ``segment_length`` along the body x-axis with the IMU at the center).
* Accelerometers measure specific force: ``f = R(q_EB)ᵀ (r̈ + g e_z)`` with
  g = 9.81 m/s².
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from .chain import Joint, KinematicChain
from .quaternion import (
    heading_quat,
    qconj,
    qmult,
    quat_from_angle_axis,
    quat_from_euler,
    quat_to_gyr,
    rotate,
)

GRAVITY = 9.81


def random_angle_profile(
    rng: np.random.Generator,
    t: np.ndarray,
    low: float,
    high: float,
    keypoint_interval: Tuple[float, float] = (0.8, 2.5),
    rest_phases: Sequence[Tuple[float, float]] = (),
    smooth_time: float = 0.4,
) -> np.ndarray:
    """Smooth random angle trajectory through uniform via-points.

    Uses monotone PCHIP interpolation between randomly spaced via-points in
    ``[low, high]``. During each rest phase the angle is held exactly constant
    (PCHIP produces a flat segment between equal-valued knots). The result is
    smoothed with a positive (Hann) kernel of length ``smooth_time`` so that
    accelerations remain continuous at the via-points; the positive kernel
    guarantees that the smoothed profile stays within [low, high] and remains
    exactly constant in the interior of rest phases.
    """
    duration = float(t[-1])
    kt = [float(t[0])]
    while kt[-1] < duration:
        kt.append(kt[-1] + rng.uniform(*keypoint_interval))
    kt = np.asarray(kt)
    kv = rng.uniform(low, high, size=kt.size)
    for t0, t1 in rest_phases:
        before = kt < t0
        after = kt > t1
        hold = kv[before][-1] if np.any(before) else kv[0]
        kt = np.concatenate([kt[before], [t0, t1], kt[after]])
        kv = np.concatenate([kv[before], [hold, hold], kv[after]])
    profile = PchipInterpolator(kt, kv)(t)
    if smooth_time > 0.0 and t.size > 2:
        dt = float(t[1] - t[0])
        n = int(round(smooth_time / dt))
        if n >= 3:
            kernel = np.hanning(n + 2)[1:-1]
            kernel = kernel / kernel.sum()
            padded = np.pad(profile, (n // 2, n - 1 - n // 2), mode="edge")
            profile = np.convolve(padded, kernel, mode="valid")
    return profile


@dataclass
class DriftedFrames:
    """Emulated 6D estimates with exactly known heading offsets.

    ``quat6d[i] = heading_quat(psi_i(t)) ⊗ q_EBi(t)`` — each segment's
    reference frame E_i is rotated against the common frame E by the drifting
    heading angle ψ_i(t). The resulting true heading offset of a pair (a, b)
    is ``δ_{a,b}(t) = ψ_a(t) − ψ_b(t)``.
    """

    quat6d: np.ndarray  # (N, K, 4)
    psi: np.ndarray  # (N, K)

    def delta_true(self, a: int, b: int) -> np.ndarray:
        return self.psi[a] - self.psi[b]


@dataclass
class SimData:
    """Ground-truth data of a simulated kinematic chain."""

    t: np.ndarray
    fs: float
    chain: KinematicChain
    #: Ground-truth orientations q_EBi, shape (N, K, 4).
    quat: np.ndarray
    #: Ideal body-frame angular velocities [rad/s], shape (N, K, 3).
    gyr: np.ndarray
    #: Ideal specific forces [m/s²], shape (N, K, 3).
    acc: np.ndarray
    #: IMU positions in the common frame [m], shape (N, K, 3).
    pos: np.ndarray
    #: Joint angle trajectories, one (K, dof) array per joint.
    joint_angles: List[np.ndarray]
    #: Joint offset vectors (o1, o2) actually used per joint (IMU→joint [m]).
    joint_offsets: List[Tuple[np.ndarray, np.ndarray]]
    #: Rest phases used during trajectory generation.
    rest_phases: Tuple[Tuple[float, float], ...] = ()

    @property
    def n_segments(self) -> int:
        return self.quat.shape[0]

    def qrel_true(self, a: int, b: int) -> np.ndarray:
        """True relative orientation q_BaBb(t)."""
        return qmult(qconj(self.quat[a]), self.quat[b])

    def measurements(
        self,
        gyro_bias_std: float = np.deg2rad(0.2),
        gyro_noise_std: float = np.deg2rad(0.15),
        acc_noise_std: float = 0.03,
        gyro_bias_wander: float = 0.0,
        wander_interval: Tuple[float, float] = (20.0, 50.0),
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Ideal signals plus gyroscope bias and white noise.

        ``gyro_bias_wander`` [rad/s] adds a slowly varying component to the
        gyroscope bias (via-points every ``wander_interval`` seconds). A
        constant bias is largely estimated and removed by modern 6D fusion
        algorithms such as VQF; the wander models the bias instability that
        causes the residual heading drift in practice.
        """
        rng = np.random.default_rng(seed)
        n, k, _ = self.gyr.shape
        bias = rng.normal(0.0, gyro_bias_std, size=(n, 1, 3)) * np.ones((n, k, 3))
        if gyro_bias_wander > 0.0:
            for i in range(n):
                for ax in range(3):
                    bias[i, :, ax] += random_angle_profile(
                        rng, self.t, -gyro_bias_wander, gyro_bias_wander, wander_interval
                    )
        gyr = self.gyr + bias + rng.normal(0.0, gyro_noise_std, size=(n, k, 3))
        acc = self.acc + rng.normal(0.0, acc_noise_std, size=(n, k, 3))
        return gyr, acc

    def drifting_frames(
        self,
        max_drift_rate: float = np.deg2rad(0.3),
        offset_range: Tuple[float, float] = (-np.pi, np.pi),
        wander: float = 0.0,
        wander_interval: Tuple[float, float] = (15.0, 40.0),
        seed: Optional[int] = None,
    ) -> DriftedFrames:
        """Emulate drifting 6D estimates with known heading offsets.

        Each segment's reference frame gets a random initial heading offset
        and a random constant drift rate (default up to ±0.3 °/s, typical for
        consumer gyroscope bias). ``wander`` [rad] adds a slowly varying
        (non-linear) heading component per segment, modeling gyroscope bias
        instability; this cannot be bridged by pure drift extrapolation.
        """
        rng = np.random.default_rng(seed)
        n, k, _ = self.quat.shape
        offsets = rng.uniform(*offset_range, size=n)
        rates = rng.uniform(-max_drift_rate, max_drift_rate, size=n)
        psi = offsets[:, None] + rates[:, None] * self.t[None, :]
        if wander > 0.0:
            for i in range(n):
                psi[i] += random_angle_profile(rng, self.t, -wander, wander, wander_interval)
        quat6d = np.empty_like(self.quat)
        for i in range(n):
            quat6d[i] = qmult(heading_quat(psi[i]), self.quat[i])
        return DriftedFrames(quat6d=quat6d, psi=psi)


def _joint_relative_quat(joint: Joint, angles: np.ndarray) -> np.ndarray:
    """Relative orientation q_BiBj(t) of one joint from its angle trajectories."""
    if joint.dof == 1:
        return quat_from_angle_axis(angles[:, 0], joint.axis1)
    if joint.dof == 2:
        q1 = quat_from_angle_axis(angles[:, 0], joint.axis1)
        q2 = quat_from_angle_axis(angles[:, 1], joint.axis2)
        return qmult(q1, q2)
    return quat_from_euler(angles, joint.rom_convention)


def _default_angle_ranges(joint: Joint) -> np.ndarray:
    """Angle ranges used for random motion generation, per DoF."""
    if joint.rom is not None:
        # stay slightly inside the RoM box so it remains strictly permissible
        center = joint.rom.mean(axis=1)
        half = 0.95 * 0.5 * (joint.rom[:, 1] - joint.rom[:, 0])
        ranges = np.column_stack([center - half, center + half])
        return ranges[: joint.dof] if joint.dof < 3 else ranges
    default = np.deg2rad(55.0)
    return np.tile([-default, default], (joint.dof, 1))


def simulate_chain(
    chain: KinematicChain,
    duration: float = 60.0,
    fs: float = 100.0,
    seed: int = 0,
    rest_phases: Sequence[Tuple[float, float]] = ((0.0, 2.0),),
    keypoint_interval: Tuple[float, float] = (0.8, 2.5),
    base_rotation="random",
    base_euler_ranges: Optional[np.ndarray] = None,
    joint_angles: Optional[List[np.ndarray]] = None,
    segment_length: float = 0.3,
) -> SimData:
    """Simulate IMU data for a kinematic chain.

    Parameters
    ----------
    chain : KinematicChain
        Chain description; joint axes/RoM are used for motion generation, and
        joint offset vectors (if set) define the geometry, otherwise the
        segments are rods of ``segment_length`` with centered IMUs.
    duration : float
        Recording length [s].
    fs : float
        Sampling rate [Hz].
    seed : int
        Seed of the random motion generator.
    rest_phases : sequence of (start, end)
        Intervals in which the whole chain is at rest (default: the first two
        seconds, which also serves as a gyroscope-bias/initialization phase).
    keypoint_interval : (min, max)
        Random spacing of motion via-points [s]; smaller values create faster
        motion.
    base_rotation : {'random', 'static'} or array (K, 4)
        Motion of the first segment; an explicit orientation trajectory
        ``q_EB1(t)`` may be passed directly.
    base_euler_ranges : array (3, 2), optional
        Euler-angle ranges (intrinsic z-x-y) of the random base motion.
    joint_angles : list of arrays (K, dof), optional
        Prescribed joint-angle trajectories instead of random motion.
    segment_length : float
        Default segment length [m] used when joints define no offset vectors.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, 1.0 / fs)
    K = t.size
    n_seg = chain.n_segments
    rest_phases = tuple(rest_phases)

    # --- base segment orientation ---------------------------------------
    if not isinstance(base_rotation, str):
        quat_base = np.asarray(base_rotation, dtype=float)
        if quat_base.shape != (K, 4):
            raise ValueError(f"base_rotation array must have shape ({K}, 4)")
    elif base_rotation == "static":
        tilt = quat_from_angle_axis(rng.uniform(0, np.deg2rad(30)), rng.normal(size=3))
        quat_base = np.tile(qmult(heading_quat(rng.uniform(-np.pi, np.pi)), tilt), (K, 1))
    elif base_rotation == "random":
        if base_euler_ranges is None:
            base_euler_ranges = np.array(
                [[-np.pi / 2, np.pi / 2], [-np.pi / 5, np.pi / 5], [-np.pi / 5, np.pi / 5]]
            )
        angles = np.column_stack(
            [
                random_angle_profile(rng, t, lo, hi, keypoint_interval, rest_phases)
                for lo, hi in np.asarray(base_euler_ranges)
            ]
        )
        quat_base = quat_from_euler(angles, "zxy")
    else:
        raise ValueError("base_rotation must be 'random' or 'static'")

    # --- joint angles and orientations down the chain --------------------
    quat = np.empty((n_seg, K, 4))
    quat[0] = quat_base
    all_angles: List[np.ndarray] = []
    for j_idx, joint in enumerate(chain.joints):
        if joint_angles is not None:
            angles = np.asarray(joint_angles[j_idx], dtype=float).reshape(K, joint.dof)
        else:
            ranges = _default_angle_ranges(joint)
            angles = np.column_stack(
                [
                    random_angle_profile(rng, t, lo, hi, keypoint_interval, rest_phases)
                    for lo, hi in ranges
                ]
            )
        all_angles.append(angles)
        q_rel = _joint_relative_quat(joint, angles)
        quat[j_idx + 1] = qmult(quat[j_idx], q_rel)

    # --- geometry: IMU positions -----------------------------------------
    half = 0.5 * segment_length
    offsets: List[Tuple[np.ndarray, np.ndarray]] = []
    for joint in chain.joints:
        o1 = joint.o1 if joint.o1 is not None else np.array([half, 0.0, 0.0])
        o2 = joint.o2 if joint.o2 is not None else np.array([-half, 0.0, 0.0])
        offsets.append((o1, o2))

    pos = np.zeros((n_seg, K, 3))
    for j_idx, (o1, o2) in enumerate(offsets):
        joint_center = pos[j_idx] + rotate(quat[j_idx], o1)
        pos[j_idx + 1] = joint_center - rotate(quat[j_idx + 1], o2)

    # --- ideal sensor signals --------------------------------------------
    gyr = np.stack([quat_to_gyr(quat[i], fs) for i in range(n_seg)])
    acc = np.empty((n_seg, K, 3))
    dt = 1.0 / fs
    for i in range(n_seg):
        vel = np.gradient(pos[i], dt, axis=0)
        lin_acc = np.gradient(vel, dt, axis=0)
        acc[i] = rotate(qconj(quat[i]), lin_acc + np.array([0.0, 0.0, GRAVITY]))

    return SimData(
        t=t,
        fs=fs,
        chain=chain,
        quat=quat,
        gyr=gyr,
        acc=acc,
        pos=pos,
        joint_angles=all_angles,
        joint_offsets=offsets,
        rest_phases=rest_phases,
    )


def simulate_pair(joint: Joint, **kwargs) -> SimData:
    """Convenience wrapper: simulate a two-segment chain with one joint."""
    return simulate_chain(KinematicChain([joint]), **kwargs)
