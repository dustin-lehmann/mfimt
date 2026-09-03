"""Real IMU recordings from the paper's experimental validation.

The packaged dataset ``chain_experiment_d01`` is the multi-joint trial of the
experimental evaluation (Sec. V of the paper): a 3D-printed kinematic chain of
four segments connected by a 1D, a 2D, and a 3D joint,

    seg4 --(1D)-- seg1 --(2D)-- seg5 --(3D)-- seg2 ,

recorded for ~475 s at 100 Hz with one Xsens MTw Awinda IMU rigidly attached
to each segment in a known orientation. Ground-truth segment orientations
come from an OptiTrack optical motion capture system (9x Flex 13),
synchronized and resampled to the IMU rate. The trial purposefully includes
motions close to the practically relevant singular conditions (rest phases,
vertical joint axes). The recording starts with a ~20 s rest phase used for
static gyroscope bias calibration (see the paper's experimental protocol).

Joint geometry (axes and IMU-to-joint-center offset vectors in segment
coordinates) is taken from the known construction of the 3D-printed chain,
as used in the reference MATLAB evaluation of the paper; the magnetometer
readings (in arbitrary units, roughly normalized field strength) are
included to allow comparisons with conventional 9D sensor fusion.

Note that the optical ground truth contains a handful of brief glitches
(marker occlusions); :meth:`ChainExperiment.optical_valid` provides a
per-sample validity mask that should be used when computing error metrics.
"""

from __future__ import annotations

import importlib.resources
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .chain import Joint, KinematicChain
from .quaternion import euler_angles, qconj, qmult, rotation_angle


def identify_rom(
    qrel: np.ndarray,
    convention: str = "zxy",
    quantile: float = 0.001,
    margin: float = 0.0,
) -> np.ndarray:
    """Identify the range-of-motion box from reference relative orientations.

    Decomposes the relative orientations into intrinsic Euler angles and
    returns per-angle [min, max] ranges (robust against outliers via the
    given quantile), mirroring ``identify_rom.m`` of the reference
    implementation. In practice, the RoM would be known from the joint
    construction; identifying it from reference data is a convenient
    substitute for evaluation purposes.

    Parameters
    ----------
    qrel : array (K, 4)
        Reference relative orientations of the kinematic pair.
    convention : str
        Intrinsic Euler sequence of the RoM box.
    quantile : float
        Robustness quantile (uses [quantile, 1-quantile]).
    margin : float
        Extra margin [rad] added on both sides.

    Returns
    -------
    rom : array (3, 2)
    """
    ang = euler_angles(np.asarray(qrel, dtype=float), convention)
    lo = np.quantile(ang, quantile, axis=0) - margin
    hi = np.quantile(ang, 1.0 - quantile, axis=0) + margin
    return np.column_stack([lo, hi])


@dataclass
class ChainExperiment:
    """One recorded kinematic-chain trial with optical ground truth."""

    #: Time [s], shape (K,).
    t: np.ndarray
    #: Sampling rate [Hz].
    fs: float
    #: Segment names in chain order.
    segment_names: List[str]
    #: Angular velocities [rad/s], shape (n_segments, K, 3).
    gyr: np.ndarray
    #: Specific forces [m/s²], shape (n_segments, K, 3).
    acc: np.ndarray
    #: Magnetometer readings [a.u.], shape (n_segments, K, 3).
    mag: np.ndarray
    #: Optical ground-truth orientations q_EBi, shape (n_segments, K, 4).
    quat_opt: np.ndarray
    #: Chain description with joint axes, RoM, and offset vectors.
    chain: KinematicChain

    @property
    def n_segments(self) -> int:
        return self.gyr.shape[0]

    def qrel_ref(self, a: int, b: int) -> np.ndarray:
        """Ground-truth relative orientation q_BaBb(t) from optical data."""
        return qmult(qconj(self.quat_opt[a]), self.quat_opt[b])

    def optical_valid(
        self, threshold: float = np.deg2rad(300.0), dilate_time: float = 0.5
    ) -> np.ndarray:
        """Per-segment validity mask of the optical ground truth.

        Marks samples as invalid where the frame-to-frame angular rate of the
        optical orientation deviates from the gyroscope norm by more than
        ``threshold`` [rad/s] (brief marker occlusions/mix-ups), dilated by
        ``dilate_time`` [s] on both sides.

        Returns
        -------
        valid : bool array (n_segments, K)
        """
        n = int(round(dilate_time * self.fs))
        valid = np.ones(self.gyr.shape[:2], dtype=bool)
        for i in range(self.n_segments):
            step = (
                rotation_angle(qmult(qconj(self.quat_opt[i][:-1]), self.quat_opt[i][1:]))
                * self.fs
            )
            bad = np.abs(step - np.linalg.norm(self.gyr[i], axis=1)[:-1]) > threshold
            bad = np.convolve(bad.astype(float), np.ones(2 * n + 1), mode="same") > 0
            valid[i] = ~np.append(bad, bad[-1])
        return valid

    def pair_valid(self, a: int, b: int, t_min: float = 0.0) -> np.ndarray:
        """Combined metric mask for a kinematic pair (optical valid & t ≥ t_min)."""
        valid = self.optical_valid()
        return valid[a] & valid[b] & (self.t >= t_min)


def load_chain_experiment(gyro_bias_calibration: float = 15.0) -> ChainExperiment:
    """Load the packaged multi-joint chain trial (``D_01``).

    Parameters
    ----------
    gyro_bias_calibration : float
        Duration [s] of the initial rest phase used for static gyroscope bias
        calibration (the mean gyroscope reading over this interval is
        subtracted, following the experimental protocol of the paper). Set to
        0 to disable.

    Returns
    -------
    ChainExperiment
        Data plus a ready-to-use :class:`~mfimt.chain.KinematicChain`. The
        RoM of the 3D joint is identified from the optical ground truth
        (see :func:`identify_rom`); axes and joint offset vectors stem from
        the known geometry of the 3D-printed chain.
    """
    ref = importlib.resources.files("mfimt") / "data" / "chain_experiment_d01.npz"
    with importlib.resources.as_file(ref) as path:
        raw = np.load(path)
        fs = float(raw["fs"])
        names = [str(s) for s in raw["segment_names"]]
        gyr = np.asarray(raw["gyr"], dtype=float)
        acc = np.asarray(raw["acc"], dtype=float)
        mag = np.asarray(raw["mag"], dtype=float)
        quat_opt = np.asarray(raw["quat_opt"], dtype=float)

    K = gyr.shape[1]
    t = np.arange(K) / fs
    if gyro_bias_calibration > 0.0:
        n = int(round(gyro_bias_calibration * fs))
        gyr = gyr - gyr[:, :n].mean(axis=1, keepdims=True)

    mm = 1e-3
    rom_3d = identify_rom(qmult(qconj(quat_opt[2]), quat_opt[3]), convention="xyz")
    chain = KinematicChain(
        [
            Joint(
                dof=1,
                axis1=[0, 1, 0],
                axis2=[0, 1, 0],
                o1=np.array([98.4, 9.0, -25.3]) * mm,
                o2=np.array([-172.6, 9.0, -25.3]) * mm,
                name="1D",
            ),
            Joint(
                dof=2,
                axis1=[0, 0, 1],
                axis2=[0, 1, 0],
                o1=np.array([112.4, 9.0, -25.3]) * mm,
                o2=np.array([-179.6, 9.0, -25.3]) * mm,
                name="2D",
            ),
            Joint(
                dof=3,
                rom=rom_3d,
                rom_convention="xyz",
                o1=np.array([112.4, 9.0, -25.3]) * mm,
                o2=np.array([-179.6, 9.0, -25.3]) * mm,
                name="3D",
            ),
        ]
    )
    return ChainExperiment(
        t=t,
        fs=fs,
        segment_names=names,
        gyr=gyr,
        acc=acc,
        mag=mag,
        quat_opt=quat_opt,
        chain=chain,
    )
