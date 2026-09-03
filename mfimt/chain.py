"""Kinematic chain description and full-chain magnetometer-free tracking.

A chain of N segments is connected by N-1 rotational joints. Each joint
carries the prior knowledge required by the constraints (axes, joint offset
vectors, range of motion). The tracker runs the 6D sensor fusion per segment,
estimates the heading offset of each consecutive kinematic pair independently
(Sec. IV-A), and reconstructs arbitrary relative orientations using the
additivity of heading offsets (Eq. 10):

    δ_{a,b} = Σ_{i=a}^{b-1} δ_{i,i+1} .
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .constraints import (
    CardanConstraint,
    ConnectionConstraint,
    Constraint,
    HingeConstraint,
    PairData,
    RomConstraint,
)
from .estimator import EstimatorSettings, HeadingResult, PairHeadingEstimator
from .orientation import estimate_quat6d
from .quaternion import heading_quat, qconj, qmult


@dataclass
class Joint:
    """Description of one rotational joint connecting segments i and j = i+1.

    Attributes
    ----------
    dof : int
        Rotational degrees of freedom (1, 2 or 3).
    axis1 : array (3,), optional
        1D: hinge axis in B_i coordinates. 2D: first joint axis in B_i.
    axis2 : array (3,), optional
        1D: hinge axis in B_j coordinates (usually equal to ``axis1``).
        2D: second joint axis in B_j coordinates.
    beta0 : float
        2D joints: constant middle Euler angle defined by the construction.
    rom : array (3, 2), optional
        Permissible Euler-angle ranges [rad] of the relative orientation
        (required for 3D joints, optional extra knowledge for 1D/2D joints).
    rom_convention : str
        Intrinsic Euler sequence used for the RoM box.
    rom_mode : str
        ``'binary'`` (paper) or ``'margin'`` (continuous violation).
    o1, o2 : array (3,), optional
        Joint offset vectors from the IMUs to the joint center in segment
        coordinates [m]; enable the acceleration-based connection constraint.
    name : str
    """

    dof: int
    axis1: Optional[np.ndarray] = None
    axis2: Optional[np.ndarray] = None
    beta0: float = 0.0
    rom: Optional[np.ndarray] = None
    rom_convention: str = "zxy"
    rom_mode: str = "binary"
    o1: Optional[np.ndarray] = None
    o2: Optional[np.ndarray] = None
    name: str = ""

    def __post_init__(self):
        if self.dof not in (1, 2, 3):
            raise ValueError("dof must be 1, 2 or 3")
        for attr in ("axis1", "axis2", "o1", "o2"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, np.asarray(val, dtype=float))
        if self.rom is not None:
            self.rom = np.asarray(self.rom, dtype=float).reshape(3, 2)
        if self.dof in (1, 2) and (self.axis1 is None or self.axis2 is None):
            raise ValueError(f"{self.dof}D joint requires axis1 and axis2")
        if self.dof == 3 and self.rom is None and self.o1 is None:
            raise ValueError("3D joint requires a RoM and/or joint offset vectors")

    def constraints(self) -> List[Constraint]:
        """Build the constraint set for this joint (C_d and, if possible, C_acc)."""
        cs: List[Constraint] = []
        if self.dof == 1:
            cs.append(HingeConstraint(self.axis1, self.axis2))
        elif self.dof == 2:
            cs.append(CardanConstraint(self.axis1, self.axis2, beta0=self.beta0))
        if self.rom is not None:
            cs.append(RomConstraint(self.rom, convention=self.rom_convention, mode=self.rom_mode))
        if self.o1 is not None and self.o2 is not None:
            cs.append(ConnectionConstraint(self.o1, self.o2))
        if not cs:
            raise ValueError("joint definition yields no usable constraint")
        return cs


@dataclass
class KinematicChain:
    """A serial kinematic chain of ``len(joints) + 1`` segments."""

    joints: List[Joint]

    @property
    def n_segments(self) -> int:
        return len(self.joints) + 1


class ChainResult:
    """Results of the full-chain tracking."""

    def __init__(self, t: np.ndarray, quat6d: np.ndarray, pair_results: Dict[Tuple[int, int], HeadingResult]):
        self.t = t
        #: 6D orientation estimates, shape (n_segments, K, 4).
        self.quat6d = quat6d
        #: Per-pair heading results, keyed by (i, j) with j = i+1 (0-based).
        self.pairs = pair_results

    def heading_offset(self, a: int, b: int) -> np.ndarray:
        """Heading offset δ_{a,b}(t) via the additivity relation Eq. (10)."""
        if not 0 <= a < b:
            raise ValueError("expected 0 <= a < b")
        delta = np.zeros_like(self.t)
        for i in range(a, b):
            delta = delta + self.pairs[(i, i + 1)].delta_full
        return delta

    def relative_orientation(self, a: int, b: int) -> np.ndarray:
        """Relative orientation q̂_BaBb(t) for any segment pair a < b (Eq. 9)."""
        delta = self.heading_offset(a, b)
        return qmult(qconj(self.quat6d[a]), qmult(heading_quat(delta), self.quat6d[b]))


class ChainTracker:
    """Magnetometer-free tracker for a complete kinematic chain.

    Parameters
    ----------
    chain : KinematicChain
    settings : EstimatorSettings, optional
        Shared settings for all kinematic pairs.
    quat6d_params : dict, optional
        Keyword arguments forwarded to :func:`mfimt.orientation.estimate_quat6d`
        for the internal 6D sensor fusion (e.g.
        ``{'motionBiasEstEnabled': False}``).
    """

    def __init__(
        self,
        chain: KinematicChain,
        settings: Optional[EstimatorSettings] = None,
        quat6d_params: Optional[dict] = None,
        filter_factory=None,
    ):
        self.chain = chain
        self.settings = settings
        self.quat6d_params = dict(quat6d_params) if quat6d_params else {}
        self.filter_factory = filter_factory

    def process(
        self,
        t: np.ndarray,
        gyr: np.ndarray,
        acc: np.ndarray,
        quat6d: Optional[np.ndarray] = None,
    ) -> ChainResult:
        """Track all relative orientations of the chain.

        Parameters
        ----------
        t : array (K,)
            Time [s].
        gyr : array (n_segments, K, 3)
            Angular velocities [rad/s] per segment.
        acc : array (n_segments, K, 3)
            Specific forces [m/s²] per segment.
        quat6d : array (n_segments, K, 4), optional
            Precomputed 6D orientation estimates; if omitted, VQF (or the
            fallback complementary filter) is run on ``gyr``/``acc``.
        """
        t = np.asarray(t, dtype=float)
        gyr = np.asarray(gyr, dtype=float)
        acc = np.asarray(acc, dtype=float)
        n_seg = self.chain.n_segments
        if gyr.shape[0] != n_seg or acc.shape[0] != n_seg:
            raise ValueError(f"expected data for {n_seg} segments")

        fs = 1.0 / float(np.median(np.diff(t)))
        if quat6d is None:
            quat6d = np.stack(
                [estimate_quat6d(gyr[i], acc[i], fs, **self.quat6d_params) for i in range(n_seg)]
            )
        else:
            quat6d = np.asarray(quat6d, dtype=float)

        results: Dict[Tuple[int, int], HeadingResult] = {}
        for i, joint in enumerate(self.chain.joints):
            j = i + 1
            data = PairData(
                t=t,
                quat1=quat6d[i],
                quat2=quat6d[j],
                gyr1=gyr[i],
                gyr2=gyr[j],
                acc1=acc[i],
                acc2=acc[j],
            )
            estimator = PairHeadingEstimator(
                joint.constraints(), self.settings, filter_factory=self.filter_factory
            )
            results[(i, j)] = estimator.process(data)
        return ChainResult(t, quat6d, results)
