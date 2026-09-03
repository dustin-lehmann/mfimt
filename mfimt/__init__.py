"""mfimt — Magnetometer-free Inertial Motion Tracking of Kinematic Chains.

Python implementation of the method described in

    D. Lehmann, D. Laidig, S. Bachhuber, T. Seel, I. Weygers, D.O.M. Weber,
    "Magnetometer-free Inertial Motion Tracking of Kinematic Chains",
    manuscript in preparation for the IEEE Sensors Journal.

The method estimates all relative orientations of a kinematic chain from
gyroscope and accelerometer measurements only, by complementing 6D
(magnetometer-free) orientation estimation with a window-based estimation of
the per-pair heading offset δ from a consolidated set of kinematic
constraints.

Quick start
-----------
>>> import numpy as np
>>> from mfimt import Joint, KinematicChain, ChainTracker
>>> joint = Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1],
...               o1=[0.15, 0, 0], o2=[-0.15, 0, 0])
>>> chain = KinematicChain([joint])
>>> tracker = ChainTracker(chain)
>>> result = tracker.process(t, gyr, acc)          # doctest: +SKIP
>>> q_rel = result.relative_orientation(0, 1)      # doctest: +SKIP
"""

from .chain import ChainResult, ChainTracker, Joint, KinematicChain
from .constraints import (
    CardanConstraint,
    ConnectionConstraint,
    Constraint,
    HingeConstraint,
    PairData,
    RomConstraint,
)
from .datasets import ChainExperiment, identify_rom, load_chain_experiment
from .estimator import EstimatorSettings, HeadingResult, PairHeadingEstimator
from .filtering import HeadingFilter
from .orientation import estimate_quat6d, estimate_quat9d, reference_delta
from .simulation import SimData, simulate_chain, simulate_pair
from .validate import ValidationReport, validate

__all__ = [
    "CardanConstraint",
    "ChainExperiment",
    "ChainResult",
    "ChainTracker",
    "ConnectionConstraint",
    "Constraint",
    "EstimatorSettings",
    "HeadingFilter",
    "HeadingResult",
    "HingeConstraint",
    "Joint",
    "KinematicChain",
    "PairData",
    "PairHeadingEstimator",
    "RomConstraint",
    "SimData",
    "estimate_quat6d",
    "estimate_quat9d",
    "identify_rom",
    "load_chain_experiment",
    "reference_delta",
    "simulate_chain",
    "simulate_pair",
    "validate",
    "ValidationReport",
]

__version__ = "0.1.0"
