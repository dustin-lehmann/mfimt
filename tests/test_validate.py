"""Tests of the input validation helper."""

import numpy as np
import pytest

from mfimt import Joint, KinematicChain, simulate_chain, validate


@pytest.fixture(scope="module")
def sim():
    chain = KinematicChain(
        [
            Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
            Joint(dof=3, rom=np.deg2rad([[-45, 45], [-35, 35], [-55, 55]]),
                  o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
        ]
    )
    return chain, simulate_chain(chain, duration=30.0, seed=1)


def test_clean_data_passes(sim):
    chain, s = sim
    rep = validate(chain, s.t, s.gyr, s.acc, verbose=False)
    assert rep.ok
    assert not rep.warnings, rep.warnings
    # observability summary present
    assert any("observable in" in t for _, t in rep.messages)


def test_detects_gyro_in_degrees(sim):
    chain, s = sim
    rep = validate(chain, s.t, np.rad2deg(s.gyr), s.acc, verbose=False)
    assert any("deg/s" in w for w in rep.warnings)


def test_detects_acc_in_g(sim):
    chain, s = sim
    rep = validate(chain, s.t, s.gyr, s.acc / 9.81, verbose=False)
    assert any("probably in g" in w for w in rep.warnings)


def test_detects_gravity_removed(sim):
    chain, s = sim
    rep = validate(chain, s.t, s.gyr, s.acc * 0.01, verbose=False)
    assert any("gravity seems removed" in w for w in rep.warnings)


def test_detects_shape_mismatch(sim):
    chain, s = sim
    rep = validate(chain, s.t, s.gyr[:1], s.acc, verbose=False)
    assert not rep.ok


def test_detects_nan(sim):
    chain, s = sim
    gyr = s.gyr.copy()
    gyr[0, 100, 1] = np.nan
    rep = validate(chain, s.t, gyr, s.acc, verbose=False)
    assert not rep.ok


def test_detects_rom_in_degrees(sim):
    _, s = sim
    chain = KinematicChain(
        [
            Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
            Joint(dof=3, rom=np.array([[-45.0, 45], [-35, 35], [-55, 55]]),
                  o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
        ]
    )
    rep = validate(chain, s.t, s.gyr, s.acc, verbose=False)
    assert any("degrees" in w for w in rep.warnings)


def test_detects_mm_offsets(sim):
    _, s = sim
    chain = KinematicChain(
        [
            Joint(dof=1, axis1=[0, 0, 1], axis2=[0, 0, 1], o1=[150.0, 0, 0], o2=[-150.0, 0, 0]),
            Joint(dof=3, rom=np.deg2rad([[-45, 45], [-35, 35], [-55, 55]]),
                  o1=[0.15, 0, 0], o2=[-0.15, 0, 0]),
        ]
    )
    rep = validate(chain, s.t, s.gyr, s.acc, verbose=False)
    assert any("meters" in w for w in rep.warnings)


def test_detects_nonuniform_time(sim):
    chain, s = sim
    t = s.t.copy()
    t[500:] += 0.004
    rep = validate(chain, t, s.gyr, s.acc, verbose=False)
    assert any("equidistant" in w for w in rep.warnings)


def test_real_dataset_validates():
    from mfimt import load_chain_experiment

    data = load_chain_experiment()
    rep = validate(data.chain, data.t, data.gyr, data.acc, verbose=False)
    assert rep.ok
