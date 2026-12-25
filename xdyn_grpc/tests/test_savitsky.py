"""The planing model of examples/force/savitsky_planing.py, without xdyn."""

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "examples/force/savitsky_planing.py"
_SPEC = importlib.util.spec_from_file_location("savitsky_planing", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
savitsky = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = savitsky
_SPEC.loader.exec_module(savitsky)

PARAMETERS = """
beam: {value: 2.5, unit: m}
deadrise: {value: 18, unit: deg}
transom keel point in body frame:
    x: {value: -3.5, unit: m}
    y: {value: 0, unit: m}
    z: {value: 0.7, unit: m}
keel inclination: {value: 0, unit: deg}
maximum wetted length: {value: 10, unit: m}
lift: total
water density: {value: 1025, unit: kg/m^3}
kinematic viscosity: {value: 1.18e-6, unit: m^2/s}
gravity: {value: 9.81, unit: m/s^2}
"""


@pytest.fixture
def hull():
    return savitsky.parse_hull(PARAMETERS)


def pitched(angle: float) -> np.ndarray:
    return savitsky.rotation_body_to_ned(math.cos(angle / 2), 0, math.sin(angle / 2), 0)


def wrench(hull, *, trim=4.0, speed=12.0, z=-0.6, heave=0.0, pitch_rate=0.0):
    rotation = pitched(math.radians(trim))
    velocity = rotation.T @ np.array([speed, 0, heave])
    return savitsky.planing_wrench(hull, rotation, z, velocity, np.array([0, pitch_rate, 0]), 0.0)


def test_a_positive_pitch_quaternion_raises_the_bow():
    assert (pitched(0.1) @ np.array([1, 0, 0]))[2] == pytest.approx(-math.sin(0.1))


def test_the_lift_coefficient_of_a_flat_plate(hull):
    # 4^1.1 = 4.5948, then 4.5948 * (0.012 * sqrt(2) + 0.0055 * 2^2.5 / 3^2)
    flat = savitsky.lift_coefficient(
        dataclasses.replace(hull, deadrise=0.0),
        math.radians(4),
        2.0,
        3.0,
        math.radians(4),
    )
    assert flat == pytest.approx(0.093860, rel=1e-4)


def test_deadrise_takes_lift_away(hull):
    # 0.093860 - 0.0065 * 18 * 0.093860^0.6
    value = savitsky.lift_coefficient(hull, math.radians(4), 2.0, 3.0, math.radians(4))
    assert value == pytest.approx(0.093860 - 0.0065 * 18 * 0.093860**0.6, rel=1e-4)


def test_the_wetted_length_is_continuous_where_the_chines_get_wet(hull):
    trim = math.radians(4)
    chines_wet_from = (
        hull.beam * math.tan(hull.deadrise) / math.pi * math.sin(trim) / math.tan(trim)
    )
    below = savitsky.mean_wetted_length_to_beam(hull, chines_wet_from * 0.999999, trim)
    above = savitsky.mean_wetted_length_to_beam(hull, chines_wet_from * 1.000001, trim)
    assert above == pytest.approx(below, rel=1e-5)


def test_a_hull_shorter_than_the_keel_intersection_keeps_its_wet_chines(hull):
    # At 2 deg and 0.4 m of draft the keel meets the water 11.46 m ahead of the transom, and the
    # chines 7.41 m behind that: only the keel is longer than the 10 m hull.
    lam = savitsky.mean_wetted_length_to_beam(hull, 0.4, math.radians(2))
    assert lam == pytest.approx((10 + 11.4616 - 7.4065) / 5, rel=1e-3)


def test_the_force_pushes_up_and_aft(hull):
    force, _, observations = wrench(hull)
    in_ned = pitched(math.radians(4)) @ force
    assert in_ned[2] < 0
    assert in_ned[0] < 0
    assert force[1] == 0
    assert -in_ned[2] == pytest.approx(observations["planing_lift"], rel=0.02)
    assert -in_ned[0] == pytest.approx(observations["planing_drag"], rel=1e-9)


@pytest.mark.parametrize(
    ("case", "expected"), [({"speed": 2.0}, 0), ({"speed": -12.0}, 0), ({"z": -3.0}, 0)]
)
def test_nothing_acts_at_low_speed_astern_or_clear_of_the_water(hull, case, expected):
    force, moment, _ = wrench(hull, **case)
    assert np.all(force == expected)
    assert np.all(moment == expected)


def test_the_force_fades_in_without_a_step(hull):
    at_low = 0.6 * math.sqrt(hull.g * hull.beam)
    force, _, _ = wrench(hull, speed=at_low + 1e-3)
    assert np.linalg.norm(force) < 1


def test_sinking_and_bow_down_rotation_are_opposed(hull):
    steady, _, _ = wrench(hull)
    assert wrench(hull, heave=0.3)[0][2] < steady[2]
    # The centre of pressure, aft of the body origin, sinks when the bow rises, and then lifts more.
    assert wrench(hull, pitch_rate=0.2)[0][2] < steady[2]
    assert wrench(hull, pitch_rate=-0.2)[0][2] > steady[2]


def test_the_pitching_moment_opposes_the_pitch_rate(hull):
    steady = wrench(hull)[1][1]
    assert wrench(hull, pitch_rate=0.2)[1][1] < steady - 10_000
    assert wrench(hull, pitch_rate=-0.2)[1][1] > steady + 10_000


def test_the_transom_added_mass(hull):
    # K = 13.25 at 18 deg of deadrise, and a wetted depth of half the deadrise height once the
    # chines are wet: 1025 * (1.25 * tan(18 deg))^2 * 13.25
    assert savitsky.transom_added_mass(hull, 1.0) == pytest.approx(2240, rel=2e-3)


def test_dynamic_lift_alone_is_smaller_than_total_lift(hull):
    dynamic = savitsky.parse_hull(PARAMETERS.replace("lift: total", "lift: dynamic"))
    assert wrench(dynamic)[2]["planing_lift"] < wrench(hull)[2]["planing_lift"]


@pytest.mark.parametrize(
    "wrong",
    [
        PARAMETERS.replace("lift: total", "lift: all"),
        PARAMETERS.replace("18, unit: deg", "0.3, unit: rad"),
        PARAMETERS + "speed fade in: [1.0, 0.6]\n",
        PARAMETERS.replace("18, unit: deg", "0, unit: deg"),
    ],
)
def test_wrong_parameters_are_refused(wrong):
    with pytest.raises(ValueError):
        savitsky.parse_hull(wrong)
