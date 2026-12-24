"""The water jet of examples/force/water_jet.py, without xdyn."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "examples/force/water_jet.py"
_SPEC = importlib.util.spec_from_file_location("water_jet", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
water_jet = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = water_jet
_SPEC.loader.exec_module(water_jet)

PARAMETERS = """
inlet diameter: {value: 0.30, unit: m}
nozzle diameter: {value: 0.18, unit: m}
pump head coefficient: 4.0
pump head slope: 2.5
pump efficiency: 0.85
wake fraction: 0.05
inlet loss: 0.2
nozzle loss: 0.02
maximum shaft speed: {value: 260, unit: rad/s}
maximum nozzle angle: {value: 27, unit: deg}
intake position in body frame:
    x: {value: -2.7, unit: m}
    y: {value: 0, unit: m}
    z: {value: 0.7, unit: m}
nozzle position in body frame:
    x: {value: -3.5, unit: m}
    y: {value: 0, unit: m}
    z: {value: 0.5, unit: m}
water density: {value: 1025, unit: kg/m^3}
"""


@pytest.fixture
def jet():
    return water_jet.parse_jet(PARAMETERS)


def wrench(jet, *, speed=10.0, rpm=200.0, nozzle=0.0):
    velocity, rates = np.array([speed, 0, 0]), np.zeros(3)
    return water_jet.jet_wrench(jet, velocity, rates, rpm, nozzle)


def test_at_rest_the_pump_follows_the_affinity_laws(jet):
    slow, fast = wrench(jet, speed=0, rpm=100), wrench(jet, speed=0, rpm=200)
    assert fast[2]["jet_flow"] == pytest.approx(2 * slow[2]["jet_flow"])
    assert fast[0][0] == pytest.approx(4 * slow[0][0])
    assert fast[2]["jet_power"] == pytest.approx(8 * slow[2]["jet_power"])


def test_the_pump_head_is_what_the_duct_takes(jet):
    n, inflow = 200 / (2 * math.pi), 9.5
    flow = water_jet.flow_rate(jet, 200, inflow)
    head = 4.0 * (n * 0.3) ** 2 - 2.5 * flow * n / 0.3
    speed = flow / (math.pi * 0.09**2)
    assert head == pytest.approx(1.02 * speed**2 / 2 - 0.8 * inflow**2 / 2)


def test_the_thrust_is_the_momentum_gained(jet):
    force, moment, observations = wrench(jet)
    flow = observations["jet_flow"]
    assert force[0] == pytest.approx(1025 * flow * (flow / jet.nozzle_area - 9.5))
    assert force[1] == force[2] == 0
    assert moment[0] == moment[2] == 0


def test_a_positive_nozzle_angle_turns_to_starboard(jet):
    force, moment, _ = wrench(jet, nozzle=0.2)
    assert force[1] < 0
    assert moment[2] > 0


def test_the_water_taken_in_resists_drift(jet):
    velocity, rates = np.array([10.0, 1.0, 0]), np.array([0, 0, 0.1])
    force, moment, observations = water_jet.jet_wrench(jet, velocity, rates, 200, 0)
    side = -1025 * observations["jet_flow"] * (1.0 - 2.7 * 0.1)
    assert force[1] == pytest.approx(side)
    assert moment[2] == pytest.approx(-2.7 * side)


def test_the_commands_are_clipped(jet):
    _, _, observations = wrench(jet, rpm=1000, nozzle=-2)
    assert observations["jet_shaft_speed"] == 260
    assert observations["jet_nozzle_angle"] == pytest.approx(-27)
    assert wrench(jet, rpm=-50)[2]["jet_shaft_speed"] == 0


def test_a_cruise_point_is_what_a_zero_command_gives():
    cruise = "cruise point: {speed: {value: 12, unit: m/s}, thrust: {value: 5000, unit: N}}\n"
    jet = water_jet.parse_jet(PARAMETERS + cruise)
    force, _, _ = wrench(jet, speed=12, rpm=0)
    assert force[0] == pytest.approx(5000, rel=1e-6)


def test_an_intake_out_of_the_water_gives_no_thrust(jet):
    velocity, rates = np.array([10.0, 0, 0]), np.zeros(3)
    wet, dry = water_jet.priming(0.5), water_jet.priming(-0.2)
    assert (wet, dry) == (1, 0)
    force, moment, observations = water_jet.jet_wrench(jet, velocity, rates, 200, 0, dry)
    assert not force.any() and not moment.any()
    assert observations["jet_power"] == 0


ACTUATORS = "engine time constant: {value: 2, unit: s}\nnozzle rate: {value: 10, unit: deg/s}\n"


@pytest.fixture
def actuators():
    return water_jet.Actuators(water_jet.parse_jet(PARAMETERS + ACTUATORS))


def test_the_actuators_start_where_first_asked(actuators):
    assert actuators.at(0, 150, 0.2) == (150, 0.2)


def test_a_step_is_followed_with_the_lag_and_at_the_nozzle_rate(actuators):
    actuators.at(0, 100, 0)
    # Asked from t = 1 on: until then the earlier demand holds.
    assert actuators.at(1, 200, 0.5) == pytest.approx((100, 0))
    shaft, nozzle = actuators.at(3, 200, 0.5)
    assert shaft == pytest.approx(200 - 100 / math.e)
    assert nozzle == pytest.approx(math.radians(20))


def test_the_solver_stages_do_not_change_the_response(actuators):
    once = water_jet.Actuators(actuators.jet)
    once.at(0, 100, 0)
    once.at(0.1, 200, 0.5)
    expected = once.at(0.2, 200, 0.5)

    # RK4 asks for the start, the middle twice and the end of a step, then the end again.
    actuators.at(0, 100, 0)
    for t in (0, 0.05, 0.05, 0.1, 0.1, 0.15, 0.15, 0.2, 0.2):
        last = actuators.at(t, 100 if t < 0.1 else 200, 0 if t < 0.1 else 0.5)
    assert last == pytest.approx(expected)


def test_without_a_lag_the_commands_are_followed_at_once(jet):
    instant = water_jet.Actuators(jet)
    instant.at(0, 100, 0)
    assert instant.at(0.1, 200, 0.4) == (200, 0.4)


def test_a_negative_head_slope_is_refused():
    with pytest.raises(ValueError, match="slope"):
        water_jet.parse_jet(PARAMETERS.replace("slope: 2.5", "slope: -1"))
