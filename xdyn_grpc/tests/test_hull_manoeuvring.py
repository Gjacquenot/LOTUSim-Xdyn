"""The manoeuvring forces of examples/force/hull_manoeuvring.py, without xdyn."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "examples/force/hull_manoeuvring.py"
_SPEC = importlib.util.spec_from_file_location("hull_manoeuvring", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
model = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = model
_SPEC.loader.exec_module(model)

PARAMETERS = """
keel line in body frame:
    x: {values: [-3.5, 3.5], unit: m}
    z: {values: [0.7, 0.7], unit: m}
beam: {value: 2.5, unit: m}
deadrise: {value: 18, unit: deg}
cross-flow drag coefficient: 1.0
water density: {value: 1025, unit: kg/m^3}
"""
DRAFT = 0.3  # less than the 0.406 m of the chines above the keel
ADDED_MASS = 2 / math.pi * 1025 * DRAFT**2  # of a section, kg/m
SIDE_Z = 0.7 - DRAFT / (2 * math.sin(math.radians(18)) ** 2)


@pytest.fixture
def hull():
    return model.parse_hull(PARAMETERS)


def wrench(hull, *, u=0.0, v=0.0, r=0.0, p=0.0, depth=(DRAFT, DRAFT)):
    velocity, rates = np.array([u, v, 0.0]), np.array([p, 0.0, r])
    return model.manoeuvring_wrench(hull, velocity, rates, np.array(depth))


def test_going_straight_takes_no_force(hull):
    force, moment, _ = wrench(hull, u=10)
    assert not force.any() and not moment.any()


def test_at_rest_only_the_cross_flow_drag_acts(hull):
    force, moment, _ = wrench(hull, v=2)
    drag = -0.5 * 1025 * 1.0 * DRAFT * 4 * 7
    assert force == pytest.approx([0, drag, 0])
    assert moment == pytest.approx([-SIDE_Z * drag, 0, 0], abs=1e-9)


def test_drifting_ahead_the_transom_takes_the_side_force(hull):
    at_rest = wrench(hull, v=0.5)
    force, moment, _ = wrench(hull, u=10, v=0.5)
    shed = -10 * ADDED_MASS * 0.5
    assert force[1] - at_rest[0][1] == pytest.approx(shed)
    # The side force on the transom turns the bow into the drift, the Munk moment away from it.
    munk = -10 * ADDED_MASS * 7 * 0.5
    assert moment[2] == pytest.approx(-3.5 * shed + munk)
    assert moment[0] - at_rest[1][0] == pytest.approx(-SIDE_Z * shed)


def test_the_side_force_leans_the_hull_into_the_turn(hull):
    # Turning to starboard, the hull drifts to port and the water pushes it to starboard. Acting
    # above the centre of gravity, at the origin, it rolls the starboard side down.
    force, moment, _ = wrench(hull, u=10, v=-1, r=0.2)
    assert force[1] > 0
    assert moment[0] > 0


def test_above_the_chine_the_upright_sides_bring_the_side_force_down(hull):
    low, high = (model.height_of_action(hull, np.array([d]))[0] for d in (0.4, 0.8))
    assert low == pytest.approx(0.4 / (2 * math.sin(math.radians(18)) ** 2))
    assert high < low


def test_turning_takes_speed_off(hull):
    # In a steady turn to starboard the hull drifts to port.
    force, _, _ = wrench(hull, u=10, v=-1, r=0.2)
    assert force[0] < 0


def test_a_hull_out_of_the_water_takes_no_force(hull):
    force, moment, _ = wrench(hull, u=10, v=1, r=0.5, depth=(-0.2, -0.3))
    assert not force.any() and not moment.any()


def test_a_dry_transom_leaves_only_the_munk_moment_to_slender_body_theory(hull):
    ahead, at_rest = (wrench(hull, u=u, v=0.5, depth=(-0.1, 0.9)) for u in (10, 0))
    assert ahead[0][1] == pytest.approx(at_rest[0][1])
    assert ahead[1][2] < at_rest[1][2]


def test_the_forces_never_add_energy(hull):
    random = np.random.default_rng(1)
    for _ in range(200):
        u, v, r, p = random.uniform([-5, -3, -0.5, -0.5], [20, 3, 0.5, 0.5])
        depth = random.uniform(-0.3, 0.9, 2)
        force, moment, _ = wrench(hull, u=u, v=v, r=r, p=p, depth=depth)
        power = force[0] * u + force[1] * v + moment[0] * p + moment[2] * r
        assert power <= 1e-6


def test_a_keel_line_given_backwards_is_rejected():
    with pytest.raises(ValueError, match="x increases"):
        model.parse_hull(PARAMETERS.replace("[-3.5, 3.5]", "[3.5, -3.5]"))
