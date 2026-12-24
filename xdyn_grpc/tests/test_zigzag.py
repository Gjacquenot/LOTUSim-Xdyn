"""The zig-zag controller of examples/controller/zigzag.py, without xdyn."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from xdyn_grpc.controllers.controller import StatesEuler

_PATH = Path(__file__).resolve().parents[1] / "examples/controller/zigzag.py"
_SPEC = importlib.util.spec_from_file_location("zigzag", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
zigzag = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = zigzag
_SPEC.loader.exec_module(zigzag)

PARAMETERS = """
dt: 0.1
command: jet(nozzle)
nozzle angle: {value: 20, unit: deg}
heading change: {value: 10, unit: deg}
start: {value: 5, unit: s}
"""


def nozzle(controller, t: float, heading: float) -> float:
    """Return the nozzle angle in deg asked for at `t`, with the heading in deg."""
    states = StatesEuler(t=t, psi=math.radians(heading))
    command = controller.get_commands_euler_321(states, StatesEuler(), [])["jet(nozzle)"]
    return math.degrees(command)


@pytest.fixture
def controller():
    return zigzag.ZigZag(PARAMETERS, 0.0)


def test_the_nozzle_waits_for_the_start(controller):
    assert nozzle(controller, 4.9, 30) == 0
    assert nozzle(controller, 5.0, 30) == pytest.approx(20)


def test_the_nozzle_reverses_each_time_the_heading_has_changed_enough(controller):
    headings = [30, 39, 40.1, 43, 30, 20.1, 19.9, 17, 39, 40.1]
    asked = [nozzle(controller, 5 + 0.1 * i, heading) for i, heading in enumerate(headings)]
    assert asked == pytest.approx([20, 20, -20, -20, -20, -20, 20, 20, 20, -20])


def test_the_heading_change_is_counted_across_south(controller):
    assert nozzle(controller, 5.0, 175) == pytest.approx(20)
    assert nozzle(controller, 5.1, -179) == pytest.approx(20)
    assert nozzle(controller, 5.2, -174.9) == pytest.approx(-20)
