"""The steering of a zig-zag manoeuvre.

After `start`, the nozzle is put over by `nozzle angle` to starboard. It is reversed when the
heading has changed by `heading change` that way, reversed again when it has changed by as much to
the other side, and so on. The usual tests are 10/10 and 20/20: both angles equal.

xdyn's YAML:

    controllers:
      - type: grpc
        name: zig-zag
        url: localhost:9006
        dt: 0.05
        command: water jet(nozzle)          # in rad, positive to turn to starboard
        nozzle angle: {value: 10, unit: deg}
        heading change: {value: 10, unit: deg}
        start: {value: 10, unit: s}         # straight ahead until then

A server holds one controller: simulations run side by side each need their own, on another port.

Serve it with `uv run python examples/controller/zigzag.py [PORT]`, from xdyn_grpc/.
"""

import math
import sys

import yaml

from xdyn_grpc.controllers.controller import AbstractControllerModel, StatesEuler, serve

PORT = 9006


def _quantity(node: dict, unit: str) -> float:
    if node["unit"] != unit:
        raise ValueError(f"expected a value in {unit}, got {node['unit']}")
    return float(node["value"])


class ZigZag(AbstractControllerModel):
    """Reverse the steering each time the heading has changed enough."""

    def __init__(self, parameters: str, t0: float):
        """Initialize from the YAML of the controller."""
        node = yaml.safe_load(parameters)
        super().__init__(t0, float(node["dt"]))
        self.command = node["command"]
        self.angle = math.radians(_quantity(node["nozzle angle"], "deg"))
        self.change = math.radians(_quantity(node["heading change"], "deg"))
        self.start = _quantity(node["start"], "s")
        self.initial_heading: float | None = None
        self.side = 1.0

    def get_angle_representation(self) -> str:
        """Ask for Euler angles: the heading is all this needs."""
        return "EULER_321"

    def get_command_names(self) -> list[str]:
        """Return the command steered."""
        return [self.command]

    def get_setpoint_names(self) -> list[str]:
        """Take no setpoint from xdyn."""
        return []

    def get_commands_euler_321(
        self, states: StatesEuler, dstates_dt: StatesEuler, setpoints: list[float]
    ) -> dict[str, float]:
        """Return the nozzle angle for the current heading."""
        if states.t < self.start - self.dt / 2:
            return {self.command: 0.0}
        if self.initial_heading is None:
            self.initial_heading = states.psi
        turned = math.remainder(states.psi - self.initial_heading, math.tau)
        if self.side * turned >= self.change:
            self.side = -self.side
        return {self.command: self.side * self.angle}


if __name__ == "__main__":
    serve(ZigZag, int(sys.argv[1]) if len(sys.argv) > 1 else PORT)
