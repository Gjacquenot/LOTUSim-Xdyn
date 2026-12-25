"""A steerable water jet, from the momentum it gives the water.

The impeller follows a straight head-flow curve with the affinity laws of a pump:
g H = head * (n D)^2 - slope * Q n / D, with n in revolutions per second and D the inlet
diameter. The flow Q is what that head drives from the inflow speed to the jet speed Q / A_nozzle:

    g H = (1 + nozzle loss) V_jet^2 / 2 - (1 - inlet loss) V_in^2 / 2

The hull gets rho Q V_jet against the deflected jet, at the nozzle, and gives the water it takes
in the velocity of the hull: rho Q V_in against its x axis and rho Q times the intake's sway
velocity against its y axis, at the intake. See J. S. Carlton, "Marine propellers and propulsion", chapter 16.

Commands: `rpm`, the shaft speed in rad/s as for xdyn's propellers, and `nozzle`, the deflection
in rad, positive to turn the craft to starboard. Both are clipped to what the jet can do. With a
cruise point, `rpm` is added to the shaft speed that gives that thrust at that speed.

The shaft follows its command as a first-order lag, and the nozzle swings no faster than its
steering gear lets it. Both start where they are first commanded.

xdyn's YAML, under `external forces`:

    - model: grpc
      name: water jet
      url: localhost:9004
      inlet diameter: {value: 0.30, unit: m}
      nozzle diameter: {value: 0.18, unit: m}
      pump head coefficient: 4.0          # g H / (n D)^2 with no flow
      pump head slope: 2.5                # what it loses per unit of Q / (n D^3)
      pump efficiency: 0.85
      wake fraction: 0.05
      inlet loss: 0.2                     # share of the inflow's velocity head
      nozzle loss: 0.02                   # share of the jet's velocity head
      maximum shaft speed: {value: 260, unit: rad/s}
      maximum nozzle angle: {value: 27, unit: deg}
      engine time constant: {value: 1.0, unit: s}    # optional: none or 0 is instant
      nozzle rate: {value: 25, unit: deg/s}          # optional: none is instant
      cruise point:                       # optional: what a zero `rpm` command gives, so that
          speed: {value: 10.29, unit: m/s}   # a speed controller starts from it
          thrust: {value: 6080, unit: N}
      intake position in body frame:
          x: {value: -2.7, unit: m}
          y: {value: 0, unit: m}
          z: {value: 0.7, unit: m}
      nozzle position in body frame:
          x: {value: -3.5, unit: m}
          y: {value: 0, unit: m}
          z: {value: 0.5, unit: m}
      water density: {value: 1025, unit: kg/m^3}

Out of the water, the intake draws air: thrust and power fade out as its depth falls from 0.1 m to
nothing. The pump's coefficients are not those of a product: take them from the maker's curves.
There is no cavitation limit and no engine torque: the lag is the same at any load, and the shaft
does not race when the pump draws air.

Serve it with `uv run python examples/force/water_jet.py`, from xdyn_grpc/.
"""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import yaml

from xdyn_grpc.forces import force

PORT = 9004
SUBMERGED = 0.1  # m of water over the intake for the pump to stay primed


@dataclass(frozen=True)
class WaterJet:
    """Parameters of the jet, in SI units and radians."""

    inlet_diameter: float
    nozzle_diameter: float
    head: float
    slope: float
    efficiency: float
    wake_fraction: float
    inlet_loss: float
    nozzle_loss: float
    max_shaft_speed: float
    max_nozzle_angle: float
    intake: np.ndarray
    nozzle: np.ndarray
    rho: float
    idle_shaft_speed: float = 0.0
    engine_time_constant: float = 0.0
    nozzle_rate: float = math.inf

    @property
    def nozzle_area(self) -> float:
        return math.pi * self.nozzle_diameter**2 / 4


def _quantity(node: dict, unit: str) -> float:
    if node["unit"] != unit:
        raise ValueError(f"expected a value in {unit}, got {node['unit']}")
    return float(node["value"])


def shaft_speed_for(jet: WaterJet, speed: float, thrust: float) -> float:
    """Return the shaft speed, in rad/s, giving `thrust` straight ahead at `speed`."""
    inflow = (1 - jet.wake_fraction) * speed
    low, high = 0.0, jet.max_shaft_speed
    for _ in range(60):
        middle = (low + high) / 2
        flow = flow_rate(jet, middle, inflow)
        if jet.rho * flow * (flow / jet.nozzle_area - inflow) < thrust:
            low = middle
        else:
            high = middle
    return high


def parse_jet(parameters: str) -> WaterJet:
    """Read the YAML xdyn forwards: the whole entry of this model."""
    node = yaml.safe_load(parameters)

    def point(key: str) -> np.ndarray:
        return np.array([_quantity(node[key][axis], "m") for axis in "xyz"])

    jet = WaterJet(
        inlet_diameter=_quantity(node["inlet diameter"], "m"),
        nozzle_diameter=_quantity(node["nozzle diameter"], "m"),
        head=float(node["pump head coefficient"]),
        slope=float(node["pump head slope"]),
        efficiency=float(node["pump efficiency"]),
        wake_fraction=float(node.get("wake fraction", 0.0)),
        inlet_loss=float(node.get("inlet loss", 0.0)),
        nozzle_loss=float(node.get("nozzle loss", 0.0)),
        max_shaft_speed=_quantity(node["maximum shaft speed"], "rad/s"),
        max_nozzle_angle=math.radians(_quantity(node["maximum nozzle angle"], "deg")),
        intake=point("intake position in body frame"),
        nozzle=point("nozzle position in body frame"),
        rho=_quantity(node["water density"], "kg/m^3"),
        engine_time_constant=_quantity(
            node.get("engine time constant", {"value": 0, "unit": "s"}), "s"
        ),
        nozzle_rate=math.radians(_quantity(node["nozzle rate"], "deg/s"))
        if "nozzle rate" in node
        else math.inf,
    )
    if min(jet.inlet_diameter, jet.nozzle_diameter, jet.head, jet.efficiency) <= 0:
        raise ValueError("the diameters, the head coefficient and the efficiency are positive")
    if jet.slope < 0 or jet.nozzle_loss < 0 or not 0 <= jet.inlet_loss <= 1:
        raise ValueError("the head slope and losses are positive, the inlet loss at most 1")
    if jet.engine_time_constant < 0 or jet.nozzle_rate <= 0:
        raise ValueError("the engine time constant is positive or 0, the nozzle rate positive")
    if "cruise point" not in node:
        return jet
    cruise = node["cruise point"]
    speed, thrust = _quantity(cruise["speed"], "m/s"), _quantity(cruise["thrust"], "N")
    return replace(jet, idle_shaft_speed=shaft_speed_for(jet, speed, thrust))


def flow_rate(jet: WaterJet, shaft_speed: float, inflow: float) -> float:
    """Return Q in m^3/s for a shaft speed in rad/s and an inflow speed in m/s."""
    n, d = shaft_speed / (2 * math.pi), jet.inlet_diameter
    # a Q^2 + b Q - c = 0, the pump's head on one side and the duct's on the other
    a = (1 + jet.nozzle_loss) / (2 * jet.nozzle_area**2)
    b = jet.slope * n / d
    c = jet.head * (n * d) ** 2 + (1 - jet.inlet_loss) * inflow**2 / 2
    return (-b + math.sqrt(b * b + 4 * a * c)) / (2 * a)


def rotation_body_to_ned(qr: float, qi: float, qj: float, qk: float) -> np.ndarray:
    """Return the rotation matrix of xdyn's state quaternion."""
    q = np.array([qr, qi, qj, qk])
    a, b, c, d = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)],
        ]
    )


def priming(depth: float) -> float:
    """Return the share of its flow a pump keeps with its intake `depth` metres under water."""
    share = min(max(depth / SUBMERGED, 0.0), 1.0)
    return share * share * (3 - 2 * share)


def demand(jet: WaterJet, rpm: float, nozzle: float) -> tuple[float, float]:
    """Return the shaft speed and the nozzle angle the commands ask for, within the jet's limits."""
    return (
        min(max(jet.idle_shaft_speed + rpm, 0.0), jet.max_shaft_speed),
        min(max(nozzle, -jet.max_nozzle_angle), jet.max_nozzle_angle),
    )


class Actuators:
    """Where the shaft and the nozzle are, behind what they are asked for.

    xdyn calls a force model at the intermediate times of its solver, some of them twice, and an
    adaptive solver goes back after rejecting a step. So each call starts from the last one
    strictly earlier than it, with the demand made then, and forgets the later ones.
    """

    def __init__(self, jet: WaterJet):
        self.jet = jet
        self.past: list[tuple[float, float, float, float, float]] = []

    def at(self, t: float, shaft_demand: float, nozzle_demand: float) -> tuple[float, float]:
        """Return the shaft speed and the nozzle angle at `t`, given what is asked from then on."""
        while self.past and self.past[-1][0] >= t:
            self.past.pop()
        shaft, nozzle = shaft_demand, nozzle_demand
        if self.past:
            before, was_shaft, was_nozzle, shaft_target, nozzle_target = self.past[-1]
            lag, reach = self.jet.engine_time_constant, self.jet.nozzle_rate * (t - before)
            if lag > 0:
                shaft = shaft_target + (was_shaft - shaft_target) * math.exp((before - t) / lag)
            if math.isfinite(reach):
                nozzle = was_nozzle + min(max(nozzle_target - was_nozzle, -reach), reach)
        self.past.append((t, shaft, nozzle, shaft_demand, nozzle_demand))
        del self.past[:-8]
        return shaft, nozzle


def jet_wrench(
    jet: WaterJet,
    velocity: np.ndarray,
    rates: np.ndarray,
    rpm: float,
    nozzle: float,
    primed: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return the force and the moment at the body origin, in the body frame, and observations.

    `velocity` and `rates` are in the body frame, relative to the water. `rpm` and `nozzle` are
    where the shaft and the nozzle are, as commands.
    """
    shaft_speed, angle = demand(jet, rpm, nozzle)
    at_intake = velocity + np.cross(rates, jet.intake)
    inflow = max((1 - jet.wake_fraction) * float(at_intake[0]), 0.0)
    flow = flow_rate(jet, shaft_speed, inflow)
    speed = flow / jet.nozzle_area

    # Turning to starboard takes a force to port on the stern, hence a jet thrown to starboard.
    exit_force = jet.rho * flow * speed * np.array([math.cos(angle), -math.sin(angle), 0.0])
    intake_force = -jet.rho * flow * np.array([inflow, float(at_intake[1]), 0.0])
    total = primed * (exit_force + intake_force)
    moment = primed * (np.cross(jet.nozzle, exit_force) + np.cross(jet.intake, intake_force))

    n, d = shaft_speed / (2 * math.pi), jet.inlet_diameter
    head = jet.head * (n * d) ** 2 - jet.slope * flow * n / d
    observations = {
        "jet_thrust": float(total[0]),
        "jet_flow": primed * flow,
        "jet_power": primed * jet.rho * flow * max(head, 0.0) / jet.efficiency,
        "jet_shaft_speed": shaft_speed,
        "jet_nozzle_angle": math.degrees(angle),
    }
    return total, moment, observations


class ForceModel(force.AbstractForceModel):
    """The water jet, served to xdyn."""

    def __init__(self, parameters: str, body_name: str, _: Any):
        """Initialize from the YAML of the model."""
        self.jet = parse_jet(parameters)
        self.body_name = body_name
        self.water_level = 0.0
        # From the body origin to the intake, in NED, as of the last evaluation.
        self.to_intake = self.jet.intake.copy()
        self.actuators = Actuators(self.jet)

    def get_parameters(self) -> dict[str, Any]:
        """Apply the wrench at the body origin, in the body frame."""
        return {
            "max_history_length": 0,
            "needs_wave_outputs": True,
            "frame": self.body_name,
            "x": 0,
            "y": 0,
            "z": 0,
            "phi": 0,
            "theta": 0,
            "psi": 0,
            "required_commands": ["rpm", "nozzle"],
        }

    def required_wave_information(self, t: float, x: float, y: float, _z: float) -> dict[str, Any]:
        """Ask where the water surface is, above the intake."""
        above = self.to_intake
        return {"elevations": {"x": [x + above[0]], "y": [y + above[1]], "t": t}}

    def force(self, states, commands, wave_information, _filtered_states):
        """Evaluate the model on the current state."""
        if len(wave_information.elevations.z):
            self.water_level = wave_information.elevations.z[0]
        rotation = rotation_body_to_ned(states.qr[0], states.qi[0], states.qj[0], states.qk[0])
        self.to_intake = rotation @ self.jet.intake
        depth = states.z[0] + float(self.to_intake[2]) - self.water_level
        shaft_demand, nozzle_demand = demand(self.jet, commands["rpm"], commands["nozzle"])
        shaft, angle = self.actuators.at(states.t[0], shaft_demand, nozzle_demand)
        total, moment, observations = jet_wrench(
            self.jet,
            np.array([states.u[0], states.v[0], states.w[0]]),
            np.array([states.p[0], states.q[0], states.r[0]]),
            shaft - self.jet.idle_shaft_speed,
            angle,
            priming(depth),
        )
        observations["jet_intake_depth"] = depth
        observations["jet_shaft_demand"] = shaft_demand
        observations["jet_nozzle_demand"] = math.degrees(nozzle_demand)
        return {
            "Fx": total[0],
            "Fy": total[1],
            "Fz": total[2],
            "Mx": moment[0],
            "My": moment[1],
            "Mz": moment[2],
            "extra_observations": observations,
        }


if __name__ == "__main__":
    force.serve(ForceModel, PORT)
