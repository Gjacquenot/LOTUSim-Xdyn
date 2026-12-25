"""Sway force, yaw and roll moments on the immersed part of a slender hull, for manoeuvring.

The keel line and the water surface give the immersed depth d(x) of each section at each instant,
so the forces follow the hull as it rises on the plane, trims or meets a wave. A section moving
sideways at w = v + r x - p z is given the added mass of a flat plate as deep, next to a free
surface at high speed: a(x) = 2 rho d^2 / pi. Two forces follow from it:

- slender-body theory: going ahead at u, the hull leaves the momentum a w of its transom section
  behind, hence a side force -u a_T w_T there, and the Munk moment -u integral(a w) dx. The
  same integral gives the surge force r integral(a w) dx. This is what makes a transom stern
  keep its course;
- cross-flow drag: each section also meets -rho/2 Cd d w |w|, which is all that is left at rest.

The pressure of that flow is normal to the bottom. On a V section, taken to push halfway between
keel and waterline or chine, its line of action crosses the centre plane d / (2 sin^2(deadrise))
above the keel, well over the centre of gravity: this is what leans a planing hull into a turn.
Above the chine the sides are upright and push at their mid-height.

See J. N. Newman, "Marine hydrodynamics", 1977, chapter 7, and O. M. Faltinsen, "Hydrodynamics
of high-speed marine vehicles", 2005, chapter 10. Neither term can add energy to the hull.

The added mass xdyn integrates with must be given to xdyn: this model adds only what depends on
the velocities: xdyn has no such term for added mass.

xdyn's YAML, under `external forces`:

    - model: grpc
      name: manoeuvring
      url: localhost:9005
      keel line in body frame:            # from the transom forwards, z down
          x: {values: [-3.5, 2.5, 4.5, 5.5, 6.5], unit: m}
          z: {values: [0.7, 0.7, 0.55, 0.42, 0.1], unit: m}
      beam: {value: 2.5, unit: m}         # at the chine
      deadrise: {value: 18, unit: deg}
      cross-flow drag coefficient: 1.0
      water density: {value: 1025, unit: kg/m^3}

Nothing here is fitted to tests of a planing hull: compare turning circles and the heel in them with
trials, and tune the drag coefficient. The added mass and drag of a section are those of a plate:
deadrise and chines only set the height the force acts at. Going astern, only the cross-flow drag acts. Velocities are over ground: currents and the orbital
velocity of waves are left out.

Serve it with `uv run python examples/force/hull_manoeuvring.py`, from xdyn_grpc/.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from xdyn_grpc.forces import force

PORT = 9005
SECTIONS = 100  # along the keel line


@dataclass(frozen=True)
class Hull:
    """The keel line, aft to fore in the body frame, and coefficients, in SI units."""

    keel_x: np.ndarray
    keel_z: np.ndarray
    beam: float
    deadrise: float
    drag_coefficient: float
    rho: float

    @property
    def keel(self) -> np.ndarray:
        """One point of the keel line per row."""
        return np.column_stack([self.keel_x, np.zeros_like(self.keel_x), self.keel_z])


def parse_hull(parameters: str) -> Hull:
    """Read the YAML xdyn forwards: the whole entry of this model."""
    node = yaml.safe_load(parameters)

    def values(key: str) -> np.ndarray:
        entry = node["keel line in body frame"][key]
        if entry["unit"] != "m":
            raise ValueError(f"expected values in m, got {entry['unit']}")
        return np.array(entry["values"], dtype=float)

    def quantity(key: str, unit: str) -> float:
        if node[key]["unit"] != unit:
            raise ValueError(f"expected a value in {unit}, got {node[key]['unit']}")
        return float(node[key]["value"])

    hull = Hull(
        keel_x=values("x"),
        keel_z=values("z"),
        beam=quantity("beam", "m"),
        deadrise=math.radians(quantity("deadrise", "deg")),
        drag_coefficient=float(node["cross-flow drag coefficient"]),
        rho=quantity("water density", "kg/m^3"),
    )
    if len(hull.keel_x) != len(hull.keel_z) or len(hull.keel_x) < 2:
        raise ValueError("the keel line takes at least two points, with as many x as z")
    if np.any(np.diff(hull.keel_x) <= 0):
        raise ValueError("the keel line goes from the transom forwards: x increases")
    if hull.beam <= 0 or not 0 < hull.deadrise < math.pi / 2:
        raise ValueError("the beam is positive, the deadrise between 0 and 90 deg")
    if hull.drag_coefficient < 0:
        raise ValueError("the cross-flow drag coefficient is positive or 0")
    return hull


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


def height_of_action(hull: Hull, draft: np.ndarray) -> np.ndarray:
    """Return the height above the keel at which the side force of each section acts."""
    chine = hull.beam / 2 * math.tan(hull.deadrise)
    bottom = np.minimum(draft, chine)
    sides = draft - bottom
    moment = bottom * bottom / (2 * math.sin(hull.deadrise) ** 2) + sides * (chine + sides / 2)
    return np.divide(moment, draft, out=np.zeros_like(draft), where=draft > 0)


def manoeuvring_wrench(
    hull: Hull, velocity: np.ndarray, rates: np.ndarray, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return the force and the moment at the body origin, in the body frame, and observations.

    `depth` is that of each point of the keel line under the water, negative above it.
    """
    x = np.linspace(hull.keel_x[0], hull.keel_x[-1], SECTIONS)
    draft = np.maximum(np.interp(x, hull.keel_x, depth), 0.0)
    # Where the line of action crosses the centre plane: the flow normal to the bottom is that of
    # this point, whatever the motion, so the drag stays dissipative.
    z = np.interp(x, hull.keel_x, hull.keel_z) - height_of_action(hull, draft)
    u, v, r, p = velocity[0], velocity[1], rates[2], rates[0]
    sideways = v + r * x - p * z
    added_mass = 2 / math.pi * hull.rho * draft**2

    drag = -0.5 * hull.rho * hull.drag_coefficient * draft * sideways * np.abs(sideways)
    total = np.array([0.0, np.trapezoid(drag, x), 0.0])
    moment = np.array([np.trapezoid(-z * drag, x), 0.0, np.trapezoid(x * drag, x)])

    if u > 0:
        shed = added_mass[0] * sideways[0]
        momentum = np.trapezoid(added_mass * sideways, x)
        total += [r * momentum, -u * shed, 0.0]
        moment += [z[0] * u * shed, 0.0, -u * (x[0] * shed + momentum)]

    observations = {
        "manoeuvring_sway_force": float(total[1]),
        "manoeuvring_yaw_moment": float(moment[2]),
        "manoeuvring_transom_draft": float(draft[0]),
    }
    return total, moment, observations


class ForceModel(force.AbstractForceModel):
    """The manoeuvring forces, served to xdyn."""

    def __init__(self, parameters: str, body_name: str, _: Any):
        """Initialize from the YAML of the model."""
        self.hull = parse_hull(parameters)
        self.body_name = body_name
        self.water_level = np.zeros(len(self.hull.keel_x))
        # From the body origin to the keel points, in NED, as of the last evaluation.
        self.to_keel = self.hull.keel.copy()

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
            "required_commands": [],
        }

    def required_wave_information(self, t: float, x: float, y: float, _z: float) -> dict[str, Any]:
        """Ask where the water surface is, above the keel line."""
        return {
            "elevations": {
                "x": [x + point[0] for point in self.to_keel],
                "y": [y + point[1] for point in self.to_keel],
                "t": t,
            }
        }

    def force(self, states, _, wave_information, __):
        """Evaluate the model on the current state."""
        if len(wave_information.elevations.z):
            self.water_level = np.array(wave_information.elevations.z)
        rotation = rotation_body_to_ned(states.qr[0], states.qi[0], states.qj[0], states.qk[0])
        self.to_keel = self.hull.keel @ rotation.T
        total, moment, observations = manoeuvring_wrench(
            self.hull,
            np.array([states.u[0], states.v[0], states.w[0]]),
            np.array([states.p[0], states.q[0], states.r[0]]),
            states.z[0] + self.to_keel[:, 2] - self.water_level,
        )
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
