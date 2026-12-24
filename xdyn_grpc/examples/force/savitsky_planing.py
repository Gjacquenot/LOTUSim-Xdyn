"""Calm-water planing forces of a prismatic hard-chine hull, after D. Savitsky,
"Hydrodynamic design of planing hulls", Marine Technology, vol. 1, no. 1, 1964.

The method is a fit to steady towing-tank data. Calling it at each time step is quasi-steady:
it gives running trim, sinkage and resistance, not slamming or the response to waves.
Savitsky gives no pitch damping, and without it the model porpoises at any speed worth planing
at. It is taken from the momentum shed at the transom, as in O. M. Faltinsen, "Hydrodynamics
of high-speed marine vehicles", 2005, section 9.4.1.

xdyn's YAML, under `external forces`:

    - model: grpc
      name: planing
      url: localhost:9002
      beam: {value: 2.5, unit: m}                 # at the chine
      deadrise: {value: 18, unit: deg}
      transom keel point in body frame:
          x: {value: -3.5, unit: m}
          y: {value: 0, unit: m}
          z: {value: 0.7, unit: m}
      keel inclination: {value: 0, unit: deg}     # to the body x axis, positive bow up
      maximum wetted length: {value: 10, unit: m}
      lift: dynamic                               # `total` if nothing else computes buoyancy
      speed fade in: [0.6, 1.0]                   # beam Froude numbers
      roughness allowance: 0.0004                 # added to the ITTC-57 friction coefficient
      water density: {value: 1025, unit: kg/m^3}  # a gRPC model cannot read the environment,
      kinematic viscosity: {value: 1.18e-6, unit: m^2/s}   # so repeat xdyn's constants here
      gravity: {value: 9.81, unit: m/s^2}

With `lift: dynamic`, keep a hydrostatic model in xdyn: only the speed-dependent part of the
lift is added, and the drag is that of the dynamic lift alone, plus friction: less than Savitsky's
resistance, by what tools/capytaine_seakeeping.py measures and adds as a resistance curve. With
`lift: total` the drag is complete, so add no resistance curve for it.

The hull is symmetric and runs straight: there is no sway force, roll or yaw moment, so a boat
that is free to turn also needs a manoeuvring model, such as that of hull_manoeuvring.py.

Serve it with `uv run python examples/force/savitsky_planing.py`, from xdyn_grpc/.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from xdyn_grpc.forces import force

LOGGER = logging.getLogger("savitsky")

# Range of the data the fit comes from.
TRIM_RANGE_DEG = (2.0, 15.0)
MAX_LAMBDA = 4.0
MAX_BEAM_FROUDE = 13.0
LEVEL_TRIM = math.radians(0.1)


@dataclass(frozen=True)
class Hull:
    """Parameters of the planing surface, in SI units and radians."""

    beam: float
    deadrise: float
    transom: np.ndarray
    keel_inclination: float
    max_wetted_length: float
    total_lift: bool
    fade: tuple[float, float]
    roughness: float
    rho: float
    nu: float
    g: float

    @property
    def keel_direction(self) -> np.ndarray:
        """Unit vector along the keel towards the bow, in the body frame (z down)."""
        return np.array([math.cos(self.keel_inclination), 0.0, -math.sin(self.keel_inclination)])

    @property
    def keel_normal(self) -> np.ndarray:
        """Unit vector normal to the keel, pointing up, in the body frame (z down)."""
        return np.array([-math.sin(self.keel_inclination), 0.0, -math.cos(self.keel_inclination)])


def _quantity(node: dict, unit: str) -> float:
    if node["unit"] != unit:
        raise ValueError(f"expected a value in {unit}, got {node['unit']}")
    return float(node["value"])


def parse_hull(parameters: str) -> Hull:
    """Read the YAML xdyn forwards: the whole entry of this model."""
    node = yaml.safe_load(parameters)
    lift = node.get("lift", "dynamic")
    if not 0 < _quantity(node["deadrise"], "deg") < 45:
        raise ValueError("'deadrise' lies between 0 and 45 deg, both excluded")
    if lift not in ("dynamic", "total"):
        raise ValueError(f"'lift' is 'dynamic' or 'total', not '{lift}'")
    point = node["transom keel point in body frame"]
    low, high = node.get("speed fade in", [0.6, 1.0])
    if not 0 <= low < high:
        raise ValueError("'speed fade in' needs two increasing beam Froude numbers")
    return Hull(
        beam=_quantity(node["beam"], "m"),
        deadrise=math.radians(_quantity(node["deadrise"], "deg")),
        transom=np.array([_quantity(point[axis], "m") for axis in "xyz"]),
        keel_inclination=math.radians(_quantity(node["keel inclination"], "deg")),
        max_wetted_length=_quantity(node["maximum wetted length"], "m"),
        total_lift=lift == "total",
        fade=(float(low), float(high)),
        roughness=float(node.get("roughness allowance", 0.0004)),
        rho=_quantity(node["water density"], "kg/m^3"),
        nu=_quantity(node["kinematic viscosity"], "m^2/s"),
        g=_quantity(node["gravity"], "m/s^2"),
    )


def mean_wetted_length_to_beam(hull: Hull, draft: float, trim: float) -> float:
    """Return lambda from the draft of the keel at the transom and the trim of the keel."""
    if draft <= 0:
        return 0.0
    keel = draft / math.sin(trim)
    chine = max(keel - hull.beam * math.tan(hull.deadrise) / (math.pi * math.tan(trim)), 0.0)
    # The hull's length caps each one: the chines stay wet when the keel length exceeds it.
    return (min(keel, hull.max_wetted_length) + min(chine, hull.max_wetted_length)) / (
        2 * hull.beam
    )


def lift_coefficient(
    hull: Hull, trim: float, lam: float, froude: float, planing_trim: float
) -> float:
    """Return C_L, so that the lift is C_L * rho/2 * V^2 * beam^2.

    `trim` sets the buoyant term, which only `total` lift has, and `planing_trim` the dynamic one.
    The two differ when the hull has a vertical velocity.
    """
    flat = math.degrees(planing_trim) ** 1.1 * 0.012 * math.sqrt(lam)
    if hull.total_lift:
        flat += math.degrees(trim) ** 1.1 * 0.0055 * lam**2.5 / froude**2
    return max(flat - 0.0065 * math.degrees(hull.deadrise) * flat**0.6, 0.0)


def pressure_centre(hull: Hull, lam: float, froude: float) -> float:
    """Return the distance from the transom, along the keel, at which the lift acts."""
    if not hull.total_lift:
        return 0.75 * lam * hull.beam
    return lam * hull.beam * (0.75 - 1 / (5.21 * (froude / lam) ** 2 + 2.39))


def friction(hull: Hull, speed: float, trim: float, lam: float) -> float:
    """Return the viscous drag of the wetted bottom, along the keel."""
    dynamic = 0.012 * math.degrees(trim) ** 1.1 * math.sqrt(lam)
    slowing = (dynamic - 0.0065 * math.degrees(hull.deadrise) * dynamic**0.6) / (
        lam * math.cos(trim)
    )
    bottom_speed = speed * math.sqrt(max(1 - slowing, 0.0))
    # ITTC-57 diverges as the Reynolds number approaches 100, far below any planing hull.
    reynolds = max(bottom_speed * lam * hull.beam / hull.nu, 1e5)
    coefficient = 0.075 / (math.log10(reynolds) - 2) ** 2 + hull.roughness
    area = lam * hull.beam**2 / math.cos(hull.deadrise)
    return 0.5 * hull.rho * bottom_speed**2 * area * coefficient


def transom_added_mass(hull: Hull, draft: float) -> float:
    """Return the heave added mass per unit length of the transom section (Faltinsen, eq. 9.63)."""
    beta = hull.deadrise
    b = beta / math.pi
    gammas = math.gamma(1.5 - b) / (math.gamma(1 - b) ** 2 * math.gamma(0.5 + b))
    k = (math.pi / math.sin(beta) * gammas - 1) / math.tan(beta)
    # The water piles up to pi/2 of the draft (Wagner), until it reaches the chines.
    wetted = min(math.pi / 2 * max(draft, 0.0), 0.5 * hull.beam * math.tan(beta))
    return hull.rho * wetted**2 * k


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


def planing_wrench(
    hull: Hull,
    rotation: np.ndarray,
    z: float,
    velocity: np.ndarray,
    rates: np.ndarray,
    water_level: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return the force and the moment at the body origin, in the body frame, and observations.

    `velocity` and `rates` are in the body frame, relative to the water. `z` and `water_level`
    are NED, hence positive downwards.
    """
    keel = hull.keel_direction
    keel_ned = rotation @ keel
    trim = math.asin(max(-1.0, min(1.0, -keel_ned[2])))
    heading = keel_ned[:2] / np.linalg.norm(keel_ned[:2])
    speed = float((rotation @ velocity)[:2] @ heading)
    froude = speed / math.sqrt(hull.g * hull.beam)
    draft = z + float((rotation @ hull.transom)[2]) - water_level

    low, high = hull.fade
    ramp = min(max((froude - low) / (high - low), 0.0), 1.0)
    weight = ramp * ramp * (3 - 2 * ramp)

    highest = math.radians(TRIM_RANGE_DEG[1])
    # A level or bow-down keel has no intersection with the water ahead of the transom.
    lam = mean_wetted_length_to_beam(hull, draft, min(max(trim, LEVEL_TRIM), highest))
    observations = {
        "planing_trim": math.degrees(trim),
        "planing_draft": draft,
        "planing_lambda": lam,
        "planing_beam_froude": froude,
        "planing_lift": 0.0,
        "planing_drag": 0.0,
    }
    if weight == 0 or lam == 0:
        return np.zeros(3), np.zeros(3), observations

    # Moving down raises the angle at which the bottom meets the water: this damps heave and pitch.
    reference = hull.transom + 0.75 * lam * hull.beam * keel
    sinking = float((rotation @ (velocity + np.cross(rates, reference)))[2])
    planing_trim = min(max(trim + math.atan2(sinking, speed), 0.0), highest)
    static_trim = min(max(trim, 0.0), highest)

    lift = weight * lift_coefficient(hull, static_trim, lam, froude, planing_trim)
    lift *= 0.5 * hull.rho * speed**2 * hull.beam**2
    pressure = lift / math.cos(static_trim) * hull.keel_normal
    pressure_point = hull.transom + pressure_centre(hull, lam, froude) * keel

    viscous_drag = weight * friction(hull, speed, static_trim, lam)
    viscous = -viscous_drag * keel
    # Friction acts half way up the deadrise, between the keel and the chine.
    viscous_point = pressure_point + hull.beam * math.tan(hull.deadrise) / 4 * hull.keel_normal

    # What rotation adds to the sinking of the transom, relative to the point sampled above.
    swing = float((rotation @ np.cross(rates, hull.transom - reference))[2])
    shed = weight * speed * transom_added_mass(hull, draft) * swing * hull.keel_normal

    total = pressure + viscous + shed
    moment = np.cross(pressure_point, pressure) + np.cross(viscous_point, viscous)
    moment += np.cross(hull.transom, shed)
    observations["planing_lift"] = lift
    observations["planing_drag"] = lift * math.tan(static_trim) + viscous_drag * math.cos(
        static_trim
    )
    return total, moment, observations


class ForceModel(force.AbstractForceModel):
    """Savitsky's planing forces, served to xdyn."""

    def __init__(self, parameters: str, body_name: str, _: Any):
        """Initialize from the YAML of the model."""
        self.hull = parse_hull(parameters)
        self.body_name = body_name
        self.water_level = 0.0
        self.warned: set[str] = set()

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
        """Ask where the water surface is, below the body origin."""
        return {"elevations": {"x": [x], "y": [y], "t": t}}

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            LOGGER.warning(message)

    def _check_range(self, observations: dict[str, float]) -> None:
        if (
            observations["planing_lift"] == 0
            or observations["planing_beam_froude"] < self.hull.fade[1]
        ):
            return
        low, high = TRIM_RANGE_DEG
        if not low <= observations["planing_trim"] <= high:
            self._warn_once(
                "trim", f"trim {observations['planing_trim']:.1f} deg is outside {TRIM_RANGE_DEG}"
            )
        if observations["planing_lambda"] > MAX_LAMBDA:
            self._warn_once(
                "lambda", f"lambda {observations['planing_lambda']:.1f} exceeds {MAX_LAMBDA}"
            )
        if observations["planing_beam_froude"] > MAX_BEAM_FROUDE:
            self._warn_once("froude", f"beam Froude number exceeds {MAX_BEAM_FROUDE}")

    def force(self, states, _, wave_information, __):
        """Evaluate the model on the current state."""
        if len(wave_information.elevations.z):
            self.water_level = wave_information.elevations.z[0]
        total, moment, observations = planing_wrench(
            self.hull,
            rotation_body_to_ned(states.qr[0], states.qi[0], states.qj[0], states.qk[0]),
            states.z[0],
            np.array([states.u[0], states.v[0], states.w[0]]),
            np.array([states.p[0], states.q[0], states.r[0]]),
            self.water_level,
        )
        self._check_range(observations)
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
    force.serve(ForceModel)
