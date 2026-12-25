#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["capytaine>=3,<4", "matplotlib>=3.8", "numpy"]
# ///
"""Make a zero-speed seakeeping simulation for xdyn from a hull mesh, with Capytaine.

    uv run --script tools/capytaine_seakeeping.py OUTDIR
    uv run --script tools/capytaine_seakeeping.py OUTDIR --xdyn build/x86_64-linux-gnu/bin/xdyn --check

It floats the hull at its equilibrium, solves radiation and diffraction, and writes:

- hull.stl, the input mesh cut into smaller triangles;
- hull.hdb, added mass, radiation damping and wave forces in the AQUA+ format xdyn reads;
- sea_state.yml, heading north in sea state 2 (JONSWAP, Hs 0.3 m, Tp 4 s);
- heading_keeping_ss2.yml and heading_keeping_ss3.yml, a heading controller holding 90 deg in
  waves travelling towards -45 deg, in sea state 2 and in sea state 3 (Hs 0.88 m, Tp 5 s);
- thrust_<speed>kn_<sea>.yml, with --xdyn only: the same heading and waves, under way at 10, 20
  and 30 knots in calm water, sea state 2 and sea state 3, with the Savitsky planing model of
  xdyn_grpc/examples/force/savitsky_planing.py and a constant thrust;
- jet_<speed>kn_<sea>.yml, with --xdyn only: the same runs with the water jet of
  xdyn_grpc/examples/force/water_jet.py in place of the constant thrust. A PID controller on the
  surge speed drives its shaft, and one on the heading its nozzle;
- turn_<speed>kn_<nozzle>deg.yml, with --xdyn only: turning circles in calm water, the shaft held
  at the speed it takes to go straight and the nozzle put over after 10 s, at 10 and 27 deg
  (--turns);
- zigzag_<speed>kn_<nozzle>deg.yml, with --xdyn only: zig-zags in calm water, 10/10 and 20/20
  (--zigzags): the nozzle is reversed each time the heading has changed by as much as its own
  angle, by the gRPC controller of xdyn_grpc/examples/controller/zigzag.py. 60 s are enough.

Every run under way also has the sway force, yaw and roll moments of
xdyn_grpc/examples/force/hull_manoeuvring.py, along the keel line read from the mesh.

With --xdyn it also runs the simulations, summarises the motions and writes summary.csv for the
constant-thrust runs, jet_summary.csv for the water jet's, turn_summary.csv for the turns and
zigzag_summary.csv for the zig-zags, and draws the latter in zigzags.png: heading and nozzle angle
against time, a panel for each speed and angle.
--runs picks some of them by name, such as 'jet_20kn_*'. With --check it first runs single regular
waves and compares xdyn with the frequency-domain solution of the same data, which is how to tell
that nothing was lost in the conversion for a new hull.

The planing model, adding only the dynamic lift to the buoyancy of the mesh, has less drag than
Savitsky's method does. To make it up, the hull is towed in calm water at a range of speeds,
once as simulated (tow_<speed>kn.yml) and once with Savitsky's full method and no mesh buoyancy
(savitsky_<speed>kn.yml). The difference in the force holding the surge velocity, plus an air
drag, goes into the simulations as a resistance curve (drag.csv). The thrust of each speed is
what it takes to tow the hull with that curve, so in calm water it is Savitsky's resistance plus
the air drag. In waves it stays the same, while the curve of a sea state also has the added
resistance of Savitsky and Brown (1976), so the speed is free to drop. The planing runs need
the Python package of xdyn_grpc with its stubs generated (mise run grpc:stubs); the script
starts and stops the model servers itself, on ports 9002, 9004 and 9005, and one per zig-zag from
9006. --speeds with no value leaves them out.

The defaults are the 10 m hull of test_data/tutorials/planing_usv.stl. The input mesh follows
xdyn: x forward, y to starboard, z down, in metres, closed, with normals pointing outwards.

Conventions. Capytaine and the .hdb file share one frame (z up, y to port), and xdyn's parser
turns it into its own. A heading is the direction the waves travel towards, seen from the hull:
0 deg is a following sea, 180 deg a head sea. Capytaine works in level axes, while xdyn applies
coefficients in the body frame, so they are rotated by the trim the hull floats at. xdyn
evaluates a wave force as |H| a sin(k.x - w t + phase_of_the_wave - hdb_phase), which makes
hdb_phase = -arg(X) for Capytaine's complex force X.

Limits. Linear potential flow solved at zero forward speed. Under way, Savitsky's calm-water
forces are added to it, which nothing has validated together: no slamming, the wave orbital
velocities are ignored, and the two may overlap in heave and pitch damping. The drag has no
spray or appendage resistance. The added resistance in waves comes from tests in head seas and
is applied unchanged to any sea from ahead of the beam, on top of whatever mean force xdyn's own
wave models have in surge. Below a wave height of 0.2 beams and a speed of 2 knots/sqrt(ft), it
is scaled linearly to zero. The drag is matched to Savitsky's resistance, not to his running trim, which is higher. Below 10 knots the
resistance curve is a straight line to zero, not a prediction. The air drag area is assumed.
A hull thrown clear of the water may not come back, as radiation and diffraction forces keep
acting on it: the summary stops there.
The manoeuvring forces come from slender-body theory and an assumed cross-flow drag coefficient,
fitted to no trial of this hull. The heel in a turn hangs on where the side force is taken to act
on the V bottom, and past some 30 deg neither planing nor manoeuvring forces mean much: both take
the immersed depth along the keel alone.
The water jet's pump is not a product's, and its shaft lag and steering rate are assumed. The
viscous roll damping is
assumed, not measured, and a soft spring stands in for whatever holds a craft at rest. Radiation
damping is solved up to 9 rad/s, where a small craft still has some: xdyn's memory function
misses that tail, which shows as a few percent of error near the natural periods.
"""

import argparse
import contextlib
import csv
import fnmatch
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import capytaine as cpt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
BODY = "usv"
CONTROLLER = "heading keeping"
KNOT = 1852 / 3600  # m/s
RHO_AIR = 1.225  # kg/m^3
# Where the resistance curve is measured. At 40 knots Savitsky alone diverges.
DRAG_KNOTS = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0)
PORT = 9002  # the one the example server listens on
JET_PORT = 9004
MANOEUVRING_PORT = 9005
CROSS_FLOW_DRAG = 1.0  # of a hard-chine section moving sideways, assumed
TURN_START = 10.0  # s, when the nozzle of a turning circle or a zig-zag is put over
ZIGZAG_PORT = 9006  # the first one: each zig-zag has its controller's server
ZIGZAG_DURATION = 60.0  # s
HEEL_LIMIT = 30.0  # deg, past which a manoeuvre is flagged
PLOT_SPAN = 30.0  # s of each zig-zag drawn, enough for two cycles of the slowest
JET_MAX_SPEED = 260.0  # rad/s
# From z down, y to starboard to z up, y to port, for forces, moments and motions alike.
FLIP = np.diag([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
DOFS = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")
# Dense where a small craft responds, and ascending periods once reversed.
OMEGAS = np.concatenate([np.arange(0.4, 4.0, 0.2), np.arange(4.0, 9.01, 0.4)]).round(3)
HEADINGS = np.arange(0.0, 180.1, 15.0)


# ---------------------------------------------------------------------------- hull geometry


def read_stl(path: Path) -> np.ndarray:
    """Return the triangles of an ASCII STL file, shaped (n, 3, 3)."""
    points = [
        line.split()[1:4]
        for line in path.read_text().splitlines()
        if line.strip().startswith("vertex")
    ]
    if not points or len(points) % 3:
        raise SystemExit(f"{path}: no triangles, is it an ASCII STL?")
    return np.array(points, float).reshape(-1, 3, 3)


def write_stl(path: Path, triangles: np.ndarray) -> None:
    with path.open("w") as f:
        f.write("solid hull\n")
        for a, b, c in triangles:
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            f.write(f"facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n outer loop\n")
            for p in (a, b, c):
                f.write(f"  vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            f.write(" endloop\nendfacet\n")
        f.write("endsolid hull\n")


def refine(triangles: np.ndarray, size: float) -> np.ndarray:
    """Halve the longest edge of each triangle until none exceeds `size`.

    Splitting by edge length alone treats both triangles sharing an edge alike, so the mesh
    stays closed.
    """
    done, todo = [], list(triangles)
    while todo:
        t = todo.pop()
        lengths = [np.linalg.norm(t[(i + 1) % 3] - t[i]) for i in range(3)]
        i = int(np.argmax(lengths))
        if lengths[i] <= size:
            done.append(t)
            continue
        a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
        middle = (a + b) / 2
        todo += [np.array([a, middle, c]), np.array([middle, b, c])]
    return np.array(done)


def clip_below_water(triangles: np.ndarray) -> np.ndarray:
    """Return the part of the surface under z = 0 (z up)."""
    wetted = []
    for t in triangles:
        polygon = []
        for i in range(3):
            p, q = t[i], t[(i + 1) % 3]
            if p[2] <= 0:
                polygon.append(p)
            if (p[2] < 0 < q[2]) or (q[2] < 0 < p[2]):
                polygon.append(p + (q - p) * p[2] / (p[2] - q[2]))
        wetted += [
            np.array([polygon[0], polygon[i], polygon[i + 1]]) for i in range(1, len(polygon) - 1)
        ]
    return np.array(wetted)


def hydrostatics(wetted: np.ndarray) -> dict:
    """Integrate over the wetted surface: displaced volume, buoyancy centre and waterplane.

    Every integrand vanishes on the waterplane or is moved onto the hull by the divergence
    theorem, so no lid is needed. The edge midpoints integrate quadratics exactly.
    """
    normals = np.cross(wetted[:, 1] - wetted[:, 0], wetted[:, 2] - wetted[:, 0]) / 2
    middles = (wetted + np.roll(wetted, -1, axis=1)) / 2
    x, y, z = middles[..., 0], middles[..., 1], middles[..., 2]

    def flux(f):
        return float(np.sum(f.mean(axis=1) * normals[:, 2]))

    volume = flux(z)
    return {
        "volume": volume,
        "xb": flux(x * z) / volume,
        "zb": flux(z * z / 2) / volume,
        "area": -flux(np.ones_like(x)),
        "sx": -flux(x),
        "sy": -flux(y),
        "ixx": -flux(y * y),
        "iyy": -flux(x * x),
    }


def placed(triangles_from_cog: np.ndarray, height: float, trim: float) -> np.ndarray:
    """Put the centre of gravity `height` above the water, bow up by `trim` (z up, y to port)."""
    c, s = np.cos(trim), np.sin(trim)
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return triangles_from_cog @ rotation.T + np.array([0, 0, height])


def keel_line(triangles: np.ndarray, stations: np.ndarray) -> np.ndarray:
    """Return the lowest point of the mesh, z down, in each plane x = station."""
    a = triangles.reshape(-1, 3)
    b = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    low = []
    for x in stations:
        crossing = (np.minimum(a[:, 0], b[:, 0]) <= x) & (x <= np.maximum(a[:, 0], b[:, 0]))
        start, end = a[crossing], b[crossing]
        run = end[:, 0] - start[:, 0]
        along = np.divide(x - start[:, 0], run, out=np.zeros_like(run), where=run != 0)
        z = start[:, 2] + along * (end[:, 2] - start[:, 2])
        # An edge lying in the plane counts with both its ends.
        low.append(max(z.max(), end[run == 0, 2].max(initial=-np.inf)))
    return np.array(low)


def float_hull(triangles_from_cog: np.ndarray, volume: float) -> tuple[float, float]:
    """Return the height of the centre of gravity and the trim at which the hull floats."""

    def residual(q):
        h = hydrostatics(clip_below_water(placed(triangles_from_cog, *q)))
        return np.array([h["volume"] - volume, h["xb"]])

    # Start with the mesh's middle height at the water, level.
    z = triangles_from_cog[..., 2]
    q = np.array([-(z.max() + z.min()) / 2, 0.0])
    for _ in range(60):
        r = residual(q)
        if abs(r[0]) < 1e-6 * volume and abs(r[1]) < 1e-5:
            return float(q[0]), float(q[1])
        step = 1e-5
        jacobian = np.column_stack([(residual(q + e) - r) / step for e in np.eye(2) * step])
        q = q - np.clip(np.linalg.solve(jacobian, r), [-0.1, -0.05], [0.1, 0.05])
    raise SystemExit(
        "no floating equilibrium found: check the mass, the centre of gravity and the mesh"
    )


# ---------------------------------------------------------------------------- hydrodynamics


def solve_hydrodynamics(wetted: np.ndarray, cog_height: float, rho: float, g: float) -> dict:
    vertices = wetted.reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    mesh = cpt.Mesh(vertices=vertices, faces=faces[:, [0, 1, 2, 2]], name=BODY).merged()
    centre = (0.0, 0.0, cog_height)
    # The lid removes the irregular frequencies a surface-piercing hull would otherwise show.
    body = cpt.FloatingBody(
        mesh=mesh,
        lid_mesh=mesh.generate_lid(),
        dofs=cpt.rigid_body_dofs(rotation_center=centre),
        name=BODY,
    )
    solver = cpt.BEMSolver()
    common = {"body": body, "rho": rho, "g": g}

    def matrices(results):
        a, b = np.zeros((6, 6)), np.zeros((6, 6))
        for result in results:
            j = DOFS.index(result.radiating_dof)
            a[:, j] = [result.added_mass[dof] for dof in DOFS]
            b[:, j] = [result.radiation_damping[dof] for dof in DOFS]
        return a, b

    def radiation(omega):
        return matrices(
            solver.solve_all(
                [cpt.RadiationProblem(omega=omega, radiating_dof=d, **common) for d in DOFS],
                progress_bar=False,
            )
        )

    added_mass = np.zeros((len(OMEGAS), 6, 6))
    damping = np.zeros_like(added_mass)
    diffraction = np.zeros((len(OMEGAS), len(HEADINGS), 6), complex)
    froude_krylov = np.zeros_like(diffraction)
    for i, omega in enumerate(OMEGAS):
        print(
            f"\r  solving omega = {omega:4.1f} rad/s ({i + 1}/{len(OMEGAS)})",
            end="",
            file=sys.stderr,
            flush=True,
        )
        added_mass[i], damping[i] = radiation(omega)
        problems = [
            cpt.DiffractionProblem(omega=omega, wave_direction=float(np.radians(b)), **common)
            for b in HEADINGS
        ]
        for j, (problem, result) in enumerate(
            zip(problems, solver.solve_all(problems, progress_bar=False, _check_wavelength=False))
        ):
            diffraction[i, j] = [result.forces[dof] for dof in DOFS]
            fk = cpt.bem.airy_waves.froude_krylov_force(problem)
            froude_krylov[i, j] = [fk[dof] for dof in DOFS]
    print(file=sys.stderr)
    infinite, _ = radiation(np.inf)
    return {
        "added_mass": added_mass,
        "damping": damping,
        "diffraction": diffraction,
        "froude_krylov": froude_krylov,
        "added_mass_infinity": (infinite + infinite.T) / 2,
    }


def write_hdb(path: Path, hydro: dict) -> None:
    periods = 2 * np.pi / OMEGAS
    order = np.argsort(periods)

    def row(values):
        return " ".join(f"{v: .8e}" for v in values)

    lines = ["[SOFT] CAPYTAINE", "[FORWARD_SPEED]  0.00", "[List_calculated_periods]"]
    lines += [f"{periods[i]:.8f}" for i in order]
    lines += [
        "[List_calculated_headings]",
        *(f"{b:.6f}" for b in HEADINGS),
        "[Added_mass_Radiation_Damping]",
    ]
    for name, table in (
        ("ADDED_MASS_LINE", hydro["added_mass"]),
        ("DAMPING_TERM", hydro["damping"]),
    ):
        for k in range(6):
            lines.append(f"[{name}_{k + 1}]")
            lines += [f"{periods[i]:.8f} {row(table[i, k])}" for i in order]
    for section, tag, table in (
        ("DIFFRACTION_FORCES_AND_MOMENTS", "DFFM", hydro["diffraction"]),
        ("FROUDE-KRYLOV_FORCES_AND_MOMENTS", "FKFM", hydro["froude_krylov"]),
    ):
        # xdyn interpolates the phase linearly, so it must not jump by 2 pi between neighbours.
        phase = -np.angle(table)
        phase = np.unwrap(phase[::-1], axis=1)[::-1]  # from the longest period, along periods
        phase = np.unwrap(phase, axis=0)
        for kind, values in (("MOD", np.abs(table)), ("PH", phase)):
            lines.append(f"[{section}]" if kind == "MOD" else None)
            for j, heading in enumerate(HEADINGS):
                lines.append(f"[INCIDENCE_{tag}_{kind}_{j + 1:03d}]  {heading:.6f}")
                lines += [f"{periods[i]:.8f} {row(values[i, j])}" for i in order]
    path.write_text("\n".join(line for line in lines if line is not None) + "\n")


def in_body_axes(hydro: dict, trim: float) -> dict:
    """Rotate everything solved in level axes into the hull's, which are bow up by `trim` at rest.

    xdyn applies the coefficients in the body frame, and the mesh keeps the keel as its x axis.
    """
    c, s = np.cos(trim), np.sin(trim)
    block = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    t = np.zeros((6, 6))
    t[:3, :3] = t[3:, 3:] = block
    vectors = ("diffraction", "froude_krylov")
    return {key: value @ t.T if key in vectors else t @ value @ t.T for key, value in hydro.items()}


# ---------------------------------------------------------------------------- the simulation


def matrix_yaml(m: np.ndarray, indent: str) -> str:
    return "\n".join(
        f"{indent}row {i + 1}: [{', '.join(f'{v:.6g}' for v in row)}]" for i, row in enumerate(m)
    )


@dataclass(frozen=True)
class Underway:
    """A hull moving ahead: towed at `speed`, or pushed by a constant `thrust` from there on."""

    model: str  # of the planing model, one per simulation: its server keeps state by name
    speed: float  # m/s, at the start
    thrust: float | None = None  # N it takes in calm water at `speed`
    jet: str = ""  # of the water jet giving it, one per simulation; else a constant force
    height: float | None = None  # of the centre of gravity above the water, at the start
    trim: float | None = None  # rad, bow up, at the start
    drag: tuple[tuple[float, float], ...] = ()  # (m/s, N) on top of the planing model's
    savitsky_alone: bool = False  # his full lift, in place of the buoyancy of the mesh
    manoeuvring: str = ""  # name of the sway and yaw model, one per simulation
    turn: float | None = None  # deg of nozzle in a turning circle, in place of the controllers
    zigzag: tuple[float, int] | None = None  # deg of a zig-zag and the port of its controller


def planing_model(case: dict, name: str, lift: str) -> str:
    # The mesh's origin is the keel at the transom, seen here from the centre of gravity.
    x, y, z = (-c for c in case["cog_mesh"])
    return f"""      - model: grpc
        name: {name}
        url: localhost:{PORT}
        beam: {{value: {case["beam"]}, unit: m}}
        deadrise: {{value: {case["deadrise"]}, unit: deg}}
        transom keel point in body frame:
            x: {{value: {x}, unit: m}}
            y: {{value: {y}, unit: m}}
            z: {{value: {z}, unit: m}}
        keel inclination: {{value: 0, unit: deg}}
        maximum wetted length: {{value: {case["length"]:.3f}, unit: m}}
        lift: {lift}  # dynamic when the mesh already gives the buoyancy
        water density: {{value: {case["rho"]}, unit: kg/m^3}}
        kinematic viscosity: {{value: 1.18e-6, unit: m^2/s}}
        gravity: {{value: {case["g"]}, unit: m/s^2}}
"""


def manoeuvring_model(case: dict, name: str) -> str:
    x, z = (", ".join(f"{value:.3f}" for value in values) for values in case["keel"])
    return f"""      - model: grpc
        name: {name}
        url: localhost:{MANOEUVRING_PORT}
        keel line in body frame:
            x: {{values: [{x}], unit: m}}
            z: {{values: [{z}], unit: m}}
        beam: {{value: {case["beam"]}, unit: m}}
        deadrise: {{value: {case["deadrise"]}, unit: deg}}
        cross-flow drag coefficient: {CROSS_FLOW_DRAG}
        water density: {{value: {case["rho"]}, unit: kg/m^3}}
"""


def resistance_curve(drag: tuple[tuple[float, float], ...]) -> str:
    speeds, forces = zip(*drag, strict=True)
    return f"""      # What the planing model lacks of Savitsky's calm-water resistance, and the air drag.
      - model: resistance curve
        speed: {{unit: m/s, values: [{", ".join(f"{v:.8g}" for v in speeds)}]}}
        resistance: {{unit: N, values: [{", ".join(f"{f:.1f}" for f in forces)}]}}
"""


def thruster(thrust: float) -> str:
    zero = "{value: 0, unit: m}"
    none = "{value: 0, unit: N*m}"
    return f"""      # What holds the starting speed in calm water, along the hull and through the centre of
      # gravity, hence without a moment.
      - model: constant force
        frame: {BODY}
        x: {zero}
        y: {zero}
        z: {zero}
        X: {{value: {thrust:.1f}, unit: N}}
        Y: {{value: 0, unit: N}}
        Z: {{value: 0, unit: N}}
        K: {none}
        M: {none}
        N: {none}
"""


def water_jet(case: dict, sail: Underway) -> str:
    def point(x: float, z: float) -> str:
        # Given from the keel at the transom, the mesh's origin.
        cog = case["cog_mesh"]
        return f"""            x: {{value: {x - cog[0]:.3f}, unit: m}}
            y: {{value: {-cog[1]:.3f}, unit: m}}
            z: {{value: {z - cog[2]:.3f}, unit: m}}"""

    actuators = f"        engine time constant: {{value: {case['engine_lag']}, unit: s}}\n"
    if case["nozzle_rate"]:
        actuators += f"        nozzle rate: {{value: {case['nozzle_rate']}, unit: deg/s}}\n"

    return f"""      # The pump is made up to suit this hull: put the maker's figures here.
      - model: grpc
        name: {sail.jet}
        url: localhost:{JET_PORT}
        inlet diameter: {{value: 0.30, unit: m}}
        nozzle diameter: {{value: 0.18, unit: m}}
        pump head coefficient: 4.0
        pump head slope: 2.5
        pump efficiency: 0.85
        wake fraction: 0.05
        inlet loss: 0.2
        nozzle loss: 0.02
        maximum shaft speed: {{value: {JET_MAX_SPEED}, unit: rad/s}}
        maximum nozzle angle: {{value: 27, unit: deg}}
{actuators}        # The speed controller starts from the shaft speed this takes.
        cruise point:
            speed: {{value: {sail.speed:.6f}, unit: m/s}}
            thrust: {{value: {sail.thrust:.1f}, unit: N}}
        intake position in body frame:
{point(0.8, 0.0)}
        nozzle position in body frame:
{point(0.0, -0.2)}
        water density: {{value: {case["rho"]}, unit: kg/m^3}}
"""


def jet_controllers(sail: Underway, heading: float) -> str:
    return f"""setpoints:
  - t: [0]
    u_co: {{unit: m/s, values: [{sail.speed:.6f}]}}
    psi_co: {{unit: deg, values: [{heading}]}}
controllers:
  - type: PID
    name: speed
    dt: 0.1
    setpoint: u_co
    state weights:
        u: 1
    command: {sail.jet}(rpm)
    gains: {{Kp: 35, Ki: 5, Kd: 0}}
  - type: PID
    name: heading
    dt: 0.1
    setpoint: psi_co
    state weights:
        psi: 1
    command: {sail.jet}(nozzle)
    gains: {{Kp: 0.6, Ki: 0.05, Kd: 0.8}}
"""


def turn_commands(sail: Underway) -> str:
    times = f"[0, {TURN_START}, {TURN_START + 0.001}, 100000]"
    return f"""commands:
  # A zero `rpm` is the shaft speed of the cruise point.
  - name: {sail.jet}
    t: {times}
    rpm: {{unit: rad/s, values: [0, 0, 0, 0]}}
    nozzle: {{unit: deg, values: [0, 0, {sail.turn}, {sail.turn}]}}
"""


def zigzag_commands(sail: Underway) -> str:
    angle, port = sail.zigzag
    return f"""commands:
  # A zero `rpm` is the shaft speed of the cruise point.
  - name: {sail.jet}
    t: [0, 100000]
    rpm: {{unit: rad/s, values: [0, 0]}}
controllers:
  - type: grpc
    name: zig-zag {sail.jet}
    url: localhost:{port}
    dt: 0.05
    command: {sail.jet}(nozzle)
    nozzle angle: {{value: {angle}, unit: deg}}
    heading change: {{value: {angle}, unit: deg}}
    start: {{value: {TURN_START}, unit: s}}
"""


def keeping_spring(stiffness: np.ndarray) -> str:
    return f"""      # The hull has no propulsion here, and waves would turn it beam on within a minute. A 30 s
      # spring holds it without restraining the wave-frequency motions.
      - model: linear stiffness
        name: keeping spring
        stiffness matrix:
{matrix_yaml(stiffness, "            ")}
"""


def scenario(
    case: dict,
    waves: str | None,
    held: str = "",
    heading: float | None = None,
    sail: Underway | None = None,
) -> str:
    """Return the YAML of one simulation.

    The velocities named in `held`, among uvwpqr, are fixed at zero. With a `heading` in deg, a
    controller holds it. Without one the hull heads north, and the spring holding its position
    holds that too. Without `waves` the water is flat, and with `sail` the hull is under way.
    """
    calculation_point = """        calculation point in body frame:
            x: {value: 0, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0, unit: m}"""
    zero = "{value: 0, unit: m}"
    buoyancy = "      - model: non-linear hydrostatic (fast)\n"
    cog = case["cog_mesh"]
    forced = dict.fromkeys(held, 0)
    added_mass, underway = case["added_mass"], ""
    speed, height, trim = 0, case["cog_height"], case["trim"]
    if sail:
        speed = sail.speed
        height = height if sail.height is None else sail.height
        trim = trim if sail.trim is None else sail.trim
        # The coefficients are those of a hull at rest: its mean motion must not enter them.
        underway = "        remove constant speed: true\n"
    if sail and sail.thrust is None:
        forced["u"] = speed
        # xdyn overwrites a blocked acceleration without any constraint force, so the drag no
        # thrust balances here would leak into heave and pitch through these couplings. Without
        # them the result is what the constraint would give.
        added_mass = added_mass.copy()
        added_mass[0, 1:] = added_mass[1:, 0] = 0
    hold = ""
    if forced:
        hold = "    blocked dof:\n        from YAML:\n" + "".join(
            f"          - state: {s}\n            t: [0, 100000]\n            value: [{v}, {v}]\n            interpolation: linear\n"
            for s, v in forced.items()
        )
    psi = np.radians(heading or 0)
    damping, stiffness = case["viscous"].copy(), case["keeping"].copy()
    # The spring acts along north and east, its stiffness is chosen along the hull's axes.
    to_ned = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    stiffness[:2, :2] = to_ned @ stiffness[:2, :2] @ to_ned.T
    if sail:
        damping[0, 0] = 0  # a surge damping would be a drag of its own
    spring_damping = " The surge, sway and\n      # yaw terms damp the spring below."
    if sail and sail.manoeuvring:
        damping[1, 1] = damping[5, 5] = 0  # the manoeuvring model's to give
        spring_damping = ""
    controller, commands = "", ""
    if heading is not None:
        damping[5, 5] = stiffness[5, 5] = 0
    if sail and sail.zigzag:
        commands = zigzag_commands(sail)
    elif sail and sail.turn is not None:
        commands = turn_commands(sail)
    elif sail and sail.jet:
        commands = jet_controllers(sail, heading or 0)
    elif heading is not None:
        controller = f"""      # Tp and ksi are the period and damping ratio of the closed loop in yaw. Its moment is
      # not limited, so compare the peak with what the craft's actuators can give.
      - model: simple heading controller
        name: {CONTROLLER}
        ksi: 0.8
        Tp: {{value: 10, unit: s}}
"""
        commands = f"""commands:
  - name: {CONTROLLER}
    t: [0, 100000]
    psi_co: {{unit: deg, values: [{heading}, {heading}]}}
"""
    diffraction = f"""      - model: diffraction
        hdb: hull.hdb
{calculation_point}
        mirror for 180 to 360: true
"""
    if waves is None:
        diffraction = ""
        waves = """  - model: no waves
    constant sea elevation in NED frame: {value: 0, unit: m}
"""
    if not sail:
        forces = keeping_spring(stiffness)
    else:
        lift = "total" if sail.savitsky_alone else "dynamic"
        buoyancy = "" if sail.savitsky_alone else buoyancy
        forces = planing_model(case, sail.model, lift)
        if sail.drag:
            forces += resistance_curve(sail.drag)
        if sail.jet:
            forces += water_jet(case, sail)
        elif sail.thrust is not None:
            forces += thruster(sail.thrust)
        if sail.manoeuvring:
            forces += manoeuvring_model(case, sail.manoeuvring)
    return f"""# Written by tools/capytaine_seakeeping.py.
rotations convention: [psi, theta', phi'']

environmental constants:
    g: {{value: {case["g"]}, unit: m/s^2}}
    rho: {{value: {case["rho"]}, unit: kg/m^3}}
    nu: {{value: 1.18e-6, unit: m^2/s}}
environment models:
{waves}
bodies:
  - name: {BODY}
    mesh: hull.stl
    # The body frame is at the centre of gravity, which every coefficient refers to.
    position of body frame relative to mesh:
        frame: mesh
        x: {{value: {cog[0]}, unit: m}}
        y: {{value: {cog[1]}, unit: m}}
        z: {{value: {cog[2]}, unit: m}}
        phi: {{value: 0, unit: rad}}
        theta: {{value: 0, unit: rad}}
        psi: {{value: 0, unit: rad}}
    initial position of body frame relative to NED:
        frame: NED
        x: {zero}
        y: {zero}
        z: {{value: {-height:.6f}, unit: m}}
        phi: {{value: 0, unit: rad}}
        theta: {{value: {trim:.8f}, unit: rad}}
        psi: {{value: {psi:.8f}, unit: rad}}
    initial velocity of body frame relative to NED:
        frame: {BODY}
        u: {{value: {speed}, unit: m/s}}
        v: {{value: 0, unit: m/s}}
        # u tan(trim): no vertical velocity.
        w: {{value: {speed * np.tan(trim):.6f}, unit: m/s}}
        p: {{value: 0, unit: rad/s}}
        q: {{value: 0, unit: rad/s}}
        r: {{value: 0, unit: rad/s}}
    dynamics:
        hydrodynamic forces calculation point in body frame:
            x: {zero}
            y: {zero}
            z: {zero}
        centre of inertia:
            frame: {BODY}
            x: {zero}
            y: {zero}
            z: {zero}
        rigid body inertia matrix at the center of gravity and projected in the body frame:
{matrix_yaml(case["inertia"], "            ")}
        # At infinite frequency; the rest of the radiation force is the convolution below.
        added mass matrix at the center of gravity and projected in the body frame:
{matrix_yaml(added_mass, "            ")}
{hold}    external forces:
      - model: gravity
{buoyancy}      - model: non-linear Froude-Krylov
{diffraction}      - model: radiation damping
        hdb: hull.hdb
        type of quadrature for cos transform: simpson
        type of quadrature for convolution: simpson
        nb of points for retardation function discretization: 100
        omega min: {{value: 0, unit: rad/s}}
        omega max: {{value: {OMEGAS[-1]}, unit: rad/s}}
        tau min: {{value: 0.001, unit: s}}
        tau max: {{value: 8, unit: s}}
        output Br and K: false
{underway}{calculation_point}
      # Potential flow misses the viscous roll damping, which is assumed here.{spring_damping}
      - model: linear damping
        damping matrix at the center of gravity projected in the body frame:
            frame: {BODY}
{matrix_yaml(damping, "            ")}
{forces}{controller}{commands}"""


def sea(hs: float, peak_period: float, gamma: float, towards: float) -> str:
    return f"""  - model: waves
    discretization:
       n: 64
       omega min: {{value: {max(OMEGAS[0], 0.6 * 2 * np.pi / peak_period):.4f}, unit: rad/s}}
       omega max: {{value: {min(OMEGAS[-1], 4 * 2 * np.pi / peak_period):.4f}, unit: rad/s}}
       energy fraction: 0.999
    spectra:
      - model: airy
        depth: {{value: 100, unit: m}}
        seed of the random data generator: 1
        stretching:
          delta: 1
          h: {{unit: m, value: 0}}
        directional spreading:
           type: dirac
           waves propagating to: {{value: {towards}, unit: deg}}
        spectral density:
           type: jonswap
           Hs: {{value: {hs}, unit: m}}
           Tp: {{value: {peak_period}, unit: s}}
           gamma: {gamma}
"""


@contextlib.contextmanager
def model_server(folder: Path, example: str, port: int, *arguments: str):
    """Serve a model of xdyn_grpc's examples for as long as the block runs."""

    def listening() -> bool:
        with contextlib.suppress(OSError), socket.create_connection(("localhost", port), 1):
            return True
        return False

    if listening():
        raise SystemExit(
            f"port {port} is taken: stop what listens there, or pass --speeds with no value"
        )
    project = REPO / "xdyn_grpc"
    command = ["uv", "run", "--project", str(project), "python"]
    command += [str(project / f"examples/{example}.py"), *arguments]
    log = folder / f"{'_'.join((Path(example).name, *arguments))}.log"
    with log.open("w") as f:
        server = subprocess.Popen(command, stdout=f, stderr=f, start_new_session=True)
    try:
        deadline = time.monotonic() + 300  # the first run installs the package
        while not listening():
            if server.poll() is not None or time.monotonic() > deadline:
                raise SystemExit(
                    f"the {example} server did not start (run `mise run grpc:stubs` once):\n"
                    f"{log.read_text()[-2000:]}"
                )
            time.sleep(0.5)
        yield
    finally:
        # The whole group: `uv run` would otherwise leave Python listening.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        server.wait()


def summarise(out: dict[str, np.ndarray], duration: float) -> None:
    keep = out["t"] > min(20.0, duration / 4)
    degrees = 180 / np.pi
    print(f"{'':>8}{'mean':>10}{'std':>10}{'max from mean':>15}")
    for name, unit, factor in (
        ("z", "m", 1),
        ("phi", "deg", degrees),
        ("theta", "deg", degrees),
        ("psi", "deg", degrees),
    ):
        s = out[f"{name}({BODY})"][keep] * factor
        print(
            f"{name:>5} {unit:<3}{s.mean():9.3f}{s.std():10.3f}{np.abs(s - s.mean()).max():15.3f}"
        )
    moment = f"Mz({CONTROLLER} {BODY} {BODY})"
    if moment in out:
        print(f"peak yaw moment of the controller: {np.abs(out[moment][keep]).max():.0f} N.m")


def tow(
    xdyn: Path, folder: Path, case: dict, heading: float, sail: Underway, name: str
) -> tuple[float, float, float]:
    """Tow the hull in calm water; return the force it takes, its height and its trim."""
    text = scenario(case, None, heading=heading, sail=sail)
    out = simulate(xdyn, folder, name, text, 80, 0.05)
    force = out[f"Fx(blocked states {BODY} {BODY})"][out["t"] > 70]
    if np.ptp(force) > 0.01 * force.mean():
        raise SystemExit(
            f"towed at {sail.speed:.1f} m/s, the hull reaches no steady state: see {name}.csv"
        )
    return (
        float(force.mean()),
        -float(out[f"z({BODY})"][-1]),
        float(out[f"theta({BODY})"][-1]),
    )


def measure_drag(
    xdyn: Path,
    folder: Path,
    case: dict,
    heading: float,
    speeds: list[float],
    air_drag_area: float,
    pool: ThreadPoolExecutor,
) -> list[dict[str, float]]:
    """Return, for each speed in knots, what the planing model lacks and the thrust with it."""

    def towed(job: tuple[float, bool]) -> tuple[float, float, float] | None:
        knots, alone = job
        name = f"{'savitsky' if alone else 'tow'}_{knots:g}kn"
        sail = Underway(f"planing {name}", knots * KNOT, savitsky_alone=alone)
        try:
            return tow(xdyn, folder, case, heading, sail, name)
        except SystemExit as failure:
            print(failure, flush=True)
            return None

    jobs = [(knots, alone) for knots in speeds for alone in (False, True)]
    results = dict(zip(jobs, pool.map(towed, jobs), strict=True))
    rows = []
    for knots in speeds:
        if not (results[knots, False] and results[knots, True]):
            print(f"no drag measured at {knots:g} knots", flush=True)
            continue
        model, height, trim = results[knots, False]
        savitsky, _, savitsky_trim = results[knots, True]
        missing = max(savitsky - model, 0.0)  # a curve cannot push the hull
        air = 0.5 * RHO_AIR * air_drag_area * (knots * KNOT) ** 2
        rows.append(
            {
                "speed_kn": knots,
                "model_N": model,
                "savitsky_N": savitsky,
                "added_N": missing,
                "air_N": air,
                "thrust_N": model + missing + air,
                "trim_deg": np.degrees(trim),
                "savitsky_trim_deg": np.degrees(savitsky_trim),
                "height_m": height,
            }
        )
    return rows


def added_resistance(case: dict, speed: float, hs: float, trim: float) -> float:
    """Return the mean added resistance in irregular head seas, in N.

    D. Savitsky and P. W. Brown, "Procedures for hydrodynamic evaluation of planing hulls in
    smooth and rough water", Marine Technology, vol. 13, no. 4, 1976. `trim` is the calm-water
    running trim in deg, `speed` in m/s. Fitted for 0.2 <= Hs/beam <= 0.7, 3 <= L/beam <= 5,
    3 <= trim <= 7 and 2 <= knots/sqrt(length in ft) <= 6.
    """
    beam, deadrise, length = case["beam"], np.radians(case["deadrise"]), case["length"]
    weight, slender = case["mass"] * case["g"], length / beam
    loading = case["mass"] / (case["rho"] * beam**3)
    unit = case["rho"] * case["g"] * beam**3
    ratio = speed / KNOT / np.sqrt(length / 0.3048)
    height = max(hs / beam, 0.2)
    at_2 = unit * (66e-6 * (height + 0.5) * slender**3 / loading + 0.0043 * (trim - 4))
    at_4 = weight * 0.3 * height / (1 + 2 * height) * (1.76 - trim / 6 - 2 * np.tan(deadrise) ** 3)
    shape = 0.12 * case["deadrise"] - 21 * loading * (5.6 - slender) + 7.5 * (6 - slender)
    at_6 = unit * 0.158 * height / (1 + height * shape)
    fit = np.polyval(np.polyfit([2, 4, 6], [at_2, at_4, at_6], 2), np.clip(ratio, 2, 6))
    return float(max(fit, 0) * min(ratio / 2, 1) * min(hs / (0.2 * beam), 1))


def print_drag(rows: list[dict[str, float]]) -> None:
    columns = (
        ("speed_kn", "speed kn", ".1f", 1),
        ("model_N", "model kN", ".2f", 1e-3),
        ("savitsky_N", "Savitsky", ".2f", 1e-3),
        ("added_N", "added", ".2f", 1e-3),
        ("air_N", "air", ".2f", 1e-3),
        ("thrust_N", "thrust", ".2f", 1e-3),
        ("trim_deg", "trim deg", ".1f", 1),
        ("savitsky_trim_deg", "Savitsky", ".1f", 1),
        ("waves_ss2_N", "ss2 adds", ".2f", 1e-3),
        ("waves_ss3_N", "ss3 adds", ".2f", 1e-3),
    )
    print("\nDrag, in calm water and what each sea state adds to it")
    print("".join(f"{title:>10}" for _, title, _, _ in columns))
    for row in rows:
        print("".join(f"{row[key] * unit:>10{form}}" for key, _, form, unit in columns))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def underway_figures(out: dict[str, np.ndarray], duration: float) -> dict[str, float]:
    # Once thrown clear of the water, linear radiation and diffraction keep acting on the hull and
    # nothing that follows means anything.
    tilt = np.maximum(np.abs(out[f"theta({BODY})"]), np.abs(out[f"phi({BODY})"]))
    lost = out["t"][tilt > np.radians(20)]
    valid = max(lost[0] - 3, 1.0) if lost.size else duration
    keep = (out["t"] > min(20.0, valid / 4)) & (out["t"] <= valid)
    t, x, y = (out[key][keep] for key in ("t", f"x({BODY})", f"y({BODY})"))
    speed = np.hypot(np.gradient(x, t), np.gradient(y, t)) / KNOT
    degrees = 180 / np.pi
    psi = out[f"psi({BODY})"][keep] * degrees
    course = np.degrees(np.arctan2(y[-1] - y[0], x[-1] - x[0]))
    trim = out[f"planing_trim({BODY})"][keep]
    if f"jet_thrust({BODY})" in out:
        shaft, power = (out[f"jet_{n}({BODY})"][keep] for n in ("shaft_speed", "power"))
        propulsion = {
            "thrust_kN": out[f"jet_thrust({BODY})"][keep].mean() / 1000,
            "shaft_rpm": shaft.mean() * 30 / np.pi,
            "shaft_rpm_max": shaft.max() * 30 / np.pi,
            "at_full_speed_pct": 100 * np.mean(shaft > 0.999 * JET_MAX_SPEED),
            "power_kW": power.mean() / 1000,
            "power_max_kW": power.max() / 1000,
            "nozzle_max_deg": np.abs(out[f"jet_nozzle_angle({BODY})"][keep]).max(),
        }
    else:
        moment = out[f"Mz({CONTROLLER} {BODY} {BODY})"][keep]
        propulsion = {"yaw_moment_max_kNm": np.abs(moment).max() / 1000}
    return propulsion | {
        "valid_s": valid,
        "speed_kn": speed.mean(),
        "speed_min_kn": speed.min(),
        "speed_max_kn": speed.max(),
        "trim_deg": trim.mean(),
        "heave_std_m": out[f"z({BODY})"][keep].std(),
        "roll_std_deg": out[f"phi({BODY})"][keep].std() * degrees,
        "pitch_std_deg": out[f"theta({BODY})"][keep].std() * degrees,
        "heading_std_deg": psi.std(),
        "drift_deg": (course - psi.mean() + 180) % 360 - 180,
        # The range of Savitsky's data. The model's server only warns the first time.
        "trim_outside_data_pct": 100 * np.mean((trim < 2) | (trim > 15)),
    }


THRUST_COLUMNS = (
    ("thrust_kN", "thrust kN", ".2f"),
    ("speed_kn", "speed kn", ".1f"),
    ("speed_min_kn", "min", ".1f"),
    ("speed_max_kn", "max", ".1f"),
    ("trim_deg", "trim", ".1f"),
    ("heave_std_m", "heave m", ".3f"),
    ("roll_std_deg", "roll", ".2f"),
    ("pitch_std_deg", "pitch", ".2f"),
    ("drift_deg", "drift", ".1f"),
    ("yaw_moment_max_kNm", "yaw kNm", ".2f"),
    ("trim_outside_data_pct", "outside %", ".0f"),
    ("valid_s", "valid s", ".0f"),
)
JET_COLUMNS = (
    ("speed_kn", "speed kn", ".1f"),
    ("speed_min_kn", "min", ".1f"),
    ("speed_max_kn", "max", ".1f"),
    ("shaft_rpm", "rpm", ".0f"),
    ("shaft_rpm_max", "rpm max", ".0f"),
    ("at_full_speed_pct", "at max %", ".0f"),
    ("thrust_kN", "thrust kN", ".2f"),
    ("power_kW", "power kW", ".0f"),
    ("power_max_kW", "max", ".0f"),
    ("nozzle_max_deg", "nozzle", ".1f"),
    ("trim_deg", "trim", ".1f"),
    ("drift_deg", "drift", ".1f"),
    ("valid_s", "valid s", ".0f"),
)


def manoeuvre_valid(out: dict[str, np.ndarray], duration: float) -> float:
    """Return until when a turn or a zig-zag means something, in s."""
    # A planing hull banks hard in a turn, so only a heel beyond that is taken for a capsize.
    tilted = (np.abs(out[f"theta({BODY})"]) > np.radians(20)) | (
        np.abs(out[f"phi({BODY})"]) > np.radians(45)
    )
    lost = out["t"][tilted]
    return max(lost[0] - 3, TURN_START + 1) if lost.size else duration


def turn_figures(out: dict[str, np.ndarray], duration: float) -> dict[str, float]:
    valid = manoeuvre_valid(out, duration)
    keep = out["t"] <= valid
    t, x, y, u, v, phi = (
        out[key if key == "t" else f"{key}({BODY})"][keep]
        for key in ("t", "x", "y", "u", "v", "phi")
    )
    psi = np.unwrap(out[f"psi({BODY})"][keep])
    start = np.searchsorted(t, TURN_START)
    turned = psi - psi[start]
    side = 1 if turned[-1] >= 0 else -1
    ahead = (x - x[start]) * np.cos(psi[start]) + (y - y[start]) * np.sin(psi[start])
    across = side * ((y - y[start]) * np.cos(psi[start]) - (x - x[start]) * np.sin(psi[start]))
    speed = np.hypot(np.gradient(x, t), np.gradient(y, t))
    steady = t > TURN_START + 0.75 * (valid - TURN_START)

    def at(values: np.ndarray, angle: float) -> float:
        reached = np.nonzero(np.abs(turned) >= angle)[0]
        return values[reached[0]] if reached.size else np.nan

    rate = np.gradient(psi, t)[steady].mean()
    return {
        "approach_kn": speed[start] / KNOT,
        "speed_kn": speed[steady].mean() / KNOT,
        "advance_m": at(ahead, np.pi / 2),
        "transfer_m": at(across, np.pi / 2),
        "tactical_diameter_m": at(across, np.pi),
        "steady_diameter_m": 2 * speed[steady].mean() / abs(rate),
        "yaw_rate_deg_s": np.degrees(abs(rate)),
        # Both positive towards the inside of the turn.
        "drift_deg": np.degrees(-side * np.arctan2(v, u)[steady].mean()),
        "heel_deg": np.degrees(side * phi[steady].mean()),
        "heel_max_deg": np.degrees(np.abs(phi).max()),
        "valid_s": valid,
    }


TURN_COLUMNS = (
    ("nozzle_deg", "nozzle", ".0f"),
    ("approach_kn", "from kn", ".1f"),
    ("speed_kn", "to kn", ".1f"),
    ("advance_m", "advance", ".0f"),
    ("transfer_m", "transfer", ".0f"),
    ("tactical_diameter_m", "tactical", ".0f"),
    ("steady_diameter_m", "steady D", ".0f"),
    ("yaw_rate_deg_s", "deg/s", ".1f"),
    ("drift_deg", "drift", ".1f"),
    ("heel_deg", "heel in", ".1f"),
    ("heel_max_deg", "heel max", ".0f"),
    ("valid_s", "valid s", ".0f"),
)


def heading_and_reversals(out: dict[str, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray]:
    """Return when a zig-zag starts, the change of heading in deg and when the order reverses."""
    psi = np.unwrap(out[f"psi({BODY})"])
    start = np.searchsorted(out["t"], TURN_START)
    order = out[f"jet_nozzle_demand({BODY})"]
    reversals = np.nonzero(order[1:] * order[:-1] < 0)[0] + 1
    return start, np.degrees(psi - psi[start]), reversals


def overshoot_peaks(turned: np.ndarray, reversals: np.ndarray) -> list[int]:
    """Return where the heading goes furthest past each of the first two reversals."""
    return [
        lo + int(np.argmax(side * turned[lo:hi]))
        for lo, hi, side in zip(reversals[:2], reversals[1:3], (1, -1), strict=False)
    ]


def zigzag_figures(
    out: dict[str, np.ndarray], angle: float, length: float, duration: float
) -> dict[str, float]:
    valid = manoeuvre_valid(out, duration)
    keep = out["t"] <= valid
    kept = {key: values[keep] for key, values in out.items()}
    t, x, y, phi = (kept[key] for key in ("t", f"x({BODY})", f"y({BODY})", f"phi({BODY})"))
    start, turned, reversals = heading_and_reversals(kept)
    first, _, third = (*reversals[:3], None, None, None)[:3]
    overshoots = [
        side * turned[peak] - angle
        for side, peak in zip((1, -1), overshoot_peaks(turned, reversals), strict=False)
    ]
    overshoot1, overshoot2 = (*overshoots, np.nan, np.nan)[:2]
    path = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    speed = np.hypot(np.gradient(x, t), np.gradient(y, t)) / KNOT
    return {
        "approach_kn": speed[start],
        "slowest_kn": speed[start:].min(),
        # To the first reversal: how soon the hull answers the steering.
        "check_s": np.nan if first is None else t[first] - TURN_START,
        "check_lengths": np.nan if first is None else (path[first] - path[start]) / length,
        "overshoot1_deg": overshoot1,
        "overshoot2_deg": overshoot2,
        "period_s": np.nan if third is None else t[third] - t[first],
        "heel_max_deg": np.degrees(np.abs(phi).max()),
        "valid_s": valid,
    }


ZIGZAG_COLUMNS = (
    ("nozzle_deg", "angle", ".0f"),
    ("approach_kn", "from kn", ".1f"),
    ("slowest_kn", "slowest", ".1f"),
    ("check_s", "answer s", ".1f"),
    ("check_lengths", "lengths", ".1f"),
    ("overshoot1_deg", "over 1", ".1f"),
    ("overshoot2_deg", "over 2", ".1f"),
    ("period_s", "period s", ".1f"),
    ("heel_max_deg", "heel max", ".0f"),
    ("valid_s", "valid s", ".0f"),
)


def plot_zigzags(path: Path, runs: list[tuple[float, float, dict, dict]]) -> None:
    """Draw heading and nozzle angle of each (speed, angle, outputs, figures), a panel each."""
    blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#666666"
    speeds = sorted({knots for knots, _, _, _ in runs})
    angles = sorted({angle for _, angle, _, _ in runs})
    figure = Figure(
        figsize=(max(6 * len(angles), 7.5), 2.8 * len(speeds) + 1), layout="constrained"
    )
    axes = figure.subplots(len(speeds), len(angles), sharex=True, sharey=True, squeeze=False)
    drawn = [np.zeros(1)]
    for knots, angle, out, figures in runs:
        row, column = speeds.index(knots), angles.index(angle)
        ax = axes[row, column]
        start, turned, reversals = heading_and_reversals(out)
        since = out["t"] - TURN_START
        nozzle = out[f"jet_nozzle_angle({BODY})"]
        shown = (since >= 0) & (since <= PLOT_SPAN) & (out["t"] <= figures["valid_s"])
        drawn += [turned[shown], nozzle[shown]]
        for level in (-angle, angle):
            ax.axhline(level, color=grey, lw=1, dashes=(6, 4), zorder=1.5)
        ax.plot(since[shown], nozzle[shown], color=orange, lw=2)
        ax.plot(since[shown], turned[shown], color=blue, lw=2)
        for side, peak in zip((1, -1), overshoot_peaks(turned, reversals), strict=False):
            if not shown[peak]:
                continue
            at = (since[peak], turned[peak])
            ax.plot(*at, "o", ms=7, color=blue, mec="white", mew=1.5, zorder=3)
            ax.annotate(
                f"{side * turned[peak] - angle:.0f}° over",
                at,
                xytext=(7, 4 * side),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=ink,
                bbox={"fc": "white", "ec": "none", "pad": 1, "alpha": 0.85},
            )
        ax.set_title(f"{knots:g} knots, {angle:g}/{angle:g}", loc="left", fontweight="bold")
        notes = []
        if figures["heel_max_deg"] > HEEL_LIMIT:
            notes.append(f"heels {figures['heel_max_deg']:.0f}°: outside the model's range")
        if figures["valid_s"] < min(since[-1], PLOT_SPAN) + TURN_START:
            notes.append(f"lost after {figures['valid_s'] - TURN_START:.0f} s")
        if notes:
            ax.set_title(", ".join(notes), loc="right", fontsize=9, color=ink)

    # The axes are shared, so one limit and one set of ticks serve every panel.
    reach = 20 * int(np.ceil((np.abs(np.concatenate(drawn)).max() + 2) / 20))
    axes[0, 0].set_xlim(0, PLOT_SPAN)
    axes[0, 0].set_ylim(-reach - 5, reach + 5)
    axes[0, 0].set_yticks(range(-reach, reach + 1, 20))
    used = {(speeds.index(knots), angles.index(angle)) for knots, angle, _, _ in runs}
    for index, ax in np.ndenumerate(axes):
        if index not in used:
            ax.set_axis_off()
            continue
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        # Every panel keeps its numbers: the one below or beside may be left out of the runs.
        ax.tick_params(length=0, colors=grey, labelbottom=True, labelleft=True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    figure.supxlabel("seconds since the first nozzle order", color=grey, fontsize=10)
    figure.supylabel("degrees, + to starboard", color=grey, fontsize=10)
    # The title goes with the legend: a suptitle of its own would be drawn over it.
    figure.legend(
        handles=[
            Line2D([], [], color=blue, lw=2, label="Heading change"),
            Line2D([], [], color=orange, lw=2, label="Nozzle angle"),
            Line2D([], [], color=grey, lw=1, dashes=(6, 4), label="Heading that reverses it"),
        ],
        loc="outside upper left",
        ncols=3,
        frameon=False,
        title="Zig-zags in calm water, simulated",
        title_fontproperties={"weight": "bold", "size": 12},
        alignment="left",
    )
    figure.savefig(path, dpi=170, facecolor="white")


def print_manoeuvres(title: str, rows: list[dict], columns: tuple) -> None:
    print(f"\n{title}")
    print(f"{'run':<22}" + "".join(f"{name:>10}" for _, name, _ in columns))
    for row in rows:
        print(f"{row['run']:<22}" + "".join(f"{row[k]:>10{f}}" for k, _, f in columns))
    for row in rows:
        if row["heel_max_deg"] > HEEL_LIMIT:
            print(
                f"{row['run']}: past {HEEL_LIMIT:.0f} deg of heel, the keel line alone no longer "
                "describes the immersed hull"
            )


def print_underway(title: str, rows: list[dict], columns: tuple) -> None:
    print(f"\n{title}. Angles in deg; heave, roll and pitch are standard deviations.")
    print(f"{'run':<22}" + "".join(f"{name:>10}" for _, name, _ in columns))
    for row in rows:
        print(f"{row['run']:<22}" + "".join(f"{row[key]:>10{form}}" for key, _, form in columns))


def regular_wave(amplitude: float, omega: float, towards: float) -> str:
    """One component of known phase: its elevation at the origin is -amplitude * sin(omega t)."""
    return f"""  - model: waves
    discretization:
       n: 1
       omega min: {{value: {omega}, unit: rad/s}}
       omega max: {{value: {omega}, unit: rad/s}}
       energy fraction: 1
    spectra:
      - model: airy
        depth: {{value: 100, unit: m}}
        seed of the random data generator: none
        stretching:
          delta: 1
          h: {{unit: m, value: 0}}
        directional spreading:
           type: dirac
           waves propagating to: {{value: {towards}, unit: deg}}
        spectral density:
           type: dirac
           omega0: {{value: {omega}, unit: rad/s}}
           Hs: {{value: {2 * amplitude}, unit: m}}
"""


def simulate(
    xdyn: Path, folder: Path, name: str, text: str, duration: float, dt: float
) -> dict[str, np.ndarray]:
    (folder / f"{name}.yml").write_text(text)
    command = [
        str(xdyn.resolve()),
        f"{name}.yml",
        "--dt",
        str(dt),
        "--tend",
        str(duration),
        "-o",
        f"{name}.csv",
    ]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"xdyn failed on {name}.yml:\n{done.stderr[-3000:]}")
    with (folder / f"{name}.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    values = np.array(rows[1:], float)
    return {key: values[:, i] for i, key in enumerate(rows[0])}


# ------------------------------------------------------------------------------ the check


def harmonic(t: np.ndarray, signal: np.ndarray, omega: float, drift: bool) -> complex:
    """Return the complex amplitude X of signal = Re(X exp(-i omega t)), fitted on the data."""
    columns = [np.cos(omega * t), np.sin(omega * t), np.ones_like(t)]
    if drift:
        columns.append(t)
    coefficients = np.linalg.lstsq(np.column_stack(columns), signal, rcond=None)[0]
    return complex(coefficients[0], coefficients[1])


def check(xdyn: Path, folder: Path, case: dict, hydro: dict) -> bool:
    """Compare xdyn in small regular waves with the frequency-domain answer."""
    amplitude, towards = 0.02, 225.0
    heading = (-towards) % 360
    j = int(np.argmin(np.abs(HEADINGS - heading)))
    wave = amplitude * np.exp(-0.5j * np.pi)  # -amplitude sin(omega t), as Re(wave exp(-i omega t))
    flip_names = ("x", "y", "z", "phi", "theta", "psi")
    ok = True
    print(
        f"\nCheck in regular waves of amplitude {amplitude} m, heading {heading:.0f} deg seen from the hull."
    )
    print(
        "Each cell is the difference between xdyn and the frequency domain, as a share of the largest"
    )
    print(
        "translation or rotation at that frequency, so that a phase error counts as much as a size error."
    )
    print(f"{'period':>7} {'quantity':<22}" + "".join(f"{n:>8}" for n in flip_names))

    def report(period, label, got, expected, limit):
        nonlocal ok
        cells = ""
        for block in (slice(0, 3), slice(3, 6)):
            scale = np.abs(expected[block]).max()
            errors = np.abs(got[block] - expected[block]) / scale
            cells += "".join(f"{e:8.1%}" for e in errors)
            ok = ok and bool(errors.max() < limit)
        print(f"{period:6.2f}s {label:<22}{cells}")

    for omega in (3.2, 2.0, 1.4):
        i = int(np.argmin(np.abs(OMEGAS - omega)))
        period = 2 * np.pi / omega
        duration = 24 * period
        dt = round(min(period / 60, 0.05), 4)
        waves = regular_wave(amplitude, omega, towards)

        held = simulate(
            xdyn, folder, "check_held", scenario(case, waves, held="uvwpqr"), 6 * period, dt
        )
        last = held["t"] > 2 * period
        for label, model in (("diffraction force", "diffraction"), ("Froude-Krylov force", None)):
            names = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
            if model:
                got = np.array(
                    [
                        harmonic(
                            held["t"][last], held[f"{n}({model} {BODY} {BODY})"][last], omega, False
                        )
                        for n in names
                    ]
                )
                expected = FLIP @ (hydro["diffraction"][i, j] * wave)
                report(period, label, got, expected, 0.05)
            else:
                # The pressure of the passing wave and the change in buoyancy, together.
                got = np.array(
                    [
                        harmonic(
                            held["t"][last],
                            sum(
                                held[f"{n}({m} {BODY} {BODY})"]
                                for m in (
                                    "non-linear Froude-Krylov",
                                    "non-linear hydrostatic (fast)",
                                )
                            )[last],
                            omega,
                            False,
                        )
                        for n in names
                    ]
                )
                expected = FLIP @ (hydro["froude_krylov"][i, j] * wave)
                report(period, label, got, expected, 0.10)

        # A hull free in surge and sway drifts, which shifts the phase of the waves it meets, so
        # no steady state exists to compare. Heave, roll and pitch are checked with those held.
        free = simulate(xdyn, folder, "check_free", scenario(case, waves, held="uvr"), duration, dt)
        last = free["t"] > duration - 6 * period
        moving = [2, 3, 4]
        got = np.zeros(6, complex)
        for k in moving:
            got[k] = harmonic(free["t"][last], free[f"{flip_names[k]}({BODY})"][last], omega, False)
        system = (
            -(omega**2) * (case["inertia"] + hydro["added_mass"][i])
            - 1j * omega * (hydro["damping"][i] + FLIP @ case["viscous"] @ FLIP)
            + case["stiffness"]
        )
        excitation = (hydro["diffraction"][i, j] + hydro["froude_krylov"][i, j]) * wave
        expected = np.zeros(6, complex)
        # xdyn's blocked velocities overwrite accelerations without any constraint force, so what
        # pushes a held motion still reaches the free ones through the coupled added mass.
        inertial = case["inertia"] + hydro["added_mass_infinity"]
        reduced = (
            -(omega**2) * np.eye(3)
            + np.linalg.solve(inertial, system + omega**2 * inertial)[np.ix_(moving, moving)]
        )
        expected[moving] = np.linalg.solve(reduced, np.linalg.solve(inertial, excitation)[moving])
        report(period, "motion, x y psi held", got, FLIP @ expected, 0.10)
    print(
        "check passed"
        if ok
        else "check FAILED: a difference exceeds its limit, 5 % for diffraction, 10 % otherwise"
    )
    return ok


# ------------------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--stl", type=Path, default=REPO / "test_data/tutorials/planing_usv.stl")
    parser.add_argument("--mass", type=float, default=4500.0, help="kg")
    parser.add_argument(
        "--cog",
        type=float,
        nargs=3,
        default=(3.5, 0.0, -0.7),
        metavar=("X", "Y", "Z"),
        help="centre of gravity in mesh coordinates, z down",
    )
    parser.add_argument(
        "--gyradii",
        type=float,
        nargs=3,
        default=(1.0, 2.5, 2.5),
        metavar=("KXX", "KYY", "KZZ"),
        help="m",
    )
    parser.add_argument(
        "--roll-damping", type=float, default=0.07, help="viscous roll damping, share of critical"
    )
    parser.add_argument(
        "--hs", type=float, default=0.3, help="significant wave height, m (sea state 2: 0.1 to 0.5)"
    )
    parser.add_argument("--tp", type=float, default=4.0, help="peak period in sea state 2, s")
    parser.add_argument(
        "--ss3",
        type=float,
        nargs=2,
        default=(0.88, 5.0),
        metavar=("HS", "TP"),
        help="height (sea state 3: 0.5 to 1.25 m) and peak period of the sea state 3 run",
    )
    parser.add_argument("--gamma", type=float, default=3.3)
    parser.add_argument(
        "--waves-to",
        type=float,
        default=225.0,
        help="direction the waves of sea_state.yml travel towards, deg from north",
    )
    parser.add_argument(
        "--heading", type=float, default=90.0, help="heading kept by the controller, deg"
    )
    parser.add_argument(
        "--heading-waves-to",
        type=float,
        default=-45.0,
        help="direction the waves travel towards in the heading keeping runs, deg from north",
    )
    parser.add_argument(
        "--speeds",
        type=float,
        nargs="*",
        default=[10.0, 20.0, 30.0],
        metavar="KNOTS",
        help="speeds of the runs under way",
    )
    parser.add_argument("--runs", default="*", help="simulate only the runs of matching names")
    parser.add_argument(
        "--air-drag-area",
        type=float,
        default=1.5,
        help="drag coefficient times frontal area above water, m^2",
    )
    parser.add_argument("--beam", type=float, default=2.5, help="beam at the chine, m")
    parser.add_argument("--deadrise", type=float, default=18.0, help="deg")
    parser.add_argument("--duration", type=float, default=200.0, help="s")
    parser.add_argument("--panel", type=float, default=0.3, help="longest triangle edge, m")
    parser.add_argument("--rho", type=float, default=1025.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--xdyn", type=Path, help="run the simulation with this xdyn")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare xdyn with the frequency domain first (needs --xdyn)",
    )
    parser.add_argument(
        "--engine-lag", type=float, default=1.0, help="of the water jet's shaft, s; 0 is instant"
    )
    parser.add_argument(
        "--nozzle-rate", type=float, default=25.0, help="of the steering, deg/s; 0 is instant"
    )
    parser.add_argument(
        "--turns",
        type=float,
        nargs="*",
        default=[10.0, 27.0],
        metavar="DEG",
        help="nozzle angles of the turning circles",
    )
    parser.add_argument(
        "--zigzags",
        type=float,
        nargs="*",
        default=[10.0, 20.0],
        metavar="DEG",
        help="angles of the zig-zags, of the nozzle and of the heading change alike",
    )
    args = parser.parse_args()
    # Killed, the script would otherwise leave its model servers listening.
    signal.signal(signal.SIGTERM, lambda number, _: sys.exit(128 + number))
    if args.check and not args.xdyn:
        parser.error("--check needs --xdyn")
    if not all(1.5 <= tp <= 9 for tp in (args.tp, args.ss3[1])):
        parser.error("peak periods must lie between 1.5 and 9 s, what the solved frequencies cover")
    # xdyn's controller takes the plain difference of the angles, which jumps at +-180 deg.
    if abs(args.heading) > 150:
        parser.error("--heading must lie between -150 and 150 deg")
    slowest = np.sqrt(args.g * args.beam) / KNOT  # a beam Froude number of 1
    if any(speed < slowest for speed in args.speeds):
        parser.error(f"--speeds are at least {slowest:.1f} knots, where planing sets in")
    if not all(0 < abs(angle) <= 27 for angle in args.turns):
        parser.error("--turns are nozzle angles other than 0, within 27 deg")
    if not all(0 < angle <= 27 for angle in args.zigzags):
        parser.error("--zigzags are angles above 0, up to 27 deg")
    cog = np.array(args.cog)
    if abs(cog[1]) > 1e-9:
        parser.error("the hull is floated without heel, so the centre of gravity must have Y = 0")
    logging.getLogger("capytaine").setLevel(logging.ERROR)

    args.outdir.mkdir(parents=True, exist_ok=True)
    triangles = refine(read_stl(args.stl), args.panel)
    write_stl(args.outdir / "hull.stl", triangles)
    from_cog = (triangles - cog) * np.array([1.0, -1.0, -1.0])
    cog_height, trim = float_hull(from_cog, args.mass / args.rho)
    wetted = clip_below_water(placed(from_cog, cog_height, trim))
    h = hydrostatics(wetted)
    bg = cog_height - h["zb"]
    gm_t, gm_l = h["ixx"] / h["volume"] - bg, h["iyy"] / h["volume"] - bg
    draught = -wetted[..., 2].min()
    print(
        f"floating: draught {draught:.3f} m, trim {np.degrees(trim):.2f} deg bow up, GM {gm_t:.2f} m transverse, {gm_l:.2f} m longitudinal"
    )
    if gm_t <= 0:
        raise SystemExit("the hull is unstable in roll: lower the centre of gravity")
    if h["sy"] ** 2 > 1e-6 * h["area"] * h["ixx"]:
        raise SystemExit("the waterplane is not symmetric about the centre plane")

    stiffness = np.zeros((6, 6))
    weight = args.rho * args.g
    stiffness[2, 2] = weight * h["area"]
    stiffness[2, 4] = stiffness[4, 2] = -weight * h["sx"]
    stiffness[3, 3] = weight * h["volume"] * gm_t
    stiffness[4, 4] = weight * h["volume"] * gm_l
    stiffness = in_body_axes({"stiffness": stiffness}, trim)["stiffness"]

    print(f"{len(wetted)} wetted panels")
    hydro = in_body_axes(solve_hydrodynamics(wetted, cog_height, args.rho, args.g), trim)
    write_hdb(args.outdir / "hull.hdb", hydro)

    inertia = np.diag([args.mass] * 3 + [args.mass * k**2 for k in args.gyradii])
    added_mass = FLIP @ hydro["added_mass_infinity"] @ FLIP
    total = inertia + added_mass
    i_natural = int(np.argmin(np.abs(OMEGAS - np.sqrt(stiffness[3, 3] / total[3, 3]))))
    roll_inertia = inertia[3, 3] + hydro["added_mass"][i_natural, 3, 3]
    viscous = np.zeros((6, 6))
    keeping = np.zeros((6, 6))
    for k in (0, 1, 5):
        viscous[k, k] = total[k, k] / 10
        keeping[k, k] = total[k, k] * (2 * np.pi / 30) ** 2
    viscous[3, 3] = 2 * args.roll_damping * np.sqrt(stiffness[3, 3] * roll_inertia)

    case = {
        "g": args.g,
        "rho": args.rho,
        "cog_mesh": [float(c) for c in cog],
        "cog_height": cog_height,
        "trim": trim,
        "mass": args.mass,
        "inertia": inertia,
        "added_mass": added_mass,
        "viscous": viscous,
        "keeping": keeping,
        "stiffness": stiffness,
        "beam": args.beam,
        "deadrise": args.deadrise,
        "length": float(triangles[..., 0].max()),
        "engine_lag": args.engine_lag,
        "nozzle_rate": args.nozzle_rate,
    }
    stations = np.linspace(triangles[..., 0].min(), triangles[..., 0].max(), 11)
    case["keel"] = (stations - cog[0], keel_line(triangles, stations) - cog[2])
    seas = {
        "calm": None,
        "ss2": (args.hs, args.tp),
        "ss3": tuple(args.ss3),
    }

    def waves(sea_name: str, towards: float) -> str | None:
        height_and_period = seas[sea_name]
        return height_and_period and sea(*height_and_period, args.gamma, towards)

    texts = {"sea_state": scenario(case, waves("ss2", args.waves_to))}
    for name in ("ss2", "ss3"):
        text = scenario(case, waves(name, args.heading_waves_to), heading=args.heading)
        texts[f"heading_keeping_{name}"] = text
    for name, text in texts.items():
        (args.outdir / f"{name}.yml").write_text(text)
    print(f"wrote {args.outdir}/hull.stl, hull.hdb and {', '.join(f'{n}.yml' for n in texts)}")
    if not args.xdyn:
        print("the runs under way need their thrust, hence --xdyn")
        return 0

    passed = check(args.xdyn, args.outdir, case, hydro) if args.check else True

    texts = {name: text for name, text in texts.items() if fnmatch.fnmatch(name, args.runs)}
    wanted = [
        (f"{drive}_{knots:g}kn_{sea_name}", knots, sea_name)
        for drive in ("thrust", "jet")
        for knots in args.speeds
        for sea_name in seas
        if fnmatch.fnmatch(f"{drive}_{knots:g}kn_{sea_name}", args.runs)
    ]
    turns, zigzags = {}, {}
    manoeuvres = (("turn", args.turns, turns), ("zigzag", args.zigzags, zigzags))
    for kind, angles, found in manoeuvres:
        for knots in args.speeds:
            for angle in angles:
                name = f"{kind}_{knots:g}kn_{angle:g}deg"
                if fnmatch.fnmatch(name, args.runs):
                    found[name] = angle
                    wanted.append((name, knots, "calm"))
    ports = {name: ZIGZAG_PORT + i for i, name in enumerate(zigzags)}
    if not texts and not wanted:
        raise SystemExit(f"no run matches {args.runs!r}")

    def run(name: str) -> dict[str, np.ndarray] | None:
        duration = min(args.duration, ZIGZAG_DURATION) if name in zigzags else args.duration
        try:
            return simulate(args.xdyn, args.outdir, name, texts[name], duration, 0.05)
        except SystemExit as failure:  # one run diverging must not lose the others
            print(failure, flush=True)
            return None

    # Each is a separate xdyn process on one core, so they run side by side.
    jetted = ("jet", "turn", "zigzag")
    with contextlib.ExitStack() as servers, ThreadPoolExecutor(os.cpu_count()) as pool:
        if wanted:
            servers.enter_context(model_server(args.outdir, "force/savitsky_planing", PORT))
            servers.enter_context(
                model_server(args.outdir, "force/hull_manoeuvring", MANOEUVRING_PORT)
            )
        if any(name.startswith(jetted) for name, _, _ in wanted):
            servers.enter_context(model_server(args.outdir, "force/water_jet", JET_PORT))
        for port in ports.values():
            servers.enter_context(model_server(args.outdir, "controller/zigzag", port, str(port)))
        sails, unmeasured = {}, []
        if wanted:
            speeds = {knots for _, knots, _ in wanted}
            # Far enough past the fastest for the speed it gains in waves.
            top = next((v for v in DRAG_KNOTS if v >= 1.25 * max(speeds)), DRAG_KNOTS[-1])
            grid = sorted(speeds | {v for v in DRAG_KNOTS if v <= top})
            print(
                f"\nTowing in calm water at {len(grid)} speeds to measure the drag...", flush=True
            )
            drag = measure_drag(
                args.xdyn, args.outdir, case, args.heading, grid, args.air_drag_area, pool
            )
            # The data is for head seas: a sea from abaft the beam adds nothing here.
            ahead = np.cos(np.radians(args.heading_waves_to - args.heading)) < 0
            for row in drag:
                for name in ("ss2", "ss3"):
                    speed, hs = row["speed_kn"] * KNOT, seas[name][0]
                    added = added_resistance(case, speed, hs, row["savitsky_trim_deg"])
                    row[f"waves_{name}_N"] = added if ahead else 0.0
            print_drag(drag)
            write_csv(args.outdir / "drag.csv", drag)

            def curve(sea_name: str) -> tuple[tuple[float, float], ...]:
                waves_add = f"waves_{sea_name}_N"
                return ((0.0, 0.0),) + tuple(
                    (
                        row["speed_kn"] * KNOT,
                        row["added_N"] + row["air_N"] + row.get(waves_add, 0.0),
                    )
                    for row in drag
                )

            curves = {name: curve(name) for name in seas}
            sails = {
                row["speed_kn"]: Underway(
                    "",
                    row["speed_kn"] * KNOT,
                    thrust=row["thrust_N"],
                    height=row["height_m"],
                    trim=np.radians(row["trim_deg"]),
                )
                for row in drag
                if row["speed_kn"] in speeds
            }
        unmeasured = [name for name, knots, _ in wanted if knots not in sails]
        wanted = [run for run in wanted if run[1] in sails]
        for name, knots, sea_name in wanted:
            sail = replace(
                sails[knots],
                model=f"planing {name}",
                manoeuvring=f"manoeuvring {name}",
                drag=curves[sea_name],
            )
            if name.startswith(jetted):
                sail = replace(sail, jet=f"water jet {name}", turn=turns.get(name))
            if name in zigzags:
                sail = replace(sail, zigzag=(zigzags[name], ports[name]))
            sea_yaml = waves(sea_name, args.heading_waves_to)
            heading = None if name in turns or name in zigzags else args.heading
            texts[name] = scenario(case, sea_yaml, heading=heading, sail=sail)
        lengths = f"{args.duration:.0f} s"
        if zigzags:
            lengths += f", the zig-zags {min(args.duration, ZIGZAG_DURATION):.0f} s"
        print(f"Running {len(texts)} simulations of {lengths}...", flush=True)
        outputs = dict(zip(texts, pool.map(run, texts), strict=True))
    failed = unmeasured + [name for name, out in outputs.items() if out is None]
    outputs = {name: out for name, out in outputs.items() if out is not None}

    for name, out in outputs.items():
        if name not in {w[0] for w in wanted}:
            print(f"\n{name}")
            summarise(out, args.duration)
    for drive, title, columns, file in (
        ("thrust", "Constant thrust", THRUST_COLUMNS, "summary.csv"),
        ("jet", "Water jet", JET_COLUMNS, "jet_summary.csv"),
    ):
        rows = []
        for name, knots, _ in wanted:
            if name.startswith(drive) and name in outputs:
                figures = underway_figures(outputs[name], args.duration)
                if drive == "thrust":
                    figures["thrust_kN"] = sails[knots].thrust / 1000
                rows.append({"run": name} | figures)
        if not rows:
            continue
        print_underway(title, rows, columns)
        for row in rows:
            if row["valid_s"] < args.duration:
                print(f"{row['run']}: the hull is thrown clear, its figures stop before that")
        write_csv(args.outdir / file, rows)
    rows = [
        {"run": name, "nozzle_deg": turns[name]} | turn_figures(outputs[name], args.duration)
        for name, _, _ in wanted
        if name in turns and name in outputs
    ]
    if rows:
        print_manoeuvres(
            "Turning circles in calm water. Lengths in m, angles in deg.", rows, TURN_COLUMNS
        )
        write_csv(args.outdir / "turn_summary.csv", rows)
    rows = [
        {"run": name, "nozzle_deg": zigzags[name]}
        | zigzag_figures(
            outputs[name], zigzags[name], case["length"], min(args.duration, ZIGZAG_DURATION)
        )
        for name, _, _ in wanted
        if name in zigzags and name in outputs
    ]
    if rows:
        print_manoeuvres(
            "Zig-zags in calm water. Overshoots and heel in deg, lengths in boat lengths.",
            rows,
            ZIGZAG_COLUMNS,
        )
        write_csv(args.outdir / "zigzag_summary.csv", rows)
        by_name = {row["run"]: row for row in rows}
        plot_zigzags(
            args.outdir / "zigzags.png",
            [
                (knots, zigzags[name], outputs[name], by_name[name])
                for name, knots, _ in wanted
                if name in by_name
            ],
        )
        print(f"\nzig-zags drawn in {args.outdir / 'zigzags.png'}")
    print(f"\ntime series in the .csv files of {args.outdir}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
    return 0 if passed and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
