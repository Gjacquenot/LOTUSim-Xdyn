#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Physical checks of an HDB or PRECAL_R database, done in xdyn's z-down frame.

The file is read as xdyn reads it: an AQUA+ frame (x forward, y port, z up),
headings beta = psi - gamma from x towards port, and wave loads
F(t) = |R| a sin(k.x - omega t + theta - phi). Everything is then turned by
R_X(pi) into xdyn's body frame (x forward, y starboard, z down), and the
relative heading becomes mu = -beta, measured from x towards starboard. Each
check compares the data with a limit that holds whatever code produced the
file, so a failure means either the data are wrong or they do not follow the
convention xdyn assumes.

Complex amplitudes c stand for Im(c a e^{iS}), S = k.x - omega t + theta, so
c = |R| e^{-i phi}, and the upward elevation eta is c = 1.

Usage:
    uv run --script check_hydrodb_physics.py FILE [FILE ...] [--rho 1025]
        [--g 9.81] [--length L] [--kl-max 0.1]

Exit status is 1 if any check fails, 0 otherwise. WARN lines are limits that
real data may miss for good reasons; read them by hand.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# R_X(pi) on a 6-vector (X, Y, Z, K, M, N) and on 6x6 matrices: S^T M S.
FLIP = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
DOF = ["X", "Y", "Z", "K", "M", "N"]


@dataclass
class Database:
    name: str
    periods: np.ndarray  # s, ascending
    headings: np.ndarray  # beta in rad, AQUA+ convention
    forward_speed: float = 0.0
    mass: np.ndarray | None = None  # 6x6
    hydrostatic: np.ndarray | None = None  # 6x6
    mooring: np.ndarray | None = None  # 6x6
    added_mass: np.ndarray | None = None  # (nT, 6, 6)
    damping: np.ndarray | None = None  # (nT, 6, 6)
    added_mass_inf: np.ndarray | None = None  # 6x6
    # Complex amplitudes (6, nT, nbeta), one per wave load or motion
    loads: dict[str, np.ndarray] = field(default_factory=dict)
    drift: np.ndarray | None = None  # (6, nT, nbeta), real
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# HDB reader
# --------------------------------------------------------------------------

HDB_HEADER = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
HDB_LOADS = {
    "FKFM": "froude_krylov",
    "DFFM": "diffraction",
    "EFM": "excitation",
    "RAO": "motion",
}


def read_hdb(path: Path) -> Database:
    sections: list[tuple[str, str, list[list[float]]]] = []
    for line in path.read_text(errors="replace").splitlines():
        m = HDB_HEADER.match(line)
        if m:
            sections.append((m.group(1).strip(), m.group(2).strip(), []))
        elif line.strip() and sections:
            try:
                sections[-1][2].append([float(v) for v in line.split()])
            except ValueError:
                pass

    def scalar(name: str) -> float | None:
        for key, rest, _ in sections:
            if key == name and rest:
                return float(rest.split()[0])
        return None

    def rows(name: str) -> list[list[float]] | None:
        for key, _, data in sections:
            if key == name:
                return data
        return None

    periods = np.array([r[0] for r in rows("List_calculated_periods") or []])
    headings_deg = np.array([r[0] for r in rows("List_calculated_headings") or []])
    order = np.argsort(periods)
    db = Database(
        name=path.name,
        periods=periods[order],
        headings=np.radians(headings_deg),
        forward_speed=scalar("FORWARD_SPEED") or 0.0,
    )
    for attr, key in (
        ("mass", "Mass_Inertia_matrix"),
        ("hydrostatic", "Hydrostatic_matrix"),
        ("mooring", "Stiffness_matrix_of_the_mooring_system"),
    ):
        data = rows(key)
        if data and len(data) == 6:
            setattr(db, attr, np.array(data))

    def frequency_matrix(prefix: str) -> np.ndarray | None:
        lines = [rows(f"{prefix}{i}") for i in range(1, 7)]
        if any(not ln for ln in lines):
            return None
        out = np.zeros((len(periods), 6, 6))
        for i, ln in enumerate(lines):
            for r in ln:
                k = int(np.argmin(np.abs(periods - r[0])))
                out[k, i, :] = r[1:7]
        return out[order]

    db.added_mass = frequency_matrix("ADDED_MASS_LINE_")
    db.damping = frequency_matrix("DAMPING_TERM_")

    def table(kind: str, part: str) -> np.ndarray | None:
        out = np.full((6, len(periods), len(headings_deg)), np.nan)
        found = False
        for key, rest, data in sections:
            if not key.startswith(f"INCIDENCE_{kind}_{part}_") or not rest:
                continue
            j = int(np.argmin(np.abs(headings_deg - float(rest.split()[0]))))
            for r in data:
                k = int(np.argmin(np.abs(periods - r[0])))
                out[:, k, j] = r[1:7]
            found = True
        return out[:, order, :] if found else None

    for kind, label in HDB_LOADS.items():
        mod, ph = table(kind, "MOD"), table(kind, "PH")
        if mod is not None and ph is not None:
            db.loads[label] = mod * np.exp(-1j * ph)
    # Drift sections are INCIDENCE_DFM_001 and so on, without MOD or PH.
    drift = np.full((6, len(periods), len(headings_deg)), np.nan)
    found = False
    for key, rest, data in sections:
        if re.fullmatch(r"INCIDENCE_DFM_\d+", key) and rest:
            j = int(np.argmin(np.abs(headings_deg - float(rest.split()[0]))))
            for r in data:
                k = int(np.argmin(np.abs(periods - r[0])))
                drift[:, k, j] = r[1:7]
            found = True
    db.drift = drift[:, order, :] if found else None
    if "motion" in db.loads:
        # HDB rotations are in deg/m.
        db.loads["motion"][3:6] *= math.pi / 180
    return db


# --------------------------------------------------------------------------
# PRECAL_R reader
# --------------------------------------------------------------------------

SIGNAL = re.compile(
    r"^; Signal \d+: (?P<name>\S+(?: motion)?) at .*U=(?P<U>[-\d.]+)kn, "
    r"mu=(?P<mu>[-\d.]+)deg \(amplitude unit = (?P<unit>[^,]+), "
)
UNIT_TO_SI = {
    **{
        u: 1.0
        for u in (
            "N",
            "N/m",
            "N.m/m",
            "N/m2",
            "N.m/m2",
            "N.s/m",
            "N.s2/m",
            "N.m.s",
            "N.m.s2",
            "N.s",
            "N.s2",
        )
    },
    "kN": 1e3,
    "kN/m": 1e3,
    "kN.m/m": 1e3,
    "kN/m2": 1e3,
    "kN.m/m2": 1e3,
    "kN.s/m": 1e3,
    "kN.s2/m": 1e3,
    "kN.m.s": 1e3,
    "kN.m.s2": 1e3,
    "kN.s": 1e3,
    "kN.s2": 1e3,
    "m/m": 1.0,
    "deg/m": math.pi / 180,
    "rad/m": 1.0,
}
MOTIONS = ["surge", "sway", "heave", "roll", "pitch", "yaw"]


def precal_matrix(text: str, key: str) -> np.ndarray | None:
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*\{{([^}}]*)\}}", text, re.MULTILINE)
    if not m:
        return None
    values = [float(v) for v in re.split(r"[,\s]+", m.group(1).strip()) if v]
    return np.array(values).reshape(6, 6) if len(values) == 36 else None


def read_precal(path: Path) -> Database:
    text = path.read_text(errors="replace")

    def vector(key: str) -> list[float]:
        m = re.search(rf"^\s*{key}\s*=\s*\{{([^}}]*)\}}", text, re.MULTILINE)
        return [float(v) for v in m.group(1).split(",")] if m else []

    omegas = np.array(vector("waveFreq"))
    directions = vector("waveDir")
    unit = re.search(r"^\s*unitWaveFreq\s*=\s*(\S+)", text, re.MULTILINE)
    if unit and unit.group(1) != "rad/s":
        raise SystemExit(f"{path}: wave frequencies in {unit.group(1)}, expected rad/s")
    periods = 2 * math.pi / omegas
    order = np.argsort(periods)
    db = Database(
        name=path.name,
        periods=periods[order],
        headings=np.radians(directions),
        mass=precal_matrix(text, "total_mass_matrix"),
        hydrostatic=precal_matrix(text, "total_restoring_matrix"),
        added_mass_inf=precal_matrix(text, "total_added_mass_matrix_inf_freq_U1_mu1"),
    )
    speeds = vector("shipSpeed")
    db.forward_speed = min(speeds, key=abs) if speeds else 0.0
    if db.forward_speed:
        db.notes.append(f"lowest ship speed is {db.forward_speed} kn, not 0")

    signals: dict[tuple[str, float], np.ndarray] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = SIGNAL.match(lines[i])
        i += 1
        if not m or float(m.group("U")) != db.forward_speed:
            continue
        scale = UNIT_TO_SI.get(m.group("unit").strip())
        block = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(";"):
            block.append([float(v) for v in lines[i].split()])
            i += 1
        if scale is None or len(block) != len(omegas):
            continue
        arr = np.array(block)
        amp = arr[:, 0] * scale
        value = amp * np.exp(-1j * np.radians(arr[:, 1])) if arr.shape[1] > 1 else amp
        signals[(m.group("name"), float(m.group("mu")))] = value[order]

    def gather(fmt: str, complex_: bool = True) -> np.ndarray | None:
        out = np.full(
            (6, len(omegas), len(directions)), np.nan, complex if complex_ else float
        )
        for d in range(6):
            for j, mu in enumerate(directions):
                v = signals.get((fmt.format(d + 1, MOTIONS[d]), mu))
                if v is None:
                    return None
                out[d, :, j] = v if complex_ else np.real(v)
        return out

    for label, fmt in (
        ("froude_krylov", "F_inc_m{0}"),
        ("diffraction", "F_dif_m{0}"),
        ("excitation", "F_exc_m{0}"),
        ("motion", "{1} motion"),
    ):
        table = gather(fmt)
        if table is not None:
            db.loads[label] = table
    db.drift = gather("F_drift_m{0}", complex_=False)

    def frequency_matrix(letter: str) -> np.ndarray | None:
        out = np.zeros((len(omegas), 6, 6))
        for r in range(6):
            for c in range(6):
                v = signals.get((f"{letter}_m{r + 1}m{c + 1}", directions[0]))
                if v is None:
                    return None
                out[:, r, c] = np.real(v)
        return out

    db.added_mass = frequency_matrix("A")
    db.damping = frequency_matrix("B")
    return db


# --------------------------------------------------------------------------
# Conversion to xdyn's frame
# --------------------------------------------------------------------------


def to_xdyn(db: Database) -> Database:
    """Same data, turned by R_X(pi): body frame z down, mu = -beta."""
    S = np.diag(FLIP)

    def mat(m):
        if m is None:
            return None
        return S @ m @ S if m.ndim == 2 else np.einsum("ij,tjk,kl->til", S, m, S)

    out = Database(
        name=db.name,
        periods=db.periods,
        headings=np.mod(-db.headings, 2 * math.pi),
        forward_speed=db.forward_speed,
        mass=mat(db.mass),
        hydrostatic=mat(db.hydrostatic),
        mooring=mat(db.mooring),
        added_mass=mat(db.added_mass),
        damping=mat(db.damping),
        added_mass_inf=mat(db.added_mass_inf),
        notes=list(db.notes),
    )
    for k, v in db.loads.items():
        out.loads[k] = v * FLIP[:, None, None]
    if db.drift is not None:
        out.drift = db.drift * FLIP[:, None, None]
    return out


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def line(self, status: str, cid: str, text: str) -> None:
        if status == "FAIL":
            self.failed += 1
        print(f"  {status:<4} {cid:<4} {text}")

    def check(self, ok: bool | None, cid: str, text: str, warn: bool = False) -> None:
        if ok is None:
            self.line("SKIP", cid, text)
        else:
            self.line("ok" if ok else ("WARN" if warn else "FAIL"), cid, text)


def wavenumber(omega: float, g: float, depth: float) -> float:
    k = omega**2 / g
    if math.isfinite(depth):
        for _ in range(100):
            k = omega**2 / (g * math.tanh(k * depth))
    return k


def fmt_c(c: complex) -> str:
    return f"{abs(c):.4g} at {math.degrees(-np.angle(c)):+7.1f} deg"


def compare(c: complex, expected: complex, rtol: float) -> tuple[bool, str]:
    scale = abs(expected)
    err = abs(c - expected) / scale if scale else abs(c)
    return err <= rtol, f"data {fmt_c(c)}, expected {fmt_c(expected)} (error {err:.1%})"


def run(db_aqua: Database, args: argparse.Namespace) -> int:
    rho, g = args.rho, args.g
    db = to_xdyn(db_aqua)
    rep = Report()
    nT = len(db.periods)
    print(
        f"\n{db.name}: {nT} periods {db.periods.min():.3g}-{db.periods.max():.3g} s, "
        f"{len(db.headings)} headings, forward speed {db.forward_speed:g}"
    )
    print(
        "  all values below are in xdyn's body frame: x forward, y starboard, z down;"
    )
    print(
        "  phases are phi in |R| a sin(k.x - omega t + theta - phi), mu from x to starboard"
    )
    for n in db.notes:
        print(f"  note {n}")
    zero_speed = db.forward_speed == 0

    # ---------------- G: mass, hydrostatics --------------------------------
    print(" mass and hydrostatics")
    m = None
    if db.mass is not None:
        M = db.mass
        m = M[0, 0]
        rep.check(
            m > 0 and np.allclose(np.diag(M)[:3], m, rtol=1e-3),
            "G1",
            f"mass {m:.4g} kg on the three translations",
        )
        rep.check(
            np.allclose(M, M.T, atol=1e-6 * np.abs(M).max()),
            "G2",
            "mass matrix symmetric",
        )
        # M = [[m I, -m S(rG)], [m S(rG), I]] gives the centre of gravity.
        rG = np.array([M[1, 5], M[2, 3], M[0, 4]]) / m
        print(
            f"  info G3   centre of gravity from the mass matrix: "
            f"x {rG[0]:+.3f}, y {rG[1]:+.3f}, z {rG[2]:+.3f} m (z > 0 is below the "
            "reference point)"
        )
    C = db.hydrostatic
    L = args.length
    if C is not None and C[2, 2] != 0:
        rep.check(
            C[2, 2] > 0,
            "G4",
            f"heave stiffness C33 = rho g Awp = {C[2, 2]:.4g} N/m > 0",
        )
        awp = C[2, 2] / (rho * g)
        xF, yF = -C[2, 4] / C[2, 2], C[2, 3] / C[2, 2]
        print(
            f"  info G5   waterplane area {awp:.4g} m2, centre of flotation "
            f"x {xF:+.3f}, y {yF:+.3f} m (from C35 = -rho g Sx, C34 = rho g Sy)"
        )
        rep.check(
            C[3, 3] > 0, "G6", f"roll stiffness C44 = {C[3, 3]:.4g} N.m > 0 (stable)"
        )
        rep.check(C[4, 4] > 0, "G7", f"pitch stiffness C55 = {C[4, 4]:.4g} N.m > 0")
        if m:
            print(
                f"  info G8   GM_T = C44/(m g) = {C[3, 3] / (m * g):.3f} m, "
                f"GM_L = C55/(m g) = {C[4, 4] / (m * g):.1f} m"
            )
        if L is None and C[4, 4] > 0:
            L = math.sqrt(12 * C[4, 4] / C[2, 2])
            print(
                f"  info G9   length estimate sqrt(12 C55/C33) = {L:.1f} m "
                "(pass --length to override)"
            )
    free = db.mooring is None or not np.any(db.mooring)

    # ---------------- R: radiation -----------------------------------------
    A, B = db.added_mass, db.damping
    if A is not None and B is not None:
        print(" radiation")
        scale_a = np.abs(A).max()
        scale_b = np.abs(B).max()
        sym = 0.02
        if zero_speed:
            asym_a = max(np.abs(a - a.T).max() / np.abs(a).max() for a in A)
            asym_b = max(
                np.abs(b - b.T).max() / max(np.abs(b).max(), 1e-300) for b in B
            )
            rep.check(
                asym_a <= sym,
                "R1",
                f"A(omega) symmetric, worst {asym_a:.2%}",
                warn=True,
            )
            rep.check(
                asym_b <= sym,
                "R2",
                f"B(omega) symmetric, worst {asym_b:.2%}",
                warn=True,
            )
        else:
            rep.check(None, "R1", "A, B symmetry holds at zero speed only")
        diag_b = np.array([np.diag(b) for b in B])
        tol_b = 1e-6 * scale_b
        rep.check(
            bool(np.all(diag_b >= -tol_b)),
            "R3",
            f"B_ii >= 0 at every period, lowest {diag_b.min():.4g}",
        )
        eig = min(
            np.linalg.eigvalsh(0.5 * (b + b.T)).min() / max(np.abs(b).max(), 1e-300)
            for b in B
        )
        rep.check(
            eig >= -0.02,
            "R4",
            f"B(omega) positive semi-definite, lowest eigenvalue {eig:.2%} of max |B|",
            warn=True,
        )
        diag_a = np.array([np.diag(a) for a in A])
        rep.check(
            bool(np.all(diag_a[:, [0, 1, 3, 5]] > 0)),
            "R5",
            "A_11, A_22, A_44, A_66 > 0 at every period",
            warn=True,
        )
        odd = [(i, j) for i in (0, 2, 4) for j in (1, 3, 5)]
        lateral = (
            max(max(abs(a[i, j]), abs(a[j, i])) for a in A for i, j in odd) / scale_a
        )
        print(
            f"  info R6   couplings between (X, Z, M) and (Y, K, N): {lateral:.2e} of max |A|"
            " (0 for a hull symmetric about xz)"
        )
        a0 = A[-1]
        if a0[1, 1] > 0:
            print(
                f"  info R7   at T = {db.periods[-1]:.4g} s, centre of the sway added mass: "
                f"x = A26/A22 = {a0[1, 5] / a0[1, 1]:+.3f} m, "
                f"z = -A24/A22 = {-a0[1, 3] / a0[1, 1]:+.3f} m"
            )
        if a0[2, 2] > 0:
            print(
                f"  info R8   at T = {db.periods[-1]:.4g} s, centre of the heave added mass: "
                f"x = -A35/A33 = {-a0[2, 4] / a0[2, 2]:+.3f} m"
            )
        ratio = diag_b[-1] / np.maximum(diag_b.max(axis=0), 1e-300)
        worst = int(np.argmax(ratio))
        k_long = wavenumber(2 * math.pi / db.periods[-1], g, args.depth)
        if not L or k_long * L > 0.5:
            rep.check(
                None,
                "R9",
                f"B_ii -> 0 needs a period with kL < 0.5; the longest, "
                f"{db.periods[-1]:.4g} s, is too short",
            )
        else:
            rep.check(
                ratio.max() <= 0.05,
                "R9",
                f"B_ii -> 0 at the longest period (T = {db.periods[-1]:.4g} s): "
                f"worst {DOF[worst]} at {ratio.max():.1%} of its peak",
                warn=True,
            )

    # ---------------- I: infinite-frequency limits ------------------------
    print(" short-wave limits (omega -> infinity)")
    Ai = db.added_mass_inf
    if Ai is not None:
        asym = np.abs(Ai - Ai.T).max() / np.abs(Ai).max()
        rep.check(asym <= 0.02, "I1", f"A(inf) symmetric, worst {asym:.2%}", warn=True)
        rep.check(
            bool(np.all(np.diag(Ai) > 0)),
            "I2",
            "A_ii(inf) > 0: "
            + ", ".join(f"{d} {v:.3g}" for d, v in zip(DOF, np.diag(Ai))),
        )
        if A is not None:
            print(
                "  info I3   A_ii(shortest period) / A_ii(inf) - 1, -> 0 as omega grows: "
                + ", ".join(
                    f"{d} {r:+.1%}"
                    for d, r in zip(DOF, np.diag(A[0]) / np.diag(Ai) - 1)
                )
            )
            r = np.diag(A[0]) / np.diag(Ai)
            rep.check(
                bool(np.all((r > 0.1) & (r < 10))),
                "I6",
                "A_ii(shortest period) and A_ii(inf) within a factor 10 (same units)",
                warn=True,
            )
    else:
        rep.check(
            None, "I1", "no infinite-frequency added mass in this file (HDB has none)"
        )
    if B is not None:
        share = np.array([np.diag(b) for b in B])
        share = share[0] / np.maximum(share.max(axis=0), 1e-300)
        print(
            f"  info I4   B_ii at the shortest period (T = {db.periods[0]:.4g} s), share of "
            "its peak, -> 0 as omega grows: "
            + ", ".join(f"{d} {r:.0%}" for d, r in zip(DOF, share))
        )
    for label in ("froude_krylov", "diffraction", "excitation"):
        tab = db.loads.get(label)
        if tab is None:
            continue
        peak = np.nanmax(np.abs(tab), axis=(1, 2))
        short = np.nanmax(np.abs(tab[:, 0, :]), axis=1)
        print(
            f"  info I5   |{label}| at the shortest period, share of its peak, -> 0: "
            + ", ".join(
                f"{d} {r:.0%}" for d, r in zip(DOF, short / np.maximum(peak, 1e-300))
            )
        )

    # ---------------- L: long-wave limits ----------------------------------
    print(" long-wave limits (omega -> 0)")
    omega_l = 2 * math.pi / db.periods[-1]
    k_l = wavenumber(omega_l, g, args.depth)
    kl = k_l * L if L else None
    if kl is None or kl > args.kl_max:
        rep.check(
            None,
            "L0",
            f"longest period {db.periods[-1]:.4g} s gives kL = "
            f"{kl if kl is not None else float('nan'):.3g} > {args.kl_max}: "
            "no period is long enough",
        )
    else:
        print(
            f"  info L0   longest period {db.periods[-1]:.4g} s, k = {k_l:.3e} 1/m, "
            f"kL = {kl:.3f}"
        )
        rtol = max(0.1, 3 * kl)
        fk = db.loads.get("froude_krylov")
        dif = db.loads.get("diffraction")
        exc = db.loads.get("excitation")
        if fk is None and exc is not None and kl < 0.05:
            fk = exc
            print(
                "  note      no Froude-Krylov table: using the excitation, where diffraction"
                " is small at this kL"
            )
        if fk is not None and C is not None:
            for j, mu in enumerate(db.headings):
                ok, msg = compare(fk[2, -1, j], -C[2, 2], rtol)
                rep.check(
                    ok, "L1", f"mu {math.degrees(mu):5.1f}  FK Z -> -C33 eta: {msg}"
                )
                ok, msg = compare(
                    fk[4, -1, j], -C[4, 2], rtol + C[4, 4] * k_l / abs(C[4, 2])
                )
                rep.check(
                    ok,
                    "L2",
                    f"mu {math.degrees(mu):5.1f}  FK M -> -C53 eta: {msg}",
                    warn=True,
                )
            if m and free:
                for j, mu in enumerate(db.headings):
                    for d, proj in ((0, math.cos(mu)), (1, math.sin(mu))):
                        if abs(proj) < 0.3:
                            continue
                        expected = -1j * m * g * k_l * proj
                        ok, msg = compare(fk[d, -1, j], expected, rtol)
                        rep.check(
                            ok,
                            "L3",
                            f"mu {math.degrees(mu):5.1f}  FK {DOF[d]} -> "
                            f"-m g k {'cos' if d == 0 else 'sin'}(mu) dEta: {msg}",
                        )

        # A free-floating body follows the long wave: xi is its motion per unit
        # eta (surge, sway, heave, roll, pitch), and the diffraction force is the
        # added-mass reaction to the fluid's acceleration, -omega^2 A xi.
        def long_wave_motion(mu: float) -> np.ndarray:
            return np.array(
                [
                    1j * math.cos(mu),
                    1j * math.sin(mu),
                    -1.0,
                    -1j * k_l * math.sin(mu),
                    1j * k_l * math.cos(mu),
                    0.0,
                ]
            )

        if dif is not None and A is not None:
            for j, mu in enumerate(db.headings):
                expected = -(omega_l**2) * A[-1] @ long_wave_motion(mu)
                if fk is not None:
                    ratio = abs(dif[2, -1, j]) / abs(fk[2, -1, j])
                    rep.check(
                        ratio <= rtol,
                        "L4",
                        f"mu {math.degrees(mu):5.1f}  |diffraction Z| / |FK Z| = "
                        f"{ratio:.2%} -> 0",
                    )
                for d, proj in ((0, math.cos(mu)), (1, math.sin(mu))):
                    if abs(proj) < 0.3:
                        continue
                    ok, msg = compare(dif[d, -1, j], expected[d], max(0.25, rtol))
                    rep.check(
                        ok,
                        "L5",
                        f"mu {math.degrees(mu):5.1f}  diffraction {DOF[d]} -> "
                        f"-omega^2 (A xi)_{d + 1}: {msg}",
                        warn=True,
                    )
        mot = db.loads.get("motion")
        if mot is not None and free:
            for j, mu in enumerate(db.headings):
                for d, e in enumerate(long_wave_motion(mu)[:5]):
                    if d != 2 and abs(e) < 0.3 * (k_l if d >= 3 else 1):
                        continue
                    ok, msg = compare(mot[d, -1, j], e, rtol)
                    rep.check(
                        ok,
                        "L6",
                        f"mu {math.degrees(mu):5.1f}  motion "
                        f"{['surge', 'sway', 'heave', 'roll', 'pitch'][d]}: {msg}",
                        warn=d == 3,
                    )
        elif mot is not None:
            rep.check(None, "L6", "motions: the body is moored, no free-floating limit")

    # ---------------- E: excitation = FK + diffraction ---------------------
    fk, dif, exc = (
        db.loads.get(k) for k in ("froude_krylov", "diffraction", "excitation")
    )
    if fk is not None and dif is not None and exc is not None:
        print(" consistency")
        err = np.nanmax(np.abs(exc - fk - dif)) / np.nanmax(np.abs(exc))
        rep.check(
            err <= 0.01,
            "E1",
            f"excitation = Froude-Krylov + diffraction, "
            f"worst {err:.2%} of max |excitation|",
        )
    if exc is None and fk is not None and dif is not None:
        exc = fk + dif

    # ---------------- H: Haskind relation ----------------------------------
    if exc is not None and B is not None and zero_speed and math.isinf(args.depth):
        print(" Haskind relation, deep water")
        beta = np.degrees(db_aqua.headings)
        covers_half = beta.min() <= 1e-6 and abs(beta.max() - 180) <= 1e-6
        covers_full = beta.min() <= 1e-6 and beta.max() >= 360 - 30
        if not (covers_half or covers_full) or len(beta) < 7:
            rep.check(
                None,
                "H1",
                "needs headings from 0 to 180 deg (or 360) in steps of 30 deg or less",
            )
        else:
            h = np.radians(beta)
            order = np.argsort(h)
            h = h[order]
            bad: dict[int, list[float]] = {d: [] for d in range(6)}
            checked = set()
            for t, T in enumerate(db.periods):
                omega = 2 * math.pi / T
                for d in range(6):
                    integral = np.trapezoid(np.abs(exc[d, t, order]) ** 2, h)
                    if covers_half:
                        integral *= 2
                    predicted = omega**3 / (4 * math.pi * rho * g**3) * integral
                    bdd = B[t, d, d]
                    if bdd > 0.05 * np.abs(B[:, d, d]).max():
                        checked.add(d)
                        if abs(predicted - bdd) > 0.1 * bdd:
                            bad[d].append(T)
            for d in sorted(checked):
                text = f"B_{d + 1}{d + 1} = omega^3/(4 pi rho g^3) int |F_{DOF[d]}|^2 dbeta within 10%"
                if bad[d]:
                    text += (
                        f": off at {len(bad[d])} period(s), T = {min(bad[d]):.4g} to "
                        f"{max(bad[d]):.4g} s"
                    )
                rep.check(not bad[d], "H1", text, warn=True)

    # ---------------- D: mean drift ----------------------------------------
    if db.drift is not None and not np.all(np.isnan(db.drift)):
        print(" mean drift (shortest period)")
        for j, mu in enumerate(db.headings):
            f = db.drift[:2, 0, j]
            along = f[0] * math.cos(mu) + f[1] * math.sin(mu)
            rep.check(
                along >= 0,
                "D1",
                f"mu {math.degrees(mu):5.1f}  drift along the propagation: "
                f"{along:.4g} N/m2 >= 0",
                warn=True,
            )

    print(f"  -> {rep.failed} failure(s)")
    return rep.failed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--rho", type=float, default=1025.0)
    p.add_argument("--g", type=float, default=9.81)
    p.add_argument("--depth", type=float, default=math.inf, help="water depth, m")
    p.add_argument(
        "--length", type=float, help="ship length, m (default: from C55/C33)"
    )
    p.add_argument(
        "--kl-max",
        type=float,
        default=0.1,
        help="largest kL at which the long-wave limits are checked",
    )
    args = p.parse_args()
    failed = 0
    for f in args.files:
        db = read_precal(f) if f.name.endswith(".ini") else read_hdb(f)
        failed += run(db, args)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
