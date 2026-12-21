#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Write a PRECAL_R .raodb.ini file as an AQUA+ .hdb holding the same data.

Usage: precal_to_hdb.py input.raodb.ini output.hdb

Both formats share the frame (x forward, y port, z up) and the incidence
convention, so the data is copied unchanged and only the units move:
angular frequencies become periods, degrees become radians and kilonewtons
become newtons. An .hdb file holds one forward speed: this script keeps the
lowest one, which is the one xdyn's PRECAL_R parser reads. It writes the
Froude-Krylov, diffraction and wave drift forces, the added mass and the
radiation damping; an .hdb file has no infinite-frequency added mass, so
that matrix is lost. xdyn never reads the [RAO] section of an .hdb file, so
the motion RAOs are not written.
"""

import math
import re
import sys

KNOT = 1852 / 3600
TITLE = re.compile(
    r"; Signal \d+: (?P<name>\S+) .*U=(?P<U>[-\d.]+)kn, mu=(?P<mu>[-\d.]+)deg "
    r"\(amplitude unit = (?P<amplitude>[^,]+), phase unit = (?P<phase>[^)]+)\)"
)


def read_precal(path):
    sections = {}
    blocks = []
    current = None
    in_raos = False
    pending_key = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() == "[RAOs]":
                in_raos = True
                continue
            if in_raos:
                if line.startswith(";"):
                    match = TITLE.match(line)
                    current = match.groupdict() if match else {"name": None}
                    current["rows"] = []
                    blocks.append(current)
                elif line.strip():
                    current["rows"].append([float(v) for v in line.split()])
                continue
            content = line.split(";", 1)[0].strip()
            section = re.match(r"\[([^\]]+)\]", content)
            if section:
                current = sections.setdefault(section.group(1), {})
                pending_key = None
            elif pending_key is not None:
                current[pending_key] += content
                if "}" in content:
                    pending_key = None
            elif "=" in content and current is not None:
                key, value = (s.strip() for s in content.split("=", 1))
                current[key] = value
                if value.startswith("{") and "}" not in value:
                    pending_key = key
    return sections, blocks


def vector(text):
    return [float(v) for v in text.strip("{} ").replace(",", " ").split()]


def scale(unit):
    return 1e3 if unit.startswith("kN") else 1.0


def fmt(x):
    return f"{x:14.9E}"


def main(precal_path, out_path):
    sections, blocks = read_precal(precal_path)
    dimensions = sections["Dimensions"]
    assert dimensions["unitWaveFreq"] == "rad/s" and dimensions["unitWaveDir"] == "deg"
    frequencies = vector(dimensions["waveFreq"])
    headings = sorted(vector(dimensions["waveDir"]))
    speed = min(vector(dimensions["shipSpeed"]))
    # .hdb files list the periods in increasing order.
    order = sorted(range(len(frequencies)), key=lambda k: -frequencies[k])
    periods = [2 * math.pi / frequencies[k] for k in order]

    def block(name, mu=None):
        for b in blocks:
            if (
                b["name"] == name
                and float(b["U"]) == speed
                and (mu is None or float(b["mu"]) == mu)
            ):
                return b
        raise KeyError(f"{name} at mu={mu}")

    out = []
    out.append("[SOFT] AQUA+")
    out.append(f"[FORWARD_SPEED] {speed * KNOT:.2f}")
    out.append(f"[PERIODS_NUMBER] {len(periods)}")
    out.append(f"[HEADINGS_NUMBER] {len(headings)}")
    out.append(f"[LOWEST_HEADINGS] {headings[0]:.2f}")
    out.append(f"[HIGHEST_HEADINGS] {headings[-1]:.2f}")
    out.append("[List_calculated_periods]")
    out.extend(f"  {T:.17g}" for T in periods)
    out.append("[List_calculated_headings]")
    out.extend(f"  {mu:.6f}" for mu in headings)

    def matrix(header, values):
        out.append(f"[{header}]")
        for i in range(6):
            out.append("".join(f"  {fmt(v)}" for v in values[6 * i : 6 * i + 6]))

    matrix("Mass_Inertia_matrix", vector(sections["mass_matrix"]["total_mass_matrix"]))
    matrix(
        "Hydrostatic_matrix",
        vector(sections["restoring_matrix"]["total_restoring_matrix"]),
    )
    matrix("Stiffness_matrix_of_the_mooring_system", [0.0] * 36)

    out.append("[Added_mass_Radiation_Damping]")
    for short_name, header in (("A", "ADDED_MASS_LINE"), ("B", "DAMPING_TERM")):
        for i in range(6):
            out.append(f"[{header}_{i + 1}]")
            row = [block(f"{short_name}_m{i + 1}m{j + 1}") for j in range(6)]
            for T, k in zip(periods, order):
                values = [b["rows"][k][0] * scale(b["amplitude"]) for b in row]
                out.append(f"  {T:.17g}" + "".join(f"  {fmt(v)}" for v in values))

    def incidence_tables(section, signal, module_prefix, phase_prefix):
        out.append(f"[{section}]")
        for prefix, column in ((module_prefix, 0), (phase_prefix, 1)):
            if prefix is None:
                continue
            for n, mu in enumerate(headings):
                out.append(f"[{prefix}{n + 1:03d}] {mu:.6f}")
                modes = [block(f"{signal}{m + 1}", mu) for m in range(6)]
                for T, k in zip(periods, order):
                    if column == 0:
                        values = [b["rows"][k][0] * scale(b["amplitude"]) for b in modes]
                    else:
                        values = [math.radians(b["rows"][k][1]) for b in modes]
                    out.append(f"  {T:.17g}" + "".join(f"  {v:.17g}" for v in values))

    incidence_tables(
        "FROUDE-KRYLOV_FORCES_AND_MOMENTS",
        "F_inc_m",
        "INCIDENCE_FKFM_MOD_",
        "INCIDENCE_FKFM_PH_",
    )
    incidence_tables(
        "DIFFRACTION_FORCES_AND_MOMENTS",
        "F_dif_m",
        "INCIDENCE_DFFM_MOD_",
        "INCIDENCE_DFFM_PH_",
    )
    incidence_tables("DRIFT_FORCES_AND_MOMENTS", "F_drift_m", "INCIDENCE_DFM_", None)

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
