#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Write an AQUA+ .hdb file as a PRECAL_R .raodb.ini holding the same data.

Usage: hdb_to_precal.py input.hdb output.raodb.ini

Both formats share the frame (x forward, y port, z up) and the incidence
convention, so the data is copied unchanged and only the units move:
periods become angular frequencies, radians become degrees and newtons
become kilonewtons. A PRECAL_R file also holds the infinite-frequency added
mass, which an .hdb file lacks: xdyn's HDB parser takes the added mass at the
shortest period in its place, so that is what this script writes.
xdyn never reads the [RAO] section of an .hdb file, so the motion RAOs are
not written.
"""

import math
import re
import sys

KNOT = 1852 / 3600


def read_hdb(path):
    sections = {}
    current = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            match = re.match(r"\s*\[([^\]]+)\]\s*(.*)", line)
            if match:
                current = match.group(1)
                sections[current] = {"inline": match.group(2).strip(), "rows": []}
            elif current is not None and line.strip():
                sections[current]["rows"].append([float(v) for v in line.split()])
    return sections


def incidence_tables(sections, prefix):
    tables = {}
    for name, section in sections.items():
        if name.startswith(prefix):
            tables[float(section["inline"])] = {row[0]: row[1:] for row in section["rows"]}
    return tables


def matrix_rows(sections, prefix):
    by_period = {}
    for i in range(6):
        for row in sections[f"{prefix}_{i + 1}"]["rows"]:
            by_period.setdefault(row[0], [None] * 6)[i] = row[1:]
    return by_period


def fmt(x):
    return f"{x:.9E}"


def main(hdb_path, out_path):
    sections = read_hdb(hdb_path)
    periods = [row[0] for row in sections["List_calculated_periods"]["rows"]]
    headings = [row[0] for row in sections["List_calculated_headings"]["rows"]]
    speed = float(sections["FORWARD_SPEED"]["inline"])
    # PRECAL_R lists frequencies in increasing order and headings in decreasing order: the
    # second exercises the PRECAL_R parser's sorting, which the HDB parser does not need.
    by_frequency = sorted(periods, reverse=True)
    frequencies = [2 * math.pi / T for T in by_frequency]
    directions = sorted(headings, reverse=True)
    added_mass = matrix_rows(sections, "ADDED_MASS_LINE")
    damping = matrix_rows(sections, "DAMPING_TERM")

    out = []
    out.append("[Dimensions]")
    out.append("")
    out.append("dbType         = RAOdb")
    out.append("nrShipSpeed    = 1")
    out.append(f"shipSpeed      = {{{speed / KNOT:.3f}}}")
    out.append("unitShipSpeed  = kn")
    out.append(f"nrWaveDir      = {len(directions)}")
    out.append("waveDir        = {" + ",".join(f"{d:.3f}" for d in directions) + "}")
    out.append("unitWaveDir    = deg")
    out.append(f"nrWaveFreq     = {len(frequencies)}")
    out.append("waveFreq       = {" + ",".join(f"{w:.17g}" for w in frequencies) + "}")
    out.append("unitWaveFreq   = rad/s")
    out.append("")
    out.append("[added_mass_damping_matrix_inf_freq]")
    out.append("")
    out.append("total_added_mass_matrix_inf_freq_U1_mu1 = {")
    for row in added_mass[min(periods)]:
        out.append(",".join(fmt(v) for v in row))
    out.append("}")
    out.append("")
    out.append("[RAOs]")

    signal = 0

    def title(name, mu, amplitude_unit, phase_unit):
        return (
            f"; Signal {signal}: {name} at (0.000,0.000,0.000), h=-1.000m, phi_a=0.500deg, "
            f"U={speed / KNOT:.3f}kn, mu={mu:.3f}deg "
            f"(amplitude unit = {amplitude_unit}, phase unit = {phase_unit})"
        )

    def force_unit(mode, per):
        return ("kN" if mode < 3 else "kN.m") + per

    def wave_signals(name, module_prefix, phase_prefix):
        nonlocal signal
        modules = incidence_tables(sections, module_prefix)
        phases = incidence_tables(sections, phase_prefix) if phase_prefix else None
        for mode in range(6):
            signal += 1
            for mu in directions:
                unit = force_unit(mode, "/m" if phases else "/m2")
                out.append(title(f"{name}{mode + 1}", mu, unit, "deg" if phases else "N.A."))
                for T in by_frequency:
                    line = fmt(modules[mu][T][mode] / 1e3)
                    if phases:
                        line += f"  {math.degrees(phases[mu][T][mode]):.17g}"
                    out.append(line)

    if "INCIDENCE_FKFM_MOD_001" in sections:
        wave_signals("F_inc_m", "INCIDENCE_FKFM_MOD_", "INCIDENCE_FKFM_PH_")
    if "INCIDENCE_DFFM_MOD_001" in sections:
        wave_signals("F_dif_m", "INCIDENCE_DFFM_MOD_", "INCIDENCE_DFFM_PH_")
    if "INCIDENCE_DFM_001" in sections:
        wave_signals("F_drift_m", "INCIDENCE_DFM_", None)

    for short_name, rows, time_unit in (("A", added_mass, "s2"), ("B", damping, "s")):
        for i in range(6):
            for j in range(6):
                signal += 1
                # The unit that makes A(i,j) times acceleration j, or B(i,j) times velocity j,
                # a force (i < 3) or a moment (i >= 3).
                power = (1 if i >= 3 else 0) - (1 if j < 3 else 0)
                unit = "kN." + ("m." if power > 0 else "") + time_unit + ("/m" if power < 0 else "")
                out.append(title(f"{short_name}_m{i + 1}m{j + 1}", directions[0], unit, "N.A."))
                for T in by_frequency:
                    out.append(fmt(rows[T][i][j] / 1e3))

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
