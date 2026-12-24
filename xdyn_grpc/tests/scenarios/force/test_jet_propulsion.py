"""The water jet of examples/force/water_jet.py, steered by xdyn's PID controllers."""

import csv
import sys

import pytest


def test_the_controllers_reach_the_commanded_speed_and_heading(serve, run_xdyn, work, examples):
    serve("planing", sys.executable, examples / "force/savitsky_planing.py", port=9002)
    serve("jet", sys.executable, examples / "force/water_jet.py", port=9004)
    run_xdyn("water_jet_usv.yml", "--dt", "0.05", "--tend", "90", "-o", "out.csv")
    with (work / "out.csv").open(newline="") as f:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]

    for row in rows[-200:]:
        assert row["u(usv)"] == pytest.approx(12, abs=0.05)
        assert row["psi(usv)"] == pytest.approx(0.349066, abs=0.01)
    assert 0 < rows[-1]["jet_shaft_speed(usv)"] < 260
    assert rows[-1]["jet_thrust(usv)"] > 0
