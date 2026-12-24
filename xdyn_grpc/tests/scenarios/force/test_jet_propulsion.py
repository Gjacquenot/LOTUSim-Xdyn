"""The water jet of examples/force/water_jet.py, steered by xdyn's PID controllers."""

import csv
import math
import sys

import pytest


def sail(serve, run_xdyn, work, examples, yml: str, tend: float) -> list[dict[str, float]]:
    serve("planing", sys.executable, examples / "force/savitsky_planing.py", port=9002)
    serve("jet", sys.executable, examples / "force/water_jet.py", port=9004)
    run_xdyn(yml, "--dt", "0.05", "--tend", str(tend), "-o", "out.csv")
    with (work / "out.csv").open(newline="") as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def test_the_controllers_reach_the_commanded_speed_and_heading(serve, run_xdyn, work, examples):
    rows = sail(serve, run_xdyn, work, examples, "water_jet_usv.yml", 90)

    for row in rows[-200:]:
        assert row["u(usv)"] == pytest.approx(12, abs=0.05)
        assert row["psi(usv)"] == pytest.approx(0.349066, abs=0.01)
    assert 0 < rows[-1]["jet_shaft_speed(usv)"] < 260
    assert rows[-1]["jet_thrust(usv)"] > 0


def test_the_shaft_lags_behind_a_step_in_its_command(serve, run_xdyn, work, examples):
    yml = (work / "water_jet_usv.yml").read_text()
    step = """commands:
  - name: water jet
    t: [0, 2, 2.001, 10]
    rpm: {unit: rad/s, values: [150, 150, 200, 200]}
    nozzle: {unit: deg, values: [0, 0, 0, 0]}
"""
    (work / "step.yml").write_text(yml[: yml.index("setpoints:")] + step)

    rows = sail(serve, run_xdyn, work, examples, "step.yml", 4)

    at = {round(row["t"], 2): row["jet_shaft_speed(usv)"] for row in rows}
    assert at[2.0] == pytest.approx(150)
    # One time constant after the step, which the solver sees at the first stage after t = 2.
    assert at[3.0] == pytest.approx(200 - 50 / math.e, abs=0.6)
    assert at[4.0] == pytest.approx(200 - 50 / math.e**2, abs=0.3)
