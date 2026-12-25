"""The Savitsky planing model towed by xdyn, on the 10 m hull of planing_usv.yml."""

import csv
import math
import sys

import pytest

SPEED = 12.0
# Lift equal to the weight's body z component and no moment about the centre of gravity, for
# the total lift on the hull and speed of planing_usv.yml, solved outside xdyn.
SINKAGE = -0.4074
TRIM_DEG = 4.463


def tow(serve, run_xdyn, work, examples, yml: str) -> list[dict[str, float]]:
    serve("force_model", sys.executable, examples / "force/savitsky_planing.py", port=9002)
    run_xdyn(yml, "--dt", "0.05", "--tend", "30", "-o", "out.csv")
    with (work / "out.csv").open(newline="") as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def assert_settled(rows):
    last = rows[-200:]
    for key, tolerance in (("z(usv)", 1e-3), ("planing_trim(usv)", 1e-2)):
        values = [row[key] for row in last]
        assert max(values) - min(values) < tolerance, key


def test_total_lift_alone_runs_at_the_savitsky_equilibrium(serve, run_xdyn, work, examples):
    yml = (work / "planing_usv.yml").read_text()
    for old, new in (
        ("      - model: non-linear hydrostatic (fast)\n", ""),
        ("lift: dynamic", "lift: total"),
    ):
        assert old in yml
        yml = yml.replace(old, new)
    (work / "total_lift.yml").write_text(yml)

    rows = tow(serve, run_xdyn, work, examples, "total_lift.yml")

    assert_settled(rows)
    assert rows[-1]["z(usv)"] == pytest.approx(SINKAGE, abs=2e-3)
    assert rows[-1]["planing_trim(usv)"] == pytest.approx(TRIM_DEG, abs=2e-2)
    # NED vertical: the planing lift and the constraint on u carry the weight between them.
    assert rows[-1]["planing_lift(usv)"] == pytest.approx(
        4500 * 9.81 * math.cos(math.radians(TRIM_DEG)) ** 2, rel=5e-3
    )


def test_dynamic_lift_with_mesh_hydrostatics_settles(serve, run_xdyn, work, examples):
    rows = tow(serve, run_xdyn, work, examples, "planing_usv.yml")

    assert_settled(rows)
    assert rows[-1]["planing_lift(usv)"] > 0
    # The model is symmetric, and the towing restraints keep it upright on its course.
    assert rows[-1]["phi(usv)"] == pytest.approx(0, abs=1e-6)
    assert rows[-1]["y(usv)"] == pytest.approx(0, abs=1e-6)
