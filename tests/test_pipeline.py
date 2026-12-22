import json

import numpy as np

from uavwindsim import Scenario, run_scenario
from uavwindsim.cli import main


def test_run_scenario_writes_outputs(canyon_scenario, canyon_env, tmp_path):
    run = run_scenario(canyon_scenario, tmp_path / "out", environment=canyon_env)
    for name in ("scenario.json", "reference.npz", "timeseries.csv", "metrics.json",
                 "viewer.html", "summary.png"):
        assert (tmp_path / "out" / name).is_file(), name
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert metrics["termination"] == "arrived"
    html = (tmp_path / "out" / "viewer.html").read_text()
    assert "__DATA_JSON__" not in html and '"flight"' in html
    header = (tmp_path / "out" / "timeseries.csv").read_text().splitlines()[0].split(",")
    assert {"time_s", "x_m", "ref_x_m", "airspeed_mps", "clearance_m"} <= set(header)
    # The written scenario reproduces the run.
    again = Scenario.from_json(tmp_path / "out" / "scenario.json")
    np.testing.assert_allclose(again.control_points, canyon_scenario.control_points)
    assert again.mtsos == canyon_scenario.mtsos


def test_cli_check_and_run(tmp_path, canyon_scenario, capsys):
    assert main(["check"]) == 0
    sc_file = tmp_path / "canyon.json"
    canyon_scenario.to_json(sc_file)
    d = json.loads(sc_file.read_text())
    d["environment"] = canyon_scenario.environment          # boxes are inline
    sc_file.write_text(json.dumps(d))
    assert main(["run", str(sc_file), "-o", str(tmp_path / "cli"), "--no-viewer",
                 "--no-figure"]) == 0
    assert (tmp_path / "cli" / "metrics.json").is_file()
