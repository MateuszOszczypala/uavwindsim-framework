"""Collisions with buildings, clearance-zone and altitude-band violations."""
import json
import re
from dataclasses import replace

import numpy as np
import pytest

from uavwindsim import MTSOSSettings, Scenario, run_scenario
from uavwindsim.cli import main
from uavwindsim.environment import VoxelMap
from uavwindsim.safety import (SafetyLimits, active_events, check_flight, check_path,
                               check_trajectory, events_payload)


@pytest.fixture(scope="module")
def box_map():
    # one building 20 x 40 x 20 m in a 60 x 60 x 40 m map, 5 m zone, band 2-40 m
    return VoxelMap.from_boxes([(10, 10, 0, 30, 50, 20)], domain_m=(60, 60, 40))


def test_signed_distance(box_map):
    p = np.array([[20, 30, 10.0],      # centre: 10 m to the nearest wall (x faces)
                  [11, 30, 10.0],      # 1 m inside the west wall
                  [20, 30, 19.5],      # 0.5 m below the roof
                  [20, 30, 0.5],       # near the ground: the ground is solid, walls are 10 m away
                  [5, 30, 10.0],       # 5 m west of the building
                  [20, 30, 25.0]])     # 5 m above the roof
    np.testing.assert_allclose(box_map.signed_distance(p), [-10, -1, -0.5, -10, 5, 5])
    # outside obstacles it equals the clearance
    q = np.array([[0, 0, 5.0], [40, 55, 30.0]])
    np.testing.assert_allclose(box_map.signed_distance(q), box_map.clearance(q))


def test_collision_and_clearance_events_on_a_line(box_map):
    x = np.linspace(0, 40, 401)                       # 0.1 m steps at 1 m/s along y = 30, z = 10
    p = np.column_stack((x, np.full_like(x, 30.0), np.full_like(x, 10.0)))
    rep = check_trajectory(x, p, box_map, axis="time_s")
    col, = rep.of_kind("collision")
    zone, = rep.of_kind("clearance")
    # event ends are where the depth crosses the 1 cm tolerance
    assert col.start == pytest.approx(9.51) and col.end == pytest.approx(30.49)
    assert zone.start == pytest.approx(5.01) and zone.end == pytest.approx(34.99)
    assert col.depth_m == pytest.approx(10.5) and col.inside_building
    assert zone.depth_m == pytest.approx(15.0)
    assert col.worst_position_m[0] == pytest.approx(20.0)
    assert rep.min_distance_m == pytest.approx(-10.0)
    m = rep.metrics()
    assert m["safety_ok"] is False
    assert m["safety_collision_count"] == 1 and m["safety_clearance_violation_count"] == 1
    assert m["safety_collision_time_s"] == pytest.approx(20.98)
    assert m["safety_clearance_violation_max_depth_m"] == pytest.approx(15.0)
    assert m["safety_altitude_low_count"] == 0 and m["safety_collision_first"] == pytest.approx(9.51)
    assert [e.kind for e in active_events(rep, 20.0)] == ["clearance", "collision"]


def test_short_violation_between_samples_is_found(box_map):
    # Two samples 58 m apart, both 9.5 m from the building; the straight segment
    # between them passes 3 m from its east wall.
    a = np.array([0.0, 1.0])
    p = np.array([[33.0, 1.0, 10.0], [33.0, 59.0, 10.0]])
    rep = check_trajectory(a, p, box_map)
    zone, = rep.of_kind("clearance")
    assert zone.depth_m == pytest.approx(2.0, abs=1e-9)
    assert not rep.of_kind("collision")
    # without re-sampling both samples are far from the building and nothing is found
    assert check_trajectory(a, p, box_map, limits=SafetyLimits(resample=0)).ok


def test_collision_hidden_on_a_chord_inside_the_zone(box_map):
    # Both samples are 3 m from the building (inside the 5 m zone, outside the
    # vehicle radius); the chord between them cuts the building's corner.
    a = np.array([0.0, 1.0])
    p = np.array([[7.0, 14.0, 10.0], [14.0, 7.0, 10.0]])
    rep = check_trajectory(a, p, box_map)
    col, = rep.of_kind("collision")
    assert col.inside_building and col.depth_m > 0.5
    assert rep.of_kind("clearance")
    assert not check_trajectory(a, p, box_map, limits=SafetyLimits(resample=0)).of_kind("collision")


def test_altitude_band_and_tolerance(box_map):
    t = np.linspace(0, 10, 101)
    z = np.interp(t, [0, 2, 4, 6, 8, 10], [5, 1, 5, 39, 45, 39])   # band 2-40 m (map top)
    p = np.column_stack((np.full_like(t, 50.0), np.full_like(t, 5.0), z))
    rep = check_trajectory(t, p, box_map)
    low, = rep.of_kind("altitude_low")
    high, = rep.of_kind("altitude_high")
    assert low.start == pytest.approx(1.505) and low.end == pytest.approx(2.495)
    assert low.depth_m == pytest.approx(1.0) and low.worst_value_m == pytest.approx(1.0)
    assert high.start == pytest.approx(6.0 + 2.0 * 1.01 / 6.0)
    assert high.end == pytest.approx(8.0 + 2.0 * 4.99 / 6.0)
    assert high.depth_m == pytest.approx(5.0)
    # a custom band and the tolerance
    assert check_trajectory(t, p, box_map, limits=SafetyLimits(altitude_min_m=0.0,
                                                               altitude_max_m=46.0)).ok
    grazing = np.column_stack((np.full(3, 50.0), np.full(3, 5.0), [5, 40.005, 5]))
    assert check_trajectory([0, 1, 2], grazing, box_map).ok                 # 5 mm < 1 cm
    assert not check_trajectory([0, 1, 2], grazing, box_map,
                                limits=SafetyLimits(tolerance_m=0.0)).ok


def test_check_path_on_a_spline(box_map):
    straight = np.column_stack((np.linspace(0, 40, 6), np.full(6, 30.0), np.full(6, 10.0)))
    rep = check_path(straight, box_map)
    assert rep.axis == "arc_length_m"
    col, = rep.of_kind("collision")
    assert col.start == pytest.approx(9.51, abs=0.01) and col.end == pytest.approx(30.49, abs=0.01)
    clear = np.column_stack((np.linspace(0, 55, 6), np.full(6, 57.0), np.full(6, 30.0)))
    assert check_path(clear, box_map).ok
    assert check_path(clear, box_map, limits=SafetyLimits(clearance_m=15.0)).of_kind("clearance")


def test_limits_resolve_from_the_map(box_map):
    th = SafetyLimits().resolve(box_map)
    assert th == {"vehicle_radius_m": 0.5, "clearance_m": 5.0, "altitude_min_m": 2.0,
                  "altitude_max_m": 40.0, "tolerance_m": 0.01}
    with pytest.raises(ValueError):
        SafetyLimits(vehicle_radius_m=-1)


def test_certified_canyon_flight_is_clean(canyon_scenario, canyon_env, canyon_reference):
    from uavwindsim import simulate
    sim = simulate(canyon_reference, canyon_scenario.vehicle, canyon_scenario.controller,
                   canyon_scenario.simulation, environment=canyon_env)
    rep = check_flight(sim, canyon_env)
    assert rep.ok and rep.min_distance_m > 5.0
    assert check_path(canyon_scenario.control_points, canyon_env).ok


@pytest.fixture(scope="module")
def collision_run(canyon_scenario, tmp_path_factory):
    # straight line at 20 m through the 45 m building at x 150-190 (y 70-130)
    cp = np.column_stack((np.linspace(10, 290, 8), np.full(8, 100.0), np.full(8, 20.0)))
    sc = replace(canyon_scenario, name="canyon_direct", control_points=cp, knots=None,
                 mtsos=MTSOSSettings(max_arc_step_m=1.0, mode="kinematic_only"))
    out = tmp_path_factory.mktemp("collision")
    return run_scenario(sc, out / "run", verbose=False), out / "run", sc


def test_pipeline_reports_violations(collision_run):
    run, out, _ = collision_run
    col, = run.safety.of_kind("collision")
    assert col.depth_m == pytest.approx(20.5, abs=0.2)          # 20 m inside the building
    assert run.path_safety.of_kind("collision")[0].start == pytest.approx(139.5, abs=0.05)
    m = json.loads((out / "metrics.json").read_text())
    assert m["safety_ok"] is False and m["safety_collision_count"] == 1
    assert m["path_safety_collision_count"] == 1 and m["path_safety_collision_length_m"] > 40
    events = json.loads((out / "violations.json").read_text())
    assert events["axis"] == "time_s" and {e["kind"] for e in events["events"]} == {
        "collision", "clearance"}
    assert (out / "violations.csv").read_text().splitlines()[0].startswith("kind,start_s,end_s")
    assert (out / "path_violations.csv").read_text().splitlines()[0].startswith("kind,start_m")
    html = (out / "viewer.html").read_text()
    assert '"safety":{"axis":"time_s"' in html
    payload = events_payload(run.safety)
    assert payload["events"][0]["kind"] in ("collision", "clearance")


def test_stop_on_collision_and_cli(collision_run, tmp_path, capsys):
    _, _, sc = collision_run
    sc_file = tmp_path / "direct.json"
    sc.to_json(sc_file)
    d = json.loads(sc_file.read_text())
    d["environment"] = sc.environment                       # boxes are inline
    sc_file.write_text(json.dumps(d))
    assert main(["check-path", str(sc_file), "-o", str(tmp_path / "chk")]) == 1
    text = capsys.readouterr().out
    assert "collision: 1 event(s)" in text
    dmin = float(re.search(r"minimum distance to buildings (-?[\d.]+) m", text).group(1))
    assert dmin == pytest.approx(-20.0, abs=0.02)
    assert (tmp_path / "chk" / "path_violations.json").is_file()
    assert main(["check-path", str(sc_file), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["summary"]["collision_count"] == 1
    assert main(["run", str(sc_file), "-o", str(tmp_path / "stop"), "--no-viewer", "--no-figure",
                 "--stop-on-collision"]) == 0
    m = json.loads((tmp_path / "stop" / "metrics.json").read_text())
    assert m["termination"] == "obstacle_contact"


def test_scenario_round_trip_of_limits(tmp_path, canyon_scenario):
    sc = replace(canyon_scenario, safety=SafetyLimits(vehicle_radius_m=0.8, clearance_m=3.0))
    sc.to_json(tmp_path / "s.json")
    d = json.loads((tmp_path / "s.json").read_text())
    d["environment"] = sc.environment
    (tmp_path / "s.json").write_text(json.dumps(d))
    again = Scenario.from_json(tmp_path / "s.json")
    assert again.safety == sc.safety


@pytest.mark.parametrize("name, kinds", [
    ("collision_warsaw_direct", {"collision", "clearance"}),
    ("clearance_vienna_no_zone", {"clearance"}),
    ("altitude_sao_paulo", {"altitude_low", "altitude_high"}),
    ("wind_mismatch_warsaw", set()),                  # certified: violations only in flight
])
def test_bundled_examples_pre_flight(name, kinds):
    from pathlib import Path
    sc = Scenario.from_json(Path(__file__).resolve().parents[1] / "examples" / "safety" / f"{name}.json")
    rep = check_path(sc.control_points, sc.load_environment(), knots=sc.knots, step_m=0.25)
    assert {e.kind for e in rep.events} == kinds
