"""Shared fixtures.

``canyon_*`` is a small street canyon of five boxes, defined here as a unit-test
geometry with known dimensions (it is not a map shipped with the package).
"""
from pathlib import Path

import numpy as np
import pytest

from uavwindsim import MTSOSSettings, Scenario, plan_reference

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

CANYON = {
    "name": "test_canyon_W5",
    "environment": {
        "name": "canyon", "domain_m": [300, 200, 60], "voxel_size_m": 1.0, "clearance_m": 5.0,
        "altitude_min_m": 2.0,
        "boxes": [[60, 0, 0, 100, 80, 40], [60, 120, 0, 100, 200, 35], [150, 70, 0, 190, 130, 45],
                  [230, 0, 0, 260, 60, 30], [230, 140, 0, 260, 200, 50]],
    },
    "path": {"control_points": [[10, 100, 5], [40, 100, 8], [80, 100, 12], [115, 100, 15],
                                [145, 50, 18], [200, 50, 18], [225, 100, 14], [260, 100, 9],
                                [290, 100, 5]]},
    "wind": {"from": "W", "speed_mps": 5.0},
    "mtsos": {"max_arc_step_m": 1.0, "mode": "reference"},
    "simulation": {"dt_s": 0.01, "settle_time_s": 10.0},
}


@pytest.fixture(scope="session")
def canyon_scenario():
    return Scenario.from_dict(CANYON)


@pytest.fixture(scope="session")
def canyon_env(canyon_scenario):
    return canyon_scenario.load_environment()


@pytest.fixture(scope="session")
def canyon_reference(canyon_scenario, canyon_env, tmp_path_factory):
    cache = tmp_path_factory.mktemp("mtsos_cache")
    return plan_reference(canyon_scenario.control_points, canyon_scenario.wind_enu_mps,
                          limits=canyon_scenario.limits, settings=canyon_scenario.mtsos,
                          environment=canyon_env, cache_dir=cache)


@pytest.fixture(scope="session")
def straight_reference():
    """Straight level path, kinematic-only (no environment)."""
    cp = np.column_stack((np.linspace(0, 200, 6), np.zeros(6), np.full(6, 20.0)))
    return plan_reference(cp, np.array([0.0, 0.0, 0.0]),
                          settings=MTSOSSettings(max_arc_step_m=1.0, mode="kinematic_only"))
