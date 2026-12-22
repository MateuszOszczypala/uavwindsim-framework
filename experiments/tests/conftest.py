import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavwindsim import MTSOSSettings, plan_reference  # noqa: E402


@pytest.fixture(scope="session")
def turn_points():
    return np.array([[0, 0, 30.], [60, 0, 30], [120, 0, 30], [150, 40, 32], [150, 100, 34], [150, 160, 34]])


@pytest.fixture(scope="session")
def turn(turn_points):
    """A 280 m path with one climbing turn, planned for wind (5, 3, 0) m/s."""
    return plan_reference(turn_points, np.array([5.0, 3.0, 0.0]),
                          settings=MTSOSSettings(max_arc_step_m=1.0, mode="kinematic_only"))
