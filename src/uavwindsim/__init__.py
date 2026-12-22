"""uavwindsim: flight simulation of B-spline UAV trajectories in 3-D urban
environments with steady wind.

Pipeline
--------
1. :class:`~uavwindsim.environment.VoxelMap` - obstacles and clearance zone.
2. :func:`~uavwindsim.reference.plan_reference` - minimum-time speed profile on
   a fixed cubic B-spline with the wind-aware MTSOS solver.
3. :func:`~uavwindsim.simulator.simulate` - point-mass multirotor with a
   tracking controller flying that reference in (possibly mismatched) wind.
4. :mod:`~uavwindsim.safety` - collisions with buildings, clearance-zone and
   altitude-band violations of the planned path and of the flight.
5. :func:`~uavwindsim.metrics.flight_metrics`, the 3-D viewer and figures.

Real-city tiles (:mod:`uavwindsim.cities`) and collision-free example paths
(:mod:`uavwindsim.planning`) give ready-made environments and paths.

:func:`~uavwindsim.pipeline.run_scenario` runs all steps for a
:class:`~uavwindsim.scenario.Scenario`.
"""
__version__ = "0.1.0"

from .controller import ControllerParams, TrackingController
from .environment import VoxelMap
from .metrics import flight_metrics, timeseries_table
from .mtsos import KinematicLimits, MTSOSSettings, meteorological_wind, verify_vendored_solver
from .reference import ReferenceError, ReferenceTrajectory, plan_reference
from .scenario import Scenario
from .simulator import SimulationResult, SimulationSettings, simulate
from .vehicle import VehicleParams
from .pipeline import Run, run_scenario
from .cities import CITIES, city_metadata, load_city
from .planning import plan_example_path
from .safety import SafetyLimits, SafetyReport, check_flight, check_path

__all__ = [
    "__version__", "ControllerParams", "TrackingController", "VoxelMap", "flight_metrics",
    "timeseries_table", "KinematicLimits", "MTSOSSettings", "meteorological_wind",
    "verify_vendored_solver", "ReferenceError", "ReferenceTrajectory", "plan_reference",
    "Scenario", "SimulationResult",
    "SimulationSettings", "simulate", "VehicleParams", "Run", "run_scenario",
    "CITIES", "city_metadata", "load_city", "plan_example_path",
    "SafetyLimits", "SafetyReport", "check_flight", "check_path",
]
