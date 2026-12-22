"""Scenario description: environment, path, wind, limits, vehicle and controller.

A scenario is a JSON file (or dict) with these sections; every section except
``environment`` and ``path`` is optional::

    {
      "name": "warsaw_W_10mps",
      "environment": {"city": "warsaw"},                 # or {"file": "map.npz"}
                                                         # or {"boxes": [...], "domain_m": [...]}
      "path": {"control_points": [[x, y, z], ...]},       # or {"control_points_csv": "cp.csv"}
      "wind": {"from": "W", "speed_mps": 10},             # or {"enu_mps": [10, 0, 0]}
      "true_wind": {"enu_mps": [12, 0, 0]},               # optional, defaults to "wind"
      "limits": {"airspeed_max": 20, ...},                # KinematicLimits fields
      "mtsos": {"max_arc_step_m": 0.25, "mode": "reference"},
      "vehicle": {"mass_kg": 2.0, ...},                   # VehicleParams fields
      "controller": {"horizontal_frequency_radps": 2.0, ...},
      "simulation": {"dt_s": 0.01, ...},
      "safety": {"vehicle_radius_m": 0.5, ...}            # SafetyLimits fields
    }

Relative file names are resolved against the folder of the scenario file.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .controller import ControllerParams
from .environment import VoxelMap
from .mtsos import KinematicLimits, MTSOSSettings, meteorological_wind
from .safety import SafetyLimits
from .simulator import SimulationSettings
from .vehicle import VehicleParams

def _wind_vector(spec: dict | None) -> np.ndarray:
    if spec is None:
        return np.zeros(3)
    if "enu_mps" in spec:
        w = np.asarray(spec["enu_mps"], dtype=float)
        if w.shape != (3,):
            raise ValueError("wind enu_mps needs three components")
        return w
    return meteorological_wind(spec.get("from", "CALM"), float(spec.get("speed_mps", 0.0)))


def _make(cls, values: dict | None):
    values = dict(values or {})
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


@dataclass
class Scenario:
    """Everything needed to plan and fly one trajectory."""
    name: str
    environment: dict
    control_points: np.ndarray
    knots: np.ndarray | None = None
    wind_enu_mps: np.ndarray = field(default_factory=lambda: np.zeros(3))
    true_wind_enu_mps: np.ndarray | None = None
    limits: KinematicLimits = field(default_factory=KinematicLimits)
    mtsos: MTSOSSettings = field(default_factory=MTSOSSettings)
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    controller: ControllerParams = field(default_factory=ControllerParams)
    simulation: SimulationSettings = field(default_factory=SimulationSettings)
    safety: SafetyLimits = field(default_factory=SafetyLimits)
    base_dir: Path = field(default_factory=Path.cwd)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.control_points = np.asarray(self.control_points, dtype=float)
        if self.control_points.ndim != 2 or self.control_points.shape[1] != 3 \
                or len(self.control_points) < 4:
            raise ValueError("path needs at least 4 control points with x, y, z")
        if self.knots is not None:
            self.knots = np.asarray(self.knots, dtype=float)
        self.wind_enu_mps = np.asarray(self.wind_enu_mps, dtype=float)
        if self.true_wind_enu_mps is not None:
            self.true_wind_enu_mps = np.asarray(self.true_wind_enu_mps, dtype=float)

    # ------------------------------------------------------------------ build
    def load_environment(self) -> VoxelMap:
        """Create the :class:`VoxelMap` described by ``environment``."""
        spec = self.environment
        alt_min = float(spec.get("altitude_min_m", 2.0))
        alt_max = spec.get("altitude_max_m")
        if "city" in spec:
            from .cities import load_city
            return load_city(spec["city"], altitude_min=alt_min, altitude_max=alt_max)
        if "file" in spec:
            path = Path(spec["file"])
            path = path if path.is_absolute() else self.base_dir / path
            return VoxelMap.from_packed_npz(path, origin=spec.get("origin_m", (0, 0, 0)),
                                            altitude_min=alt_min, altitude_max=alt_max,
                                            name=spec.get("name"))
        if "boxes" in spec:
            return VoxelMap.from_boxes(spec["boxes"], domain_m=spec["domain_m"],
                                       voxel_size_m=float(spec.get("voxel_size_m", 1.0)),
                                       clearance_m=float(spec.get("clearance_m", 5.0)),
                                       origin=spec.get("origin_m", (0, 0, 0)),
                                       altitude_min=alt_min, altitude_max=alt_max,
                                       name=spec.get("name", "boxes"))
        raise ValueError('environment needs "city", "file" or "boxes"')

    # ------------------------------------------------------------------- I/O
    @classmethod
    def from_dict(cls, data: dict, base_dir: str | Path = ".") -> "Scenario":
        base = Path(base_dir)
        path = data["path"]
        if "control_points" in path:
            cp = np.asarray(path["control_points"], dtype=float)
        elif "control_points_csv" in path:
            f = Path(path["control_points_csv"])
            cp = read_control_points_csv(f if f.is_absolute() else base / f)
        else:
            raise ValueError('path needs "control_points" or "control_points_csv"')
        wind = _wind_vector(data.get("wind"))
        true_wind = _wind_vector(data["true_wind"]) if data.get("true_wind") else None
        return cls(
            name=str(data.get("name", "scenario")), environment=dict(data["environment"]),
            control_points=cp, knots=path.get("knots"), wind_enu_mps=wind,
            true_wind_enu_mps=true_wind, limits=_make(KinematicLimits, data.get("limits")),
            mtsos=_make(MTSOSSettings, data.get("mtsos")),
            vehicle=_make(VehicleParams, data.get("vehicle")),
            controller=_make(ControllerParams, data.get("controller")),
            simulation=_make(SimulationSettings, data.get("simulation")),
            safety=_make(SafetyLimits, data.get("safety")),
            base_dir=base, metadata=dict(data.get("metadata", {})))

    @classmethod
    def from_json(cls, path: str | Path) -> "Scenario":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name, "environment": self.environment,
            "path": {"control_points": self.control_points.tolist()},
            "wind": {"enu_mps": self.wind_enu_mps.tolist()},
            "limits": asdict(self.limits), "mtsos": asdict(self.mtsos),
            "vehicle": asdict(self.vehicle), "controller": asdict(self.controller),
            "simulation": asdict(self.simulation), "safety": asdict(self.safety),
        }
        if self.knots is not None:
            out["path"]["knots"] = self.knots.tolist()
        if self.true_wind_enu_mps is not None:
            out["true_wind"] = {"enu_mps": self.true_wind_enu_mps.tolist()}
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def read_control_points_csv(path: str | Path) -> np.ndarray:
    """Read control points from a CSV with columns ``x_m, y_m, z_m`` (an index
    column such as ``control_index`` is ignored) or three unnamed columns."""
    text = Path(path).read_text(encoding="utf-8").strip().splitlines()
    header = [h.strip() for h in text[0].split(",")]
    try:
        [float(v) for v in header]
        rows, names = text, None
    except ValueError:
        rows, names = text[1:], header
    data = np.array([[float(v) for v in r.split(",")] for r in rows if r.strip()])
    if names is not None and all(n in names for n in ("x_m", "y_m", "z_m")):
        return data[:, [names.index("x_m"), names.index("y_m"), names.index("z_m")]]
    if data.shape[1] == 3:
        return data
    raise ValueError(f"{path}: expected columns x_m, y_m, z_m")
