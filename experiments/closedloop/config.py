"""Configuration, wind scenarios and hashes shared by all experiment modules."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from uavwindsim import ControllerParams, KinematicLimits, MTSOSSettings, SimulationSettings, VehicleParams
from uavwindsim.safety import SafetyLimits

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config.json"
DATA_DIR = ROOT / "data"          # versioned inputs and results
RUN_DIR = ROOT / "runs"           # work files: references, per-path logs (not versioned)

#: Package and experiment files that determine a trial; their digest is part of every key.
SOLVER_FILES = ("_vendor/wind_mtsos.py", "_vendor/bernstein_bounds.py", "mtsos.py", "reference.py",
                "environment.py")
FLIGHT_FILES = ("vehicle.py", "controller.py", "simulator.py", "safety.py", "environment.py",
                "reference.py")


@dataclass(frozen=True)
class Wind:
    """One wind scenario; ``angle_deg`` is the direction the vector points to,
    counter-clockwise from east (not the meteorological direction)."""
    id: str
    speed_mps: float
    angle_deg: float
    group: str

    @property
    def enu(self) -> np.ndarray:
        a = np.deg2rad(self.angle_deg)
        w = self.speed_mps * np.array([np.cos(a), np.sin(a), 0.0])
        return np.where(np.abs(w) < 1e-12, 0.0, w)

    @property
    def meteorological_deg(self) -> float | None:
        """Direction the wind blows FROM, clockwise from north; None in calm air."""
        return None if self.speed_mps == 0 else (270.0 - self.angle_deg) % 360.0


@lru_cache(maxsize=1)
def config() -> dict:
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def winds() -> dict[str, Wind]:
    return {w["id"]: Wind(**w) for w in config()["wind"]["scenarios"]}


def forecast() -> Wind:
    return winds()[config()["wind"]["forecast_id"]]


def limits() -> KinematicLimits:
    return KinematicLimits(**config()["limits"])


def mtsos_settings(step: float | None = None, mode: str = "reference") -> MTSOSSettings:
    return MTSOSSettings(max_arc_step_m=step or config()["mtsos"]["max_arc_step_m"], mode=mode)


def vehicle() -> VehicleParams:
    return VehicleParams(**config()["vehicle"])


def controller(estimate: str) -> ControllerParams:
    """``estimate``: "planned" (the wind of the speed profile) or "true"."""
    return ControllerParams(wind_estimate=estimate, **config()["controller"])


def simulation(dt: float | None = None) -> SimulationSettings:
    s = dict(config()["simulation"])
    if dt is not None:
        s["dt_s"] = dt
    return SimulationSettings(**s)


def safety_limits() -> SafetyLimits:
    e = config()["evaluation"]
    return SafetyLimits(vehicle_radius_m=e["vehicle_radius_m"], clearance_m=e["clearance_m"],
                        altitude_min_m=e["altitude_min_m"], altitude_max_m=e["altitude_max_m"],
                        tolerance_m=e["spatial_tolerance_m"])


def variant_winds(variant: str, true_wind: Wind) -> tuple[Wind, Wind]:
    """(wind of the speed profile, wind estimate of the controller)."""
    v = config()["variants"][variant]
    pick = {"forecast": forecast(), "true": true_wind}
    return pick[v["profile_wind"]], pick[v["estimate"]]


# ---------------------------------------------------------------------------- digests
def digest(obj, n: int = 20) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=_plain).encode()).hexdigest()[:n]


def _plain(v):
    if isinstance(v, np.ndarray):
        return [float(x).hex() for x in v.reshape(-1)]
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def _normalised(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


@lru_cache(maxsize=None)
def code_digest(kind: str) -> str:
    """Digest of the source files behind a result (``solver``, ``flight``, ``evaluate``, ``sixdof``)."""
    import uavwindsim
    pkg = Path(uavwindsim.__file__).parent
    here = Path(__file__).parent
    files = {"solver": [pkg / f for f in SOLVER_FILES],
             "flight": [pkg / f for f in FLIGHT_FILES],
             "evaluate": [pkg / "safety.py", pkg / "environment.py", here / "evaluate.py"],
             "sixdof": [pkg / f for f in FLIGHT_FILES] + [here / "sixdof.py"]}[kind]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + _normalised(f))
    return h.hexdigest()[:16]


def versions() -> dict:
    import casadi
    import scipy
    import uavwindsim
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "casadi": casadi.__version__, "uavwindsim": uavwindsim.__version__,
           "platform": platform.platform()}
    try:
        from importlib.metadata import version
        out["rotorpy"] = version("rotorpy")
    except Exception:
        out["rotorpy"] = None
    return out
