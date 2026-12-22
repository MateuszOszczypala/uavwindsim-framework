"""Access to the wind-aware MTSOS reference solver.

The solver itself lives in ``uavwindsim/_vendor`` as two files
(``wind_mtsos.py`` and ``bernstein_bounds.py``). They are never edited; their
SHA-256 digests are listed in :data:`VENDORED_SHA256` and can be checked with
:func:`verify_vendored_solver`.

The vendored ``wind_mtsos.py`` imports ``bernstein_bounds`` as a top-level
module. :func:`load_solver` registers the vendored copy under that name before
importing the solver, so no directory has to be added to ``sys.path``.

Two in-memory adaptations are made, without touching the files:

* ``make_spline`` of the original accepts exactly 10 control points. It is
  replaced by :func:`_make_spline_any_size`, which calls the original for 10
  points and applies the same checks for any other number N >= 4 of control
  points of a clamped cubic B-spline. All other solver routines work on the
  knot spans and do not depend on N.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.interpolate import BSpline

VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"

#: SHA-256 digests of the vendored solver files.
VENDORED_SHA256 = {
    "wind_mtsos.py": "b8657773e5a2acc566da542fd7588ffea185dbaf962502ec012c74e0efd2a106",
    "bernstein_bounds.py": "d221c91e575da87444c5ed643f7828316d08f4061431ff015a044e409d688a72",
}


def verify_vendored_solver() -> dict[str, bool]:
    """Return ``{file name: digest matches}`` for the vendored solver files."""
    return {
        name: hashlib.sha256((VENDOR_DIR / name).read_bytes()).hexdigest() == digest
        for name, digest in VENDORED_SHA256.items()
    }


def _preload_windows_ipopt() -> str | None:
    """On Windows, load CasADi's IPOPT plugin DLL by full path before CasADi
    looks it up by name (helps with non-ASCII install paths). Returns an
    error message or ``None``."""
    if sys.platform != "win32":
        return None
    from ctypes import WinDLL
    import casadi
    dll = Path(casadi.__file__).resolve().with_name("libcasadi_nlpsol_ipopt.dll")
    if not dll.is_file():
        return f"Missing IPOPT DLL at {dll}"
    try:
        WinDLL(str(dll))
    except OSError as exc:
        return f"Windows could not load {dll}: {exc}"
    return None


@lru_cache(maxsize=1)
def load_solver() -> ModuleType:
    """Import and return the vendored ``wind_mtsos`` module (cached)."""
    _preload_windows_ipopt()
    bounds = importlib.import_module("uavwindsim._vendor.bernstein_bounds")
    previous = sys.modules.get("bernstein_bounds")
    sys.modules["bernstein_bounds"] = bounds
    try:
        module = importlib.import_module("uavwindsim._vendor.wind_mtsos")
    finally:
        if previous is not None:
            sys.modules["bernstein_bounds"] = previous
    original = module.make_spline

    def _make_spline_any_size(control_points, knots=None):
        """``make_spline`` for any number N >= 4 of control points.

        For N = 10 the original routine is called unchanged. For other N the
        same checks are applied: finite points, N + 4 clamped knots and simple,
        strictly increasing interior knots.
        """
        p = np.asarray(control_points, dtype=float)
        if p.ndim == 2 and p.shape == (10, 3):
            return original(control_points, knots)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4 or not np.isfinite(p).all():
            raise ValueError("Expected at least 4 finite [x, y, z] cubic B-spline control points")
        n = len(p)
        k = module.uniform_clamped_knots(n) if knots is None else np.asarray(knots, dtype=float)
        if (k.shape != (n + 4,) or not np.isfinite(k).all() or not np.all(k[:4] == 0)
                or not np.all(k[-4:] == 1) or not np.all(np.diff(k[3:n + 1]) > 0)):
            raise ValueError(f"Expected {n + 4} clamped knots with simple increasing interior knots")
        return BSpline(k, p, 3, extrapolate=False)

    module.make_spline = _make_spline_any_size
    module._original_make_spline = original
    return module


@dataclass(frozen=True)
class KinematicLimits:
    """Kinematic limits of the fixed-path speed optimisation.

    The defaults are illustrative, not those of a validated vehicle:
    Va = 20 m/s, At = 3, An = 5, A = 5 m/s^2, Vz+ = 4 m/s, Vz- = 3 m/s, Az+ = Az- = 3 m/s^2.
    """
    airspeed_max: float = 20.0       #: maximum airspeed Va [m/s]
    tangential_accel: float = 3.0    #: tangential acceleration and braking At [m/s^2]
    normal_accel: float = 5.0        #: normal (centripetal) acceleration An [m/s^2]
    total_accel: float = 5.0         #: total acceleration A [m/s^2]
    climb_speed: float = 4.0         #: maximum climb rate Vz+ [m/s]
    descent_speed: float = 3.0       #: maximum descent rate Vz- [m/s]
    upward_accel: float = 3.0        #: maximum upward acceleration Az+ [m/s^2]
    downward_accel: float = 3.0      #: maximum downward acceleration Az- [m/s^2]

    def to_solver(self):
        return load_solver().KinematicLimits(**asdict(self))


@dataclass(frozen=True)
class MTSOSSettings:
    """Settings of one MTSOS solve.

    ``max_arc_step_m`` is the largest arc-length mesh interval. A
    coarser mesh is much faster and gives a slightly longer time, because the
    limits hold on enclosures of whole intervals: on
    ``examples/warsaw_w_10mps.json`` about 1 % between 0.5 and 0.25 m.
    ``mode`` is ``"reference"`` (requires a voxel environment and certifies the
    whole curve against it) or ``"kinematic_only"`` (no geometry checks).
    ``overrides`` passes further fields of the solver's ``SolverSettings``.
    """
    max_arc_step_m: float = 0.25
    mode: str = "reference"
    overrides: dict = field(default_factory=dict)

    def to_solver(self):
        cfg = dict(self.overrides)
        cfg["max_arc_step"] = float(self.max_arc_step_m)
        return load_solver().SolverSettings(**cfg)


def meteorological_wind(direction_from: str, speed_mps: float) -> np.ndarray:
    """ENU wind vector of a wind that blows FROM a compass direction.

    ``direction_from`` is one of N, NE, E, SE, S, SW, W, NW or an angle in
    degrees clockwise from north given as a string or number. A westerly wind
    (``"W"``) flows towards +x (east).
    """
    names = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}
    key = str(direction_from).strip().upper()
    if key in ("CALM", "NONE") or float(speed_mps) == 0.0:
        return np.zeros(3)
    deg = float(names[key]) if key in names else float(direction_from)
    rad = np.deg2rad(deg)
    # Wind comes from bearing `deg`, so it flows towards bearing deg + 180.
    return np.array([-np.sin(rad) * speed_mps, -np.cos(rad) * speed_mps, 0.0])
