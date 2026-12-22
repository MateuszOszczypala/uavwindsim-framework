"""Minimum-time reference trajectory on a fixed B-spline (wind-aware MTSOS).

:func:`plan_reference` solves the fixed-path speed optimisation for a cubic
B-spline in a steady, uniform wind and returns a :class:`ReferenceTrajectory`.
The optimised quantity is the ground speed along the path; the maximum
airspeed bounds it through the wind triangle.

:class:`ReferenceTrajectory` evaluates the time-parameterised reference
``p(t), v(t), a(t)`` at any times, vectorised:

* within each mesh interval the squared speed is linear in arc length, so the
  tangential acceleration is constant and the speed is linear in time;
* the arc length ``s(t)`` follows exactly; the spline parameter ``u(s)`` is
  found by Newton steps on the Gauss-Legendre arc-length integral inside the
  interval;
* ``v = V T`` and ``a = a_t T + V^2 q``, with the unit tangent ``T`` and the
  curvature vector ``q = dT/ds``.

This is the same construction as ``sample_time_trajectory`` of the solver,
but returns vectors and handles many samples at once. After the final time
the reference rests at the goal.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from .mtsos import KinematicLimits, MTSOSSettings, load_solver, VENDORED_SHA256

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


class ReferenceError(RuntimeError):
    """MTSOS did not return a usable speed profile."""


@dataclass
class ReferenceTrajectory:
    """Time-parameterised minimum-time reference on a fixed cubic B-spline."""
    control_points: np.ndarray
    knots: np.ndarray
    wind_enu_mps: np.ndarray
    limits: KinematicLimits
    status: str
    reason: str
    u_nodes: np.ndarray = field(repr=False)
    s_nodes: np.ndarray = field(repr=False)
    t_nodes: np.ndarray = field(repr=False)
    speed_nodes: np.ndarray = field(repr=False)
    accel_intervals: np.ndarray = field(repr=False)
    diagnostics: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.control_points = np.asarray(self.control_points, dtype=float)
        self.knots = np.asarray(self.knots, dtype=float)
        self.wind_enu_mps = np.asarray(self.wind_enu_mps, dtype=float)
        self.spline = BSpline(self.knots, self.control_points, 3, extrapolate=False)
        self._d1 = self.spline.derivative(1)
        self._d2 = self.spline.derivative(2)

    # ------------------------------------------------------------- properties
    @property
    def duration(self) -> float:
        """Minimum traversal time T_ref [s]."""
        return float(self.t_nodes[-1])

    @property
    def path_length(self) -> float:
        return float(self.s_nodes[-1])

    @property
    def start(self) -> np.ndarray:
        return self.control_points[0].copy()

    @property
    def goal(self) -> np.ndarray:
        return self.control_points[-1].copy()

    # ------------------------------------------------------------- evaluation
    def _u_of_s(self, index: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Spline parameter at arc length ``s`` inside mesh interval ``index``."""
        ua, ub = self.u_nodes[index], self.u_nodes[index + 1]
        sa, sb = self.s_nodes[index], self.s_nodes[index + 1]
        target = s - sa
        frac = np.where(sb > sa, target / np.where(sb > sa, sb - sa, 1.0), 0.0)
        u = ua + np.clip(frac, 0.0, 1.0) * (ub - ua)
        for _ in range(6):
            half = 0.5 * (u - ua)
            nodes = ua[:, None] + half[:, None] * (_GL_X[None, :] + 1.0)
            speed = np.linalg.norm(self._d1(nodes.reshape(-1)), axis=1).reshape(nodes.shape)
            length = half * (speed @ _GL_W)
            deriv = np.linalg.norm(self._d1(u), axis=1)
            step = (length - target) / np.maximum(deriv, 1e-300)
            u = np.clip(u - step, ua, ub)
            if np.max(np.abs(step * deriv), initial=0.0) < 1e-11:
                break
        return u

    def sample(self, times: np.ndarray) -> dict[str, np.ndarray]:
        """Reference state at ``times`` [s].

        Returns arrays: ``time_s``, ``arc_length_m``, ``u``, ``position_m``
        (n, 3), ``velocity_mps`` (n, 3, ground velocity), ``acceleration_mps2``
        (n, 3), ``ground_speed_mps``, ``tangential_accel_mps2``,
        ``unit_tangent``, ``curvature_vector`` (n, 3, ``dT/ds``) and
        ``air_velocity_mps`` (n, 3). Times after the end give the goal at rest.
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        T = self.duration
        tc = np.clip(t, 0.0, T)
        n = len(self.s_nodes) - 1
        i = np.clip(np.searchsorted(self.t_nodes, tc, side="right") - 1, 0, n - 1)
        tau = tc - self.t_nodes[i]
        dt = self.t_nodes[i + 1] - self.t_nodes[i]
        frac = np.clip(tau / dt, 0.0, 1.0)
        v_left = self.speed_nodes[i]
        speed = (1.0 - frac) * v_left + frac * self.speed_nodes[i + 1]
        s = self.s_nodes[i] + 0.5 * (v_left + speed) * tau
        s = np.clip(s, self.s_nodes[i], self.s_nodes[i + 1])
        accel_t = self.accel_intervals[i].copy()
        u = self._u_of_s(i, s)
        u[tc >= T] = self.u_nodes[-1]
        r1 = self._d1(u)
        r2 = self._d2(u)
        norm = np.linalg.norm(r1, axis=1)
        tangent = r1 / norm[:, None]
        curvature = np.cross(np.cross(r1, r2), r1) / norm[:, None] ** 4
        position = self.spline(u)
        velocity = speed[:, None] * tangent
        accel = accel_t[:, None] * tangent + (speed ** 2)[:, None] * curvature
        after = t > T
        if np.any(after):
            position[after] = self.goal
            velocity[after] = 0.0
            accel[after] = 0.0
            speed[after] = 0.0
            accel_t[after] = 0.0
            s[after] = self.path_length
        return {
            "time_s": t, "arc_length_m": s, "u": u, "position_m": position,
            "velocity_mps": velocity, "acceleration_mps2": accel,
            "ground_speed_mps": speed, "tangential_accel_mps2": accel_t,
            "unit_tangent": tangent, "curvature_vector": curvature,
            "air_velocity_mps": velocity - self.wind_enu_mps,
        }

    def curve(self, count: int = 2001) -> np.ndarray:
        """Points of the B-spline, equally spaced in the spline parameter."""
        return self.spline(np.linspace(0.0, 1.0, count))

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz`` file (reload with :meth:`load`)."""
        meta = {"status": self.status, "reason": self.reason, "limits": asdict(self.limits),
                "diagnostics": self.diagnostics}
        np.savez_compressed(
            path, control_points=self.control_points, knots=self.knots,
            wind_enu_mps=self.wind_enu_mps, u_nodes=self.u_nodes, s_nodes=self.s_nodes,
            t_nodes=self.t_nodes, speed_nodes=self.speed_nodes,
            accel_intervals=self.accel_intervals,
            meta=np.array(json.dumps(meta, default=_json_default)))

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceTrajectory":
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            return cls(d["control_points"], d["knots"], d["wind_enu_mps"],
                       KinematicLimits(**meta["limits"]), meta["status"], meta["reason"],
                       d["u_nodes"], d["s_nodes"], d["t_nodes"], d["speed_nodes"],
                       d["accel_intervals"], meta.get("diagnostics", {}))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def reference_key(control_points, knots, wind, limits: KinematicLimits,
                  settings: MTSOSSettings, environment_fingerprint: str | None) -> str:
    """Cache key of one MTSOS problem."""
    h = hashlib.sha256()
    for arr in (control_points, knots, wind):
        h.update(np.ascontiguousarray(np.asarray(arr, dtype=float)).tobytes())
    h.update(json.dumps([asdict(limits), asdict(settings), environment_fingerprint,
                         VENDORED_SHA256], sort_keys=True, default=str).encode())
    return h.hexdigest()[:24]


def plan_reference(control_points, wind_enu_mps, *, knots=None,
                   limits: KinematicLimits | None = None,
                   settings: MTSOSSettings | None = None,
                   environment=None, cache_dir: str | Path | None = None,
                   require_accepted: bool = True) -> ReferenceTrajectory:
    """Solve the wind-aware MTSOS problem on a fixed cubic B-spline.

    Parameters
    ----------
    control_points:
        ``(N, 3)`` control points [m] of a clamped cubic B-spline (N >= 4).
    wind_enu_mps:
        Steady wind vector (east, north, up) [m/s]; the vertical part must be 0
        and its magnitude below the maximum airspeed.
    knots:
        ``N + 4`` clamped knots; uniform interior knots if omitted.
    environment:
        :class:`~uavwindsim.environment.VoxelMap`. Required in ``"reference"``
        mode, where the whole curve is certified against its prohibited voxels.
    cache_dir:
        If given, results are stored there and reused for identical problems.
    require_accepted:
        Raise :class:`ReferenceError` unless the solver accepted the profile.
    """
    solver = load_solver()
    limits = limits or KinematicLimits()
    settings = settings or MTSOSSettings()
    cp = np.asarray(control_points, dtype=float)
    k = solver.uniform_clamped_knots(len(cp)) if knots is None else np.asarray(knots, dtype=float)
    w = np.asarray(wind_enu_mps, dtype=float)
    fp = environment.fingerprint() if environment is not None else None
    cache_file = None
    if cache_dir is not None:
        cache_file = Path(cache_dir) / f"mtsos_{reference_key(cp, k, w, limits, settings, fp)}.npz"
        if cache_file.exists():
            return ReferenceTrajectory.load(cache_file)
    kwargs = {}
    if settings.mode == "reference":
        if environment is None:
            raise ValueError('MTSOS mode "reference" needs an environment')
        kwargs = dict(voxel_environment=environment.to_solver_environment(),
                      expected_start=cp[0], expected_goal=cp[-1])
    result = solver.solve_wind_mtsos(cp, w, limits.to_solver(), settings.to_solver(), knots=k,
                                     mode=settings.mode, **kwargs)
    if not result.solved or (require_accepted and settings.mode == "reference"
                             and not result.accepted):
        raise ReferenceError(f"MTSOS status {result.status}: {result.reason}")
    ref = ReferenceTrajectory(
        cp, k, w, limits, result.status, result.reason, result.u, result.s, result.t,
        result.speed_ground, result.tangential_accel_interval, dict(result.diagnostics))
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        ref.save(cache_file)
    return ref
