"""Wind-aware, fixed-path MTSOS reference solver for cubic 3-D B-splines.

Implements the fixed-path reference solver and final geometry checks in
Sections 3.2, 3.3 and 3.6 of UAV_Methodology_Wind_verified.docx.

The optimized speed is ground speed. Steady, uniform wind changes the
ground-speed bound imposed by the fixed maximum airspeed.
The fixed-path program is convex; it is solved with CasADi/Ipopt, not the
original specialized MTSOS C solver.

Requirements: numpy, scipy, casadi. Matplotlib is optional for plots.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import casadi as ca
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import BSpline
from scipy.optimize import brentq

from bernstein_bounds import (bezier_spans, box_norm_bounds, down,
                              enclose_fraction, linear_bounds, product_bounds,
                              ratio_bounds, split_bezier_half, sum_outward, up)

class RegularityUnresolved(ValueError):
    """A strictly positive derivative lower bound could not be established."""


@dataclass(frozen=True)
class KinematicLimits:
    airspeed_max: float  # Va [m/s]
    tangential_accel: float  # At [m/s²], acceleration and braking
    normal_accel: float  # An [m/s²]
    total_accel: float  # A [m/s²]
    climb_speed: float  # Vz+ [m/s]
    descent_speed: float  # Vz- [m/s]
    upward_accel: float  # Az+ [m/s²]
    downward_accel: float  # Az- [m/s²]

    def __post_init__(self) -> None:
        if any(not (math.isfinite(v) and v > 0) for v in asdict(self).values()):
            raise ValueError("Every kinematic limit must be finite and strictly positive")


@dataclass(frozen=True)
class SolverSettings:
    # Set max_arc_step=0.05 for the intended fine reference grid. A larger
    # step is deliberately used for interactive demonstrations/quick checks.
    max_arc_step: float = 1.0  # [m]
    geometric_samples: int = 2001  # search/screen grid including endpoints
    final_geometric_samples: int = 5001  # separately prescribed final grid
    endpoint_tolerance_m: float = 1e-8
    diagnostic_interior_samples: int = 3  # independent kinematic grid / interval
    diagnostic_gauss_order: int = 16
    arc_abs_tol: float = 1e-10  # quadrature [m]
    arc_rel_tol: float = 1e-10
    derivative_rel_floor: float = 1e-10  # compared with upper derivative bound
    max_refinement_depth: int = 22
    max_intervals: int = 60000
    bound_rel_margin: float = 1e-11  # additional inward margin on speed caps
    ipopt_tol: float = 1e-9
    ipopt_max_iter: int = 2000
    primal_tol: float = 1e-6  # dimensionless maximum relative violations
    speed_cap_rel_tol: float = 1e-6
    diagnostic_relative_tol: float = 1e-6
    stationarity_tol: float = 1e-5
    dual_tol: float = 1e-4
    complementarity_tol: float = 1e-5
    max_geometry_depth: int = 22
    max_geometry_boxes: int = 100000

    def __post_init__(self) -> None:
        positive = (self.max_arc_step, self.arc_abs_tol, self.arc_rel_tol,
                    self.derivative_rel_floor, self.ipopt_tol, self.primal_tol,
                    self.speed_cap_rel_tol, self.diagnostic_relative_tol,
                    self.stationarity_tol, self.dual_tol, self.complementarity_tol)
        if any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Mesh, solver and verification tolerances must be finite and positive")
        if min(self.geometric_samples, self.final_geometric_samples, self.max_intervals) < 2:
            raise ValueError("At least two geometry samples and two intervals are required")
        if self.final_geometric_samples < self.geometric_samples:
            raise ValueError("Final geometric grid must be at least as dense as screening grid")
        if not math.isfinite(self.endpoint_tolerance_m) or self.endpoint_tolerance_m < 0:
            raise ValueError("Endpoint tolerance must be finite and nonnegative")
        if self.diagnostic_interior_samples < 1 or self.diagnostic_gauss_order < 4:
            raise ValueError("Independent kinematic diagnostics require sampling and quadrature")
        if (self.max_refinement_depth < 0 or not math.isfinite(self.bound_rel_margin)
                or not 0 <= self.bound_rel_margin < 0.1):
            raise ValueError("Invalid subdivision depth or bound margin")
        if self.max_geometry_depth < 0 or self.max_geometry_boxes < 1:
            raise ValueError("Invalid continuous geometry subdivision limits")


@dataclass(frozen=True)
class VoxelEnvironment:
    """Precomputed inadmissible voxels, shape (nx, ny, nz), ordered x/y/z.

    ``blocked`` must already include obstacles AND their prescribed exclusion
    or clearance zones. Voxel construction/dilation is a separate process.
    Internal faces go to the higher index; a point on the outer upper face
    belongs to the final voxel. Membership is checked before indexing.
    """

    origin: tuple[float, float, float]
    size: tuple[float, float, float]
    blocked: np.ndarray = field(repr=False)
    altitude_min: float = -math.inf
    altitude_max: float = math.inf

    def __post_init__(self) -> None:
        arr = np.asarray(self.blocked)
        if arr.ndim != 3 or any(n <= 0 for n in arr.shape):
            raise ValueError("blocked must be a nonempty 3-D array indexed [x,y,z]")
        if arr.dtype != np.dtype("bool"):
            raise ValueError("blocked must have bool dtype; True means unavailable")
        if len(self.origin) != 3 or len(self.size) != 3:
            raise ValueError("origin and size must each have three entries")
        if not np.isfinite(self.origin).all() or not np.isfinite(self.size).all():
            raise ValueError("Nonfinite voxel grid origin/size")
        if not (np.asarray(self.size) > 0).all() or not self.altitude_min <= self.altitude_max:
            raise ValueError("Invalid voxel sizes or altitude limits")
        object.__setattr__(self, "blocked", arr)

    def check(self, positions: np.ndarray) -> tuple[bool, str]:
        p = np.asarray(positions, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            return False, "nonfinite_or_invalid_positions"
        origin = np.asarray(self.origin)
        spacing = np.asarray(self.size)
        end = origin + spacing * np.asarray(self.blocked.shape)
        inside = np.logical_and(p >= origin, p <= end).all(axis=1)
        if not inside.all():
            return False, f"outside_environment_at_sample_{int(np.flatnonzero(~inside)[0])}"
        altitude = (p[:, 2] >= self.altitude_min) & (p[:, 2] <= self.altitude_max)
        if not altitude.all():
            return False, f"altitude_violation_at_sample_{int(np.flatnonzero(~altitude)[0])}"
        # The upper domain face has no index n; explicitly assign n-1.
        indices = np.floor((p - origin) / spacing).astype(np.int64)
        indices = np.minimum(indices, np.asarray(self.blocked.shape) - 1)
        hits = self.blocked[indices[:, 0], indices[:, 1], indices[:, 2]]
        if hits.any():
            return False, f"blocked_voxel_at_sample_{int(np.flatnonzero(hits)[0])}"
        return True, "sampled_geometry_accepted"

    def check_continuous(self, spline: BSpline, *, max_depth: int = 22,
                         max_boxes: int = 100000) -> tuple[str, str, int]:
        """Certify the complete spline against closed inadmissible voxels."""
        if max_depth < 0 or max_boxes < 1:
            raise ValueError("Invalid continuous geometry subdivision limits")
        origin = tuple(Fraction(float(v)) for v in self.origin)
        size = tuple(Fraction(float(v)) for v in self.size)
        domain_end = tuple(o + d*n for o,d,n in zip(origin,size,self.blocked.shape))
        altitude_lo = (Fraction(float(self.altitude_min)) if math.isfinite(self.altitude_min)
                       else self.altitude_min)
        altitude_hi = (Fraction(float(self.altitude_max)) if math.isfinite(self.altitude_max)
                       else self.altitude_max)
        domain_lo = (*origin[:2], max(origin[2], altitude_lo))
        domain_hi = (*domain_end[:2], min(domain_end[2], altitude_hi))

        def inside(lo, hi):
            return all(lower <= a <= b <= upper
                       for a,b,lower,upper in zip(lo,hi,domain_lo,domain_hi))

        def intersects_blocked(lo, hi):
            ranges = tuple(slice(max(0, math.ceil((a-o)/d)-1),
                                 min(n, math.floor((b-o)/d)+1))
                           for a,b,o,d,n in zip(lo,hi,origin,size,self.blocked.shape))
            return bool(self.blocked[ranges].any())

        stack = [(span.control, 0) for span in reversed(bezier_spans(spline))]
        examined = 0
        unresolved = False
        while stack and examined < max_boxes:
            control, depth = stack.pop()
            examined += 1
            axes = tuple(zip(*control))
            lo, hi = tuple(map(min, axes)), tuple(map(max, axes))
            if inside(lo, hi) and not intersects_blocked(lo, hi):
                continue
            # A Bézier endpoint lies on the curve. An interior control point
            # can lie in a blocked voxel even when the curve is clear.
            for p in (control[0], control[-1]):
                if not inside(p, p):
                    return "GEOMETRIC_REJECTION", "continuous_domain_or_altitude_violation", examined
                if intersects_blocked(p, p):
                    return "GEOMETRIC_REJECTION", "continuous_blocked_voxel_intersection", examined
            if depth >= max_depth:
                unresolved = True
                continue
            left, right = split_bezier_half(control)
            stack.extend(((right, depth+1), (left, depth+1)))
        if stack or unresolved:
            return "GEOMETRY_UNRESOLVED", "continuous_subdivision_limit", examined
        return "CERTIFIED", "continuous_geometry_certified", examined

@dataclass
class IntervalBound:
    curvature_upper: float  # K_i [1/m]
    ground_speed_lower_cap: float  # W_i [m/s]
    tangent_z_min: float
    tangent_z_max: float
    tangent_derivative_z_min: float  # q_z=d(tau_z)/ds [1/m]
    tangent_derivative_z_max: float
    derivative_norm_lower: float  # m_i [m / unit spline u]
    derivative_norm_upper: float  # M_i [m / unit spline u]
    arc_length_lower: float
    arc_length_upper: float


@dataclass
class PreparedMesh:
    spline: BSpline = field(repr=False)
    u: np.ndarray
    s: np.ndarray
    h: np.ndarray
    bounds: list[IntervalBound] = field(repr=False)
    max_arc_step_actual: float
    wind: np.ndarray
    preparation_seconds: float

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def intervals(self) -> int:
        return len(self.bounds)


@dataclass
class MTSOSResult:
    status: str
    reason: str
    duration: float | None
    path_length: float | None
    u: np.ndarray | None = field(default=None, repr=False)
    s: np.ndarray | None = field(default=None, repr=False)
    xyz: np.ndarray | None = field(default=None, repr=False)
    t: np.ndarray | None = field(default=None, repr=False)
    speed_ground: np.ndarray | None = field(default=None, repr=False)
    speed_squared: np.ndarray | None = field(default=None, repr=False)
    tangential_accel_interval: np.ndarray | None = field(default=None, repr=False)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status == "ACCEPTED"

    @property
    def solved(self) -> bool:
        """Valid kinematic solve; may still lack required reference geometry checks."""
        return self.status in {"ACCEPTED", "KINEMATIC_ONLY"}

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status, "reason": self.reason, "duration_s": self.duration,
            "path_length_m": self.path_length, "diagnostics": self.diagnostics,
        }

    def save(self, folder: str | Path) -> None:
        """Save JSON metadata and node/interval CSV for reproducibility."""
        destination = Path(folder)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        if self.s is None:
            return
        # Interior acceleration has two one-sided values; save intervals
        # separately so the acceleration jumps are not hidden.
        np.savetxt(
            destination / "nodes.csv",
            np.column_stack((self.u, self.s, self.t, self.xyz, self.speed_ground, self.speed_squared)),
            delimiter=",", header="u,s_m,t_s,x_m,y_m,z_m,ground_speed_mps,x_m2ps2", comments="",
        )
        np.savetxt(
            destination / "intervals.csv",
            np.column_stack((self.s[:-1], self.s[1:], self.tangential_accel_interval)),
            delimiter=",", header="s_start_m,s_end_m,tangential_accel_mps2", comments="",
        )


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def uniform_clamped_knots(n_control_points: int = 10, degree: int = 3) -> np.ndarray:
    """Simple, equally spaced interior knots with clamped endpoints."""
    if n_control_points < degree + 1:
        raise ValueError("Insufficient control points")
    interior = n_control_points - degree - 1
    return np.concatenate((np.zeros(degree + 1),
                           np.arange(1, interior + 1) / (interior + 1),
                           np.ones(degree + 1)))


def make_spline(control_points: np.ndarray, knots: np.ndarray | None = None) -> BSpline:
    """Construct the prescribed 10-control-point, regular cubic B-spline."""
    p = np.asarray(control_points, dtype=float)
    if p.shape != (10, 3) or not np.isfinite(p).all():
        raise ValueError("Expected 10 finite [x,y,z] cubic B-spline control points")
    k = uniform_clamped_knots() if knots is None else np.asarray(knots, dtype=float)
    if k.shape != (14,) or not np.isfinite(k).all():
        raise ValueError("Expected 14 finite clamped cubic spline knots")
    if (not np.all(k[:4] == 0) or not np.all(k[-4:] == 1)
            or not np.all(np.diff(k[4:10]) > 0)
            or not (0 < k[4] and k[9] < 1)):
        raise ValueError("Expected six strictly increasing simple knots in (0,1)")
    return BSpline(k, p, 3, extrapolate=False)


def _spline_positions(spline: BSpline, u: np.ndarray) -> np.ndarray:
    # Evaluating displacements keeps constant coordinates exact, including
    # paths that lie on a permitted altitude or environment boundary.
    origin = spline.c[0]
    centered = BSpline(spline.t, spline.c - origin, spline.k, extrapolate=False)
    return centered(u) + origin


def meteorological_wind(direction_from: str, magnitude: float) -> np.ndarray:
    """ENU flow vector. 'N' means wind COMES FROM north (flows toward -y)."""
    if not math.isfinite(magnitude) or magnitude < 0:
        raise ValueError("Wind speed must be finite and nonnegative")
    unit_flow = {
        "N": (0, -1, 0), "E": (-1, 0, 0),
        "S": (0, 1, 0), "W": (1, 0, 0),
        "CALM": (0, 0, 0),
    }
    label = direction_from.strip().upper()
    if label not in unit_flow:
        raise ValueError("Use N/E/S/W/CALM (meteorological 'from' direction)")
    if label == "CALM" and magnitude != 0:
        raise ValueError("CALM requires zero magnitude")
    return magnitude * np.asarray(unit_flow[label], dtype=float)


def _wind_budget(wind: np.ndarray, max_airspeed: float) -> tuple[float, float]:
    """Lower bound on Va² - W² and upper bound on W for exact input floats."""
    if wind.shape != (3,) or not np.isfinite(wind).all() or wind[2] != 0:
        raise ValueError("Wind must be a finite, horizontal ENU vector")
    if not math.isfinite(max_airspeed) or max_airspeed <= 0:
        raise ValueError("Maximum airspeed must be finite and positive")
    wind_sq = sum(Fraction(float(v))**2 for v in wind[:2])
    budget = Fraction(float(max_airspeed))**2 - wind_sq
    if budget <= 0:
        raise ValueError("Methodology requires |wind| < maximum airspeed")
    budget_lo, _ = enclose_fraction(budget)
    _, wind_sq_hi = enclose_fraction(wind_sq)
    if budget_lo <= 0:
        raise ValueError("Airspeed margin is outside the supported numeric range")
    w_hi = float(up(math.sqrt(wind_sq_hi))) if wind_sq else 0.
    return budget_lo, w_hi


def wind_ground_speed_cap(tangent: np.ndarray, wind: np.ndarray,
                          max_airspeed: float) -> np.ndarray:
    """Directional cap for a unit tangent, using the stable positive root."""
    w = np.asarray(wind, dtype=float)
    tau = np.asarray(tangent, dtype=float)
    budget, _ = _wind_budget(w, max_airspeed)
    beta = np.sum(tau * w, axis=-1)
    root = np.hypot(np.sqrt(budget), beta)
    return np.where(beta >= 0, root + beta, budget / (root + np.abs(beta)))


def _positive_power(value: float, exponent: int, rounding) -> float:
    result = value
    for _ in range(1, exponent):
        result = rounding(result * value)
    return float(result)


def _interval_geometry_bounds(spline: BSpline, ua: float, ub: float,
                              wind: np.ndarray, limits: KinematicLimits,
                              settings: SolverSettings, *, span=None,
                              budget=None) -> IntervalBound | None:
    """Enclose derivatives, directional limits and physical interval length."""
    if not ua < ub:
        return None
    if span is None:
        span = next(seg for seg in bezier_spans(spline)
                    if float(seg.left) <= ua < ub <= float(seg.right))
    if budget is None:
        budget = _wind_budget(wind, limits.airspeed_max)
    budget_lo, wind_norm_hi = budget
    (d_lo, d_hi), (c_lo, c_hi), (fz_lo, fz_hi) = span.bounds_on(ua, ub)

    _, d_norm_hi = box_norm_bounds(d_lo, d_hi)
    upper_norm = float(np.max(d_norm_hi))
    lower_norm, _ = box_norm_bounds(d_lo.min(axis=0), d_hi.max(axis=0))
    # Use an arbitrary fixed direction near the middle derivative to get
    # tight tangent bounds on nearly straight paths with variable |r'|.
    center = d_lo[1] / 2 + d_hi[1] / 2
    center_norm_lo, center_norm_hi = box_norm_bounds(center, center)
    axial_lo = float(np.min(linear_bounds(d_lo, d_hi, center)[0]))
    if axial_lo > 0:
        lower_norm = max(lower_norm, down(axial_lo / center_norm_hi))
    norm4_lo = _positive_power(lower_norm, 4, down)
    norm4_hi = _positive_power(upper_norm, 4, up)
    if (not np.isfinite([lower_norm, upper_norm, norm4_hi]).all()
            or lower_norm <= settings.derivative_rel_floor * upper_norm
            or norm4_lo <= np.finfo(float).tiny):
        return None

    _, c_norm_hi = box_norm_bounds(c_lo, c_hi)
    curvature = up(c_norm_hi.max() / _positive_power(lower_norm, 3, down))
    tz_lo, tz_hi = ratio_bounds(d_lo[:,2].min(), d_hi[:,2].max(),
                                lower_norm, upper_norm)
    qz_lo, qz_hi = ratio_bounds(fz_lo.min(), fz_hi.max(), norm4_lo, norm4_hi)
    beta_lo_coeff = linear_bounds(d_lo, d_hi, wind)[0].min()
    beta_lo = ratio_bounds(beta_lo_coeff, beta_lo_coeff, lower_norm, upper_norm)[0]
    if axial_lo > 0 and center_norm_lo > 0:
        cx, cy, cz = center
        crosses = [linear_bounds(d_lo, d_hi, np.array(weights))
                   for weights in ((0.,cz,-cy), (-cz,0.,cx), (cy,-cx,0.))]
        _, cross_norm_hi = box_norm_bounds(np.column_stack([lo for lo,_ in crosses]),
                                           np.column_stack([hi for _,hi in crosses]))
        radius = up(cross_norm_hi.max() / axial_lo)
        axis_z_lo, axis_z_hi = ratio_bounds(cz, cz, center_norm_lo, center_norm_hi)
        tz_lo = max(tz_lo, down(axis_z_lo - radius))
        tz_hi = min(tz_hi, up(axis_z_hi + radius))
        center_beta_lo, center_beta_hi = linear_bounds(center, center, wind)
        axis_beta_lo = ratio_bounds(center_beta_lo, center_beta_hi,
                                    center_norm_lo, center_norm_hi)[0]
        beta_lo = max(beta_lo, down(axis_beta_lo - up(wind_norm_hi * radius)))
    tz_lo, tz_hi = max(-1., tz_lo), min(1., tz_hi)
    beta_lo = max(-wind_norm_hi, beta_lo)
    if beta_lo < 0:
        root_hi = up(math.sqrt(up(budget_lo + up(beta_lo * beta_lo))))
        wcap = down(budget_lo / up(root_hi - beta_lo))
    else:
        root_lo = down(math.sqrt(max(0., down(budget_lo + down(beta_lo * beta_lo)))))
        wcap = down(beta_lo + root_lo)
    wcap = down(wcap * down(1-settings.bound_rel_margin))

    # Integrating the Bézier derivative gives the chord lower bound and
    # control-polygon upper bound. The derivative norm also bounds the integral.
    du_lo, du_hi = enclose_fraction(Fraction(float(ub))-Fraction(float(ua)))
    chord_norm_lo, _ = box_norm_bounds(sum_outward(d_lo.T, down), sum_outward(d_hi.T, up))
    h_lo = max(down(du_lo * lower_norm), down(du_lo * down(chord_norm_lo / 3)))
    h_hi = min(up(du_hi * upper_norm),
               up(du_hi * up(sum_outward(d_norm_hi, up) / 3)))
    values = (curvature, wcap, tz_lo, tz_hi, qz_lo, qz_hi, lower_norm,
              upper_norm, h_lo, h_hi)
    if (not np.isfinite(values).all() or wcap <= 0 or h_lo <= 0
            or h_lo > h_hi or tz_lo > tz_hi or qz_lo > qz_hi):
        return None
    return IntervalBound(*(float(v) for v in values))


def _arc_length(spline: BSpline, a: float, b: float, settings: SolverSettings,
                derivative: BSpline | None = None) -> float:
    if a >= b:
        return 0.0
    if derivative is None:
        derivative = spline.derivative(1)
    value, _ = quad(lambda u: float(np.linalg.norm(derivative(u))), a, b,
                    epsabs=settings.arc_abs_tol, epsrel=settings.arc_rel_tol, limit=100)
    return float(value)


def _u_at_arc_length(spline: BSpline, a: float, b: float, needed: float,
                     settings: SolverSettings, derivative: BSpline | None = None) -> float:
    """Bracketed inverse on a knot span or on a subinterval of one."""
    if derivative is None:
        derivative = spline.derivative(1)
    total = _arc_length(spline, a, b, settings, derivative)
    if not 0 < needed < total:
        raise ValueError("Requested arc-length node must lie in the interval")
    return float(brentq(lambda u: _arc_length(spline, a, u, settings, derivative) - needed,
                        a, b, xtol=4*np.finfo(float).eps, rtol=4*np.finfo(float).eps))


class _ArcLengthMap:
    def __init__(self, spline: BSpline, settings: SolverSettings):
        self.spline = spline
        self.settings = settings
        self.derivative = spline.derivative(1)
        self.u_knots = np.unique(spline.t)
        lengths = [self.length_between(a,b) for a,b in zip(self.u_knots[:-1],self.u_knots[1:])]
        if not np.isfinite(lengths).all() or min(lengths) <= 0:
            raise RegularityUnresolved("Nonpositive or nonfinite arc length in a knot span")
        self.s_knots = np.r_[0., np.cumsum(lengths)]
        if np.any(np.diff(self.s_knots) <= 0):
            raise RegularityUnresolved("Unresolvable arc-length spacing at spline knots")
        self.length = float(self.s_knots[-1])

    def length_between(self, a: float, b: float) -> float:
        return _arc_length(self.spline, float(a), float(b), self.settings, self.derivative)

    def parameters(self, distances: np.ndarray) -> np.ndarray:
        if np.any(distances < 0) or np.any(distances > self.length):
            raise ValueError("Arc-length grid must lie in [0, length]")
        indices = np.clip(np.searchsorted(self.s_knots, distances, side="right")-1,
                          0, len(self.u_knots)-2)
        out = np.empty_like(distances)
        for k,(i,s) in enumerate(zip(indices, distances)):
            if s == self.s_knots[i]:
                out[k] = self.u_knots[i]
            elif s == self.s_knots[i+1]:
                out[k] = self.u_knots[i+1]
            else:
                out[k] = _u_at_arc_length(
                    self.spline, self.u_knots[i], self.u_knots[i+1], s-self.s_knots[i],
                    self.settings, self.derivative)
        return out

    def sampled_positions(self, count: int) -> np.ndarray:
        u = self.parameters(np.linspace(0., self.length, count))
        return _spline_positions(self.spline, u)


def prepare_mesh(spline: BSpline, wind: np.ndarray, limits: KinematicLimits,
                 settings: SolverSettings, extra_s_nodes: tuple[float, ...] = (),
                 *, _arc_map: _ArcLengthMap | None = None) -> PreparedMesh:
    """Start with a global uniform arc-length grid and insert knot spans."""
    start_time = time.perf_counter()
    arc = _arc_map if _arc_map is not None else _ArcLengthMap(spline, settings)
    wind = np.asarray(wind, dtype=float)
    budget = _wind_budget(wind, limits.airspeed_max)
    count = max(2, math.ceil(arc.length/settings.max_arc_step))
    if count > settings.max_intervals:
        raise ValueError("Mesh exceeds max_intervals; increase the safety limit")
    extra = np.asarray(extra_s_nodes, dtype=float)
    if not np.isfinite(extra).all() or np.any((extra <= 0) | (extra >= arc.length)):
        raise ValueError("extra_s_nodes must lie strictly inside (0, length)")
    candidates = np.unique(np.r_[np.linspace(0.,arc.length,count+1)[1:-1], extra])
    coordinate_roundoff = 8 * np.spacing(arc.length)
    snap = max(min(settings.arc_abs_tol, settings.max_arc_step * 1e-6), coordinate_roundoff)
    interior = []
    for node in candidates:
        k = np.searchsorted(arc.s_knots,node)
        if min(node-arc.s_knots[k-1], arc.s_knots[k]-node) <= snap:
            continue
        if not interior or node-interior[-1] > snap:
            interior.append(node)
    u_nominal = np.unique(np.r_[arc.u_knots, arc.parameters(np.asarray(interior,dtype=float))])
    if len(u_nominal)-1 > settings.max_intervals:
        raise ValueError("Mesh including knot locations exceeds max_intervals")

    spans = bezier_spans(spline)
    stack = [(float(a),float(b),0) for a,b in zip(u_nominal[-2::-1],u_nominal[:0:-1])]
    certified = []
    arc_step_tol = max(coordinate_roundoff, settings.max_arc_step * 1e-10)
    while stack:
        a, b, depth = stack.pop()
        k = int(np.searchsorted(arc.u_knots,a,side="right")-1)
        bound = _interval_geometry_bounds(spline,a,b,wind,limits,settings,
                                          span=spans[k],budget=budget)
        length = arc.length_between(a,b)
        if bound is None or length > settings.max_arc_step + arc_step_tol:
            if (depth >= settings.max_refinement_depth
                    or len(stack)+len(certified)+2 > settings.max_intervals):
                raise RegularityUnresolved(
                    f"Could not establish derivative bound/mesh at u in [{a:.12g},{b:.12g}]")
            mid = a + (b-a)/2
            if not a < mid < b:
                raise RegularityUnresolved("Subdivision reached machine precision")
            stack.extend(((mid,b,depth+1), (a,mid,depth+1)))
            continue
        quadrature_tol = max(settings.arc_abs_tol, settings.arc_rel_tol*length)
        if (length < bound.arc_length_lower-quadrature_tol
                or length > bound.arc_length_upper+quadrature_tol):
            raise RegularityUnresolved("Quadrature disagrees with interval length bounds")
        length = min(bound.arc_length_upper,max(bound.arc_length_lower,length))
        certified.append((a,b,length,bound))

    u = np.array([certified[0][0]]+[row[1] for row in certified])
    h = np.array([row[2] for row in certified])
    s = np.r_[0.,np.cumsum(h)]
    if len(h) < 2 or not np.all(np.diff(u)>0) or not np.all(np.diff(s)>0):
        raise RegularityUnresolved("Parameter and arc-length nodes must be strictly increasing")
    return PreparedMesh(spline,u,s,h,[row[3] for row in certified],float(np.max(h)),
                        wind.copy(),time.perf_counter()-start_time)


def _nodal_squared_caps(mesh: PreparedMesh, limits: KinematicLimits) -> np.ndarray:
    """Cap each node by every adjacent interval, rounding the cap down."""
    interval_cap = np.empty(mesh.intervals)
    for i,b in enumerate(mesh.bounds):
        caps = [down(b.ground_speed_lower_cap*b.ground_speed_lower_cap)]
        if up(b.curvature_upper*caps[0]) > limits.normal_accel:
            caps.append(down(limits.normal_accel / b.curvature_upper))
        if up(b.tangent_z_max*b.ground_speed_lower_cap) > limits.climb_speed:
            v = down(limits.climb_speed / b.tangent_z_max)
            caps.append(down(v*v))
        if up(-b.tangent_z_min*b.ground_speed_lower_cap) > limits.descent_speed:
            v = down(limits.descent_speed / -b.tangent_z_min)
            caps.append(down(v*v))
        interval_cap[i] = min(caps)
    nodal = np.minimum(np.r_[interval_cap[0],interval_cap],
                       np.r_[interval_cap,interval_cap[-1]])
    nodal[[0,-1]] = 0.
    return nodal


def _bound_array(mesh: PreparedMesh, field_name: str) -> np.ndarray:
    return np.array([getattr(bound,field_name) for bound in mesh.bounds])


def _initialize_profile(mesh: PreparedMesh, limits: KinematicLimits,
                        caps: np.ndarray) -> np.ndarray:
    """Feasible positive initial guess, in physical squared-speed units."""
    x = caps.copy()
    h = _bound_array(mesh,"arc_length_lower")
    for i in range(len(h)):
        x[i+1] = min(x[i+1], x[i]+2*limits.tangential_accel*h[i])
    for i in range(len(h)-1,-1,-1):
        x[i] = min(x[i], x[i+1]+2*limits.tangential_accel*h[i])
    ratio = _physical_checks(mesh,limits,x,caps)["max_certified_limit_ratio"]
    return x[1:-1] * (0.5 / max(1.,ratio))


def _build_nlp(mesh: PreparedMesh, limits: KinematicLimits, caps: np.ndarray,
               time_scale: float):
    """Convex NLP scaled by local caps; x_j = cap_j * y_j, 0 <= y_j <= 1."""
    n = mesh.intervals
    h_lo = _bound_array(mesh,"arc_length_lower")
    h_hi = _bound_array(mesh,"arc_length_upper")
    k = ca.DM(_bound_array(mesh,"curvature_upper"))
    qlo = ca.DM(_bound_array(mesh,"tangent_derivative_z_min"))
    qhi = ca.DM(_bound_array(mesh,"tangent_derivative_z_max"))
    # With uncertain physical interval length, use h_lower for acceleration
    # magnitudes and bound tau_z/h over its entire signed interval.
    tlo,thi = ratio_bounds(_bound_array(mesh,"tangent_z_min"),
                           _bound_array(mesh,"tangent_z_max"),h_lo,h_hi)
    tlo,thi = ca.DM(tlo),ca.DM(thi)
    At,A = limits.tangential_accel,limits.total_accel
    Azp,Azm = limits.upward_accel,limits.downward_accel

    y = ca.SX.sym("fraction_of_local_squared_speed_cap",n-1)
    x_all = ca.vertcat(0, ca.DM(caps[1:-1])*y, 0)
    xl,xr = x_all[:n],x_all[1:]
    half_dx = (xr-xl)/2
    a_t = half_dx/ca.DM(h_lo)
    t_dimless = ca.sum1(ca.DM(2*mesh.h/time_scale)/(ca.sqrt(xl)+ca.sqrt(xr)))

    constraints = [a_t/At-1, -a_t/At-1]
    for endpoint in (xl,xr):
        constraints.append((a_t/A)**2+((k*endpoint)/A)**2-1)
        for t_bound in (tlo,thi):
            for q_bound in (qlo,qhi):
                a_z = t_bound*half_dx+q_bound*endpoint
                constraints.extend((a_z/Azp-1, -a_z/Azm-1))

    g = ca.vertcat(*constraints)
    f = ca.Function("f_ref",[y],[t_dimless])
    grad = ca.Function("grad_ref",[y],[ca.gradient(t_dimless,y)])
    constraint_fun = ca.Function("g_ref",[y],[g])
    jac_fun = ca.Function("jac_ref",[y],[ca.jacobian(g,y)])
    return {"x":y,"f":t_dimless,"g":g}, f,grad,constraint_fun,jac_fun


def _kkt_diagnostics(y: np.ndarray, lam_x: np.ndarray, lam_g: np.ndarray,
                     upper: np.ndarray, f, grad, g_fun, jac_fun) -> dict[str, float]:
    """Nondimensional first-order checks; conservative with scaling floors."""
    constraint = np.asarray(g_fun(y)).reshape(-1)
    gradient = np.asarray(grad(y)).reshape(-1)
    jac = jac_fun(y)
    # scipy sparse conversion directly from CasADi sparse is version-dependent;
    # this product remains sparse on large grids and avoids dense N-by-M arrays.
    from scipy.sparse import csc_matrix
    # CasADi .row() is one index per nonzero, and colind() is a column
    # pointer. Reconstruct CSC from sparsity rather than densifying the Jacobian.
    structure = jac.sparsity()
    rows, cols = structure.get_triplet()
    jacobian = csc_matrix((np.asarray(jac.nonzeros(), dtype=float),
                           (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))),
                          shape=jac.shape)
    stationarity = gradient + np.asarray(jacobian.T @ lam_g).ravel() + lam_x
    primal = max(float(np.max(np.maximum(constraint, 0), initial=0)),
                 float(np.max(np.maximum(-y, 0), initial=0)),
                 float(np.max(np.maximum(y - upper, 0), initial=0)))
    # Split the signed box multiplier into nonnegative upper/lower parts.
    # For g<=0, multipliers must be nonnegative. No arbitrary "near-active"
    # cutoff is needed: complementarity of both box faces is tested directly.
    mu_upper = np.maximum(lam_x, 0)
    mu_lower = np.maximum(-lam_x, 0)
    dual = float(np.max(np.maximum(-lam_g, 0), initial=0))
    comp_g = np.max(np.abs(lam_g * constraint), initial=0)
    comp_x = max(np.max(np.abs(mu_upper * (upper - y)), initial=0),
                 np.max(np.abs(mu_lower * y), initial=0))
    return {"primal": primal,
            "stationarity": float(np.max(np.abs(stationarity), initial=0)),
            "dual": dual, "complementarity": float(max(comp_g, comp_x)),
            "objective_dimensionless": float(f(y))}


def _physical_checks(mesh: PreparedMesh, limits: KinematicLimits,
                     x: np.ndarray, caps: np.ndarray | None = None) -> dict[str,float]:
    """Outward bounds on continuous constraint usage for the returned x."""
    cap = _nodal_squared_caps(mesh,limits) if caps is None else caps
    dx = np.diff(x)
    h_lo = _bound_array(mesh,"arc_length_lower")
    h_hi = _bound_array(mesh,"arc_length_upper")
    at_lo,at_hi = ratio_bounds(down(dx),up(dx),2*h_lo,2*h_hi)
    at_abs = np.maximum(np.abs(at_lo),np.abs(at_hi))
    x_lo = np.minimum(x[:-1],x[1:])
    x_hi = np.maximum(x[:-1],x[1:])
    an_hi = up(_bound_array(mesh,"curvature_upper")*x_hi)
    zero = np.zeros_like(at_abs)
    _,a_hi = box_norm_bounds(np.column_stack((zero,zero)),np.column_stack((at_abs,an_hi)))
    t_lo,t_hi = product_bounds(_bound_array(mesh,"tangent_z_min"),
                               _bound_array(mesh,"tangent_z_max"),at_lo,at_hi)
    q_lo,q_hi = product_bounds(_bound_array(mesh,"tangent_derivative_z_min"),
                               _bound_array(mesh,"tangent_derivative_z_max"),x_lo,x_hi)
    az_lo,az_hi = down(t_lo+q_lo),up(t_hi+q_hi)
    acceleration_ratio = max(float(np.max(up(at_abs/limits.tangential_accel))),
                             float(np.max(up(an_hi/limits.normal_accel))),
                             float(np.max(up(a_hi/limits.total_accel))),
                             float(np.max(up(az_hi/limits.upward_accel))),
                             float(np.max(up(-az_lo/limits.downward_accel))))
    local_ratio = float(np.max(up(x[1:-1]/cap[1:-1]),initial=0.))
    global_violation = float(np.max(np.maximum(np.maximum(x-cap,-x),0.)
                                    /limits.airspeed_max**2,initial=0.))
    return {"physical_primal_relative": max(global_violation,acceleration_ratio-1.),
            "speed_cap_relative_violation": max(0.,local_ratio-1.),
            "max_certified_limit_ratio": max(local_ratio,acceleration_ratio),
            "max_tangential_abs_mps2": float(np.max(np.abs(dx)/(2*mesh.h))),
            "min_interior_ground_speed_mps": float(np.min(np.sqrt(np.maximum(x[1:-1],0.))))}


def _independent_kinematic_checks(mesh: PreparedMesh, limits: KinematicLimits,
                                  x: np.ndarray, settings: SolverSettings) -> dict[str, float]:
    """Evaluate ORIGINAL pointwise physics independently of Bernstein bounds.

    Samples include both sides of every mesh knot, plus configured interior
    points per interval. Local physical arc length is recomputed by vectorized
    Gauss quadrature, not inferred by linearly interpolating spline parameter.
    These are diagnostics, not a proof of extrema between the sampled points.
    """
    n = mesh.intervals
    local = np.r_[0., np.arange(1, settings.diagnostic_interior_samples + 1)
                  / (settings.diagnostic_interior_samples + 1), 1.]
    ua = mesh.u[:-1]
    du = np.diff(mesh.u)
    us = ua[:, None] + du[:, None] * local[None, :]
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(settings.diagnostic_gauss_order)
    gauss_x = (gauss_x + 1) / 2
    gauss_w = gauss_w / 2
    # Arc length from the left-hand interval node to each independent sample.
    params = ua[:, None, None] + (us - ua[:, None])[:, :, None] * gauss_x
    d_quadrature = mesh.spline.derivative(1)(params.reshape(-1)).reshape(
        n, len(local), len(gauss_x), 3)
    arc_local = ((us - ua[:, None])
                 * np.sum(np.linalg.norm(d_quadrature, axis=-1)
                          * gauss_w[None, None, :], axis=-1))
    h = mesh.h
    arc_discrepancy = float(np.max(np.abs(arc_local[:, -1] - h) / h))
    arc_local = np.clip(arc_local, 0, h[:, None])

    derivative = mesh.spline.derivative(1)(us.reshape(-1)).reshape(n, len(local), 3)
    second = mesh.spline.derivative(2)(us.reshape(-1)).reshape(n, len(local), 3)
    speed_du = np.linalg.norm(derivative, axis=-1)
    if not np.isfinite(speed_du).all() or np.any(speed_du <= 0):
        raise RegularityUnresolved("Nonregular derivative on independent diagnostic grid")
    tangent = derivative / speed_du[:, :, None]
    cross = np.cross(derivative, second)
    kappa = np.linalg.norm(cross, axis=-1) / speed_du**3
    q = np.cross(cross, derivative) / speed_du[:, :, None]**4
    at = np.diff(x) / (2 * h)
    xx = x[:-1, None] + np.diff(x)[:, None] * (arc_local / h[:, None])
    if np.any(xx < -settings.primal_tol * limits.airspeed_max**2):
        raise ValueError("Negative squared speed on diagnostic grid")
    xx = np.maximum(xx, 0)
    v = np.sqrt(xx)
    va = np.linalg.norm(v[:, :, None] * tangent - mesh.wind, axis=-1)
    vz = v * tangent[:, :, 2]
    an = kappa * xx
    acceleration = at[:, None, None] * tangent + xx[:, :, None] * q
    az = acceleration[:, :, 2]
    acc_total = np.linalg.norm(acceleration, axis=-1)
    limits_and_values = {
        "airspeed": (va, limits.airspeed_max),
        "climb_speed": (vz, limits.climb_speed),
        "descent_speed": (-vz, limits.descent_speed),
        "tangential_accel": (abs(at), limits.tangential_accel),
        "normal_accel": (an, limits.normal_accel),
        "total_accel": (acc_total, limits.total_accel),
        "upward_accel": (az, limits.upward_accel),
        "downward_accel": (-az, limits.downward_accel),
    }
    violations = {f"dense_violation_{name}": float(np.max(np.maximum(value - bound, 0)
                                                           / bound, initial=0))
                  for name, (value, bound) in limits_and_values.items()}
    return {
        **violations,
        "dense_max_relative_violation": float(max(violations.values())),
        "dense_arc_quadrature_relative_discrepancy": arc_discrepancy,
        "dense_samples_total": int(n * len(local)),
        "dense_max_airspeed_mps": float(np.max(va)),
        "dense_max_total_accel_mps2": float(np.max(acc_total)),
    }


def solve_wind_mtsos(control_points: np.ndarray, wind: np.ndarray,
                     limits: KinematicLimits, settings: SolverSettings | None = None,
                     *, knots: np.ndarray | None = None,
                     voxel_environment: VoxelEnvironment | None = None,
                     expected_start: np.ndarray | None = None,
                     expected_goal: np.ndarray | None = None,
                     mode: str = "reference",
                     extra_s_nodes: tuple[float, ...] = (),
                     _defer_continuous: bool = False) -> MTSOSResult:
    """Minimize flight time on one fixed B-spline (no geometry optimization).

    ``mode='reference'`` requires the obstacle/clearance occupancy grid AND
    prescribed start/goal coordinates. A result is ACCEPTED after sampled
    geometry, kinematic validation and certification of the entire curve.

    ``mode='kinematic_only'`` skips mandatory geometry inputs for analytical
    testing. A solved result is marked KINEMATIC_ONLY, NEVER ACCEPTED, to stop
    it from being silently used as a verified reference label.
    """
    cfg = settings if settings is not None else SolverSettings()
    w = np.asarray(wind, dtype=float)
    _wind_budget(w,limits.airspeed_max)
    if mode not in ("reference", "kinematic_only"):
        raise ValueError("mode must be 'reference' or 'kinematic_only'")
    try:
        spline = make_spline(control_points, knots)
    except (TypeError, ValueError) as exc:
        return MTSOSResult("INPUT_REJECTION", str(exc), None, None)
    if mode == "reference" and voxel_environment is None:
        return MTSOSResult("CONFIGURATION_ERROR",
                           "Reference mode requires a voxel occupancy/exclusion grid", None, None)
    if mode == "reference" and (expected_start is None or expected_goal is None):
        return MTSOSResult("CONFIGURATION_ERROR",
                           "Reference mode requires fixed expected_start and expected_goal", None, None)
    if expected_start is not None or expected_goal is not None:
        for label, expected, u in (("start", expected_start, 0), ("goal", expected_goal, 1)):
            if expected is None:
                return MTSOSResult("CONFIGURATION_ERROR", f"Missing expected {label}", None, None)
            xyz = np.asarray(expected, dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                return MTSOSResult("CONFIGURATION_ERROR", f"Invalid expected {label}", None, None)
            if not np.allclose(spline(u), xyz, rtol=0, atol=cfg.endpoint_tolerance_m):
                return MTSOSResult("INPUT_REJECTION", f"B-spline {label} differs from prescribed point",
                                   None, None)
    try:
        arc = _ArcLengthMap(spline,cfg)
        geometric_start = time.perf_counter()
        if voxel_environment is not None:
            for label,count in (("screen_grid",cfg.geometric_samples),
                                ("final_grid",cfg.final_geometric_samples)):
                accepted,reason = voxel_environment.check(arc.sampled_positions(count))
                if not accepted:
                    return MTSOSResult("GEOMETRIC_REJECTION", f"{label}: {reason}", None, arc.length)
        geometric_seconds = time.perf_counter()-geometric_start
        mesh = prepare_mesh(spline,w,limits,cfg,extra_s_nodes,_arc_map=arc)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        return MTSOSResult("REGULARITY_OR_MESH_FAILURE", str(exc), None, None)

    caps = _nodal_squared_caps(mesh, limits)
    if np.any(caps[1:-1] <= 0) or not np.isfinite(caps).all():
        return MTSOSResult("NUMERICAL_REJECTION", "Could not represent positive interior speed caps",
                           None, mesh.length)

    build_start = time.perf_counter()
    try:
        x_guess = _initialize_profile(mesh,limits,caps)
        if not np.isfinite(x_guess).all() or np.any(x_guess <= 0):
            raise ValueError("Could not build a positive initial speed profile")
        initial_speed = np.sqrt(np.r_[0.,x_guess,0.])
        time_scale = float(np.sum(2*mesh.h/(initial_speed[:-1]+initial_speed[1:])))
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("Reference time scale is outside the numeric range")
        nlp, f, grad, g_fun, jac_fun = _build_nlp(mesh,limits,caps,time_scale)
        solver = ca.nlpsol("wind_mtsos", "ipopt", nlp, {
            "ipopt.print_level": 0, "print_time": False,
            "ipopt.sb": "yes", "ipopt.tol": cfg.ipopt_tol,
            "ipopt.max_iter": cfg.ipopt_max_iter,
            "ipopt.constr_viol_tol": max(1e-10, cfg.ipopt_tol),
            "ipopt.bound_relax_factor": 0.,
        })
        construction_seconds = time.perf_counter() - build_start
        max_y = np.ones_like(x_guess)
        solver_start = time.perf_counter()
        sol = solver(x0=x_guess / caps[1:-1],
                     lbx=np.zeros_like(max_y), ubx=max_y,
                     lbg=-np.inf, ubg=0)
        solver_seconds = time.perf_counter() - solver_start
    except Exception as exc:
        return MTSOSResult("SOLVER_FAILED", f"{type(exc).__name__}: {exc}", None,
                           mesh.length, diagnostics={"mesh_intervals": mesh.intervals})

    stats = solver.stats()
    status = str(stats.get("return_status", "unknown"))
    y = np.asarray(sol["x"], dtype=float).ravel()
    lam_x = np.asarray(sol["lam_x"], dtype=float).ravel()
    lam_g = np.asarray(sol["lam_g"], dtype=float).ravel()
    diagnostics = {
        "ipopt_status": status, "ipopt_success": bool(stats.get("success", False)),
        "ipopt_iterations": int(stats.get("iter_count", -1)),
        "mesh_intervals": mesh.intervals,
        "geometric_screen_seconds": geometric_seconds,
        "reference_max_arc_step_m": mesh.max_arc_step_actual,
        "objective_time_scale_s": time_scale,
        "preparation_seconds": mesh.preparation_seconds,
        "construction_seconds": construction_seconds,
        "solver_seconds": solver_seconds,
        "wind_enu_mps": w.tolist(), "kinematic_limits": asdict(limits),
        "solver_settings": asdict(cfg),
        "validation_mode": mode,
        "geometric_screen": ("applied" if voxel_environment is not None else "not_configured"),
        "geometric_grid_coordinate": "arc_length",
        "geometric_screen_samples": (cfg.geometric_samples if voxel_environment is not None else 0),
        "final_geometric_samples": (cfg.final_geometric_samples if voxel_environment is not None else 0),
    }
    if not np.isfinite(y).all() or np.any(y <= 0):
        return MTSOSResult("NUMERICAL_REJECTION", "Nonfinite or nonpositive interior squared speeds",
                           None, mesh.length, diagnostics=diagnostics)
    verification_start = time.perf_counter()
    try:
        kkt = _kkt_diagnostics(y, lam_x, lam_g, max_y, f, grad, g_fun, jac_fun)
        raw_x = caps * np.r_[0,y,0]
        physical = _physical_checks(mesh,limits,raw_x,caps)
        dense = _independent_kinematic_checks(mesh, limits, raw_x, cfg)
        diagnostics.update(kkt)
        diagnostics.update(physical)
        diagnostics.update(dense)
        diagnostics["verification_seconds"] = time.perf_counter() - verification_start
    except Exception as exc:
        return MTSOSResult("NUMERICAL_REJECTION", f"Residual calculation failed: {exc}",
                           None, mesh.length, diagnostics=diagnostics)

    status_ok = status in {"Solve_Succeeded", "Solved_To_Acceptable_Level"}
    tests = {"primal": cfg.primal_tol, "physical_primal_relative": cfg.primal_tol,
             "speed_cap_relative_violation": cfg.speed_cap_rel_tol,
             "dense_max_relative_violation": cfg.diagnostic_relative_tol,
             "dense_arc_quadrature_relative_discrepancy": cfg.diagnostic_relative_tol,
             "stationarity": cfg.stationarity_tol, "dual": cfg.dual_tol,
             "complementarity": cfg.complementarity_tol}
    failed = [k for k, tol in tests.items() if not np.isfinite(diagnostics[k])
              or diagnostics[k] > tol]
    if not status_ok or failed:
        reported_infeasible = status == "Infeasible_Problem_Detected"
        return MTSOSResult("INFEASIBLE_REPORTED" if reported_infeasible else "NUMERICAL_REJECTION",
                           f"IPOPT={status}; unsuccessful checks: {', '.join(failed)}",
                           None, mesh.length, diagnostics=diagnostics)

    x = raw_x
    factor = 1.
    ratio = physical["max_certified_limit_ratio"]
    if ratio > 1.:
        # Every interval constraint is homogeneous in squared speed.
        # A tiny retreat puts the returned profile inside the actual bounds.
        factor = float(down((1-16*np.finfo(float).eps)/ratio))
        x = raw_x*factor
        ratio = _physical_checks(mesh,limits,x,caps)["max_certified_limit_ratio"]
    diagnostics["certified_profile_scale"] = factor
    diagnostics["certified_profile_max_limit_ratio"] = ratio
    if ratio > 1. or not math.isfinite(ratio) or np.any(x[1:-1] <= 0):
        return MTSOSResult("NUMERICAL_REJECTION","Could not enclose the returned speed profile",
                           None,mesh.length,diagnostics=diagnostics)
    speed = np.sqrt(x)
    dt = 2*mesh.h/(speed[:-1]+speed[1:])
    if not np.isfinite(dt).all():
        return MTSOSResult("NUMERICAL_REJECTION", "Infinite time due to zero-speed interval",
                           None, mesh.length, diagnostics=diagnostics)
    t = np.r_[0, np.cumsum(dt)]
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return MTSOSResult("NUMERICAL_REJECTION","Unresolvable cumulative flight times",
                           None,mesh.length,diagnostics=diagnostics)
    a_t = np.diff(x)/(2*mesh.h)
    result = MTSOSResult("KINEMATIC_ONLY","Validated fixed-path speed profile",
                         float(t[-1]),mesh.length,mesh.u,mesh.s,_spline_positions(spline,mesh.u),
                         t,speed,x,a_t,diagnostics)
    if mode == "reference":
        result.status = "SCREENED_REFERENCE"
        result.reason = "Sampled geometry and kinematic checks passed"
        if not _defer_continuous:
            result = _certify_reference_geometry(result,spline,voxel_environment,cfg)
    return result


def _certify_reference_geometry(result: MTSOSResult, spline: BSpline,
                                 environment: VoxelEnvironment,
                                 settings: SolverSettings) -> MTSOSResult:
    start = time.perf_counter()
    status,reason,boxes = environment.check_continuous(
        spline,max_depth=settings.max_geometry_depth,max_boxes=settings.max_geometry_boxes)
    diagnostics = dict(result.diagnostics,continuous_geometry_status=status,
                       continuous_geometry_boxes=boxes,
                       continuous_geometry_seconds=time.perf_counter()-start)
    if status == "CERTIFIED":
        return replace(result,status="ACCEPTED",reason=reason,diagnostics=diagnostics)
    return MTSOSResult(status,reason,None,result.path_length,diagnostics=diagnostics)


def select_reference_finalist(control_polygons: Iterable[np.ndarray], wind: np.ndarray,
                              limits: KinematicLimits, settings: SolverSettings | None = None,
                              *, voxel_environment: VoxelEnvironment,
                              expected_start: np.ndarray, expected_goal: np.ndarray,
                              knots: np.ndarray | None = None) -> tuple[int | None,list[MTSOSResult]]:
    """Evaluate the final archive, then certify curves in reference-time order."""
    cfg = settings if settings is not None else SolverSettings()
    paths = list(control_polygons)
    results = [solve_wind_mtsos(path,wind,limits,cfg,knots=knots,
                                voxel_environment=voxel_environment,
                                expected_start=expected_start,expected_goal=expected_goal,
                                _defer_continuous=True) for path in paths]
    order = sorted((i for i,r in enumerate(results) if r.status == "SCREENED_REFERENCE"),
                   key=lambda i: (results[i].duration,i))
    for i in order:
        results[i] = _certify_reference_geometry(
            results[i],make_spline(paths[i],knots),voxel_environment,cfg)
        if results[i].accepted:
            return i,results
    return None,results


def straight_path_analytic_time(length: float, cap_speed: float,
                                accel_forward: float, accel_braking: float) -> tuple[float, float, float]:
    """S183--S184. Returns (time, peak_speed, first_switch_distance)."""
    if min(length, cap_speed, accel_forward, accel_braking) <= 0:
        raise ValueError("All straight-path quantities must be strictly positive")
    peak = min(cap_speed, math.sqrt(2 * length / (1 / accel_forward + 1 / accel_braking)))
    first_switch = peak**2 / (2 * accel_forward)
    last_switch = length - peak**2 / (2 * accel_braking)
    travel = peak / accel_forward + peak / accel_braking
    travel += max(0., last_switch - first_switch) / peak
    return travel, peak, first_switch


def sample_time_trajectory(result: MTSOSResult, control_points: np.ndarray,
                           query_times: np.ndarray, wind: np.ndarray,
                           *, knots: np.ndarray | None = None,
                           settings: SolverSettings | None = None) -> dict[str, np.ndarray]:
    """Exact s(t) inversion of the piecewise-linear squared-speed profile.

    Spatial inversion s->u uses bracketed root finding and quadrature. At a
    mesh knot the RIGHT-hand acceleration is reported (except at t=T, where
    the left value is used). Acceleration jumps are expected, not smoothed.
    """
    if not result.solved:
        raise ValueError("A numerically solved speed profile is required")
    cfg = settings if settings is not None else SolverSettings()
    spline = make_spline(control_points, knots)
    w = np.asarray(wind, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError("Wind must have three finite coordinates")
    times = np.asarray(query_times, dtype=float).reshape(-1)
    if not np.isfinite(times).all() or np.any(times < 0) or np.any(times > result.t[-1]):
        raise ValueError("Query times must lie in [0, reference duration]")
    n = len(result.s) - 1
    index = np.clip(np.searchsorted(result.t, times, side="right") - 1, 0, n - 1)
    tau_i = times - result.t[index]
    accel_t = result.tangential_accel_interval[index]
    interval_time = result.t[index + 1] - result.t[index]
    fraction = tau_i / interval_time
    speed_left = result.speed_ground[index]
    speed = (1 - fraction) * speed_left + fraction * result.speed_ground[index + 1]
    s = result.s[index] + 0.5 * (speed_left + speed) * tau_i
    s = np.minimum(np.maximum(s, result.s[index]), result.s[index + 1])
    s[times == result.t[-1]] = result.s[-1]
    u = np.empty_like(s)
    derivative = spline.derivative(1)
    for k, (i, sk) in enumerate(zip(index, s)):
        if sk - result.s[i] <= max(1e-10, cfg.arc_abs_tol):
            u[k] = result.u[i]
        elif result.s[i + 1] - sk <= max(1e-10, cfg.arc_abs_tol):
            u[k] = result.u[i + 1]
        else:
            u[k] = _u_at_arc_length(spline, float(result.u[i]),
                                    float(result.u[i + 1]),
                                    float(sk - result.s[i]), cfg, derivative)
    r1 = derivative(u)
    r2 = spline.derivative(2)(u)
    norm = np.linalg.norm(r1, axis=1)
    unit_tangent = r1 / norm[:, None]
    q = np.cross(np.cross(r1, r2), r1) / norm[:, None]**4
    x = speed * speed
    ground_velocity = speed[:, None] * unit_tangent
    air_velocity = ground_velocity - w
    acceleration = accel_t[:, None] * unit_tangent + x[:, None] * q
    return {
        "time_s": times, "arc_length_m": s, "u": u,
        "position_m": _spline_positions(spline, u), "ground_velocity_mps": ground_velocity,
        "air_velocity_mps": air_velocity, "airspeed_mps": np.linalg.norm(air_velocity, axis=1),
        "ground_speed_mps": speed, "tangential_accel_mps2": accel_t,
        "normal_accel_mps2": np.linalg.norm(x[:, None] * q, axis=1),
        "vertical_accel_mps2": acceleration[:, 2],
        "total_accel_mps2": np.linalg.norm(acceleration, axis=1),
    }


def plot_solution(result: MTSOSResult, output: str | Path) -> None:
    """Three trace panels: ground speed, tangential acceleration, 3-D spline."""
    if not result.solved:
        raise ValueError("Only solved speed profiles can be plotted")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 4.3), constrained_layout=True)
    ax1 = fig.add_subplot(131)
    ax1.plot(result.s, result.speed_ground, color="#123b64")
    ax1.set(xlabel="Arc length (m)", ylabel="Ground speed (m/s)")
    ax1.grid(alpha=.25)
    ax2 = fig.add_subplot(132)
    ax2.step(result.s[:-1], result.tangential_accel_interval, where="post",
             color="#8d2f48")
    ax2.set(xlabel="Arc length (m)", ylabel="Tangential acceleration (m/s²)")
    ax2.grid(alpha=.25)
    ax3 = fig.add_subplot(133, projection="3d")
    ax3.plot(result.xyz[:, 0], result.xyz[:, 1], result.xyz[:, 2],
             color="#123b64", lw=1.7)
    ax3.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _demo() -> None:
    # These numbers are illustrative only; replace with measured/configured
    # vehicle limits. Do not interpret them as validated multicopter limits.
    limits = KinematicLimits(airspeed_max=20, tangential_accel=3,
                             normal_accel=5, total_accel=5,
                             climb_speed=4, descent_speed=3,
                             upward_accel=3, downward_accel=3)
    control = np.column_stack((np.linspace(0, 300, 10),
                               np.array([0, 0, 10, 25, 50, 60, 50, 25, 10, 0]),
                               np.array([30, 32, 35, 36, 38, 38, 36, 35, 32, 30])))
    wind = meteorological_wind("W", 5)  # from West, flows to +x
    result = solve_wind_mtsos(control, wind, limits,
                              SolverSettings(max_arc_step=2.0), mode="kinematic_only")
    print(json.dumps(result.summary(), indent=2, ensure_ascii=False, default=_json_default))
    if result.solved:
        result.save("example_output")
        plot_solution(result, "example_output/reference_profile.png")


if __name__ == "__main__":
    _demo()
