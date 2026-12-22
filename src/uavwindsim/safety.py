"""Safety checks: collisions with buildings, clearance-zone and altitude violations.

A trajectory - the flown positions of a simulation or the planned B-spline -
is checked against four rules of a :class:`~uavwindsim.environment.VoxelMap`:

``collision``
    the vehicle, a sphere of radius ``vehicle_radius_m`` around its centre,
    touches a building: the signed distance ``d`` from the centre to the
    building surfaces is below the radius. ``d`` is the exact distance outside
    buildings and minus the penetration depth inside them
    (:meth:`VoxelMap.signed_distance`). Depth = ``vehicle_radius_m - d``, so a
    centre 3 m inside a wall gives a depth of 3.5 m.
``clearance``
    the centre is closer than ``clearance_m`` (default: the map's 5 m) to a
    building, i.e. inside the zone around buildings. Depth = ``clearance_m - d``.
    Every collision is also a clearance violation.
``altitude_low`` / ``altitude_high``
    the centre is below the minimum or above the maximum altitude of the band
    (default: the map's 2 m and the top of the map, 120 m). Depth = the
    distance outside the band.
``outside_domain``
    the centre leaves the horizontal extent of the map.

Distances are exact point-to-box distances, not voxel look-ups. Because the
signed distance is 1-Lipschitz in position, a dip below a
threshold between two samples ``p_k`` and ``p_k+1`` is only possible when
``min(d_k, d_k+1) - |p_k+1 - p_k| / 2`` is below it. Such chords are found for
each distance threshold (vehicle radius and clearance) separately and
re-sampled at ``resample`` inner points, so a dip between samples ``l`` apart
is found when it is deeper than ``l / (2 (resample + 1)) + tolerance_m``.

Violations not deeper than ``tolerance_m`` (default 1 cm) are ignored, so a
flight that grazes a threshold within numerical noise is not reported.

Each maximal interval in violation is one :class:`SafetyEvent` with its start
and end (interpolated threshold crossings), duration, the worst point and its
depth. :func:`check_flight` checks a :class:`~uavwindsim.simulator.SimulationResult`
against time; :func:`check_path` checks a B-spline before flight against arc
length. :meth:`SafetyReport.metrics` gives flat ``safety_*`` metrics.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

KINDS = ("collision", "clearance", "altitude_low", "altitude_high", "outside_domain")


@dataclass(frozen=True)
class SafetyLimits:
    """Thresholds of the safety checks (``None``: take the value of the map)."""
    vehicle_radius_m: float = 0.5        #: radius of the sphere enclosing the vehicle [m]
    clearance_m: float | None = None     #: zone around buildings [m] (map: 5 m)
    altitude_min_m: float | None = None  #: lowest allowed altitude [m] (map: 2 m)
    altitude_max_m: float | None = None  #: highest allowed altitude [m] (map: top, 120 m)
    tolerance_m: float = 0.01            #: violations not deeper than this are ignored [m]
    resample: int = 8                    #: sub-samples per suspicious interval

    def __post_init__(self) -> None:
        if self.vehicle_radius_m < 0 or (self.clearance_m is not None and self.clearance_m < 0) \
                or self.tolerance_m < 0:
            raise ValueError("vehicle radius, clearance and tolerance must not be negative")

    def resolve(self, environment) -> dict:
        """Thresholds with the map defaults filled in."""
        return {
            "vehicle_radius_m": float(self.vehicle_radius_m),
            "clearance_m": float(environment.clearance_m if self.clearance_m is None
                                 else self.clearance_m),
            "altitude_min_m": float(environment.altitude_min if self.altitude_min_m is None
                                    else self.altitude_min_m),
            "altitude_max_m": float(environment.altitude_max if self.altitude_max_m is None
                                    else self.altitude_max_m),
            "tolerance_m": float(self.tolerance_m),
        }


@dataclass
class SafetyEvent:
    """One maximal interval in violation of one rule."""
    kind: str
    start: float               #: start time [s] or arc length [m] (see SafetyReport.axis)
    end: float
    duration: float
    worst_at: float
    worst_position_m: list
    worst_value_m: float       #: signed distance to buildings, or altitude, at the worst point
    depth_m: float             #: how far the rule was violated at the worst point
    inside_building: bool = False


@dataclass
class SafetyReport:
    """Events and thresholds of one check."""
    axis: str                  #: "time_s" (flight) or "arc_length_m" (planned path)
    thresholds: dict
    events: list = field(default_factory=list)
    min_distance_m: float = float("inf")   #: signed (negative: inside a building)
    altitude_range_m: tuple = (float("nan"), float("nan"))

    @property
    def ok(self) -> bool:
        return not self.events

    def of_kind(self, kind: str) -> list:
        return [e for e in self.events if e.kind == kind]

    def metrics(self, prefix: str = "safety_") -> dict:
        """Flat summary: per kind ``count``, ``time_s`` (or ``length_m``),
        ``max_depth_m`` and ``first`` (start of the first event)."""
        span = "time_s" if self.axis == "time_s" else "length_m"
        out = {f"{prefix}ok": self.ok,
               f"{prefix}min_distance_to_buildings_m": self.min_distance_m,
               f"{prefix}vehicle_radius_m": self.thresholds["vehicle_radius_m"],
               f"{prefix}altitude_band_m": [self.thresholds["altitude_min_m"],
                                            self.thresholds["altitude_max_m"]]}
        for kind in KINDS:
            ev = self.of_kind(kind)
            key = f"{prefix}{kind}" if kind != "clearance" else f"{prefix}clearance_violation"
            out[f"{key}_count"] = len(ev)
            out[f"{key}_{span}"] = float(sum(e.duration for e in ev))
            out[f"{key}_max_depth_m"] = float(max((e.depth_m for e in ev), default=0.0))
            out[f"{key}_first"] = float(ev[0].start) if ev else None
        return out

    def to_dict(self) -> dict:
        return {"axis": self.axis, "thresholds": self.thresholds, "ok": self.ok,
                "min_distance_to_buildings_m": self.min_distance_m,
                "altitude_range_m": list(self.altitude_range_m),
                "summary": self.metrics(prefix=""),
                "events": [asdict(e) for e in self.events]}

    def write(self, folder: str | Path, stem: str = "violations") -> None:
        """Write ``<stem>.json`` and ``<stem>.csv`` (one row per event)."""
        folder = Path(folder)
        (folder / f"{stem}.json").write_text(json.dumps(_finite(self.to_dict()), indent=2),
                                             encoding="utf-8")
        names = ["kind", "start", "end", "duration", "worst_at", "worst_x_m", "worst_y_m",
                 "worst_z_m", "worst_value_m", "depth_m", "inside_building"]
        with open(folder / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([f"{n}_{self.axis.split('_')[-1]}" if n in ("start", "end", "duration",
                        "worst_at") else n for n in names])
            for e in self.events:
                w.writerow([e.kind, f"{e.start:.3f}", f"{e.end:.3f}", f"{e.duration:.3f}",
                            f"{e.worst_at:.3f}", *(f"{v:.3f}" for v in e.worst_position_m),
                            f"{e.worst_value_m:.3f}", f"{e.depth_m:.3f}", int(e.inside_building)])

    def summary_text(self) -> str:
        if self.ok:
            return "no collisions, clearance-zone or altitude violations"
        unit = "s" if self.axis == "time_s" else "m"
        parts = []
        for kind in KINDS:
            ev = self.of_kind(kind)
            if ev:
                parts.append(f"{kind}: {len(ev)} event(s), {sum(e.duration for e in ev):.2f} {unit}, "
                             f"max depth {max(e.depth_m for e in ev):.2f} m")
        return "; ".join(parts)


def _finite(obj):
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index ranges of the True runs of a boolean array."""
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _crossing(a0, a1, v0, v1, thr):
    """Linear interpolation of the axis value where the signal crosses thr."""
    if v1 == v0:
        return a1
    return a0 + (thr - v0) / (v1 - v0) * (a1 - a0)


def check_trajectory(axis_values: np.ndarray, positions_m: np.ndarray, environment, *,
                     limits: SafetyLimits | None = None, axis: str = "time_s") -> SafetyReport:
    """Check sampled positions (ordered by ``axis_values``) against the rules."""
    limits = limits or SafetyLimits()
    thr = limits.resolve(environment)
    a = np.asarray(axis_values, dtype=float).reshape(-1)
    p = np.asarray(positions_m, dtype=float).reshape(-1, 3)
    if len(a) != len(p) or len(a) == 0:
        raise ValueError("axis values and positions must have the same, non-zero length")
    d = environment.signed_distance(p)
    # Re-sample intervals where the distance could dip below a threshold between samples.
    if len(p) > 1 and limits.resample > 0:
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        near = np.minimum(d[:-1], d[1:])
        lower = near - 0.5 * step
        # A chord can hide a dip below each distance threshold separately: one whose
        # ends are in the clearance zone can still hide a collision.
        hidden = np.zeros(len(step), dtype=bool)
        for cut in {thr["clearance_m"], thr["vehicle_radius_m"]}:
            hidden |= (lower < cut) & (near >= cut)
        susp = np.flatnonzero(hidden & (step > 0))
        if len(susp):
            f = np.arange(1, limits.resample + 1) / (limits.resample + 1)
            a_new = (a[susp, None] + f[None, :] * (a[susp + 1] - a[susp])[:, None]).reshape(-1)
            p_new = (p[susp, None, :] + f[None, :, None] * (p[susp + 1] - p[susp])[:, None, :]
                     ).reshape(-1, 3)
            order = np.argsort(np.r_[a, a_new], kind="stable")
            a = np.r_[a, a_new][order]
            p = np.vstack((p, p_new))[order]
            d = np.r_[d, environment.signed_distance(p_new)][order]
    z = p[:, 2]
    lo, hi = environment.lower_corner, environment.upper_corner
    outside = (p[:, 0] < lo[0]) | (p[:, 0] > hi[0]) | (p[:, 1] < lo[1]) | (p[:, 1] > hi[1])
    in_building = d < 0.0
    tol = thr["tolerance_m"]
    rules = {
        # kind: (signal, threshold crossed at the event ends, depth)
        "collision": (d, thr["vehicle_radius_m"] - tol, thr["vehicle_radius_m"] - d),
        "clearance": (d, thr["clearance_m"] - tol, thr["clearance_m"] - d),
        "altitude_low": (z, thr["altitude_min_m"] - tol, thr["altitude_min_m"] - z),
        "altitude_high": (z, thr["altitude_max_m"] + tol, z - thr["altitude_max_m"]),
        "outside_domain": (None, None, np.zeros(len(p))),
    }
    events = []
    for kind, (sig, t, depth) in rules.items():
        mask = outside if sig is None else depth > tol
        for i0, i1 in _runs(mask):
            start = a[i0] if (i0 == 0 or sig is None) else _crossing(a[i0 - 1], a[i0], sig[i0 - 1], sig[i0], t)
            end = a[i1] if (i1 == len(a) - 1 or sig is None) else _crossing(a[i1], a[i1 + 1], sig[i1], sig[i1 + 1], t)
            k = i0 + int(np.argmax(depth[i0:i1 + 1]))
            events.append(SafetyEvent(
                kind=kind, start=float(start), end=float(end), duration=float(end - start),
                worst_at=float(a[k]), worst_position_m=[round(float(v), 3) for v in p[k]],
                worst_value_m=float(z[k] if kind.startswith("altitude") else d[k]),
                depth_m=float(depth[k]), inside_building=bool(in_building[i0:i1 + 1].any())))
    events.sort(key=lambda e: (e.start, KINDS.index(e.kind)))
    return SafetyReport(axis=axis, thresholds=thr, events=events,
                        min_distance_m=float(d.min()),
                        altitude_range_m=(float(z.min()), float(z.max())))


def check_flight(sim, environment, limits: SafetyLimits | None = None) -> SafetyReport:
    """Check the flown positions of a simulation (axis: time [s])."""
    return check_trajectory(sim.time_s, sim.position_m, environment, limits=limits,
                            axis="time_s")


def check_path(control_points, environment, *, knots=None, step_m: float = 0.1,
               limits: SafetyLimits | None = None) -> SafetyReport:
    """Pre-flight check of a clamped cubic B-spline (axis: arc length [m]).

    The curve is sampled at about ``step_m`` of arc length; ``knots`` default
    to clamped uniform knots, as in the MTSOS solver.
    """
    cp = np.asarray(control_points, dtype=float)
    n = len(cp)
    if knots is None:
        knots = np.r_[0.0, 0.0, 0.0, np.linspace(0.0, 1.0, n - 2), 1.0, 1.0, 1.0]
    spline = BSpline(np.asarray(knots, dtype=float), cp, 3)
    polygon = float(np.sum(np.linalg.norm(np.diff(cp, axis=0), axis=1)))
    u = np.linspace(0.0, 1.0, max(200, int(polygon / step_m) * 2))
    p = spline(u)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return check_trajectory(s, p, environment, limits=limits, axis="arc_length_m")


def active_events(report: SafetyReport, at: float) -> list:
    """Events in progress at a given axis value."""
    return [e for e in report.events if e.start <= at <= e.end]


def events_payload(report: SafetyReport, digits: int = 3) -> dict:
    """Compact form for the viewer."""
    return {"axis": report.axis, "thresholds": report.thresholds,
            "events": [{"kind": e.kind, "start": round(e.start, digits), "end": round(e.end, digits),
                        "worst_at": round(e.worst_at, digits), "p": e.worst_position_m,
                        "value": round(e.worst_value_m, digits), "depth": round(e.depth_m, digits),
                        "inside": e.inside_building} for e in report.events]}


__all__ = ["KINDS", "SafetyLimits", "SafetyEvent", "SafetyReport", "check_trajectory",
           "check_flight", "check_path", "active_events", "events_payload"]
