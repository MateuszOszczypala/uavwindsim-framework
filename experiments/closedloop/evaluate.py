"""Common evaluation of references and flights (levels L2, L3 and L4).

The same functions evaluate the reference, the point-mass flight and the 6-DoF flight, from
sampled time, position, velocity and acceleration only, so a difference between two models
cannot come from the evaluation.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from uavwindsim.safety import check_trajectory

from .config import config, limits, safety_limits

LIMIT_NAMES = ("airspeed", "climb_speed", "descent_speed", "tangential_accel", "normal_accel",
               "total_accel", "upward_accel", "downward_accel")
_FIELD = {"airspeed": "airspeed_max"}


def tolerance_tag(tol: float) -> str:
    """0.001 -> "0p1", 0.01 -> "1", 0.05 -> "5" (per cent)."""
    return f"{100 * tol:g}".replace(".", "p")


def limit_signals(v: np.ndarray, a: np.ndarray, wind: np.ndarray) -> dict[str, np.ndarray]:
    """Signals compared with the planning limits. The tangential and normal parts of the
    acceleration are undefined at rest; below ``min_speed_for_decomposition_mps`` they are
    set to zero and only the total and vertical accelerations are checked."""
    speed = np.linalg.norm(v, axis=1)
    moving = speed >= config()["evaluation"]["min_speed_for_decomposition_mps"]
    unit = v / np.maximum(speed, 1e-12)[:, None]
    at = np.einsum("ij,ij->i", a, unit)
    an = np.linalg.norm(a - at[:, None] * unit, axis=1)
    return {"airspeed": np.linalg.norm(v - wind, axis=1),
            "climb_speed": np.maximum(v[:, 2], 0.0), "descent_speed": np.maximum(-v[:, 2], 0.0),
            "tangential_accel": np.where(moving, np.abs(at), 0.0),
            "normal_accel": np.where(moving, an, 0.0),
            "total_accel": np.linalg.norm(a, axis=1),
            "upward_accel": np.maximum(a[:, 2], 0.0), "downward_accel": np.maximum(-a[:, 2], 0.0)}


def limit_metrics(v, a, wind, dt: float, prefix: str = "") -> dict:
    """Peak, ratio to the limit and time above it for every planning limit, at every
    reporting tolerance, and the flag "any limit exceeded"."""
    lim, tols = limits(), config()["evaluation"]["limit_tolerances"]
    out, over = {}, {t: np.zeros(len(v), dtype=bool) for t in tols}
    for name, sig in limit_signals(v, a, wind).items():
        bound = getattr(lim, _FIELD.get(name, name))
        out[f"{prefix}{name}_max"] = float(sig.max())
        out[f"{prefix}{name}_ratio"] = float(sig.max() / bound)
        for t in tols:
            mask = sig > bound * (1.0 + t)
            out[f"{prefix}{name}_time_{tolerance_tag(t)}_s"] = float(np.count_nonzero(mask) * dt)
            over[t] |= mask
    for t in tols:
        out[f"{prefix}any_limit_{tolerance_tag(t)}"] = bool(over[t].any())
        out[f"{prefix}any_limit_time_{tolerance_tag(t)}_s"] = float(np.count_nonzero(over[t]) * dt)
    return out


class Curve:
    """The planned curve as a polyline with vertices ``step`` apart, for the distance of a point
    to the whole curve (nearest vertex, then projection on the segments around it)."""

    def __init__(self, spline, length: float, step: float | None = None):
        step = step or config()["evaluation"]["curve_step_m"]
        u = np.linspace(0.0, 1.0, max(400, int(np.ceil(length / step)) * 10))
        p = spline(u)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        self.p = spline(np.interp(np.linspace(0, s[-1], int(np.ceil(s[-1] / step)) + 1), s, u))
        self.tree = cKDTree(self.p)

    def distance(self, q: np.ndarray, neighbours: int = 4) -> np.ndarray:
        near = self.tree.query(q, k=neighbours)[1]
        best = np.full(len(q), np.inf)
        for col in range(neighbours):
            for shift in (-1, 0):
                i = np.clip(near[:, col] + shift, 0, len(self.p) - 2)
                a, d = self.p[i], self.p[i + 1] - self.p[i]
                t = np.clip(np.einsum("ij,ij->i", q - a, d) / np.einsum("ij,ij->i", d, d), 0, 1)
                best = np.minimum(best, np.linalg.norm(q - a - t[:, None] * d, axis=1))
        return best


def wind_components(tangent: np.ndarray, ds: np.ndarray, wind: np.ndarray, forecast: np.ndarray) -> dict:
    """Length-weighted wind components along and across the local path tangent."""
    w = ds / ds.sum()
    along = tangent @ wind
    cross = np.linalg.norm(wind - along[:, None] * tangent, axis=1)
    err = tangent @ (wind - forecast)
    return {"wind_along_mean_mps": float(w @ along), "wind_cross_mean_mps": float(w @ cross),
            "wind_headwind_share": float(w @ (along < 0)),
            "wind_error_along_mean_mps": float(w @ err), "wind_error_along_min_mps": float(err.min()),
            "wind_error_along_max_mps": float(err.max())}


# ------------------------------------------------------------------------------------ L2
def reference_check(ref, true_wind: np.ndarray, vehicle) -> dict:
    """Level L2: the unchanged reference re-checked in the true wind, with ideal tracking.

    Only the airspeed limit depends on the wind; the other limits bind ground-frame motion and
    stay certified. The reference is sampled every ``reference_dt_s`` and at every mesh node.
    Because the airspeed cannot change faster than the total-acceleration limit, the true
    maximum exceeds the sampled one by at most ``limit * dt / 2`` (``l2_airspeed_bound_mps``).
    The tilt and thrust needed to hold the reference are reported as a diagnostic.
    """
    dt = config()["evaluation"]["reference_dt_s"]
    t = np.union1d(np.arange(0.0, ref.duration, dt), ref.t_nodes)
    s = ref.sample(t)
    out = limit_metrics(s["velocity_mps"], s["acceleration_mps2"], true_wind, 0.0, prefix="l2_")
    out = {k: v for k, v in out.items() if "_time_" not in k}
    air = np.linalg.norm(s["velocity_mps"] - true_wind, axis=1)
    w = np.gradient(t)
    for tol in config()["evaluation"]["limit_tolerances"]:
        out[f"l2_airspeed_time_{tolerance_tag(tol)}_s"] = float(
            w[air > limits().airspeed_max * (1 + tol)].sum())
    out["l2_airspeed_bound_mps"] = limits().total_accel * dt / 2
    k = int(np.argmax(air))
    out["l2_airspeed_max_time_s"] = float(t[k])
    f = (s["acceleration_mps2"] + np.array([0, 0, vehicle.gravity_mps2])
         - vehicle.drag_acceleration(s["velocity_mps"] - true_wind))
    out["l2_required_tilt_max_deg"] = float(np.degrees(np.arctan2(np.hypot(f[:, 0], f[:, 1]), f[:, 2])).max())
    out["l2_required_thrust_to_weight_max"] = float(np.linalg.norm(f, axis=1).max() / vehicle.gravity_mps2)
    mid = 0.5 * (ref.s_nodes[1:] + ref.s_nodes[:-1])
    tan = ref.sample(np.interp(mid, ref.s_nodes, ref.t_nodes))["unit_tangent"]
    out.update(wind_components(tan, np.diff(ref.s_nodes), true_wind, ref.wind_enu_mps))
    return out


# ------------------------------------------------------------------------------- L3 and L4
def flight_check(sim, ref, env, curve: Curve) -> dict:
    """Metrics of one flight of either model (``sim`` has the fields of ``SimulationResult``)."""
    dt = float(sim.extras["dt_s"])
    w = sim.true_wind_enu_mps
    e = np.linalg.norm(sim.position_m - sim.ref_position_m, axis=1)
    off = curve.distance(sim.position_m)
    out = {"termination": sim.termination, "arrived": sim.arrival_time_s is not None,
           "time_reference_s": ref.duration, "time_arrival_s": sim.arrival_time_s,
           "samples": len(sim), "tracking_error_max_m": float(e.max()),
           "tracking_error_rms_m": float(np.sqrt(np.mean(e ** 2))),
           "path_distance_max_m": float(off.max()),
           "path_distance_rms_m": float(np.sqrt(np.mean(off ** 2)))}
    report = check_trajectory(sim.time_s, sim.position_m, env, limits=safety_limits())
    z = sim.position_m[:, 2]
    out.update(signed_distance_min_m=report.min_distance_m, altitude_min_m=float(z.min()),
               altitude_max_m=float(z.max()))
    for kind in ("collision", "clearance", "altitude_low", "altitude_high", "outside_domain"):
        ev = report.of_kind(kind)
        out[f"{kind}_count"] = len(ev)
        out[f"{kind}_time_s"] = float(sum(x.duration for x in ev))
        out[f"{kind}_depth_max_m"] = float(max((x.depth_m for x in ev), default=0.0))
    inside = env.signed_distance(sim.position_m) < 0 if report.min_distance_m < 0 else np.zeros(1)
    out["centre_inside_time_s"] = float(np.count_nonzero(inside) * dt)
    first = report.of_kind("collision")
    out["first_contact_s"] = float(first[0].start) if first else None
    out["spatial_violation"] = any(out[f"{k}_count"] for k in ("clearance", "altitude_low", "altitude_high"))
    out["sample_spacing_max_m"] = float(np.linalg.norm(np.diff(sim.position_m, axis=0), axis=1).max())
    out.update(limit_metrics(sim.velocity_mps, sim.acceleration_mps2, w, dt))
    # The models have no contact dynamics: what follows the first contact is diagnostic only.
    if first:
        pre = sim.time_s <= out["first_contact_s"]
        pre[0] = True
        out.update(limit_metrics(sim.velocity_mps[pre], sim.acceleration_mps2[pre], w, dt, prefix="pre_contact_"))
        out["pre_contact_tracking_error_max_m"] = float(e[pre].max())
    out["collision_free_arrival"] = bool(out["arrived"] and not first)
    f = sim.thrust_mps2
    fn = np.linalg.norm(f, axis=1)
    out.update(tilt_max_deg=float(np.degrees(np.arccos(np.clip(f[:, 2] / np.maximum(fn, 1e-12), -1, 1))).max()),
               thrust_to_weight_max=float(fn.max() / sim.extras["gravity_mps2"]),
               saturation_time_s=float(np.count_nonzero(sim.saturated) * dt))
    return out
