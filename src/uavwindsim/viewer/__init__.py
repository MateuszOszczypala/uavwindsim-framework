"""Self-contained interactive 3-D viewer (one HTML file, works offline).

:func:`write_viewer` writes an HTML page with the environment, the MTSOS
reference coloured by ground speed, the flown path, an animated UAV oriented by
its thrust vector and heading, the velocity triangle (ground velocity = air
velocity + wind) and linked time-series charts. three.js (MIT licence) is
embedded, so the page needs no network access. The page can also record the
flight as a video and exposes ``window.uavwindsim.frame(t, options)``, which
:mod:`uavwindsim.video` uses to render MP4 and GIF files frame by frame.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from importlib import resources
from pathlib import Path

import numpy as np

from ..metrics import safety_signals


def _asset(name: str) -> str:
    return (resources.files("uavwindsim.viewer") / name).read_text(encoding="utf-8")


def _round(a, digits=2):
    return np.round(np.asarray(a, dtype=float), digits).reshape(-1).tolist()


def viewer_payload(sim, reference, environment, *, name: str, metrics: dict | None = None,
                   vehicle=None, rate_hz: float = 20.0, label: str | None = None,
                   attribution: str | None = None, safety=None) -> dict:
    """Data embedded in the viewer (decimated to ``rate_hz``).

    ``label`` is the title of video frames (default ``name``); ``attribution``
    is shown in the viewer and on every video frame (required for city maps).
    """
    dt = float(np.median(np.diff(sim.time_s))) if len(sim) > 1 else 1.0
    stride = max(1, int(round(1.0 / (rate_hz * dt))))
    idx = np.r_[np.arange(0, len(sim), stride), len(sim) - 1]
    idx = np.unique(idx)
    d = sim.derived()
    s = safety_signals(sim, environment)
    ref_t = np.linspace(0.0, reference.duration, max(200, int(reference.path_length / 1.0)))
    ref = reference.sample(ref_t)
    nan_to_none = lambda a: [None if not np.isfinite(v) else round(float(v), 3) for v in a]
    if safety is None:
        from ..safety import check_flight
        safety = check_flight(sim, environment)
    from ..safety import events_payload
    return {
        "safety": events_payload(safety),
        "meta": {
            "name": name, "environment": environment.name, "label": label or name,
            "attribution": attribution,
            "domain": environment.lower_corner.tolist() + environment.upper_corner.tolist(),
            "wind_planned": sim.planned_wind_enu_mps.tolist(), "wind_true": sim.true_wind_enu_mps.tolist(),
            "t_ref": reference.duration, "clearance_m": environment.clearance_m,
            "safety_thresholds": safety.thresholds,
            "limits": asdict(reference.limits),
            "vehicle": asdict(vehicle) if vehicle is not None else {"max_tilt_deg": 45.0},
            "metrics": metrics or {},
        },
        "boxes": _round(environment.obstacle_boxes(), 2),
        "control_points": np.round(reference.control_points, 3).tolist(),
        "ref_curve": {"xyz": _round(ref["position_m"], 2), "speed": _round(ref["ground_speed_mps"], 2)},
        "flight": {
            "t": _round(sim.time_s[idx], 3),
            "p": _round(sim.position_m[idx], 3), "pr": _round(sim.ref_position_m[idx], 3),
            "v": _round(sim.velocity_mps[idx], 3), "f": _round(sim.thrust_mps2[idx], 3),
            "heading": _round(d["heading_deg"][idx], 1), "course": _round(d["course_deg"][idx], 1),
            "gs": _round(d["ground_speed_mps"][idx], 3), "as": _round(d["airspeed_mps"][idx], 3),
            "gs_ref": _round(d["ref_ground_speed_mps"][idx], 3),
            "vz": _round(d["vertical_speed_mps"][idx], 3),
            "err": _round(d["tracking_error_m"][idx], 4), "xte": _round(d["cross_track_error_m"][idx], 4),
            "clr": nan_to_none(np.minimum(environment.signed_distance(sim.position_m[idx]), 1e6)),
            "tilt": _round(d["tilt_deg"][idx], 2), "tw": _round(d["thrust_to_weight"][idx], 3),
            "crab": _round(d["crab_angle_deg"][idx], 1),
            "sat": sim.saturated[idx].astype(int).tolist(),
            "zone": s["in_prohibited"][idx].astype(int).tolist(),
        },
    }


def write_viewer(path: str | Path, sim, reference, environment, *, name: str = "uavwindsim",
                 metrics: dict | None = None, vehicle=None, rate_hz: float = 20.0,
                 label: str | None = None, attribution: str | None = None,
                 safety=None) -> Path:
    """Write the interactive viewer to ``path`` and return the path."""
    payload = viewer_payload(sim, reference, environment, name=name, metrics=metrics,
                             vehicle=vehicle, rate_hz=rate_hz, label=label,
                             attribution=attribution, safety=safety)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (_asset("template.html")
            .replace("__TITLE__", f"{name} - uavwindsim")
            .replace("__DATA_JSON__", data)
            .replace("__THREE_SRC__", _asset("three.module.min.js"))
            .replace("__ORBIT_SRC__", _asset("OrbitControls.js")))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
