"""One-call pipeline: scenario -> MTSOS reference -> closed-loop flight -> outputs.

>>> from uavwindsim import Scenario, run_scenario
>>> run = run_scenario(Scenario.from_json("examples/warsaw_w_10mps.json"), "out/warsaw")
>>> run.metrics["tracking_error_max_m"]

Files written to the output folder:

``scenario.json``     the resolved scenario (all parameters, for reproducibility)
``reference.npz``     the MTSOS reference (reload with ``ReferenceTrajectory.load``)
``timeseries.csv``    all logged and derived signals at every integration step
``metrics.json``      summary metrics (see :mod:`uavwindsim.metrics`)
``viewer.html``       interactive 3-D replay (works offline)
``summary.png``       six-panel summary figure (needs matplotlib)
``violations.json``   collisions, clearance-zone and altitude violations of the flight
``violations.csv``    the same events, one row each (see :mod:`uavwindsim.safety`)
``path_violations.*`` the same check of the planned B-spline before flight
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .environment import VoxelMap
from .metrics import flight_metrics, timeseries_table
from .mtsos import VENDORED_SHA256
from .reference import ReferenceTrajectory, plan_reference
from .safety import SafetyReport, check_flight, check_path
from .scenario import Scenario
from .simulator import SimulationResult, simulate


@dataclass
class Run:
    """Everything produced for one scenario."""
    scenario: Scenario
    environment: VoxelMap
    reference: ReferenceTrajectory
    simulation: SimulationResult
    metrics: dict
    output_dir: Path | None = None
    safety: SafetyReport | None = None        #: check of the flown trajectory
    path_safety: SafetyReport | None = None   #: pre-flight check of the B-spline


def _clean(value):
    """JSON-safe copy (NaN and infinity become None)."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run_scenario(scenario: Scenario, output_dir: str | Path | None = None, *,
                 cache_dir: str | Path | None = None, environment: VoxelMap | None = None,
                 viewer: bool = True, figure: bool = True, verbose: bool = False) -> Run:
    """Plan, simulate and evaluate one scenario; write outputs if ``output_dir``.

    ``cache_dir`` stores MTSOS solutions for reuse (default: ``output_dir/mtsos_cache``).
    ``environment`` reuses an already loaded map.
    """
    say = print if verbose else (lambda *a, **k: None)
    env = environment if environment is not None else scenario.load_environment()
    out = Path(output_dir) if output_dir is not None else None
    cache = cache_dir if cache_dir is not None else (out / "mtsos_cache" if out else None)
    path_safety = check_path(scenario.control_points, env, knots=scenario.knots,
                             limits=scenario.safety)
    say(f"[uavwindsim] {scenario.name}: pre-flight path check: {path_safety.summary_text()}")
    say(f"[uavwindsim] {scenario.name}: solving MTSOS (max arc step "
        f"{scenario.mtsos.max_arc_step_m} m) ...")
    ref = plan_reference(scenario.control_points, scenario.wind_enu_mps, knots=scenario.knots,
                         limits=scenario.limits, settings=scenario.mtsos, environment=env,
                         cache_dir=cache)
    say(f"[uavwindsim]   {ref.status}: T_ref = {ref.duration:.3f} s, L = {ref.path_length:.1f} m")
    sim = simulate(ref, scenario.vehicle, scenario.controller, scenario.simulation,
                   true_wind_enu_mps=scenario.true_wind_enu_mps, environment=env)
    safety = check_flight(sim, env, scenario.safety)
    metrics = flight_metrics(sim, ref, env, scenario.limits, safety_report=safety)
    metrics.update(path_safety.metrics(prefix="path_safety_"))
    metrics = _clean(metrics)
    metrics["uavwindsim_version"] = __version__
    say(f"[uavwindsim]   flight: {sim.termination}, max tracking error "
        f"{metrics['tracking_error_max_m']:.3f} m, min clearance "
        f"{metrics.get('safety_clearance_min_m', float('nan')):.2f} m")
    say(f"[uavwindsim]   safety: {safety.summary_text()}")
    run = Run(scenario, env, ref, sim, metrics, out, safety=safety, path_safety=path_safety)
    if out is not None:
        write_outputs(run, viewer=viewer, figure=figure)
        say(f"[uavwindsim]   outputs in {out}")
    return run


def write_outputs(run: Run, *, viewer: bool = True, figure: bool = True) -> None:
    """Write the files listed in the module docstring to ``run.output_dir``."""
    out = run.output_dir
    out.mkdir(parents=True, exist_ok=True)
    run.scenario.to_json(out / "scenario.json")
    run.reference.save(out / "reference.npz")
    meta = dict(run.metrics, scenario=run.scenario.name,
                environment=run.environment.name, solver_sha256=VENDORED_SHA256)
    (out / "metrics.json").write_text(json.dumps(_clean(meta), indent=2), encoding="utf-8")
    write_timeseries_csv(out / "timeseries.csv", run.simulation, run.environment)
    if run.safety is not None:
        run.safety.write(out, "violations")
    if run.path_safety is not None:
        run.path_safety.write(out, "path_violations")
    if viewer:
        from .viewer import write_viewer
        label, attribution = _labels(run.scenario)
        write_viewer(out / "viewer.html", run.simulation, run.reference, run.environment,
                     name=run.scenario.name, metrics=_clean(run.metrics),
                     vehicle=run.scenario.vehicle, label=label, attribution=attribution,
                     safety=run.safety)
    if figure:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            return
        import matplotlib.pyplot as plt
        from .plotting import summary_figure
        fig = summary_figure(run.simulation, run.reference, run.environment,
                             out / "summary.png", name=run.scenario.name,
                             vehicle=run.scenario.vehicle, safety=run.safety)
        plt.close(fig)


def _labels(scenario) -> tuple[str, str | None]:
    """Title and data attribution for the viewer and videos."""
    meta = scenario.metadata or {}
    attribution = meta.get("attribution")
    label = scenario.name
    city = scenario.environment.get("city")
    if city:
        from .cities import city_metadata
        cm = city_metadata(city)
        attribution = attribution or cm["source"]["attribution"]
        label = f"{cm['city']['name']} · {cm['city']['district'].split(':')[0]}"
    elif isinstance(meta.get("city"), dict):
        label = meta["city"].get("name", label)
    return label, attribution


def write_timeseries_csv(path: str | Path, sim: SimulationResult, environment=None) -> None:
    cols = timeseries_table(sim, environment)
    names = list(cols)
    data = np.column_stack([np.asarray(cols[n], dtype=float) for n in names])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(names)
        for row in data:
            writer.writerow([f"{v:.6g}" if np.isfinite(v) else "" for v in row])
