"""Command-line interface: ``uavwindsim <command> ...``.

Commands
--------
``check``        verify the vendored MTSOS solver files and the IPOPT plugin
``run``          simulate one scenario file and write all outputs
``check-path``   pre-flight check of a scenario's B-spline: collisions with buildings,
                 clearance-zone and altitude-band violations (exit code 1 if any)
``cities``       list the bundled real-city maps
``build-city``   build a city map from Overture Maps buildings (needs network)
``city-scenario`` plan an example path in a city map and write a scenario file
``video``        render a flight video (MP4 or GIF) from a run folder or viewer.html
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_check(args) -> int:
    from . import __version__
    from .mtsos import verify_vendored_solver
    ok = verify_vendored_solver()
    try:
        import casadi
        ipopt = bool(casadi.has_nlpsol("ipopt"))
        casadi_version = casadi.__version__
    except Exception as exc:  # pragma: no cover - depends on the installation
        ipopt, casadi_version = False, f"unavailable ({exc})"
    report = {"uavwindsim": __version__, "vendored_solver_sha256_ok": ok,
              "casadi": casadi_version, "ipopt_available": ipopt}
    print(json.dumps(report, indent=2))
    return 0 if all(ok.values()) and ipopt else 1


def _cmd_run(args) -> int:
    from .pipeline import run_scenario
    from .scenario import Scenario
    from dataclasses import replace
    scenario = Scenario.from_json(args.scenario)
    if args.max_arc_step is not None:
        scenario.mtsos = replace(scenario.mtsos, max_arc_step_m=args.max_arc_step)
    if args.stop_on_collision:
        scenario.simulation = replace(scenario.simulation, stop_on_collision=True)
    out = Path(args.output or Path("results") / scenario.name)
    run = run_scenario(scenario, out, cache_dir=args.cache, viewer=not args.no_viewer,
                       figure=not args.no_figure, verbose=True)
    keys = ("termination", "time_reference_s", "time_arrival_s", "tracking_error_max_m",
            "safety_clearance_min_m", "safety_time_in_clearance_zone_s", "limit_airspeed_ratio",
            "actuator_tilt_max_deg", "actuator_saturation_fraction", "safety_ok",
            "safety_min_distance_to_buildings_m", "safety_collision_count",
            "safety_clearance_violation_count", "safety_altitude_low_count",
            "safety_altitude_high_count")
    print(json.dumps({k: run.metrics.get(k) for k in keys}, indent=2))
    if args.video:
        from .video import render_video
        render_video(out / "viewer.html", out / "flight.mp4", speed=args.video_speed)
    return 0


def _safety_limits(args, scenario):
    from dataclasses import replace
    limits = scenario.safety
    for name, value in (("vehicle_radius_m", args.radius), ("clearance_m", args.clearance),
                        ("altitude_min_m", args.altitude_min), ("altitude_max_m", args.altitude_max)):
        if value is not None:
            limits = replace(limits, **{name: value})
    return limits


def _cmd_check_path(args) -> int:
    from .safety import check_path
    from .scenario import Scenario
    scenario = Scenario.from_json(args.scenario)
    env = scenario.load_environment()
    report = check_path(scenario.control_points, env, knots=scenario.knots,
                        limits=_safety_limits(args, scenario), step_m=args.step)
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        report.write(out, "path_violations")
    if args.json:
        from .safety import _finite
        print(json.dumps(_finite(report.to_dict()), indent=2))
    else:
        th = report.thresholds
        print(f"{scenario.name}: {report.summary_text()}")
        print(f"  thresholds: vehicle radius {th['vehicle_radius_m']:g} m, clearance zone "
              f"{th['clearance_m']:g} m, altitude band {th['altitude_min_m']:g}-"
              f"{th['altitude_max_m']:g} m; minimum distance to buildings "
              f"{report.min_distance_m:.2f} m")
        if report.events:
            print(f"  {'kind':15s} {'from [m]':>9s} {'to [m]':>9s} {'length':>8s} {'depth [m]':>9s}  worst point")
            for e in report.events:
                print(f"  {e.kind:15s} {e.start:9.1f} {e.end:9.1f} {e.duration:8.1f} {e.depth_m:9.2f}  "
                      f"({', '.join(f'{v:.1f}' for v in e.worst_position_m)})")
    return 0 if report.ok else 1


def _cmd_cities(args) -> int:
    from .cities import CITIES, city_metadata
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # non-ASCII names on legacy consoles
    print(f"{'key':10s} {'city':12s} {'continent':14s} {'prohibited':>10s} {'max h':>6s}  district")
    for key, c in CITIES.items():
        st = city_metadata(key)["statistics"]
        print(f"{key:10s} {c.name:12s} {c.continent:14s} {100 * st['prohibited_fraction']:9.1f}% "
              f"{st['max_building_height_m']:5.0f}m  {c.district}")
    return 0


def _cmd_build_city(args) -> int:
    from .cities import CITIES, City, build_city
    if args.key in CITIES and args.lat is None:
        city = CITIES[args.key]
    elif args.lat is not None and args.lon is not None:
        city = City(args.key, args.name or args.key, args.country or "", args.continent or "",
                    args.district or "", float(args.lat), float(args.lon))
    else:
        raise SystemExit(f"unknown city {args.key!r}: give --lat and --lon")
    build_city(city, args.output, release=args.release, cache_dir=args.cache)
    return 0


def _cmd_city_scenario(args) -> int:
    from .cities import city_scenario
    scenario = city_scenario(args.key, wind_from=args.wind_from, wind_speed_mps=args.wind_speed,
                             map_file=args.map)
    out = Path(args.output or f"{scenario.name}.json")
    scenario.to_json(out)
    print(f"wrote {out} ({len(scenario.control_points)} control points)")
    return 0


def _cmd_video(args) -> int:
    from .video import render_video
    src = Path(args.source)
    html = src / "viewer.html" if src.is_dir() else src
    out = Path(args.output) if args.output else html.parent / "flight.mp4"
    try:
        w, h = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        raise SystemExit("--size must look like 1280x720")
    render_video(html, out, fps=args.fps, speed=args.speed, camera=args.camera, width=w, height=h,
                 start_s=args.start, end_s=args.end, exag=args.exag, uav_scale=args.uav_scale,
                 browser=args.browser, gpu=args.gpu)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uavwindsim", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify solver files and IPOPT").set_defaults(func=_cmd_check)
    r = sub.add_parser("run", help="simulate one scenario")
    r.add_argument("scenario", help="scenario JSON file")
    r.add_argument("-o", "--output", help="output folder (default results/<name>)")
    r.add_argument("--cache", help="folder for cached MTSOS solutions")
    r.add_argument("--max-arc-step", type=float, help="override the MTSOS mesh step [m]")
    r.add_argument("--no-viewer", action="store_true", help="skip viewer.html")
    r.add_argument("--no-figure", action="store_true", help="skip summary.png")
    r.add_argument("--video", action="store_true", help="also render flight.mp4 (extra 'video')")
    r.add_argument("--video-speed", type=float, default=5.0, help="playback speed of the video")
    r.add_argument("--stop-on-collision", action="store_true",
                   help="end the flight when the centre enters a building")
    r.set_defaults(func=_cmd_run)
    k = sub.add_parser("check-path", help="pre-flight safety check of a scenario's B-spline")
    k.add_argument("scenario", help="scenario JSON file")
    k.add_argument("--json", action="store_true", help="print the full report as JSON")
    k.add_argument("-o", "--output", help="folder for path_violations.json/.csv")
    k.add_argument("--step", type=float, default=0.1, help="arc-length sampling step [m]")
    k.add_argument("--radius", type=float, help="vehicle radius [m] (default 0.5)")
    k.add_argument("--clearance", type=float, help="clearance zone [m] (default: the map's)")
    k.add_argument("--altitude-min", type=float, help="lowest altitude [m] (default: the map's)")
    k.add_argument("--altitude-max", type=float, help="highest altitude [m] (default: the map's)")
    k.set_defaults(func=_cmd_check_path)
    sub.add_parser("cities", help="list the bundled city maps").set_defaults(func=_cmd_cities)
    b = sub.add_parser("build-city", help="build a city map from Overture Maps buildings")
    b.add_argument("key", help="bundled city key, or a new key together with --lat/--lon")
    b.add_argument("--lat", type=float, help="tile centre latitude [deg]")
    b.add_argument("--lon", type=float, help="tile centre longitude [deg]")
    b.add_argument("--name"), b.add_argument("--country"), b.add_argument("--continent")
    b.add_argument("--district")
    b.add_argument("--release", help="Overture release (default: the newest)")
    b.add_argument("--cache", help="folder for the Overture row-group index")
    b.add_argument("-o", "--output", default="cities", help="output folder (default cities/)")
    b.set_defaults(func=_cmd_build_city)
    c = sub.add_parser("city-scenario", help="plan an example path in a city map")
    c.add_argument("key", help="city key (bundled, or the stem of --map)")
    c.add_argument("--map", help="city map .npz built with build-city (default: bundled map)")
    c.add_argument("--wind-from", default="W", help="wind direction (N, E, S, W, ...)")
    c.add_argument("--wind-speed", type=float, default=5.0, help="wind speed [m/s]")
    c.add_argument("-o", "--output", help="scenario file to write")
    c.set_defaults(func=_cmd_city_scenario)
    v = sub.add_parser("video", help="render a flight video (MP4/GIF) from a run folder")
    v.add_argument("source", help="run folder (with viewer.html) or a viewer.html file")
    v.add_argument("-o", "--output", help="video file: .mp4, .gif or .webm (default flight.mp4)")
    v.add_argument("--camera", default="chase", choices=["chase", "follow", "top", "overview"])
    v.add_argument("--speed", type=float, default=5.0, help="flight seconds per video second")
    v.add_argument("--fps", type=float, default=30.0, help="frames per second (GIF: at most 12)")
    v.add_argument("--size", default="1280x720", help="frame size, e.g. 1920x1080")
    v.add_argument("--start", type=float, default=0.0, help="flight time to start at [s]")
    v.add_argument("--end", type=float, help="flight time to end at [s]")
    v.add_argument("--exag", type=float, default=1.0, help="tracking-error magnification")
    v.add_argument("--uav-scale", type=float, default=8.0, help="UAV model magnification")
    v.add_argument("--browser", help="Chromium/Chrome executable for Playwright")
    v.add_argument("--gpu", action="store_true", help="use the GPU instead of software WebGL")
    v.set_defaults(func=_cmd_video)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
