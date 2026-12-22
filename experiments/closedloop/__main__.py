"""Command line of the experiments: ``python -m closedloop <command>`` in ``experiments/``."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time

from . import config as C


def cmd_check(args) -> int:
    from uavwindsim.mtsos import verify_vendored_solver
    v = C.versions()
    for k, x in v.items():
        print(f"{k:12s} {x}")
    digests = verify_vendored_solver()
    print("solver files unchanged:", all(digests.values()))
    for w in C.winds().values():
        met = w.meteorological_deg
        print(f"{w.id:6s} vector ENU ({w.enu[0]:7.3f}, {w.enu[1]:7.3f}, 0) m/s, "
              f"blows from {'-' if met is None else f'{met:5.1f} deg'}, {w.group}")
    return 0 if all(digests.values()) and v["rotorpy"] else 1


def cmd_paths(args) -> int:
    from .geometry import sample_city
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.map(sample_city, C.config()["cities"], chunksize=1)
    paths = [p for r in results for p in r[0]]
    log = [row for r in results for row in r[1]]
    C.DATA_DIR.mkdir(exist_ok=True)
    (C.DATA_DIR / "paths.json").write_text(json.dumps(
        {"config": C.config()["geometry"], "seed": C.config()["seed"], "paths": paths}, indent=1), encoding="utf-8")
    (C.DATA_DIR / "path_attempts.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"{len(paths)} paths, {len(log)} logged draws and attempts, {time.time() - t0:.0f} s")
    return 0


def _selection(args):
    from .geometry import load_paths
    from .runner import pilot_paths, sixdof_paths
    paths, winds = load_paths(), list(C.winds())
    small = C.config()["sixdof"]["winds"]
    return {"pilot": ("main", pilot_paths(paths), small, "pointmass"),
            "pilot-sixdof": ("sixdof", pilot_paths(paths), small, "sixdof"),
            "main": ("main", list(paths), winds, "pointmass"),
            "sixdof": ("sixdof", sixdof_paths(paths), small, "sixdof")}[args.series]


def cmd_run(args) -> int:
    from .runner import run
    series, pids, wids, model = _selection(args)
    run(series, pids, wids, model=model, workers=args.workers)
    return cmd_status(args)


def cmd_status(args) -> int:
    from .runner import status
    series, pids, wids, model = _selection(args)
    s = status(series, pids, wids, model=model)["summary"]
    print(json.dumps(s, indent=1))
    return 0 if s["missing_positions"] == 0 else 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m closedloop", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="versions, solver digests and wind vectors").set_defaults(func=cmd_check)
    s = sub.add_parser("paths", help="sample start-goal pairs and B-spline paths")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=cmd_paths)
    for name, func, text in (("run", cmd_run, "run or resume a series"),
                             ("status", cmd_status, "compare a series with its plan")):
        s = sub.add_parser(name, help=text)
        s.add_argument("series", choices=("pilot", "pilot-sixdof", "main", "sixdof"))
        s.add_argument("--workers", type=int, default=4)
        s.set_defaults(func=func)
    from . import commands
    commands.register(sub)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
