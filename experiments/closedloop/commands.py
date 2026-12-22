"""Commands that verify, extend, time, tabulate and draw the experiment."""
from __future__ import annotations

import json


def _verify(args) -> int:
    from . import verify
    for name in args.checks or verify.CHECKS:
        table = verify.run(name, args.workers)
        print(f"{name}: {len(table)} rows", flush=True)
    verify.summary()
    return 0


def _margin(args) -> int:
    from . import margin
    margin.run(args.workers)
    return 0


def _transfer(args) -> int:
    from . import transfer
    transfer.run(args.workers)
    return 0


def _rerun(args) -> int:
    from . import rerun
    print(json.dumps(rerun.run(args.workers), indent=1))
    return 0


def _linear(args) -> int:
    from . import linear
    print(len(linear.run(args.workers)), "predicted flights")
    return 0


def _warsaw(args) -> int:
    from . import warsaw
    print(json.dumps(warsaw.run(), indent=1))
    return 0


def _bench(args) -> int:
    from . import bench
    print(len(bench.run(args.repeat)), "timings")
    return 0


def _collect(args) -> int:
    from .tables import collect
    report = collect()
    print(json.dumps({k: report[k] for k in ("main", "sixdof")}, indent=1))
    return 0


def _analyse(args) -> int:
    from . import analysis
    print(json.dumps(analysis.run(), indent=1)[:3000])
    return 0


def _manifest(args) -> int:
    from .tables import manifest
    print(len(manifest()), "files")
    return 0


def _figures(args) -> int:
    from . import figures
    for name in args.names or figures.FIGURES:
        print(figures.draw(name)[1])
    return 0


def register(sub) -> None:
    from . import verify
    s = sub.add_parser("verify", help="numerical checks on the pilot paths")
    s.add_argument("checks", nargs="*", choices=[[], *verify.CHECKS])
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=_verify)
    s = sub.add_parser("margin", help="supplementary analysis S1: tighter planning limits")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=_margin)
    s = sub.add_parser("transfer", help="supplementary analysis S4: two margins on other paths and winds, L3 and L4")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=_transfer)
    s = sub.add_parser("rerun", help="repeat a part of the flights in the current environment and compare them with data/")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=_rerun)
    s = sub.add_parser("linear", help="exploratory: predict the limit violations with the linear loop, without a flight")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(func=_linear)
    s = sub.add_parser("figures", help="draw the figures of the article from the versioned tables")
    s.add_argument("names", nargs="*")
    s.set_defaults(func=_figures)
    s = sub.add_parser("bench", help="stage times and the cost of L3 and L4 (idle machine, one process)")
    s.add_argument("--repeat", type=int, default=3)
    s.set_defaults(func=_bench)
    for name, func, text in (("warsaw", _warsaw, "motivating example in the planned and the reversed wind"),
                             ("collect", _collect, "write the versioned tables from the logs"),
                             ("analyse", _analyse, "statistical analysis of the versioned tables"),
                             ("manifest", _manifest, "sizes and SHA-256 of the versioned data files")):
        sub.add_parser(name, help=text).set_defaults(func=func)
