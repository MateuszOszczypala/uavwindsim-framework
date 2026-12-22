"""Versioned tables of the experiment: logs in ``runs/`` -> flat files in ``data/``.

``trials_*`` has one row per distinct simulation, ``positions_*`` one row per cell of the design
(path, wind, variant) with the key of its trial. Copies are therefore visible as repeated keys and
are never counted as replications.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from . import config as C
from .geometry import load_paths
from .runner import sixdof_paths, status

WINDOW = {"main": "pointmass", "sixdof": "sixdof"}


def write_csv(frame: pd.DataFrame, file: Path) -> None:
    """CSV, gzip-compressed with a fixed time stamp so that equal tables give equal files."""
    text = frame.to_csv(index=False, lineterminator="\n", float_format="%.10g")
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.suffix == ".gz":
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as fh:
            fh.write(text.encode("utf-8"))
        file.write_bytes(buffer.getvalue())
    else:
        file.write_text(text, encoding="utf-8")


def collect() -> dict:
    """Write all tables; returns the completeness report, which is also saved."""
    paths = load_paths()
    winds = list(C.winds())
    plans = {"main": (list(paths), winds), "sixdof": (sixdof_paths(paths), C.config()["sixdof"]["winds"])}
    report = {}
    for series, (pids, wids) in plans.items():
        s = status(series, pids, wids, model=WINDOW[series])
        report[series] = s["summary"]
        pos = pd.DataFrame(s["positions"])
        trials = pd.DataFrame(list(s["trials"].values())).sort_values(["path_id", "wind_id", "first_variant"])
        write_csv(pos, C.DATA_DIR / f"positions_{series}.csv.gz")
        write_csv(trials.drop(columns=["kind"]), C.DATA_DIR / f"trials_{series}.csv.gz")
        if series == "main":
            solves = pd.DataFrame(s["solves"]).drop(columns=["kind"]).sort_values(["path_id", "wind_id"])
            write_csv(solves, C.DATA_DIR / "solves.csv.gz")
    rows = [{k: v for k, v in p.items() if k != "control_points_m" and not isinstance(v, (list, dict))}
            for p in paths.values()]
    write_csv(pd.DataFrame(rows), C.DATA_DIR / "paths.csv")
    from uavwindsim.cities import city_metadata
    write_csv(pd.DataFrame([_city_row(c, city_metadata(c)) for c in C.config()["cities"]]), C.DATA_DIR / "cities.csv")
    report["versions"] = C.versions()
    report["code"] = {k: C.code_digest(k) for k in ("solver", "flight", "evaluate", "sixdof")}
    report["config_sha256"] = hashlib.sha256(C.CONFIG_FILE.read_bytes()).hexdigest()
    (C.DATA_DIR / "completeness.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _city_row(key: str, meta: dict) -> dict:
    flat = {"city": key}

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        elif not isinstance(value, list):
            flat[prefix] = value
    walk("", {k: v for k, v in meta.items() if k in ("city", "model", "statistics", "voxel_size_m", "clearance_m")})
    return {**flat, "city": key}


def manifest() -> list[dict]:
    """Size and SHA-256 of every versioned data file."""
    rows = []
    for f in sorted(C.DATA_DIR.rglob("*")):
        if f.is_file() and f.name != "MANIFEST.csv":
            rows.append({"file": f.relative_to(C.ROOT).as_posix(), "bytes": f.stat().st_size,
                         "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    write_csv(pd.DataFrame(rows), C.DATA_DIR / "MANIFEST.csv")
    return rows
