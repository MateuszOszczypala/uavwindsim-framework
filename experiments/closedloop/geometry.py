"""Start-goal pairs and distinct, certified cubic B-spline paths (protocol, Section 2).

For every city the start-goal bearing is stratified into sectors. In each sector one pair is
drawn at random from the free air at 5 m altitude; six distinct paths are then generated
between its end points. Attempt 0 is the shortest weighted-A* route; every further attempt
passes a randomly drawn via point and draws the wall margin, the climbing penalty, the corner
length and the ceiling. A path is accepted only on geometric grounds (certificate of the whole
curve, length, distinctness). Every draw and attempt is logged with its outcome. No wind, speed
profile or flight enters this module.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from uavwindsim.cities import free_region, load_city
from uavwindsim.mtsos import load_solver
from uavwindsim.planning import (_astar, _control_points, _points_safe, _segment_safe,
                                 clamped_uniform_knots, safe_mask)

from .config import config


class RouteFailure(RuntimeError):
    """A path attempt that did not give a curve; ``args[0]`` is the logged reason."""


class CityGeometry:
    """Free-space masks and search grids of one tile, built on demand."""

    def __init__(self, city: str):
        self.g = config()["geometry"]
        e = config()["evaluation"]
        self.city = city
        self.map = load_city(city, altitude_min=e["altitude_min_m"], altitude_max=e["altitude_max_m"])
        self.solver_env = self.map.to_solver_environment()
        self.lo = self.map.lower_corner
        self.size = np.asarray(self.map.voxel_size)
        self._safe: dict = {}
        self._grid: dict = {}

    def safe(self, margin: float) -> np.ndarray:
        if margin not in self._safe:
            mask = safe_mask(self.map, margin)
            b = int(round(self.g["path_border_m"] / self.size[0]))
            mask[:b], mask[-b:], mask[:, :b], mask[:, -b:] = False, False, False, False
            self._safe[margin] = mask
        return self._safe[margin]

    def grid(self, margin: float, ceiling: float) -> np.ndarray:
        """Coarse search grid: a cell is free when all its voxels are safe and below the ceiling."""
        key = (margin, ceiling)
        if key not in self._grid:
            c = int(round(self.g["grid_cell_m"] / self.size[0]))
            safe = self.safe(margin)
            nx, ny, nz = (n // c for n in safe.shape)
            free = safe[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c).all(axis=(1, 3, 5))
            free[:, :, int(ceiling // self.g["grid_cell_m"]):] = False
            self._grid[key] = free
        return self._grid[key]

    # ------------------------------------------------------------------ end points
    def endpoint_candidates(self) -> np.ndarray:
        region = free_region(self.map, self.g["endpoint_free_margin_m"])
        z = self.g["endpoint_altitude_m"]
        k = int(math.floor((z - self.lo[2]) / self.size[2] + 1e-9))
        layer = region[:, :, k].copy()
        b = int(round(self.g["tile_border_m"] / self.size[0]))
        layer[:b], layer[-b:], layer[:, :b], layer[:, -b:] = False, False, False, False
        i, j = np.nonzero(layer)
        return np.column_stack((self.lo[0] + (i + 0.5) * self.size[0],
                                self.lo[1] + (j + 0.5) * self.size[1], np.full(len(i), z)))

    # ------------------------------------------------------------------ routes
    def _attach(self, p, free, safe):
        cs = self.g["grid_cell_m"]
        cell = np.floor((p - self.lo) / cs).astype(int)
        r = 5
        lo = np.maximum(cell - r, 0)
        cand = np.argwhere(free[lo[0]:cell[0] + r + 1, lo[1]:cell[1] + r + 1, lo[2]:cell[2] + r + 1]) + lo
        centres = self.lo + (cand + 0.5) * cs
        for k in np.argsort(np.linalg.norm(centres - p, axis=1), kind="stable"):
            if _segment_safe(p, centres[k], safe, self.lo, self.size, 0.2):
                return tuple(int(v) for v in cand[k])
        raise RouteFailure("endpoint_not_connected")

    def _leg(self, a, b, prm) -> np.ndarray:
        """Shortened A* polyline from ``a`` to ``b``."""
        margin = prm["margin_m"] + 1.0
        free, safe = self.grid(margin, prm["ceiling_m"]), self.safe(margin)
        cs = self.g["grid_cell_m"]
        try:
            cells, _ = _astar(free, self._attach(a, free, safe), self._attach(b, free, safe),
                              prm["vertical_weight"], self.g["heuristic_weight"], 20_000_000)
        except RouteFailure:
            raise
        except RuntimeError as exc:
            raise RouteFailure("no_grid_route") from exc
        route = np.vstack([a] + [self.lo + (np.asarray(c) + 0.5) * cs for c in cells] + [b])
        keep, i = [0], 0
        while i < len(route) - 1:
            j = len(route) - 1
            while j > i + 1 and not _segment_safe(route[i], route[j], safe, self.lo, self.size, 0.2):
                j -= 1
            keep.append(j)
            i = j
        return route[keep]

    def via_point(self, start, goal, prm, rng) -> np.ndarray:
        """Random free point beside the straight line, reachable at the drawn margin."""
        g = self.g
        free = self.grid(prm["margin_m"] + 1.0, prm["ceiling_m"])
        d = goal[:2] - start[:2]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        for _ in range(50):
            f = rng.uniform(*g["via_fraction"])
            q = start[:2] + f * d + rng.choice([-1.0, 1.0]) * rng.uniform(*g["via_lateral_m"]) * n
            z = rng.uniform(g["via_altitude_m"][0], min(g["via_altitude_m"][1], prm["ceiling_m"]))
            cell = np.floor((np.array([q[0], q[1], z]) - self.lo) / g["grid_cell_m"]).astype(int)
            if np.all(cell >= 0) and np.all(cell < free.shape) and free[tuple(cell)]:
                return self.lo + (cell + 0.5) * g["grid_cell_m"]
        raise RouteFailure("no_free_via_point")

    def route(self, start, goal, prm, rng) -> tuple[np.ndarray, np.ndarray | None]:
        """Waypoints of one attempt (and the via point)."""
        via = None
        if prm["via"]:
            via = self.via_point(start, goal, prm, rng)
            w = np.vstack((self._leg(start, via, prm), self._leg(via, goal, prm)[1:]))
        else:
            w = self._leg(start, goal, prm)
        out = [w[0]]
        for k in range(1, len(w) - 1):
            a, b = w[k] - out[-1], w[k + 1] - w[k]
            if np.linalg.norm(a) < 1.0 or np.linalg.norm(b) < 1e-6:
                continue
            if a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) > 1 - 1e-9:
                continue
            out.append(w[k])
        out.append(w[-1])
        return np.asarray(out), via

    def smooth(self, w: np.ndarray, prm) -> np.ndarray:
        """Cubic B-spline control points with rounded corners that keep the drawn margin."""
        safe = self.safe(prm["margin_m"])
        seg = np.linalg.norm(np.diff(w, axis=0), axis=1)
        d = np.zeros(len(w))
        for i in range(1, len(w) - 1):
            d[i] = min(prm["corner_m"], 0.45 * seg[i - 1], 0.45 * seg[i])
        for _ in range(40):
            cp = _control_points(w, d)
            spline = BSpline(clamped_uniform_knots(len(cp)), cp, 3)
            p = spline(np.linspace(0.0, 1.0, max(2000, int(seg.sum() / 0.2) * 3)))
            bad = ~_points_safe(p, safe, self.lo, self.size)
            if not bad.any():
                return cp
            if len(w) == 2:
                break
            corner = np.unique(np.argmin(np.linalg.norm(p[bad][:, None] - w[None, 1:-1], axis=2), axis=1) + 1)
            if np.all(d[corner] <= 0.25):
                break
            d[corner] = np.maximum(0.5 * d[corner], 0.25)
        raise RouteFailure("corners_not_clear")

    def certify(self, cp: np.ndarray) -> tuple[bool, str, int]:
        """Exact certificate that the whole curve avoids every prohibited voxel (level L1)."""
        solver = load_solver()
        spline = solver.make_spline(cp, clamped_uniform_knots(len(cp)))
        status, reason, boxes = self.solver_env.check_continuous(spline)
        return status == "CERTIFIED", reason, boxes


def curve_points(cp: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Points of the clamped uniform cubic B-spline about ``step`` apart in arc length."""
    spline = BSpline(clamped_uniform_knots(len(cp)), cp, 3)
    length = np.linalg.norm(np.diff(cp, axis=0), axis=1).sum()
    p = spline(np.linspace(0, 1, max(200, int(length / step) * 20)))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.interp(np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1)), s,
                  np.linspace(0, 1, len(p)))
    return spline(u)


def separation(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(symmetric mean nearest-point distance, Hausdorff distance) of two sampled curves."""
    dab = cKDTree(b).query(a)[0]
    dba = cKDTree(a).query(b)[0]
    return float(0.5 * (dab.mean() + dba.mean())), float(max(dab.max(), dba.max()))


def describe(cp: np.ndarray, vmap) -> dict:
    """Length, detour, curvature, altitude and clearance of a path."""
    spline = BSpline(clamped_uniform_knots(len(cp)), cp, 3)
    p = curve_points(cp, 0.25)
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    u = np.linspace(0, 1, 20001)
    r1, r2 = spline.derivative(1)(u), spline.derivative(2)(u)
    speed = np.linalg.norm(r1, axis=1)
    kappa = np.linalg.norm(np.cross(r1, r2), axis=1) / speed ** 3
    turn = float(np.degrees(np.trapezoid(kappa * speed, u)))
    d = vmap.signed_distance(p)
    straight = float(np.linalg.norm(cp[-1] - cp[0]))
    return {"length_m": length, "straight_m": straight, "detour_ratio": length / straight,
            "control_points": int(len(cp)), "curvature_max_1pm": float(kappa.max()),
            "turning_deg": turn, "altitude_max_m": float(p[:, 2].max()),
            "altitude_mean_m": float(p[:, 2].mean()), "clearance_min_m": float(d.min()),
            "clearance_median_m": float(np.median(d)),
            "share_within_10m": float(np.mean(d < 10.0))}


# --------------------------------------------------------------------------- city sampling
def attempt_parameters(attempt: int, rng) -> dict:
    g = config()["geometry"]
    if attempt == 0:
        return {"via": False, "margin_m": 1.0, "vertical_weight": 3.0, "corner_m": 40.0,
                "ceiling_m": max(g["ceilings_m"])}
    return {"via": True, "margin_m": float(rng.choice(g["margins_m"])),
            "vertical_weight": float(rng.choice(g["vertical_weights"])),
            "corner_m": float(rng.choice(g["corner_lengths_m"])),
            "ceiling_m": float(rng.choice(g["ceilings_m"]))}


def draw_pair(cand, tree, sector, used, rng) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Start and goal with a bearing in ``sector`` (degrees CCW from east), or None."""
    g = config()["geometry"]
    for k in range(1, g["max_draws_per_pair"] + 1):
        start = cand[rng.integers(len(cand))]
        theta = np.deg2rad(rng.uniform(*sector))
        target = start[:2] + rng.uniform(*g["distance_range_m"]) * np.array([np.cos(theta), np.sin(theta)])
        dist, idx = tree.query(target)
        if dist > g["snap_radius_m"]:
            continue
        goal = cand[idx]
        if all(np.linalg.norm(p - q) >= g["min_endpoint_separation_m"] for p in (start, goal) for q in used):
            return start, goal, k
    return None


def sample_city(city: str, verbose: bool = True) -> tuple[list[dict], list[dict]]:
    """All accepted paths of one city and the log of every draw and attempt."""
    cfg = config()
    g = cfg["geometry"]
    ci = cfg["cities"].index(city)
    geo = CityGeometry(city)
    cand = geo.endpoint_candidates()
    tree = cKDTree(cand[:, :2])
    offset = float(np.random.default_rng([cfg["seed"], ci]).uniform(0, g["bearing_sector_deg"]))
    paths, log, used = [], [], []
    for stratum in range(g["pairs_per_city"]):
        sector = (offset + stratum * g["bearing_sector_deg"], offset + (stratum + 1) * g["bearing_sector_deg"])
        for redraw in range(g["max_pair_redraws"]):
            rng = np.random.default_rng([cfg["seed"], ci, stratum, redraw])
            pair_id = f"{city}-p{stratum + 1}"
            pair = draw_pair(cand, tree, sector, used, rng)
            if pair is None:
                log.append({"city": city, "pair": pair_id, "redraw": redraw, "attempt": None,
                            "outcome": "no_pair_in_sector"})
                continue
            start, goal, draws = pair
            accepted, curves = [], []
            for attempt in range(g["max_attempts_per_pair"]):
                t0 = time.perf_counter()
                arng = np.random.default_rng([cfg["seed"], ci, stratum, redraw, attempt])
                prm = attempt_parameters(attempt, arng)
                row = {"city": city, "pair": pair_id, "redraw": redraw, "attempt": attempt, "draws": draws,
                       **prm, "start_m": start.tolist(), "goal_m": goal.tolist()}
                try:
                    w, via = geo.route(start, goal, prm, arng)
                    row["via_m"] = None if via is None else via.tolist()
                    cp = np.round(geo.smooth(w, prm), 4)
                    cp[0], cp[-1] = start, goal
                    t_route = time.perf_counter()
                    ok, reason, boxes = geo.certify(cp)
                    row["certificate_s"] = time.perf_counter() - t_route
                    if not ok:
                        raise RouteFailure(f"certificate:{reason}")
                    info = describe(cp, geo.map)
                    row.update(length_m=info["length_m"], detour_ratio=info["detour_ratio"])
                    if info["detour_ratio"] > g["max_detour_ratio"]:
                        raise RouteFailure("too_long")
                    pts = curve_points(cp)
                    sep = [separation(pts, c) for c in curves]
                    row["min_mean_separation_m"] = min((s[0] for s in sep), default=None)
                    row["min_hausdorff_m"] = min((s[1] for s in sep), default=None)
                    if any(m < g["min_mean_separation_m"] or h < g["min_hausdorff_m"] for m, h in sep):
                        raise RouteFailure("not_distinct")
                    row["outcome"] = "accepted"
                    curves.append(pts)
                    accepted.append({"city": city, "pair": pair_id, "attempt": attempt, "redraw": redraw,
                                     "start_m": start.tolist(), "goal_m": goal.tolist(), **prm, **info,
                                     "certificate_boxes": boxes, "control_points_m": cp.tolist()})
                except RouteFailure as exc:
                    row["outcome"] = exc.args[0]
                row["seconds"] = time.perf_counter() - t0
                log.append(row)
                if verbose:
                    print(f"{pair_id} r{redraw} a{attempt:02d} {row['outcome']:<24s} "
                          f"{row.get('length_m', float('nan')):7.1f} m {row['seconds']:5.1f} s", flush=True)
                if len(accepted) == g["paths_per_pair"]:
                    break
            if len(accepted) == g["paths_per_pair"]:
                for k, p in enumerate(accepted, 1):
                    paths.append({"path_id": f"{pair_id}-r{k}", **p})
                used += [start, goal]
                break
            log.append({"city": city, "pair": pair_id, "redraw": redraw, "attempt": None,
                        "outcome": f"pair_dropped_{len(accepted)}_paths"})
    return paths, log


def load_paths() -> dict[str, dict]:
    from .config import DATA_DIR
    rows = json.loads((DATA_DIR / "paths.json").read_text(encoding="utf-8"))["paths"]
    return {r["path_id"]: r for r in rows}
