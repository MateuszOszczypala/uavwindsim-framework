"""Example paths: a collision-free cubic B-spline between two points.

This module is not a path optimiser. It gives a quick, deterministic,
collision-free path for any :class:`VoxelMap` so that a new environment
(for example a city tile) can be flown at once:

1. **Grid search.** Weighted A* on a coarse grid (``cell_m``, default 2 m)
   whose cells are free when every voxel in them keeps a margin
   ``margin_m + route_slack_m`` from the prohibited zone and the altitude
   band. Moves go to
   the 26 neighbours; climbing and descending cost ``vertical_weight`` times
   more than level flight, because the vertical speed limits are far below
   the airspeed limit.
2. **Shortcuts.** The cell path is reduced to few straight segments that
   keep the same margin (greedy farthest-visible rule).
3. **Rounded corners.** Each corner ``W`` becomes three control points
   ``W - d*u_in, W, W + d*u_out``; the cubic B-spline then turns inside the
   triangle they span. ``d`` starts at ``max_corner_m`` (at most 45 % of the
   adjacent segments) and is halved at every corner where the sampled
   spline comes closer than ``margin_m`` to the prohibited zone, until the
   whole spline keeps that margin.

The result is certified again by MTSOS (``mode="reference"``) when the
scenario is planned.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.interpolate import BSpline

from .environment import VoxelMap


@dataclass
class PlannedPath:
    """Result of :func:`plan_example_path`."""
    control_points: np.ndarray
    knots: np.ndarray
    waypoints: np.ndarray
    corner_distances_m: np.ndarray
    info: dict = field(default_factory=dict)


def clamped_uniform_knots(n_points: int) -> np.ndarray:
    """Clamped cubic knots with equally spaced interior knots."""
    interior = np.linspace(0.0, 1.0, n_points - 2)
    return np.r_[0.0, 0.0, 0.0, interior, 1.0, 1.0, 1.0]


def safe_mask(vmap: VoxelMap, margin_m: float = 1.0) -> np.ndarray:
    """Voxels that are free, inside the altitude band and at least
    ``margin_m`` (per axis) away from any prohibited or out-of-band voxel."""
    from scipy import ndimage
    s = np.asarray(vmap.voxel_size)
    z_lo = vmap.lower_corner[2] + np.arange(vmap.shape[2]) * s[2]
    band = (z_lo >= vmap.altitude_min - 1e-9) & (z_lo + s[2] <= vmap.altitude_max + 1e-9)
    blocked = vmap.prohibited | ~band[None, None, :]
    r = np.ceil(margin_m / s - 1e-9).astype(int)
    if np.any(r > 0):
        blocked = ndimage.maximum_filter(blocked.view(np.uint8), size=tuple(2 * r + 1),
                                         mode="constant", cval=1).astype(bool)
    return ~blocked


def _segment_safe(a, b, safe, lo, size, step) -> bool:
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    p = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
    idx = np.floor((p - lo) / size).astype(np.int64)
    shape = np.asarray(safe.shape)
    if (idx < 0).any() or (idx >= shape).any():
        return False
    return bool(safe[idx[:, 0], idx[:, 1], idx[:, 2]].all())


def _points_safe(p, safe, lo, size) -> np.ndarray:
    idx = np.floor((p - lo) / size).astype(np.int64)
    shape = np.asarray(safe.shape)
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    out = np.zeros(len(p), dtype=bool)
    k = idx[ok]
    out[ok] = safe[k[:, 0], k[:, 1], k[:, 2]]
    return out


def _astar(free: np.ndarray, start: tuple, goal: tuple, vertical_weight: float,
           heuristic_weight: float, max_expansions: int) -> list[tuple[int, int, int]]:
    """Weighted A* on a boolean grid with 26-connectivity."""
    nx, ny, nz = free.shape
    flat = free.reshape(-1)
    n = flat.size
    g = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int64)
    closed = np.zeros(n, dtype=bool)
    sy, sx = nz, ny * nz
    offsets = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx or dy or dz:
                    offsets.append((dx, dy, dz, dx * sx + dy * sy + dz,
                                    math.sqrt(dx * dx + dy * dy + (vertical_weight * dz) ** 2)))
    gx, gy, gz = goal
    wv = vertical_weight
    hw = heuristic_weight

    def h(x, y, z):
        return hw * math.sqrt((x - gx) ** 2 + (y - gy) ** 2 + (wv * (z - gz)) ** 2)

    s_idx = start[0] * sx + start[1] * sy + start[2]
    goal_idx = gx * sx + gy * sy + gz
    g[s_idx] = 0.0
    heap = [(h(*start), 0.0, s_idx)]
    expansions = 0
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        if cur == goal_idx:
            break
        closed[cur] = True
        expansions += 1
        if expansions > max_expansions:
            raise RuntimeError("grid search exceeded max_expansions")
        x, rem = divmod(cur, sx)
        y, z = divmod(rem, sy)
        for dx, dy, dz, d, c in offsets:
            xx, yy, zz = x + dx, y + dy, z + dz
            if xx < 0 or yy < 0 or zz < 0 or xx >= nx or yy >= ny or zz >= nz:
                continue
            nb = cur + d
            if closed[nb] or not flat[nb]:
                continue
            ng = gc + c
            if ng < g[nb]:
                g[nb] = ng
                parent[nb] = cur
                heapq.heappush(heap, (ng + h(xx, yy, zz), ng, nb))
    else:
        raise RuntimeError("no grid path between start and goal")
    path = []
    cur = goal_idx
    while cur != -1:
        x, rem = divmod(int(cur), sx)
        y, z = divmod(rem, sy)
        path.append((x, y, z))
        cur = parent[cur]
    return path[::-1], expansions


def _nearest_free_cell(free: np.ndarray, cell: np.ndarray) -> tuple[int, int, int]:
    idx = np.argwhere(free)
    if len(idx) == 0:
        raise RuntimeError("no free cell")
    return tuple(int(v) for v in idx[np.argmin(np.sum((idx - cell) ** 2, axis=1))])


def _control_points(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    pts = [w[0]]
    for i in range(1, len(w) - 1):
        u_in = (w[i] - w[i - 1]) / np.linalg.norm(w[i] - w[i - 1])
        u_out = (w[i + 1] - w[i]) / np.linalg.norm(w[i + 1] - w[i])
        pts += [w[i] - d[i] * u_in, w[i], w[i] + d[i] * u_out]
    pts.append(w[-1])
    cp = np.asarray(pts)
    if len(cp) == 2:   # straight line: four collinear control points
        cp = np.vstack((cp[0], cp[0] + (cp[1] - cp[0]) / 3, cp[0] + 2 * (cp[1] - cp[0]) / 3, cp[1]))
    elif len(cp) == 3:
        cp = np.vstack((cp[0], 0.5 * (cp[0] + cp[1]), cp[1], cp[2]))
    return cp


def plan_example_path(vmap: VoxelMap, start: Sequence[float], goal: Sequence[float], *,
                      cell_m: float = 2.0, margin_m: float = 1.0, route_slack_m: float = 1.0,
                      vertical_weight: float = 3.0,
                      heuristic_weight: float = 1.5, max_corner_m: float = 40.0,
                      check_step_m: float = 0.2, max_expansions: int = 20_000_000) -> PlannedPath:
    """Collision-free cubic B-spline from ``start`` to ``goal`` (see module doc)."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    size = np.asarray(vmap.voxel_size)
    lo = vmap.lower_corner
    spline_safe = safe_mask(vmap, margin_m)
    safe = safe_mask(vmap, margin_m + route_slack_m)
    for name, p in (("start", start), ("goal", goal)):
        if not _points_safe(p[None], safe, lo, size)[0]:
            raise ValueError(f"{name} {p.tolist()} is not {margin_m + route_slack_m} m clear "
                             "of the prohibited zone and the altitude band")

    # 1. coarse grid and A*
    c = np.maximum(1, np.round(cell_m / size).astype(int))
    shape = np.asarray(vmap.shape)
    cs = -(-shape // c)
    padded = np.zeros(cs * c, dtype=bool)
    padded[:shape[0], :shape[1], :shape[2]] = safe
    free = padded.reshape(cs[0], c[0], cs[1], c[1], cs[2], c[2]).all(axis=(1, 3, 5))
    cell_size = c * size

    def centre(cell):
        return lo + (np.asarray(cell) + 0.5) * cell_size

    def attach(p):
        cell = np.floor((p - lo) / cell_size).astype(int)
        if free[tuple(cell)] and _segment_safe(p, centre(cell), safe, lo, size, check_step_m):
            return tuple(int(v) for v in cell)
        r = 5
        best = None
        for idx in np.argwhere(free[max(0, cell[0] - r):cell[0] + r + 1,
                                    max(0, cell[1] - r):cell[1] + r + 1,
                                    max(0, cell[2] - r):cell[2] + r + 1]):
            cand = idx + np.maximum(cell - r, 0)
            if _segment_safe(p, centre(cand), safe, lo, size, check_step_m):
                dist = np.linalg.norm(centre(cand) - p)
                if best is None or dist < best[0]:
                    best = (dist, tuple(int(v) for v in cand))
        if best is None:
            raise RuntimeError(f"point {p.tolist()} cannot be connected to the grid")
        return best[1]

    s_cell, g_cell = attach(start), attach(goal)
    cells, expansions = _astar(free, s_cell, g_cell, vertical_weight, heuristic_weight,
                               max_expansions)
    route = np.vstack([start] + [centre(cl) for cl in cells] + [goal])

    # 2. shortcuts (greedy farthest visible)
    keep = [0]
    i = 0
    while i < len(route) - 1:
        j = len(route) - 1
        while j > i + 1 and not _segment_safe(route[i], route[j], safe, lo, size, check_step_m):
            j -= 1
        keep.append(j)
        i = j
    w = route[keep]
    # drop (near-)duplicate and collinear vertices
    out = [w[0]]
    for k in range(1, len(w) - 1):
        a, b = w[k] - out[-1], w[k + 1] - w[k]
        if np.linalg.norm(a) < 1e-6:
            continue
        cosang = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        if cosang > 1 - 1e-9:
            continue
        out.append(w[k])
    out.append(w[-1])
    w = np.asarray(out)

    # 3. rounded corners
    seg = np.linalg.norm(np.diff(w, axis=0), axis=1)
    d = np.zeros(len(w))
    for i in range(1, len(w) - 1):
        d[i] = min(max_corner_m, 0.45 * seg[i - 1], 0.45 * seg[i])
    d_min = 0.25
    for iteration in range(40):
        cp = _control_points(w, d)
        knots = clamped_uniform_knots(len(cp))
        spline = BSpline(knots, cp, 3)
        length = float(np.sum(seg))
        u = np.linspace(0.0, 1.0, max(2000, int(length / check_step_m) * 3))
        p = spline(u)
        bad = ~_points_safe(p, spline_safe, lo, size)
        if not bad.any():
            break
        corners = np.unique(np.argmin(np.linalg.norm(p[bad][:, None, :] - w[None, 1:-1, :], axis=2),
                                      axis=1) + 1) if len(w) > 2 else np.array([], dtype=int)
        if len(corners) == 0 or np.all(d[corners] <= d_min):
            raise RuntimeError("could not round the corners without losing the margin")
        d[corners] = np.maximum(d[corners] * 0.5, d_min)
    else:
        raise RuntimeError("corner rounding did not converge")
    return PlannedPath(cp, knots, w, d, info={
        "grid_cells": int(len(cells)), "expansions": int(expansions), "corners": int(len(w) - 2),
        "control_points": int(len(cp)), "polyline_length_m": round(float(np.sum(seg)), 2),
        "rounding_iterations": iteration + 1, "cell_m": float(cell_size[0]), "margin_m": margin_m,
        "vertical_weight": vertical_weight})
