"""3-D obstacle environments on a regular voxel grid.

A :class:`VoxelMap` holds two boolean masks indexed ``[x, y, z]``:

``occupied``
    voxels that contain an obstacle (buildings);
``prohibited``
    voxels the vehicle must not enter: obstacles plus their clearance zone.
    A voxel is prohibited when the smallest Euclidean distance between the
    closed voxel cube and an obstacle is at most ``clearance_m``.

Voxel ``(i, j, k)`` covers ``origin + [i, i+1) x [j, j+1) x [k, k+1)`` times the
voxel size. A point on an interior face belongs to the higher index and a point
on the upper outer face to the last voxel, as in the MTSOS solver.

Obstacles are also available as a list of axis-aligned boxes
(:meth:`VoxelMap.obstacle_boxes`), which gives exact point-to-obstacle
distances (:meth:`VoxelMap.clearance`) and compact geometry for the viewer.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .mtsos import load_solver


@dataclass
class VoxelMap:
    """Occupancy and clearance masks of a 3-D environment.

    Parameters
    ----------
    occupied, prohibited:
        Boolean arrays of the same shape ``(nx, ny, nz)``; ``True`` marks an
        obstacle voxel or a forbidden voxel respectively.
    origin:
        World coordinates [m] of the lower corner of voxel ``(0, 0, 0)``.
    voxel_size:
        Edge lengths [m] of one voxel along x, y and z.
    clearance_m:
        Clearance used to build ``prohibited`` (metadata only).
    altitude_min, altitude_max:
        Allowed altitude band [m] for planning and safety checks.
    name:
        Label used in reports and the viewer.
    """
    occupied: np.ndarray = field(repr=False)
    prohibited: np.ndarray = field(repr=False)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    clearance_m: float = 5.0
    altitude_min: float = 2.0
    altitude_max: float | None = None
    name: str = "environment"
    _boxes: np.ndarray | None = field(default=None, repr=False, init=False)
    _clearance_index: "_ClearanceIndex | None" = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        self.occupied = np.ascontiguousarray(self.occupied, dtype=bool)
        self.prohibited = np.ascontiguousarray(self.prohibited, dtype=bool)
        if self.occupied.ndim != 3 or self.occupied.shape != self.prohibited.shape:
            raise ValueError("occupied and prohibited must be 3-D arrays of the same shape")
        self.origin = tuple(float(v) for v in self.origin)
        self.voxel_size = tuple(float(v) for v in self.voxel_size)
        if len(self.origin) != 3 or len(self.voxel_size) != 3 or min(self.voxel_size) <= 0:
            raise ValueError("origin and voxel_size need three entries; sizes must be positive")
        if np.any(self.occupied & ~self.prohibited):
            raise ValueError("every occupied voxel must also be prohibited")
        if self.altitude_max is None:
            self.altitude_max = self.upper_corner[2]

    # ------------------------------------------------------------------ geometry
    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.occupied.shape)

    @property
    def lower_corner(self) -> np.ndarray:
        return np.asarray(self.origin, dtype=float)

    @property
    def upper_corner(self) -> np.ndarray:
        return self.lower_corner + np.asarray(self.voxel_size) * np.asarray(self.shape)

    def fingerprint(self) -> str:
        """SHA-256 of masks, grid and altitude band (used for caching)."""
        h = hashlib.sha256()
        for arr in (self.occupied, self.prohibited):
            h.update(np.packbits(arr.reshape(-1)).tobytes())
        h.update(np.asarray(self.shape + self.origin + self.voxel_size
                            + (self.altitude_min, self.altitude_max), dtype=float).tobytes())
        return h.hexdigest()

    # ----------------------------------------------------------------- creation
    @classmethod
    def from_packed_npz(cls, path: str | Path, *, origin=(0.0, 0.0, 0.0),
                        altitude_min: float = 2.0, altitude_max: float | None = None,
                        name: str | None = None) -> "VoxelMap":
        """Load the bit-packed format ``urban_packed_v1``.

        The file stores ``occupied_packed`` and ``prohibited_packed`` (one bit
        per voxel, little-endian bit order, ``[z, y, x]`` order), ``shape_zyx``,
        ``voxel_size_m`` and ``clearance_m``.
        """
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            shape = tuple(int(v) for v in data["shape_zyx"])
            count = int(np.prod(shape))
            size = float(data["voxel_size_m"])
            clearance = float(data["clearance_m"])

            def unpack(key):
                bits = np.unpackbits(data[key], count=count, bitorder="little")
                return bits.reshape(shape).transpose(2, 1, 0).astype(bool)

            occupied = unpack("occupied_packed")
            prohibited = unpack("prohibited_packed")
        return cls(occupied, prohibited, origin=origin, voxel_size=(size, size, size),
                   clearance_m=clearance, altitude_min=altitude_min,
                   altitude_max=altitude_max, name=name or path.stem)

    @classmethod
    def from_boxes(cls, boxes: Iterable[Sequence[float]], *, domain_m: Sequence[float],
                   voxel_size_m: float = 1.0, clearance_m: float = 5.0,
                   origin=(0.0, 0.0, 0.0), altitude_min: float = 2.0,
                   altitude_max: float | None = None, name: str = "boxes") -> "VoxelMap":
        """Rasterise axis-aligned boxes ``(x0, y0, z0, x1, y1, z1)`` [m].

        A voxel is occupied when it overlaps a box with positive volume and
        prohibited when its closed cube lies within ``clearance_m`` of a box.
        """
        size = float(voxel_size_m)
        o = np.asarray(origin, dtype=float)
        shape = tuple(int(math.ceil(float(d) / size - 1e-9)) for d in domain_m)
        occupied = np.zeros(shape, dtype=bool)
        prohibited = np.zeros(shape, dtype=bool)
        for box in boxes:
            lo = (np.asarray(box[:3], dtype=float) - o) / size
            hi = (np.asarray(box[3:6], dtype=float) - o) / size
            if np.any(hi <= lo):
                raise ValueError(f"box {tuple(box)} has no volume")
            i0 = np.clip(np.floor(lo + 1e-9).astype(int), 0, shape)
            i1 = np.clip(np.ceil(hi - 1e-9).astype(int), 0, shape)
            occupied[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = True
            _mark_clearance(prohibited, lo, hi, clearance_m / size)
        prohibited |= occupied
        return cls(occupied, prohibited, origin=tuple(o), voxel_size=(size,) * 3,
                   clearance_m=clearance_m, altitude_min=altitude_min,
                   altitude_max=altitude_max, name=name)

    @classmethod
    def from_occupancy(cls, occupied: np.ndarray, *, clearance_m: float = 5.0,
                       voxel_size_m: float = 1.0, origin=(0.0, 0.0, 0.0),
                       altitude_min: float = 2.0, altitude_max: float | None = None,
                       name: str = "occupancy") -> "VoxelMap":
        """Build the clearance mask for a given occupancy array ``[x, y, z]``."""
        occupied = np.asarray(occupied, dtype=bool)
        prohibited = occupied.copy()
        for box in _decompose_boxes(occupied):
            _mark_clearance(prohibited, box[:3].astype(float), box[3:].astype(float),
                            clearance_m / float(voxel_size_m))
        return cls(occupied, prohibited, origin=origin, voxel_size=(float(voxel_size_m),) * 3,
                   clearance_m=clearance_m, altitude_min=altitude_min,
                   altitude_max=altitude_max, name=name)

    # ------------------------------------------------------------------ queries
    def voxel_index(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Voxel indices of points and a mask of points inside the domain."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        lo, hi = self.lower_corner, self.upper_corner
        inside = np.all((p >= lo) & (p <= hi), axis=1) & np.isfinite(p).all(axis=1)
        idx = np.floor((p - lo) / np.asarray(self.voxel_size))
        idx = np.where(np.isfinite(idx), idx, 0).astype(np.int64)
        idx = np.minimum(idx, np.asarray(self.shape) - 1)
        return idx, inside

    def point_status(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Per-point flags: inside domain, in an obstacle, in the clearance
        zone (prohibited) and below/above the altitude band."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        idx, inside = self.voxel_index(p)
        occ = np.zeros(len(p), dtype=bool)
        pro = np.zeros(len(p), dtype=bool)
        k = idx[inside]
        occ[inside] = self.occupied[k[:, 0], k[:, 1], k[:, 2]]
        pro[inside] = self.prohibited[k[:, 0], k[:, 1], k[:, 2]]
        return {
            "inside_domain": inside,
            "in_obstacle": occ,
            "in_prohibited": pro,
            "below_min_altitude": p[:, 2] < self.altitude_min,
            "above_max_altitude": p[:, 2] > self.altitude_max,
        }

    def obstacle_boxes(self) -> np.ndarray:
        """Obstacles as world-coordinate boxes, array ``(B, 6)``:
        ``x0, y0, z0, x1, y1, z1`` [m]. Exact decomposition of ``occupied``."""
        if self._boxes is None:
            b = _decompose_boxes(self.occupied).astype(float)
            s = np.asarray(self.voxel_size)
            o = self.lower_corner
            b[:, :3] = o + b[:, :3] * s
            b[:, 3:] = o + b[:, 3:] * s
            self._boxes = b
        return self._boxes

    def clearance(self, points: np.ndarray) -> np.ndarray:
        """Exact Euclidean distance [m] from each point to the nearest obstacle
        (0 inside an obstacle; ``inf`` if there are no obstacles)."""
        if self._clearance_index is None:
            self._clearance_index = _ClearanceIndex(self.obstacle_boxes())
        return self._clearance_index.query(points)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance [m] to the building surfaces: the exact clearance
        outside obstacles and minus the penetration depth inside them (the
        distance to the nearest free space; the ground, ``z`` below the map, is
        solid, while the air above and beside the map is free)."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        d = self.clearance(p)
        inside = self.point_status(p)["in_obstacle"] & (d <= 0.0)
        if inside.any():
            d[inside] = -self._penetration(p[inside])
        return d

    def _penetration(self, points: np.ndarray, pad: int = 8) -> np.ndarray:
        """Distance from points inside obstacles to the nearest free space.

        Points are grouped in blocks of 32 voxels. For each block the free
        voxels of a window ``pad`` voxels wider than the block are decomposed
        into boxes and the exact point-to-box distance is taken; a result
        larger than ``pad`` voxels may miss free space outside the window, so
        those points are done again with a twice wider window.
        """
        s = np.asarray(self.voxel_size)
        shape = np.asarray(self.shape)
        rel = (points - self.lower_corner) / s
        out = np.full(len(points), np.nan)
        todo = np.arange(len(points))
        while len(todo):
            block = np.floor(rel[todo] / 32.0).astype(int)
            keys, group = np.unique(block, axis=0, return_inverse=True)
            redo = []
            for g in range(len(keys)):
                idx = todo[group.reshape(-1) == g]
                a = np.floor(rel[idx].min(axis=0)).astype(int) - pad
                b = np.floor(rel[idx].max(axis=0)).astype(int) + pad + 1
                window = np.zeros(tuple(b - a), dtype=bool)      # True = solid
                ca, cb = np.maximum(a, 0), np.minimum(b, shape)
                window[tuple(slice(ca[k] - a[k], cb[k] - a[k]) for k in range(3))] = \
                    self.occupied[tuple(slice(ca[k], cb[k]) for k in range(3))]
                if a[2] < 0:
                    window[:, :, :-a[2]] = True                   # the ground is solid
                free = _decompose_boxes(~window).astype(float)
                free[:, :3] = self.lower_corner + (free[:, :3] + a) * s
                free[:, 3:] = self.lower_corner + (free[:, 3:] + a) * s
                depth = _ClearanceIndex(free).query(points[idx])
                ok = depth <= pad * s.min() + 1e-9
                out[idx[ok]] = depth[ok]
                redo.extend(idx[~ok].tolist())
            todo = np.asarray(redo, dtype=int)
            pad *= 2
        return out

    def to_solver_environment(self):
        """The ``VoxelEnvironment`` of the MTSOS solver (prohibited mask)."""
        return load_solver().VoxelEnvironment(
            origin=self.origin, size=self.voxel_size, blocked=self.prohibited,
            altitude_min=float(self.altitude_min), altitude_max=float(self.altitude_max))

    def height_map(self) -> np.ndarray:
        """Top of the highest obstacle voxel above each (x, y) column [m]
        (0 where the column is free)."""
        nz = self.shape[2]
        any_occ = self.occupied.any(axis=2)
        top = nz - np.argmax(self.occupied[:, :, ::-1], axis=2)
        top = np.where(any_occ, top, 0)
        return self.lower_corner[2] + top * self.voxel_size[2]


# ---------------------------------------------------------------------- helpers
class _ClearanceIndex:
    """Exact nearest-obstacle distance for many points.

    Boxes are cut into pieces of at most ``piece_m`` per axis (the union is
    unchanged) and their centres are put into a k-d tree. For each point the
    distance to the pieces with the nearest centres gives an upper bound ``d``;
    every piece that can be closer has its centre within ``d + r_max`` (``r_max``
    = largest half-diagonal), so the minimum over those pieces is exact.
    """

    def __init__(self, boxes: np.ndarray, piece_m: float = 16.0):
        from scipy.spatial import cKDTree
        pieces = []
        for b in np.asarray(boxes, dtype=float).reshape(-1, 6):
            edges = [np.linspace(b[a], b[a + 3], max(1, int(math.ceil((b[a + 3] - b[a]) / piece_m))) + 1)
                     for a in range(3)]
            gx, gy, gz = (np.stack((e[:-1], e[1:]), axis=1) for e in edges)
            for x in gx:
                for y in gy:
                    for z in gz:
                        pieces.append((x[0], y[0], z[0], x[1], y[1], z[1]))
        self.boxes = np.asarray(pieces, dtype=float).reshape(-1, 6)
        if len(self.boxes):
            centres = 0.5 * (self.boxes[:, :3] + self.boxes[:, 3:])
            self.r_max = float(np.max(np.linalg.norm(self.boxes[:, 3:] - centres, axis=1)))
            self.tree = cKDTree(centres)

    def _distance(self, p: np.ndarray, which: np.ndarray) -> np.ndarray:
        b = self.boxes[which]
        gap = np.maximum(np.maximum(b[..., :3] - p[..., None, :], p[..., None, :] - b[..., 3:]), 0.0)
        return np.sqrt(np.einsum("...k,...k->...", gap, gap))

    def query(self, points: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, dtype=float))
        if len(self.boxes) == 0:
            return np.full(len(p), np.inf)
        k = min(8, len(self.boxes))
        _, near = self.tree.query(p, k=k)
        near = near.reshape(len(p), k)
        upper = self._distance(p, near).min(axis=1)
        out = upper.copy()
        candidates = self.tree.query_ball_point(p, upper + self.r_max + 1e-9)
        for i, cand in enumerate(candidates):
            if len(cand) > k:
                out[i] = self._distance(p[i], np.asarray(cand)).min()
        return out


def _mark_clearance(prohibited: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                    reach: float) -> None:
    """Mark voxels whose closed cube is within ``reach`` (voxel units) of the
    box ``[lo, hi]`` (voxel units)."""
    shape = np.asarray(prohibited.shape)
    r = int(math.ceil(reach)) + 1
    a = np.clip(np.floor(lo).astype(int) - r, 0, shape)
    b = np.clip(np.ceil(hi).astype(int) + r, 0, shape)
    if np.any(b <= a):
        return
    gaps = []
    for axis in range(3):
        i = np.arange(a[axis], b[axis], dtype=float)
        gaps.append(np.maximum(np.maximum(lo[axis] - (i + 1), i - hi[axis]), 0.0))
    inside = (gaps[0][:, None, None] ** 2 + gaps[1][None, :, None] ** 2
              + gaps[2][None, None, :] ** 2) <= reach ** 2 + 1e-10
    prohibited[a[0]:b[0], a[1]:b[1], a[2]:b[2]] |= inside


def _decompose_boxes(occupied: np.ndarray) -> np.ndarray:
    """Exact decomposition of a boolean ``[x, y, z]`` array into boxes.

    Every column is split into vertical runs; runs with the same rank and the
    same ``(z0, z1)`` are merged into rectangles in the x-y plane. Returns an
    int array ``(B, 6)`` of voxel-index boxes ``x0, y0, z0, x1, y1, z1``
    (upper bounds exclusive).
    """
    occ = np.asarray(occupied, dtype=bool)
    nx, ny, nz = occ.shape
    if not occ.any():
        return np.zeros((0, 6), dtype=np.int64)
    pad = np.zeros((nx, ny, 1), dtype=bool)
    d = np.diff(np.concatenate((pad, occ, pad), axis=2).astype(np.int8), axis=2)
    sx, sy, sz = np.nonzero(d == 1)      # run starts (sorted by x, y, z)
    ex, ey, ez = np.nonzero(d == -1)     # run ends, same order
    column = sx * ny + sy
    first = np.r_[True, column[1:] != column[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(column)), 0))
    rank = np.arange(len(column)) - group_start
    boxes = []
    for r in range(int(rank.max()) + 1):
        sel = rank == r
        label = np.full((nx, ny), -1, dtype=np.int64)
        label[sx[sel], sy[sel]] = sz[sel] * (nz + 1) + ez[sel]
        for x0, y0, x1, y1, lab in _merge_rectangles(label):
            boxes.append((x0, y0, lab // (nz + 1), x1, y1, lab % (nz + 1)))
    return np.asarray(boxes, dtype=np.int64)


def _merge_rectangles(label: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Greedy merge of equal non-negative labels of a 2-D array into
    rectangles ``(x0, y0, x1, y1, label)`` (upper bounds exclusive)."""
    nx, ny = label.shape
    rects = []
    active: dict[tuple[int, int, int], int] = {}
    for x in range(nx + 1):
        runs = set()
        if x < nx:
            row = label[x]
            change = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
            ends = np.r_[change[1:], ny]
            for a, b in zip(change, ends):
                lab = int(row[a])
                if lab >= 0:
                    runs.add((int(a), int(b), lab))
        for key in list(active):
            if key not in runs:
                y0, y1, lab = key
                rects.append((active.pop(key), y0, x, y1, lab))
        for key in runs:
            active.setdefault(key, x)
    return rects
