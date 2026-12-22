"""Real-city environments built from Overture Maps building data.

A city map is a 1000 m x 1000 m x 120 m tile with 1 m voxels and a 5 m
clearance zone, centred on a given latitude and longitude:

1. **Fetch.** Buildings and building parts are read from the Overture Maps
   buildings theme (GeoParquet on anonymous S3, :data:`OVERTURE_BUCKET`).
   Only the Parquet row groups whose bounding box meets the tile are
   downloaded; a row-group index of the release is built once from the file
   footers and cached (:func:`row_group_index`).
2. **Assemble** (:func:`assemble_prisms`). Every building becomes one or
   more LoD1 prisms (flat-roofed footprint extrusions) in local metres:
   x east, y north, z up, origin at the south-west corner of the tile
   (transverse Mercator centred on the tile). A building with parts is
   replaced by its parts (OpenStreetMap Simple 3D Buildings rule).
   Heights come from ``height``, else ``num_floors`` x ``floor_height_m``,
   else the median height of the nearest buildings with a known height;
   the share of each source is stored in the metadata. Underground
   buildings are dropped and terrain is taken as flat.
3. **Rasterise** (:func:`rasterise_prisms`). A voxel is occupied when the
   interior of a footprint overlaps its cell and its height range overlaps
   the prism. Prisms above the tile are cut at its top.
4. **Clearance.** :meth:`VoxelMap.from_occupancy` adds the 5 m clearance
   zone.
5. **Endpoints** (:func:`choose_endpoints`). Start and goal are the points
   at 5 m altitude nearest to (20, 20, 5) and
   (980, 980, 5) that lie in the largest connected free-air region with a
   3 m margin, so a collision-free route between them exists.

The bundled maps of :data:`CITIES` were built with :func:`build_city` from
Overture release ``2026-12-16.0``. They are derived from OpenStreetMap and
other sources and are licensed under the Open Database License (ODbL 1.0),
not under the licence of the code: see ``data/cities/LICENSE-DATA.md``.

Fetching needs the optional dependencies ``pyarrow``, ``shapely`` and
``pyproj`` (``pip install uavwindsim[cities]``); loading a bundled map does not.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .environment import VoxelMap

OVERTURE_BUCKET = "overturemaps-us-west-2"
OVERTURE_REGION = "us-west-2"
BUNDLED_RELEASE = "2026-12-16.0"
ATTRIBUTION = "\u00a9 OpenStreetMap contributors, Overture Maps Foundation"
DATA_LICENCE = "ODbL-1.0"
CITY_FORMAT = "uavwindsim_city_v1"

#: Nominal endpoints; city endpoints are the nearest connected free points to them.
NOMINAL_START_M = (20.0, 20.0, 5.0)
NOMINAL_GOAL_M = (980.0, 980.0, 5.0)


@dataclass(frozen=True)
class City:
    """A city tile: centre and descriptive labels."""
    key: str
    name: str
    country: str
    continent: str
    district: str
    lat: float
    lon: float


#: The bundled city tiles (three in Europe, three in the Americas, two in Asia).
CITIES: dict[str, City] = {c.key: c for c in (
    City("warsaw", "Warsaw", "Poland", "Europe",
         "Śródmieście: Palace of Culture and Science, Rondo ONZ", 52.2319, 21.0067),
    City("london", "London", "United Kingdom", "Europe",
         "City of London: Bishopsgate, Leadenhall, Bank", 51.5140, -0.0850),
    City("vienna", "Vienna", "Austria", "Europe",
         "Innere Stadt: Stephansplatz, Graben", 48.2085, 16.3730),
    City("new_york", "New York", "United States", "North America",
         "Midtown Manhattan: Bryant Park, Times Square, Grand Central", 40.7540, -73.9840),
    City("chicago", "Chicago", "United States", "North America",
         "The Loop: LaSalle Street, Willis Tower", 41.8810, -87.6300),
    City("sao_paulo", "São Paulo", "Brazil", "South America",
         "Avenida Paulista, Bela Vista", -23.5610, -46.6560),
    City("singapore", "Singapore", "Singapore", "Asia",
         "Downtown Core: Raffles Place, Marina Bay", 1.2800, 103.8510),
    City("osaka", "Osaka", "Japan", "Asia",
         "Kita: Umeda, Osaka Station", 34.7020, 135.4960),
)}


# --------------------------------------------------------------------- bundled
def city_map_path(key: str) -> Path:
    """Path of a bundled city map (``urban_packed_v1`` npz)."""
    if key not in CITIES:
        raise KeyError(f"unknown city {key!r}; choose one of {tuple(CITIES)}")
    return Path(str(resources.files("uavwindsim") / "data" / "cities" / f"{key}.npz"))


def city_metadata(key: str) -> dict:
    """Metadata of a bundled city map (source, licence, statistics, endpoints)."""
    path = city_map_path(key).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8"))


def load_city(key: str, altitude_min: float = 2.0, altitude_max: float | None = None) -> VoxelMap:
    """Load a bundled city map as a :class:`VoxelMap`."""
    return VoxelMap.from_packed_npz(city_map_path(key), altitude_min=altitude_min,
                                    altitude_max=altitude_max, name=key)


# ------------------------------------------------------------------- Overture
def _require(*names: str):
    import importlib
    mods = []
    for n in names:
        try:
            mods.append(importlib.import_module(n))
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(f"building city maps needs {', '.join(names)}: "
                              "pip install uavwindsim[cities]") from exc
    return mods


def _s3():
    from pyarrow import fs as pafs
    return pafs.S3FileSystem(anonymous=True, region=OVERTURE_REGION)


def latest_release() -> str:
    """Name of the newest Overture release on S3, e.g. ``2026-12-16.0``."""
    _require("pyarrow")
    from pyarrow import fs as pafs
    infos = _s3().get_file_info(pafs.FileSelector(f"{OVERTURE_BUCKET}/release"))
    names = sorted(i.base_name for i in infos if i.type == pafs.FileType.Directory)
    if not names:
        raise RuntimeError("no Overture release found on S3")
    return names[-1]


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "uavwindsim" / "overture"


def row_group_index(release: str, cache_dir: str | Path | None = None,
                    threads: int = 32) -> list[tuple]:
    """Bounding boxes of all Parquet row groups of the buildings theme.

    Rows are ``(type, file, row_group, num_rows, xmin, ymin, xmax, ymax)``
    with ``type`` ``"building"`` or ``"building_part"``. Built from the file
    footers (about 500 small requests) and cached as JSON per release.
    """
    _require("pyarrow")
    from concurrent.futures import ThreadPoolExecutor
    from pyarrow import fs as pafs
    import pyarrow.parquet as pq

    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    path = cache / f"{release}_buildings_rowgroups.json"
    if path.exists():
        return [tuple(r) for r in json.loads(path.read_text())["rows"]]
    fs = _s3()
    rows: list[tuple] = []
    for typ in ("building", "building_part"):
        base = f"{OVERTURE_BUCKET}/release/{release}/theme=buildings/type={typ}/"
        files = sorted(i.path for i in fs.get_file_info(pafs.FileSelector(base))
                       if i.path.endswith(".parquet") or "part-" in i.path)

        def footer(f, typ=typ):
            err = None
            for _ in range(4):
                try:
                    with fs.open_input_file(f) as fh:
                        md = pq.ParquetFile(fh).metadata
                    break
                except OSError as exc:  # transient network errors
                    err = exc
                    time.sleep(2.0)
            else:
                raise err
            names = [md.row_group(0).column(j).path_in_schema
                     for j in range(md.row_group(0).num_columns)]
            col = {k: names.index(f"bbox.{k}") for k in ("xmin", "ymin", "xmax", "ymax")}
            out = []
            for r in range(md.num_row_groups):
                rg = md.row_group(r)
                st = {k: rg.column(i).statistics for k, i in col.items()}
                out.append((typ, f, r, rg.num_rows, st["xmin"].min, st["ymin"].min,
                            st["xmax"].max, st["ymax"].max))
            return out

        with ThreadPoolExecutor(threads) as ex:
            for res in ex.map(footer, files):
                rows.extend(res)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"release": release, "rows": rows}))
    return rows


def lonlat_bbox(lat: float, lon: float, half_size_m: float) -> tuple[float, float, float, float]:
    """Conservative lon/lat box around a point (``xmin, ymin, xmax, ymax``)."""
    dlat = half_size_m / 110_574.0
    dlon = half_size_m / (111_320.0 * math.cos(math.radians(abs(lat) + dlat)))
    return lon - 1.05 * dlon, lat - 1.05 * dlat, lon + 1.05 * dlon, lat + 1.05 * dlat


_BUILDING_COLUMNS = ["id", "height", "min_height", "num_floors", "min_floor", "is_underground",
                     "class", "subtype", "has_parts", "geometry", "bbox", "sources"]
_PART_COLUMNS = ["id", "building_id", "height", "min_height", "num_floors", "min_floor",
                 "is_underground", "geometry", "bbox", "sources"]


def fetch_buildings(lat: float, lon: float, half_size_m: float = 520.0, *,
                    release: str | None = None, cache_dir: str | Path | None = None,
                    threads: int = 16) -> dict:
    """Overture buildings and building parts whose bounding box meets the
    square of half size ``half_size_m`` around ``(lat, lon)``.

    Returns ``{"release", "buildings": [dict], "parts": [dict]}`` with the
    Overture attributes and the WKB ``geometry`` of each feature.
    """
    _require("pyarrow")
    from concurrent.futures import ThreadPoolExecutor
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    release = release or latest_release()
    index = row_group_index(release, cache_dir)
    x0, y0, x1, y1 = lonlat_bbox(lat, lon, half_size_m)
    fs = _s3()

    def read(row, columns):
        err = None
        for _ in range(4):
            try:
                with fs.open_input_file(row[1]) as fh:
                    table = pq.ParquetFile(fh).read_row_group(row[2], columns=columns)
                break
            except OSError as exc:
                err = exc
                time.sleep(2.0)
        else:
            raise err
        b = table.column("bbox")
        keep = pc.and_(
            pc.and_(pc.less_equal(pc.struct_field(b, "xmin"), x1),
                    pc.greater_equal(pc.struct_field(b, "xmax"), x0)),
            pc.and_(pc.less_equal(pc.struct_field(b, "ymin"), y1),
                    pc.greater_equal(pc.struct_field(b, "ymax"), y0)))
        return table.filter(keep).to_pylist()

    out = {"release": release, "bbox_lonlat": [x0, y0, x1, y1]}
    for typ, columns, key in (("building", _BUILDING_COLUMNS, "buildings"),
                              ("building_part", _PART_COLUMNS, "parts")):
        rows = [r for r in index if r[0] == typ and r[4] <= x1 and r[6] >= x0
                and r[5] <= y1 and r[7] >= y0]
        with ThreadPoolExecutor(threads) as ex:
            chunks = list(ex.map(lambda r: read(r, columns), rows))
        out[key] = [rec for chunk in chunks for rec in chunk]
    return out


# ------------------------------------------------------------------- assemble
@dataclass
class Prism:
    """A flat-roofed extrusion of a footprint (local metres)."""
    footprint: object          # shapely Polygon or MultiPolygon
    base_m: float
    top_m: float
    height_source: str         # "height", "num_floors" or "imputed"
    feature_id: str
    dataset: str


def local_projection(lat: float, lon: float, half_size_m: float = 500.0) -> str:
    """PROJ string of the local frame: transverse Mercator centred on the tile,
    false easting/northing so that the tile's south-west corner is (0, 0)."""
    return (f"+proj=tmerc +lat_0={lat:.7f} +lon_0={lon:.7f} +k=1 "
            f"+x_0={half_size_m:g} +y_0={half_size_m:g} +ellps=WGS84 +units=m +no_defs")


def _level_height(value, floor_height_m):
    return None if value is None else float(value) * floor_height_m


def assemble_prisms(buildings: Sequence[dict], parts: Sequence[dict], *, lat: float, lon: float,
                    half_size_m: float = 500.0, floor_height_m: float = 3.0,
                    impute_neighbours: int = 10, default_height_m: float = 10.0) -> list[Prism]:
    """LoD1 prisms in local metres from Overture records (see module docstring)."""
    shapely, pyproj = _require("shapely", "pyproj")
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", local_projection(lat, lon, half_size_m), always_xy=True)

    def to_local(wkb):
        geom = shapely.from_wkb(wkb)
        geom = shapely.transform(geom, lambda xy: np.column_stack(
            transformer.transform(xy[:, 0], xy[:, 1])))
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        polys = [g for g in getattr(geom, "geoms", [geom])
                 if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 0]
        if not polys:
            return None
        return shapely.union_all(polys) if len(polys) > 1 else polys[0]

    def dataset(rec):
        src = rec.get("sources") or []
        return str(src[0].get("dataset")) if src and src[0].get("dataset") else "unknown"

    parts_by_building: dict[str, list[dict]] = {}
    for p in parts:
        parts_by_building.setdefault(p.get("building_id"), []).append(p)

    pending = []  # (geometry, base, top or None, source, id, dataset)
    parent_height = {}
    for b in buildings:
        if b.get("is_underground"):
            continue
        h = b.get("height")
        if h is None and b.get("num_floors") is not None:
            h = _level_height(b["num_floors"], floor_height_m)
        parent_height[b["id"]] = h
        own_parts = parts_by_building.get(b["id"]) if b.get("has_parts") else None
        if own_parts:
            continue  # rendered by its parts
        pending.append((b, None))
    for p in parts:
        if not p.get("is_underground"):
            pending.append((p, parent_height.get(p.get("building_id"))))

    prisms, unknown = [], []
    for rec, fallback in pending:
        geom = to_local(rec["geometry"])
        if geom is None:
            continue
        base = rec.get("min_height")
        if base is None:
            base = _level_height(rec.get("min_floor"), floor_height_m) or 0.0
        if rec.get("height") is not None:
            top, src = float(rec["height"]), "height"
        elif rec.get("num_floors") is not None:
            top, src = _level_height(rec["num_floors"], floor_height_m), "num_floors"
        elif fallback is not None and "building_id" in rec:
            top, src = float(fallback), "height"
        else:
            top, src = None, "imputed"
        prism = Prism(geom, max(0.0, float(base)), top, src, str(rec.get("id")), dataset(rec))
        (unknown if top is None else prisms).append(prism)

    # Impute missing heights: median of the nearest buildings with a known height.
    if unknown:
        known = [p for p in prisms if p.top_m > p.base_m]
        if known:
            from scipy.spatial import cKDTree
            centres = np.array([[c.x, c.y] for c in (p.footprint.centroid for p in known)])
            heights = np.array([p.top_m for p in known])
            tree = cKDTree(centres)
            k = min(impute_neighbours, len(known))
            q = np.array([[c.x, c.y] for c in (p.footprint.centroid for p in unknown)])
            _, near = tree.query(q, k=k)
            near = near.reshape(len(q), k)
            values = np.median(heights[near], axis=1)
        else:
            values = np.full(len(unknown), default_height_m)
        for p, v in zip(unknown, values):
            p.top_m = max(float(v), p.base_m + floor_height_m)
        prisms.extend(unknown)
    return [p for p in prisms if p.top_m > p.base_m]


def rasterise_prisms(prisms: Iterable[Prism], shape: Sequence[int] = (1000, 1000, 120),
                     voxel_size_m: float = 1.0) -> np.ndarray:
    """Occupancy ``[x, y, z]`` of LoD1 prisms on a voxel grid with origin (0, 0, 0).

    A column is occupied where the footprint interior overlaps the cell
    (boundary contact alone does not count); voxels ``k`` with
    ``[k, k+1) * size`` overlapping ``(base, top)`` are filled.
    """
    (shapely,) = _require("shapely")
    nx, ny, nz = (int(n) for n in shape)
    s = float(voxel_size_m)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    domain = shapely.box(0.0, 0.0, nx * s, ny * s)
    for p in prisms:
        g = p.footprint
        if not g.intersects(domain):
            continue
        k0 = int(math.floor(p.base_m / s + 1e-9))
        k1 = min(nz, int(math.ceil(p.top_m / s - 1e-9)))
        if k1 <= k0 or k0 >= nz:
            continue
        x0, y0, x1, y1 = g.bounds
        i0, j0 = max(0, int(math.floor(x0 / s))), max(0, int(math.floor(y0 / s)))
        i1, j1 = min(nx, int(math.ceil(x1 / s))), min(ny, int(math.ceil(y1 / s)))
        if i1 <= i0 or j1 <= j0:
            continue
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        cells = shapely.box(ii * s, jj * s, (ii + 1) * s, (jj + 1) * s)
        shapely.prepare(g)
        hit = shapely.intersects(g, cells) & ~shapely.touches(g, cells)
        occ[ii[hit], jj[hit], k0:k1] = True
    return occ


# ------------------------------------------------------------------ endpoints
def free_region(vmap: VoxelMap, margin_m: float = 2.0) -> np.ndarray:
    """Largest 6-connected region of voxels that keep ``margin_m`` from the
    prohibited zone and the altitude band (boolean array)."""
    from scipy import ndimage
    from .planning import safe_mask
    labels, n = ndimage.label(safe_mask(vmap, margin_m))
    if n == 0:
        return np.zeros(vmap.shape, dtype=bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(np.argmax(counts))


def nearest_free_point(vmap: VoxelMap, target: Sequence[float], region: np.ndarray,
                       altitude_m: float = 5.0) -> np.ndarray:
    """Point at ``altitude_m`` (x, y at a voxel centre) nearest to ``target``
    whose voxel lies in ``region``."""
    s = np.asarray(vmap.voxel_size)
    o = vmap.lower_corner
    k = int(math.floor((altitude_m - o[2]) / s[2] + 1e-9))
    ii, jj = np.nonzero(region[:, :, k])
    if len(ii) == 0:
        raise RuntimeError(f"no free point at {altitude_m} m altitude")
    x = o[0] + (ii + 0.5) * s[0]
    y = o[1] + (jj + 0.5) * s[1]
    best = int(np.argmin((x - target[0]) ** 2 + (y - target[1]) ** 2))
    return np.array([x[best], y[best], float(altitude_m)])


def choose_endpoints(vmap: VoxelMap, start=NOMINAL_START_M, goal=NOMINAL_GOAL_M,
                     altitude_m: float = 5.0, margin_m: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Start and goal near the nominal endpoints, connected through free air
    with ``margin_m`` to spare (see :func:`free_region`)."""
    region = free_region(vmap, margin_m)
    return (nearest_free_point(vmap, start, region, altitude_m),
            nearest_free_point(vmap, goal, region, altitude_m))


# ---------------------------------------------------------------------- build
def save_packed_npz(vmap: VoxelMap, path: str | Path) -> None:
    """Write ``urban_packed_v1`` (bit-packed voxel masks)."""
    def pack(a):
        return np.packbits(a.transpose(2, 1, 0).reshape(-1), bitorder="little")
    np.savez_compressed(Path(path), occupied_packed=pack(vmap.occupied),
                        prohibited_packed=pack(vmap.prohibited),
                        shape_zyx=np.asarray(vmap.shape[::-1], dtype=np.int64),
                        voxel_size_m=np.float64(vmap.voxel_size[0]),
                        clearance_m=np.float64(vmap.clearance_m),
                        format=np.str_("urban_packed_v1"))


def build_city(city: City, out_dir: str | Path, *, release: str | None = None,
               half_size_m: float = 500.0, height_m: float = 120.0, clearance_m: float = 5.0,
               floor_height_m: float = 3.0, cache_dir: str | Path | None = None,
               data: dict | None = None, verbose: bool = True) -> tuple[VoxelMap, dict]:
    """Fetch, assemble, rasterise and save one city tile.

    Writes ``<key>.npz`` (voxel map) and ``<key>.json`` (metadata) to
    ``out_dir``; ``data`` may pass the result of :func:`fetch_buildings`.
    """
    from . import __version__
    t0 = time.perf_counter()
    log = print if verbose else (lambda *a, **k: None)
    if data is None:
        data = fetch_buildings(city.lat, city.lon, half_size_m + clearance_m + 15.0,
                               release=release, cache_dir=cache_dir)
    log(f"{city.key}: {len(data['buildings'])} buildings, {len(data['parts'])} parts "
        f"(Overture {data['release']}, {time.perf_counter() - t0:.1f} s)")
    prisms = assemble_prisms(data["buildings"], data["parts"], lat=city.lat, lon=city.lon,
                             half_size_m=half_size_m, floor_height_m=floor_height_m)
    n = int(round(2 * half_size_m))
    nz = int(round(height_m))
    occupied = rasterise_prisms(prisms, (n, n, nz))
    vmap = VoxelMap.from_occupancy(occupied, clearance_m=clearance_m, name=city.key)
    start, goal = choose_endpoints(vmap)
    log(f"{city.key}: rasterised and clearance zone added ({time.perf_counter() - t0:.1f} s)")

    (shapely,) = _require("shapely")
    domain = shapely.box(0, 0, n, n)
    inside = [p for p in prisms if p.footprint.intersects(domain)]
    area = np.array([p.footprint.intersection(domain).area for p in inside])
    sources = np.array([p.height_source for p in inside])
    datasets: dict[str, int] = {}
    for p in inside:
        datasets[p.dataset] = datasets.get(p.dataset, 0) + 1
    tops = np.array([p.top_m for p in inside]) if inside else np.zeros(0)
    meta = {
        "format": CITY_FORMAT,
        "city": asdict(city),
        "domain_m": [float(n), float(n), float(nz)],
        "voxel_size_m": 1.0,
        "clearance_m": clearance_m,
        "frame": {"projection": local_projection(city.lat, city.lon, half_size_m),
                  "axes": "x east, y north, z up; origin at the south-west corner, ground at z = 0",
                  "terrain": "flat (heights are above ground)"},
        "source": {
            "dataset": "Overture Maps Foundation, buildings theme (building, building_part)",
            "release": data["release"],
            "location": f"s3://{OVERTURE_BUCKET}/release/{data['release']}/theme=buildings/",
            "licence": DATA_LICENCE,
            "attribution": ATTRIBUTION,
            "feature_sources": dict(sorted(datasets.items(), key=lambda kv: -kv[1])),
        },
        "model": {"level_of_detail": "LoD1 (flat-roofed prisms)",
                  "floor_height_m": floor_height_m,
                  "height_rule": "height, else num_floors x floor height, else median of the "
                                 "10 nearest buildings with a known height",
                  "parts_rule": "a building with parts is replaced by its parts"},
        "statistics": {
            "prisms_in_tile": len(inside),
            "height_source_share_by_area": {k: round(float(area[sources == k].sum() / max(area.sum(), 1e-12)), 4)
                                            for k in ("height", "num_floors", "imputed")},
            "height_source_count": {k: int((sources == k).sum()) for k in ("height", "num_floors", "imputed")},
            "footprint_area_m2": round(float(area.sum()), 1),
            "max_building_height_m": round(float(tops.max()), 1) if len(tops) else 0.0,
            "prisms_above_tile_top": int((tops > nz).sum()),
            "occupied_fraction": round(float(vmap.occupied.mean()), 5),
            "prohibited_fraction": round(float(vmap.prohibited.mean()), 5),
            "obstacle_boxes": int(len(vmap.obstacle_boxes())),
        },
        "start_m": [round(float(v), 3) for v in start],
        "goal_m": [round(float(v), 3) for v in goal],
        "endpoint_rule": "points at 5 m altitude nearest to (20, 20, 5) and (980, 980, 5) in the "
                         "largest 6-connected region of voxels at least 3 m from the prohibited "
                         "zone and inside the 2-120 m altitude band",
        "generated_by": f"uavwindsim {__version__} build-city",
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_packed_npz(vmap, out / f"{city.key}.npz")
    (out / f"{city.key}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    log(f"{city.key}: saved ({time.perf_counter() - t0:.1f} s); prohibited "
        f"{100 * meta['statistics']['prohibited_fraction']:.1f} %, start {meta['start_m']}, "
        f"goal {meta['goal_m']}")
    return vmap, meta


# ------------------------------------------------------------------ scenarios
def city_scenario(key: str, *, wind_from: str = "W", wind_speed_mps: float = 5.0,
                  map_file: str | Path | None = None, max_arc_step_m: float = 0.5,
                  **planner_options):
    """Scenario with an example path (:func:`~uavwindsim.planning.plan_example_path`)
    from the city's start to its goal.

    ``map_file`` selects a map built with :func:`build_city` (its metadata
    JSON must lie next to it); by default the bundled map of ``key`` is used.
    """
    from .mtsos import MTSOSSettings, meteorological_wind
    from .planning import plan_example_path
    from .scenario import Scenario

    if map_file is None:
        vmap, meta, env = load_city(key), city_metadata(key), {"city": key}
    else:
        map_file = Path(map_file).resolve()
        vmap = VoxelMap.from_packed_npz(map_file, name=key)
        meta = json.loads(map_file.with_suffix(".json").read_text(encoding="utf-8"))
        env = {"file": str(map_file), "name": key}
    planned = plan_example_path(vmap, meta["start_m"], meta["goal_m"], **planner_options)
    speed = float(wind_speed_mps)
    return Scenario(
        name=f"{key}_{str(wind_from).upper()}_{speed:g}mps", environment=env,
        control_points=np.round(planned.control_points, 4),
        wind_enu_mps=meteorological_wind(wind_from, speed),
        mtsos=MTSOSSettings(max_arc_step_m=max_arc_step_m),
        metadata={"city": meta["city"], "wind": {"from": str(wind_from).upper(), "speed_mps": speed},
                  "path": "example path from uavwindsim.planning.plan_example_path "
                          "(not an optimised path)",
                  "planner": planned.info, "map_source": meta["source"]["dataset"]
                  + f", release {meta['source']['release']}",
                  "attribution": meta["source"]["attribution"],
                  "data_licence": meta["source"]["licence"]})
