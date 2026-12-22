"""City maps: rasterisation, height rules, bundled maps and example paths."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import BSpline

from uavwindsim import Scenario
from uavwindsim.cities import (CITIES, assemble_prisms, city_map_path, city_metadata, load_city,
                               rasterise_prisms, save_packed_npz, Prism)
from uavwindsim.environment import VoxelMap
from uavwindsim.planning import plan_example_path, safe_mask

shapely = pytest.importorskip("shapely")
pytest.importorskip("pyproj")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "cities"


def test_rasterise_counts_interior_overlap_only():
    prism = Prism(shapely.box(10.2, 30.0, 20.7, 40.0), 0.0, 15.5, "height", "a", "test")
    occ = rasterise_prisms([prism], (50, 50, 20))
    xs, ys, zs = np.nonzero(occ)
    assert (xs.min(), xs.max()) == (10, 20)     # partial cells count
    assert (ys.min(), ys.max()) == (30, 39)     # touching y = 40 does not
    assert (zs.min(), zs.max()) == (0, 15)      # 15.5 m reaches voxel 15
    assert occ.sum() == 11 * 10 * 16


def test_rasterise_base_height_and_clipping():
    prism = Prism(shapely.box(0, 0, 2, 2), 10.0, 500.0, "height", "b", "test")
    occ = rasterise_prisms([prism], (4, 4, 30))
    assert not occ[:, :, :10].any() and occ[:2, :2, 10:].all()


def _wkb_square(lat, lon, half_m):
    dlat = half_m / 111_132.0
    dlon = half_m / (111_320.0 * np.cos(np.radians(lat)))
    return shapely.to_wkb(shapely.box(lon - dlon, lat - dlat, lon + dlon, lat + dlat))


def test_assemble_height_rules_and_parts():
    lat, lon = 52.0, 21.0
    east = 1.0 / (111_320.0 * np.cos(np.radians(lat)))
    rec = lambda i, dx, **kw: {"id": i, "geometry": _wkb_square(lat, lon + dx * east, 8.0),
                               "sources": [{"dataset": "OpenStreetMap"}], **kw}
    buildings = [
        rec("h", 0, height=30.0),
        rec("f", 40, num_floors=4),
        rec("n", 80),                                       # no height: imputed
        rec("p", 120, height=60.0, has_parts=True),         # replaced by its part
        rec("u", 160, height=10.0, is_underground=True),    # dropped
    ]
    parts = [{"id": "p1", "building_id": "p", "geometry": _wkb_square(lat, lon + 120 * east, 4.0),
              "min_height": 10.0, "height": 50.0, "sources": []}]
    prisms = {p.feature_id: p for p in assemble_prisms(buildings, parts, lat=lat, lon=lon)}
    assert set(prisms) == {"h", "f", "n", "p1"}
    assert prisms["h"].top_m == 30.0 and prisms["h"].height_source == "height"
    assert prisms["f"].top_m == 12.0 and prisms["f"].height_source == "num_floors"
    assert prisms["n"].height_source == "imputed" and prisms["n"].top_m == pytest.approx(30.0)
    assert (prisms["p1"].base_m, prisms["p1"].top_m) == (10.0, 50.0)
    c = prisms["h"].footprint.centroid                     # tile centre -> (500, 500)
    assert c.x == pytest.approx(500.0, abs=0.05) and c.y == pytest.approx(500.0, abs=0.05)
    assert prisms["h"].footprint.area == pytest.approx(256.0, rel=0.01)
    assert prisms["f"].footprint.centroid.x == pytest.approx(540.0, abs=0.1)


def test_packed_npz_roundtrip(tmp_path, canyon_env):
    save_packed_npz(canyon_env, tmp_path / "m.npz")
    back = VoxelMap.from_packed_npz(tmp_path / "m.npz")
    assert np.array_equal(back.occupied, canyon_env.occupied)
    assert np.array_equal(back.prohibited, canyon_env.prohibited)


@pytest.mark.parametrize("key", list(CITIES))
def test_bundled_city_map(key):
    meta = city_metadata(key)
    vmap = load_city(key)
    assert vmap.shape == (1000, 1000, 120)
    assert meta["source"]["licence"] == "ODbL-1.0" and "OpenStreetMap" in meta["source"]["attribution"]
    assert vmap.prohibited.mean() == pytest.approx(meta["statistics"]["prohibited_fraction"], abs=1e-5)
    ends = np.array([meta["start_m"], meta["goal_m"]])
    st = vmap.point_status(ends)
    assert st["inside_domain"].all() and not st["in_prohibited"].any()
    assert vmap.clearance(ends).min() > vmap.clearance_m + 2.0


@pytest.mark.parametrize("key", list(CITIES))
def test_city_example_path_is_clear(key):
    sc = Scenario.from_json(EXAMPLES / f"{key}.json")
    meta = city_metadata(key)
    assert sc.environment == {"city": key}
    assert np.allclose(sc.control_points[0], meta["start_m"])
    assert np.allclose(sc.control_points[-1], meta["goal_m"])
    n = len(sc.control_points)
    knots = np.r_[0, 0, 0, np.linspace(0, 1, n - 2), 1, 1, 1]
    p = BSpline(knots, sc.control_points, 3)(np.linspace(0, 1, 40_000))
    st = load_city(key).point_status(p)
    assert st["inside_domain"].all() and not st["in_prohibited"].any()
    assert not st["below_min_altitude"].any() and not st["above_max_altitude"].any()


def test_plan_example_path_in_canyon(canyon_env):
    start, goal = np.array([10.0, 100.0, 5.0]), np.array([290.0, 100.0, 5.0])
    planned = plan_example_path(canyon_env, start, goal)
    cp = planned.control_points
    assert np.allclose(cp[0], start) and np.allclose(cp[-1], goal)
    p = BSpline(planned.knots, cp, 3)(np.linspace(0, 1, 20_000))
    safe = safe_mask(canyon_env, 1.0)
    idx, inside = canyon_env.voxel_index(p)
    assert inside.all() and safe[idx[:, 0], idx[:, 1], idx[:, 2]].all()
