import numpy as np
import pytest

from uavwindsim import VoxelMap, load_city
from uavwindsim.environment import _decompose_boxes


def brute_clearance(points, occupied, size=1.0):
    idx = np.argwhere(occupied)
    lo, hi = idx * size, (idx + 1) * size
    return np.array([np.sqrt(np.min(np.sum(np.maximum(np.maximum(lo - p, p - hi), 0) ** 2, axis=1)))
                     for p in points])


def test_box_rasterisation_and_clearance_rule():
    env = VoxelMap.from_boxes([[10, 10, 0, 14, 12, 6]], domain_m=(30, 30, 12), clearance_m=3.0)
    assert env.occupied.sum() == 4 * 2 * 6
    # A voxel is prohibited iff its closed cube is within 3 m of the box.
    i, j, k = np.indices(env.shape)
    gap = lambda a, lo, hi: np.maximum(np.maximum(lo - (a + 1), a - hi), 0)
    d2 = gap(i, 10, 14) ** 2 + gap(j, 10, 12) ** 2 + gap(k, 0, 6) ** 2
    np.testing.assert_array_equal(env.prohibited, d2 <= 9)


def test_from_occupancy_reproduces_from_boxes():
    boxes = [[3, 4, 0, 9, 7, 5], [15, 2, 0, 18, 20, 9], [12, 12, 4, 14, 14, 6]]
    a = VoxelMap.from_boxes(boxes, domain_m=(24, 24, 12), clearance_m=2.5)
    b = VoxelMap.from_occupancy(a.occupied, clearance_m=2.5)
    np.testing.assert_array_equal(a.prohibited, b.prohibited)


def test_box_decomposition_is_exact():
    rng = np.random.default_rng(3)
    occ = rng.random((17, 13, 9)) < 0.3
    rebuilt = np.zeros_like(occ)
    for x0, y0, z0, x1, y1, z1 in _decompose_boxes(occ):
        assert not rebuilt[x0:x1, y0:y1, z0:z1].any()      # boxes do not overlap
        rebuilt[x0:x1, y0:y1, z0:z1] = True
    np.testing.assert_array_equal(rebuilt, occ)


def test_clearance_is_exact():
    rng = np.random.default_rng(5)
    occ = rng.random((20, 20, 10)) < 0.05
    env = VoxelMap.from_occupancy(occ, clearance_m=2.0)
    pts = rng.uniform([0, 0, 0], [20, 20, 10], (300, 3))
    np.testing.assert_allclose(env.clearance(pts), brute_clearance(pts, occ), atol=1e-12)


def test_voxel_index_convention():
    env = VoxelMap.from_boxes([[0, 0, 0, 1, 1, 1]], domain_m=(4, 4, 4), clearance_m=0.0,
                              altitude_min=0.0)
    idx, inside = env.voxel_index(np.array([[1.0, 0.5, 0.5], [4.0, 4.0, 4.0], [4.1, 1, 1]]))
    assert idx[0].tolist() == [1, 0, 0]          # interior face -> higher index
    assert idx[1].tolist() == [3, 3, 3]          # upper outer face -> last voxel
    assert inside.tolist() == [True, True, False]


def test_city_clearance_mask_matches_box_construction():
    env = load_city("vienna")
    assert env.clearance_m == 5.0 and env.prohibited[env.occupied].all()
    rebuilt = VoxelMap.from_occupancy(env.occupied, clearance_m=env.clearance_m)
    np.testing.assert_array_equal(rebuilt.prohibited, env.prohibited)
