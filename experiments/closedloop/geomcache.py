"""Reuse of wind-independent geometry when one path is solved in many winds.

The solver recomputes the arc-length map, the mesh nodes and the Bernstein enclosures of the
curve derivatives for every solve, although none of them depends on the wind.
:func:`geometry_cache` memoises these pure functions in memory while it is active. No solver
file is changed and the returned profiles are bit-identical to those of a plain solve
(``tests/test_experiments.py``).
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from uavwindsim.mtsos import load_solver


def _spline_key(spline) -> bytes:
    return spline.t.tobytes() + spline.c.tobytes()


class _Span:
    """Bezier span with memoised derivative enclosures."""

    def __init__(self, span):
        self.left, self.right, self.control = span.left, span.right, span.control
        self._span, self._memo = span, {}

    def bounds_on(self, a, b):
        key = (a, b)
        if key not in self._memo:
            self._memo[key] = self._span.bounds_on(a, b)
        return self._memo[key]


@contextmanager
def geometry_cache():
    """Memoise the geometry of the most recent path; cleared when the path changes."""
    solver = load_solver()
    base_map, base_spans = solver._ArcLengthMap, solver.bezier_spans
    store: dict = {}

    class ArcLengthMap(base_map):
        def length_between(self, a, b):
            memo = self.__dict__.setdefault("_lengths", {})
            key = (float(a), float(b))
            if key not in memo:
                memo[key] = super().length_between(a, b)
            return memo[key]

        def parameters(self, distances):
            memo = self.__dict__.setdefault("_parameters", {})
            key = np.asarray(distances, dtype=float).tobytes()
            if key not in memo:
                memo[key] = super().parameters(distances)
            return memo[key].copy()

    def cached(kind, spline, extra, make):
        path = _spline_key(spline)
        if store.get("path") != path:
            store.clear()
            store["path"] = path
        key = (kind, extra)
        if key not in store:
            store[key] = make()
        return store[key]

    def arc_map(spline, settings):
        return cached("arc", spline, (settings.arc_abs_tol, settings.arc_rel_tol),
                      lambda: ArcLengthMap(spline, settings))

    def spans(spline):
        return cached("spans", spline, None, lambda: tuple(_Span(s) for s in base_spans(spline)))

    solver._ArcLengthMap, solver.bezier_spans = arc_map, spans
    try:
        yield
    finally:
        solver._ArcLengthMap, solver.bezier_spans = base_map, base_spans
