"""Exact spline spans and outward-rounded Bernstein enclosures.

Input coordinates, knots and wind components are the exact values represented
by their binary floats. Exact arithmetic is used once per knot span and in the
continuous collision check. Subinterval kinematic bounds use binary64
arithmetic rounded outwards.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import comb

import numpy as np


def down(value):
    return np.nextafter(value, -np.inf)


def up(value):
    return np.nextafter(value, np.inf)


def sum_outward(values, rounding):
    total = values[..., 0]
    for i in range(1, values.shape[-1]):
        total = rounding(total + values[..., i])
    return total


def product_bounds(lo, hi, other_lo, other_hi):
    a, b = lo * other_lo, lo * other_hi
    c, d = hi * other_lo, hi * other_hi
    return down(np.minimum(np.minimum(a, b), np.minimum(c, d))), up(
        np.maximum(np.maximum(a, b), np.maximum(c, d)))


def ratio_bounds(lo, hi, den_lo, den_hi):
    """Divide a signed interval by a strictly positive interval."""
    a, b = lo / den_lo, lo / den_hi
    c, d = hi / den_lo, hi / den_hi
    return down(np.minimum(np.minimum(a, b), np.minimum(c, d))), up(
        np.maximum(np.maximum(a, b), np.maximum(c, d)))


def box_norm_bounds(lo, hi):
    near = np.maximum(0., np.maximum(lo, -hi))
    far = np.maximum(np.abs(lo), np.abs(hi))
    near_sq = np.maximum(0., sum_outward(down(near * near), down))
    far_sq = sum_outward(up(far * far), up)
    return np.maximum(0., down(np.sqrt(near_sq))), up(np.sqrt(far_sq))


def linear_bounds(lo, hi, coefficients):
    """Bounds on a dot product with a fixed binary64 coefficient vector."""
    a, b = lo * coefficients, hi * coefficients
    return sum_outward(down(np.minimum(a, b)), down), sum_outward(
        up(np.maximum(a, b)), up)


def enclose_fraction(value):
    nominal = float(value)
    if not np.isfinite(nominal):
        raise ValueError("Exact coefficient is outside the supported floating-point range")
    exact_float = Fraction(nominal)
    return (float(down(nominal)) if exact_float > value else nominal,
            float(up(nominal)) if exact_float < value else nominal)


def _blend(a, b, t):
    return tuple(x + t * (y - x) for x, y in zip(a, b))


def _de_boor(points, knots, degree, span, u):
    values = list(points[span-degree:span+1])
    for r in range(1, degree+1):
        for j in range(degree, r-1, -1):
            i = span - degree + j
            alpha = (u - knots[i]) / (knots[i+degree-r+1] - knots[i])
            values[j] = _blend(values[j-1], values[j], alpha)
    return values[-1]


def split_bezier_half(points):
    """Exact midpoint subdivision of a cubic Bézier control polygon."""
    a, b, c, d = points
    ab, bc, cd = (_blend(x, y, Fraction(1, 2)) for x, y in ((a,b), (b,c), (c,d)))
    abc = _blend(ab, bc, Fraction(1, 2))
    bcd = _blend(bc, cd, Fraction(1, 2))
    mid = _blend(abc, bcd, Fraction(1, 2))
    return (a, ab, abc, mid), (mid, bcd, cd, d)


def _differentiate(points, step):
    degree = len(points)-1
    return tuple(tuple(degree * (y-x) / step for x, y in zip(a, b))
                 for a, b in zip(points[:-1], points[1:]))


def _cross_bernstein(left, right):
    m, n = len(left)-1, len(right)-1
    coefficients = [[Fraction(0)] * 3 for _ in range(m+n+1)]
    for j, a in enumerate(left):
        for k, b in enumerate(right):
            weight = Fraction(comb(m,j)*comb(n,k), comb(m+n,j+k))
            for axis in range(3):
                first, second = (axis+1)%3, (axis+2)%3
                coefficients[j+k][axis] += weight * (
                    a[first]*b[second] - a[second]*b[first])
    return coefficients


def _split_enclosed(lo, hi, t_lo, t_hi):
    left_lo, left_hi = [lo[0]], [hi[0]]
    right_lo, right_hi = [lo[-1]], [hi[-1]]
    w_lo = max(0., down(1-t_hi))
    w_hi = min(1., up(1-t_lo))
    for _ in range(1, len(lo)):
        a, b = product_bounds(lo[:-1], hi[:-1], w_lo, w_hi)
        c, d = product_bounds(lo[1:], hi[1:], t_lo, t_hi)
        lo, hi = down(a+c), up(b+d)
        left_lo.append(lo[0])
        left_hi.append(hi[0])
        right_lo.append(lo[-1])
        right_hi.append(hi[-1])
    return ((np.array(left_lo), np.array(left_hi)),
            (np.array(right_lo[::-1]), np.array(right_hi[::-1])))


@dataclass(frozen=True)
class BezierSpan:
    left: Fraction
    right: Fraction
    control: tuple

    @cached_property
    def polynomials(self):
        d = _differentiate(self.control, self.right-self.left)
        e = _differentiate(d, self.right-self.left)
        c = _cross_bernstein(d, e)
        f_z = [(row[2],) for row in _cross_bernstein(c, d)]
        return tuple(tuple(np.moveaxis(
            np.array([[enclose_fraction(v) for v in row] for row in polynomial]), -1, 0))
            for polynomial in (d,c,f_z))

    def bounds_on(self, a, b):
        """Coefficient enclosures for r', r'×r'' and ((r'×r'')×r')_z."""
        left, right = Fraction(float(a)), Fraction(float(b))
        if not self.left <= left < right <= self.right:
            raise ValueError("Each interval must lie within one cubic span")
        t_end = (None if right == self.right else
                 enclose_fraction((right-self.left)/(self.right-self.left)))
        t_start = (None if left == self.left else
                   enclose_fraction((left-self.left)/(right-self.left)))
        polynomials = []
        for lo, hi in self.polynomials:
            if t_end is not None:
                (lo, hi), _ = _split_enclosed(lo, hi, *t_end)
            if t_start is not None:
                _, (lo, hi) = _split_enclosed(lo, hi, *t_start)
            polynomials.append((lo, hi))
        return polynomials


def bezier_spans(spline):
    """Extract each clamped cubic span without rounding its control points."""
    knots = tuple(Fraction(float(t)) for t in spline.t)
    points = tuple(tuple(Fraction(float(v)) for v in p) for p in spline.c)
    derivatives = tuple(tuple(3*(y-x)/(knots[i+4]-knots[i+1])
                              for x,y in zip(a,b))
                        for i,(a,b) in enumerate(zip(points[:-1],points[1:])))
    derivative_knots = knots[1:-1]
    result = []
    for i in range(3,len(points)):
        a,b = knots[i:i+2]
        p0 = _de_boor(points, knots, 3, i, a)
        p3 = _de_boor(points, knots, 3, i, b)
        d0 = _de_boor(derivatives, derivative_knots, 2, i-1, a)
        d3 = _de_boor(derivatives, derivative_knots, 2, i-1, b)
        q1 = tuple(x+(b-a)*d/3 for x,d in zip(p0,d0))
        q2 = tuple(x-(b-a)*d/3 for x,d in zip(p3,d3))
        result.append(BezierSpan(a,b,(p0,q1,q2,p3)))
    return tuple(result)
