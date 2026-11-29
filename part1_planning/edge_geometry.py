"""Continuous edge measurements in Habitat world X/Z, in metres."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from testcase import PersonalSpace


Point = Sequence[float]
_ROUNDOFF = 16.0 * math.ulp(1.0)


class ObstacleGeometry:
    """Measure distances to the occupied samples of the planning map."""

    def __init__(self, obstacles: np.ndarray) -> None:
        obstacles = np.asarray(obstacles, dtype=float)
        if obstacles.ndim != 2 or obstacles.shape[1] != 2:
            raise ValueError("obstacle samples must have shape (N, 2)")
        self._tree = cKDTree(obstacles, copy_data=True)

    def point_clearances(self, points: np.ndarray) -> np.ndarray:
        """Return the distance from each point to its closest obstacle sample."""
        distances, _ = self._tree.query(points)
        return np.asarray(distances)

    def clearance(self, start: Point, end: Point) -> float:
        """Return the minimum Euclidean distance to the entire closed edge."""
        if self._tree.n == 0:
            return math.inf

        origin = np.asarray(start, dtype=float)
        destination = np.asarray(end, dtype=float)
        delta = destination - origin
        length = math.hypot(*delta)
        if length == 0.0:
            return float(self._tree.query(origin)[0])

        midpoint = origin + 0.5 * delta
        upper_bound, seed = self._tree.query(midpoint)
        # The midpoint belongs to the edge, so its nearest obstacle supplies
        # an upper bound. Any sample that improves that bound is at most that
        # far from some point of the edge, and hence lies in this ball.
        reach = max(math.dist(origin, midpoint), math.dist(destination, midpoint))
        radius = reach + upper_bound
        margin = _ROUNDOFF * max(1.0, abs(midpoint[0]), abs(midpoint[1]), radius)
        indices = self._tree.query_ball_point(midpoint, radius + margin)
        if not indices:
            indices = [seed]

        axis = delta / length
        samples = self._tree.data[indices]
        from_start, from_end = samples - origin, samples - destination
        at_start = from_start @ axis <= 0.0
        at_end = from_end @ axis >= 0.0
        # Inside the two endpoint planes use perpendicular distance. At the
        # ends use the original coordinates, including exact endpoint contact.
        distances = np.abs(from_start[:, 0] * axis[1] - from_start[:, 1] * axis[0])
        distances[at_start] = np.hypot(*from_start[at_start].T)
        distances[at_end] = np.hypot(*from_end[at_end].T)
        return float(np.min(distances))


def _orientation(a: Point, b: Point, p: Point) -> int:
    """Sign of the oriented area (zero within floating-point roundoff)."""
    left = (b[0] - a[0]) * (p[1] - a[1])
    right = (b[1] - a[1]) * (p[0] - a[0])
    cross = left - right
    error = _ROUNDOFF * (abs(left) + abs(right))
    if cross > error:
        return 1
    if cross < -error:
        return -1
    return 0


def _in_segment_bounds(p: Point, a: Point, b: Point) -> bool:
    return bool(
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    ab_c = _orientation(a, b, c)
    ab_d = _orientation(a, b, d)
    cd_a = _orientation(c, d, a)
    cd_b = _orientation(c, d, b)
    return (
        (ab_c * ab_d < 0 and cd_a * cd_b < 0)
        or (ab_c == 0 and _in_segment_bounds(c, a, b))
        or (ab_d == 0 and _in_segment_bounds(d, a, b))
        or (cd_a == 0 and _in_segment_bounds(a, c, d))
        or (cd_b == 0 and _in_segment_bounds(b, c, d))
    )


def polygon_contains(point: Point, vertices: Sequence[Point]) -> bool:
    """Return whether the point is in the polygon or on its boundary."""
    inside = False
    for i, b in enumerate(vertices):
        a = vertices[i - 1]
        side = _orientation(a, b, point)
        if side == 0 and _in_segment_bounds(point, a, b):
            return True
        # Count crossings of the ray towards +X. The half-open Z test avoids
        # double counting a vertex shared by two polygon edges.
        if (a[1] > point[1]) != (b[1] > point[1]):
            if side * (b[1] - a[1]) > 0:
                inside = not inside
    return inside


def segment_intersects_polygon(
    start: Point, end: Point, vertices: Sequence[Point]
) -> bool:
    """Return whether the closed segment intersects the closed polygon."""
    if polygon_contains(start, vertices) or polygon_contains(end, vertices):
        return True
    return any(
        _segments_intersect(start, end, vertices[i - 1], vertex)
        for i, vertex in enumerate(vertices)
    )


def _intersects_normalized_half(
    a0: float, b0: float, a1: float, b1: float, reach: float, side: float
) -> bool:
    # Scaling by the two radii turns this half-ellipse test into a unit-disk
    # test. Its nearest point on the edge is the clamped origin projection.
    a0, b0 = a0 / reach, b0 / side
    u, v = a1 / reach - a0, b1 / side - b0
    length_squared = u * u + v * v
    t = -(a0 * u + b0 * v) / length_squared if length_squared else 0.0
    t = min(1.0, max(0.0, t))
    return math.hypot(a0 + t * u, b0 + t * v) <= 1.0 + _ROUNDOFF


def segment_intersects_personal_space(
    start: Point, end: Point, person: PersonalSpace
) -> bool:
    """Test a closed segment against the rotated, asymmetric personal-space egg."""
    angle = math.radians(person.phi)
    forward_x, forward_z = math.cos(angle), math.sin(angle)
    x0, z0 = start[0] - person.position[0], start[1] - person.position[1]
    x1, z1 = end[0] - person.position[0], end[1] - person.position[1]
    a0, b0 = x0 * forward_x + z0 * forward_z, -x0 * forward_z + z0 * forward_x
    a1, b1 = x1 * forward_x + z1 * forward_z, -x1 * forward_z + z1 * forward_x

    if (a0 < 0.0 < a1) or (a1 < 0.0 < a0):
        # The longitudinal radius changes at alpha == 0. Minimize on each
        # side using its own radius and include the shared axis in both.
        t = -a0 / (a1 - a0)
        b_at_axis = b0 + t * (b1 - b0)
        reach0 = person.b if a0 < 0.0 else person.f
        reach1 = person.b if a1 < 0.0 else person.f
        return _intersects_normalized_half(a0, b0, 0.0, b_at_axis, reach0, person.s) or (
            _intersects_normalized_half(0.0, b_at_axis, a1, b1, reach1, person.s)
        )

    reach = person.b if min(a0, a1) < 0.0 else person.f
    return _intersects_normalized_half(a0, b0, a1, b1, reach, person.s)
