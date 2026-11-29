"""Semantic goal selection and a guided, continuous-space RRT.

The raster is a sampling heuristic, not the path and not the edge validator.
Only the measured facts and SHACL decide whether a proposed edge is kept.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from scene import PROJECTION, pixel_to_world, semantic_color, world_to_pixel
from edge_geometry import (ObstacleGeometry, polygon_contains,
                           segment_intersects_personal_space, segment_intersects_polygon)
from rdf_record import PlanningRecord


FLOOR_SUPPORT_M = 0.35
GOAL_PROXY_M = 0.75
TARGET_CLUSTER_LINK_M = 0.12
MIN_TARGET_CLUSTER_CELLS = 8
COMFORT_CLEARANCE_M = 0.42  # Sampling preference, distinct from the SHACL minimum.
COMFORT_COST_WEIGHT = 35.0
COMFORT_LEVELS_M = (0.36, 0.30, 0.26, 0.23, 0.20, 0.18, 0.16, 0.14)
ENDPOINT_CLEARANCE_RAMP = 0.32
NOMINAL_STEP_M = 0.30
SHORT_STEP_M = 0.115
GOAL_BIAS = 0.10
GLOBAL_BIAS = 0.10
COMPONENT_BIAS = 0.10


def _polygon_mask(vertices, x, z):
    """Approximate polygon membership at the grid centers for sampling only."""
    inside = np.zeros(x.shape, dtype=bool)
    boundary = np.zeros(x.shape, dtype=bool)
    for (ax, az), (bx, bz) in zip(vertices, (*vertices[1:], vertices[0])):
        if (ax, az) == (bx, bz):
            continue
        dx, dz = bx - ax, bz - az
        cross = dx * (z - az) - dz * (x - ax)
        on_span = ((x >= min(ax, bx)) & (x <= max(ax, bx))
                   & (z >= min(az, bz)) & (z <= max(az, bz)))
        boundary |= (np.abs(cross) <= 1e-12) & on_span
        if dz != 0:
            inside ^= ((az > z) != (bz > z)) & ((cross > 0) if dz > 0 else (cross < 0))
    return inside | boundary


def _person_mask(person, x, z):
    angle = math.radians(person.phi)
    x, z = x - person.position[0], z - person.position[1]
    a = x * math.cos(angle) + z * math.sin(angle)
    b = -x * math.sin(angle) + z * math.cos(angle)
    return (a / np.where(a >= 0, person.f, person.b)) ** 2 + (b / person.s) ** 2 <= 1.0


def supported_target_points(points):
    """Use coherent clusters to select a semantic stop, not isolated RGB hits.

    Retain all sufficiently supported instances. For a genuinely undersampled
    category, fall back to its largest component(s). This does not change O:
    every saved map cell still counts in every obstacle-clearance calculation.
    """
    points = np.unique(points, axis=0)
    pairs = cKDTree(points).query_pairs(TARGET_CLUSTER_LINK_M, output_type="ndarray")
    graph = sparse.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                              shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return points[sizes[labels] >= min(MIN_TARGET_CLUSTER_CELLS, int(sizes.max()))]


class PlanningMap:
    """One shared obstacle map, plus floor evidence for drawing random samples."""

    def __init__(self, map_arrays, scan, threshold):
        px, pz, colors = map_arrays
        if not (px.ndim == pz.ndim == 1 and px.shape == pz.shape and colors.shape == (len(px), 3)):
            raise ValueError("map arrays must contain aligned x_img, z_img, and RGB rows")
        size = PROJECTION.size
        if not len(px) or not np.all((0 <= px) & (px < size) & (0 <= pz) & (pz < size)):
            raise ValueError("map must contain obstacle samples inside the fixed raster")
        points = np.column_stack(pixel_to_world(px, pz))
        self.obstacles = ObstacleGeometry(np.unique(points, axis=0))
        self.points = points
        self.colors = colors

        self.size = size
        gx, gz = np.indices((size, size), dtype=float).reshape(2, -1) + 0.5
        self.grid = np.column_stack(pixel_to_world(gx, gz))
        self.clearance = self.obstacles.point_clearances(self.grid)
        raw_points, raw_colors = scan
        floor = raw_points[(raw_colors == semantic_color("floor")).all(axis=1)][:, (0, 2)]
        if not len(floor):
            raise ValueError("the raw scan has no floor samples to guide sampling")
        self.floor_gap, _ = cKDTree(floor).query(self.grid)
        self.free = (self.clearance >= threshold) & (self.floor_gap <= FLOOR_SUPPORT_M)
        self.samples = np.flatnonzero(self.free)
        if not self.samples.size:
            raise ValueError("no floor-supported sample meets the SHACL clearance threshold")
        self._zone_masks = {}

    def zone_mask(self, zone):
        key = tuple(zone.polygon)
        if key not in self._zone_masks:
            self._zone_masks[key] = _polygon_mask(key, *self.grid.T)
        return self._zone_masks[key]

    def cell(self, point):
        x, z = world_to_pixel(*point)
        if not (0 <= x < self.size and 0 <= z < self.size):
            raise ValueError(f"point {point} is outside the planning raster")
        return x * self.size + z

    def target_distances(self, name):
        points = self.points[(self.colors == semantic_color(name)).all(axis=1)]
        if not len(points):
            raise ValueError(f"no '{name}' samples were retained in the planning map")
        return cKDTree(supported_target_points(points)).query(self.grid)[0]


@dataclass
class GoalChoice:
    point: tuple
    index: int
    proxy_m: float
    zones: set
    allowed: np.ndarray
    near_target: bool


def choose_goal(case, world):
    """Rank nearby free stops, favoring a grid component attached to the start.

    A stop's location determines which restricted zones are allowed, so we
    compare stops with the same zone membership under the same raster mask.
    This optimistic reachability test is for ranking only.
    """
    if len(case.restricted_zones) > 63:
        raise ValueError("the raster guide supports at most 63 restricted zones")
    membership = np.zeros(len(world.grid), dtype=np.uint64)
    root_zones = 0
    for i, zone in enumerate(case.restricted_zones):
        membership[world.zone_mask(zone)] |= np.uint64(1 << i)
        if polygon_contains(case.start_world, zone.polygon):
            root_zones |= 1 << i
    no_people = np.ones(len(world.grid), dtype=bool)
    for person in case.people:
        no_people &= ~_person_mask(person, *world.grid.T)

    distance = world.target_distances(case.goal_object)
    eligible = world.free & no_people
    nearby = eligible & (distance <= GOAL_PROXY_M)
    if not np.any(nearby):
        # If the 2-D representation gives no close stop, still keep an honest
        # search record, without promoting a distant fallback to a final path.
        if not np.any(eligible):
            eligible = world.free
        nearby = eligible & (distance <= np.min(distance[eligible]) + PROJECTION.resolution)

    root = np.asarray(case.start_world)
    root_dist = np.linalg.norm(world.grid - root, axis=1)
    root_clearance = float(world.obstacles.point_clearances(root))
    attachment_radius = max(1.5 * PROJECTION.resolution, min(0.10, 0.95 * root_clearance))
    attached = root_dist <= attachment_radius
    # Prefer space to stop and a close target. Root distance is a light tie
    # breaker, not a reason to choose the wrong object or remove an obstacle.
    score = (np.minimum(world.clearance, 0.40) - 0.36 * distance
             - 0.60 * np.maximum(distance - 0.60, 0.0)
             - 0.16 * world.floor_gap - 0.008 * root_dist)

    best = None
    for signature in np.unique(membership[nearby]):
        allowed = world.free & no_people & ((membership & ~signature) == 0)
        labels, _ = ndimage.label(allowed.reshape(world.size, world.size))
        labels = labels.ravel()
        touching = np.unique(labels[attached & allowed])
        candidates = np.flatnonzero(nearby & (membership == signature))
        connected = np.isin(labels[candidates], touching) & ((int(signature) & root_zones) == root_zones)
        if np.any(connected):
            candidates = candidates[connected]
            reachable = True
        else:
            reachable = False
        index = int(candidates[np.argmax(score[candidates])])
        rank = (reachable, float(score[index]), -index)
        if best is None or rank > best[0]:
            best = rank, index, allowed

    _, index, allowed = best
    point = tuple(map(float, world.grid[index]))
    zones = {zone.id for zone in case.restricted_zones if polygon_contains(point, zone.polygon)}
    return GoalChoice(point, index, float(distance[index]), zones, allowed,
                      bool(distance[index] <= GOAL_PROXY_M))


def _preferred_corridor(world, goal, start, start_cell):
    """Use the widest connected raster mask; relax near the fixed endpoints."""
    if not (goal.allowed[start_cell] and goal.allowed[goal.index]):
        return goal.allowed

    start_room = min(world.clearance[start_cell], world.obstacles.point_clearances(start))
    root_ramp = start_room + ENDPOINT_CLEARANCE_RAMP * np.linalg.norm(world.grid - start, axis=1)
    goal_ramp = (world.clearance[goal.index] + ENDPOINT_CLEARANCE_RAMP
                 * np.linalg.norm(world.grid - goal.point, axis=1))
    endpoint_margin = np.minimum(root_ramp, goal_ramp) - 0.006
    for level in COMFORT_LEVELS_M:
        mask = goal.allowed & (world.clearance >= np.minimum(level, endpoint_margin))
        labels, _ = ndimage.label(mask.reshape(world.size, world.size))
        labels = labels.ravel()
        if labels[start_cell] and labels[start_cell] == labels[goal.index]:
            return mask
    return goal.allowed


class SamplingGuide:
    """Clearance-weighted distance-to-go on cell centers, for sampling only."""

    def __init__(self, world, goal, start):
        size = world.size
        self.distance = np.full(len(world.grid), np.inf)
        mask = _preferred_corridor(world, goal, start, world.cell(start))
        active = np.flatnonzero(mask)
        self.pool = self.sorted_distance = self.sorted_cells = np.array([])
        if not mask[goal.index]:
            return

        ids = np.full(len(world.grid), -1, dtype=int)
        ids[active] = np.arange(len(active))
        grid = ids.reshape(size, size)
        src, dst = [], []
        for left, right in ((grid[:-1, :], grid[1:, :]), (grid[:, :-1], grid[:, 1:])):
            pair = (left >= 0) & (right >= 0)
            src.append(left[pair])
            dst.append(right[pair])
        src, dst = np.concatenate(src), np.concatenate(dst)
        room = np.minimum(world.clearance[active[src]], world.clearance[active[dst]])
        setback = np.maximum(0.0, 1.0 - room / COMFORT_CLEARANCE_M)
        weights = PROJECTION.resolution * (1.0 + COMFORT_COST_WEIGHT * setback ** 2)
        graph = sparse.csr_matrix((weights, (src, dst)), shape=(len(active), len(active)))
        costs = dijkstra(graph, directed=False, indices=int(ids[goal.index]))
        self.distance[active] = costs
        self.pool = active[np.isfinite(costs)]
        order = np.argsort(self.distance[self.pool], kind="stable")
        self.sorted_cells = self.pool[order]
        self.sorted_distance = self.distance[self.sorted_cells]

    def sample(self, world, frontier, progress, rng):
        lo = self.sorted_distance.searchsorted(progress - 0.80)
        hi = self.sorted_distance.searchsorted(progress + 0.15, side="right")
        if lo == hi:
            return rng.choice(self.pool)
        # Choose a random cell near the progressing branch. The other sample
        # modes still explore beyond this distance band and around dead ends.
        picks = self.sorted_cells[[rng.randrange(lo, hi) for _ in range(7)]]
        offsets = world.grid[picks] - frontier
        room = np.minimum(world.clearance[picks], COMFORT_CLEARANCE_M)
        return picks[np.argmin(np.linalg.norm(offsets, axis=1) - 0.50 * room)]


@dataclass
class PlanResult:
    record: PlanningRecord
    candidates: int
    kept: int
    path_edges: int
    goal_proxy_m: float


def plan(case, world, rules, rng, max_iterations):
    """Use a seeded RRT; do not make Habitat calls or manipulate a saved graph."""
    start_cell = world.cell(case.start_world)
    goal = choose_goal(case, world)
    guide = SamplingGuide(world, goal, np.asarray(case.start_world))
    record = PlanningRecord(case, goal.point, goal.zones, rules)

    tree = np.empty((max_iterations + 1, 2), dtype=float)
    tree[0] = case.start_world
    nodes = [record.root]
    parents = [None]
    incoming = [None]
    count = 0
    path = []
    best = 0
    progress = float(guide.distance[start_cell])
    examined = set()

    for _ in range(max_iterations):
        roll = rng.random()
        if goal.near_target and roll < GOAL_BIAS:
            sample = np.asarray(goal.point)
        else:
            if not guide.pool.size or roll < GOAL_BIAS + GLOBAL_BIAS:
                cell = rng.choice(world.samples)
            elif roll < GOAL_BIAS + GLOBAL_BIAS + COMPONENT_BIAS or not math.isfinite(progress):
                cell = rng.choice(guide.pool)
            else:
                cell = guide.sample(world, tree[best], progress, rng)
            jitter = 0.36 * PROJECTION.resolution
            sample = world.grid[cell] + (rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter))

        offsets = sample - tree[:len(nodes)]
        parent = int(np.argmin(np.sum(offsets * offsets, axis=1)))
        start = tree[parent]
        delta = offsets[parent]
        length = math.hypot(*delta)
        narrow = world.clearance[world.cell(start)] < 0.22
        step = SHORT_STEP_M if rng.random() < (0.45 if narrow else 0.23) else NOMINAL_STEP_M
        if length == 0:
            continue
        end = sample if length <= step else start + (step / length) * delta
        end_point = tuple(map(float, end))
        endpoint_is_goal = goal.near_target and end_point == goal.point
        # Repeated exact goal draws can propose an edge already evaluated.
        # Keep the original result, without running a duplicate evaluation.
        attempted = (parent, end_point)
        if attempted in examined:
            continue
        examined.add(attempted)
        end_node = record.goal if endpoint_is_goal else record.add_node(end_point)
        obstacle_clearance = world.obstacles.clearance(start, end_point)
        zones = [zone.id for zone in case.restricted_zones
                 if segment_intersects_polygon(start, end_point, zone.polygon)]
        people = [person.id for person in case.people
                  if segment_intersects_personal_space(start, end_point, person)]
        edge, accepted = record.evaluate_edge(nodes[parent], end_node, obstacle_clearance, zones, people)
        count += 1
        if not accepted:
            continue

        new_index = len(nodes)
        tree[new_index] = end
        nodes.append(end_node)
        parents.append(parent)
        incoming.append(edge)
        local_cost = guide.distance[world.cell(end_point)]
        if local_cost < progress:
            progress = float(local_cost)
            best = new_index
        if endpoint_is_goal:
            while new_index != 0:
                path.append(incoming[new_index])
                new_index = parents[new_index]
            path.reverse()
            record.mark_path(path)
            break

    return PlanResult(record, count, len(nodes) - 1, len(path), goal.proxy_m)
