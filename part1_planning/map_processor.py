import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
from scene import PROJECTION, load_scan, save_map, semantic_color, world_to_pixel


BODY_ENVELOPE_M = 1.60
FLOOR_NEIGHBORHOOD_M = 0.35
STRUCTURAL_ALIGNMENT_M = 0.10


def unsupported_overhead_structure(coords, colors):
    """Find high-only wall/door samples above a local 1.60 m envelope.

    Keep high points aligned with a lower wall or door, and keep points whose
    floor estimate is uncertain. Preserve the low door surfaces as obstacles
    and as evidence for selecting a goal near a door.
    """
    structural_rows = np.flatnonzero((colors == semantic_color("wall")).all(axis=1)
                                     | (colors == semantic_color("door")).all(axis=1))
    floor = coords[(colors == semantic_color("floor")).all(axis=1)]
    remove = np.zeros(len(coords), dtype=bool)
    if not len(structural_rows) or len(floor) < 8:
        return remove

    structure = coords[structural_rows]
    xz = structure[:, (0, 2)]
    floor_tree = cKDTree(floor[:, (0, 2)])
    distances, neighbors = floor_tree.query(xz, k=min(24, len(floor)),
                                             distance_upper_bound=FLOOR_NEIGHBORHOOD_M)
    known = np.isfinite(distances).sum(axis=1) >= 8
    floor_y = np.append(floor[:, 1], np.nan)  # cKDTree's missing index is len(floor).
    above = np.zeros(len(structure), dtype=bool)
    above[known] = (structure[known, 1] - np.nanmedian(floor_y[neighbors[known]], axis=1)
                    > BODY_ENVELOPE_M)
    low = known & ~above
    if not np.any(low) or not np.any(above):
        return remove

    alignment, _ = cKDTree(xz[low]).query(xz[above])
    remove[structural_rows[above]] = alignment > STRUCTURAL_ALIGNMENT_M
    return remove


def main():
    parser = argparse.ArgumentParser(
        description="Clean the scan into the one map all ten cases are planned on.")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder to write {paths.MAP_NAME} into "
                             f"(default: {paths.PART1_OUTPUT}).")
    parser.add_argument("--baseline-filter", action="store_true",
                        help="Keep overhead wall/door samples for comparison.")
    args = parser.parse_args()

    coords, colors = load_scan()
    scanned = len(coords)

    # This scan's padding is zero in both world coordinates and RGB.
    padding = (coords == 0).all(axis=1) & (colors == 0).all(axis=1)
    keep = ~padding
    # Match complete semantic colors; rug and door are navigation targets.
    for label in ("floor", "ceiling"):
        keep &= ~(colors == semantic_color(label)).all(axis=1)
    if not args.baseline_filter:
        keep &= ~unsupported_overhead_structure(coords, colors)
    coords, colors = coords[keep], colors[keep]

    # Y is vertical; the planner uses the fixed X/Z pixel projection.
    x_img, z_img = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)

    os.makedirs(args.part1_output, exist_ok=True)
    destination = os.path.join(args.part1_output, paths.MAP_NAME)
    save_map(destination, x_img, z_img, colors)
    print(f"kept {len(x_img)} of {scanned} points -> {destination}")


if __name__ == "__main__":
    main()
