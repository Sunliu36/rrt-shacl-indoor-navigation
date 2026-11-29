import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
import scene
from rdf_record import clearance_threshold, load_rules
from rrt_planner import PlanningMap, plan
from testcase import select_cases


def main():
    parser = argparse.ArgumentParser(
        description="Plan each test case under the rules, and record every "
                    "candidate the search considered.")
    parser.add_argument("--case", default=None,
                        help="Test case id to plan (default: every case).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seeds each case's sampler, so a run can be repeated "
                             "(default: 0).")
    parser.add_argument("--max-iterations", type=int, default=2000,
                        help="Maximum number of RRT draws per case (default: 2000).")
    parser.add_argument("--rules", default=paths.ONTOLOGY_RULES,
                        help=f"SHACL feasibility shapes (default: {paths.ONTOLOGY_RULES}).")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder holding {paths.MAP_NAME}, and where each case's "
                             f"{paths.RECORD_NAME} is written "
                             f"(default: {paths.PART1_OUTPUT}).")
    args = parser.parse_args()
    if args.max_iterations < 1:
        parser.error("--max-iterations must be positive")

    map_path = os.path.join(args.part1_output, paths.MAP_NAME)
    if not os.path.exists(map_path):
        print(f"{map_path} not found -- run process-map first.")
        sys.exit(1)

    rules = load_rules(args.rules)
    planning_map = PlanningMap(scene.load_map(map_path), scene.load_scan(),
                               clearance_threshold(rules))
    for case in select_cases(paths.TESTCASES, args.case):
        # Seeded per case, so planning one case alone repeats the batch exactly.
        rng = random.Random(f"{args.seed}:{case.id}")
        os.makedirs(os.path.join(args.part1_output, case.id), exist_ok=True)
        record_path = os.path.join(args.part1_output, case.id, paths.RECORD_NAME)
        result = plan(case, planning_map, rules, rng, args.max_iterations)
        result.record.write(record_path)
        route = f"{result.path_edges} path edges" if result.path_edges else "no path found"
        print(f"{case.id}: {result.candidates} candidates, {result.kept} kept, {route}; "
              f"goal is {result.goal_proxy_m:.2f} m from a mapped {case.goal_object} "
              f"sample -> {record_path}", flush=True)


if __name__ == "__main__":
    main()
