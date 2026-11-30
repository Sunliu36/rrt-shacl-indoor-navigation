# Semantic Indoor Navigation with RRT and SHACL

This project builds a 2D map from a semantic point cloud and uses a rapidly exploring random tree (RRT) to find a route to a free stopping point near the requested object. The planner records each candidate segment's obstacle clearance, restricted-zone entry, and personal-space intersections in RDF. Only candidates that pass the SHACL rules enter the tree.

Course handout: [HW2 — A Robot Navigation Framework (PDF)](source/NTHU_HW2_A_Robot_Navigation_Framework.pdf).

## Set up the navigation workspace

This repository contains the planner and rules. To run a fresh clone, use the original Physical AI starter at commit `9ec6d2903f45a854e66b07c0d294186c96082488`. Copy `part1_planning/*.py` and `ontology/rules.ttl` into the corresponding locations under the starter's `hw2/` directory. The starter provides the Pixi configuration and lockfile, point cloud, test cases, ontology schema, and verifier. The full Drive working copy already contains these inputs.

## Plan and verify

Run the following from the full navigation workspace, with `pixi` installed and on `PATH`. Use a separate working copy if you need to preserve the archived outputs: the pipeline writes to `part1_output/` and `part2_output/`.

```sh
pixi install -e habitat
pixi run -e habitat smoke
# Fetch the scene only if replica_v1/apartment_0/habitat is missing.
pixi run -e habitat fetch-replica
pixi run -e habitat part1
pixi run -e habitat part2 --no-draw
```

In the saved local run, all ten scenarios passed the verifier's RDF structure, SHACL consistency, collision, and goal-arrival checks. Habitat reported zero collisions. Those checks do not independently verify restricted-zone and personal-space geometry.

## Keep local files out of Git

The ignore rules keep the starter inputs and verifier, Replica scene, virtual environment, generated maps and RDF records, and local reports out of commits. Check the upstream project and dataset permissions before redistributing any of those files.
