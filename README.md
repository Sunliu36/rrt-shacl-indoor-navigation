# Physical AI HW2: Robot Navigation

This repository tracks the HW2 planner implementation and its SHACL rules. The planner builds a 2D map from a semantic point cloud, uses an RRT to propose and validate candidate edges, and writes the evaluated edges and final route to RDF.

## Set up the course workspace

This is an overlay, not a standalone distribution. For a fresh Git clone, first obtain the official course starter at commit `9ec6d2903f45a854e66b07c0d294186c96082488`. Copy the tracked `part1_planning/*.py` and `ontology/rules.ttl` into the corresponding locations in a working copy of the starter's `hw2/` folder. The starter provides the Pixi configuration and lockfile, point cloud, test cases, ontology schema, and verifier. The full Drive working copy already contains these inputs.

## Plan and verify

Run the following from the full HW2 working directory, with `pixi` installed and on `PATH`. Use a separate working copy if you need to preserve the archived outputs: the pipeline writes to `part1_output/` and `part2_output/`.

```sh
pixi install -e habitat
pixi run -e habitat smoke
# Fetch the scene only if replica_v1/apartment_0/habitat is missing.
pixi run -e habitat fetch-replica
pixi run -e habitat part1
pixi run -e habitat part2 --no-draw
```

The saved local run passed the four public checks for all ten test cases. The final grader independently checks restricted-zone and personal-space geometry.

## Keep local files out of Git

The ignore rules keep the course starter inputs and verifier, Replica scene, virtual environment, maps and RDF outputs, report, and submission archive out of commits. The submission ZIP is maintained separately from this Git workspace. Use a private GitHub repository for coursework and check course and dataset permissions before sharing it more widely.
