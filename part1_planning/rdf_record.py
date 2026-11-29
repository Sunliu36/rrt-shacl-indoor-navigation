"""Record planning facts and use the declared SHACL policy to accept edges."""

import math
import os
import tempfile
from pathlib import Path
from typing import Iterable, Union
from urllib.parse import quote

import pyshacl
from rdflib import Graph, Literal, Namespace, RDF, SH, URIRef, XSD
from rdflib.plugins.serializers.turtle import TurtleSerializer
from rdflib.term import Node

from testcase import TestCase, WorldPoint


HW2 = Namespace("http://taica.course/hw2/ontology#")


def load_rules(path: Union[str, Path]) -> Graph:
    """Load the feasibility rules, not the separate structural constraints."""
    return Graph().parse(str(path), format="turtle")


def clearance_threshold(rules: Graph) -> float:
    """Read the single finite nonnegative double bound on the clearance shape."""
    shape = HW2.FeasibleEdgeShape
    if ((shape, RDF.type, SH.NodeShape) not in rules or
            (shape, SH.targetClass, HW2.Edge) not in rules):
        raise ValueError("The named feasibility shape must target hw2:Edge.")
    properties = [prop for prop in rules.objects(shape, SH.property)
                  if (prop, SH.path, HW2.obstacleClearance) in rules]
    if len(properties) != 1:
        raise ValueError("Expected one obstacle-clearance property shape.")
    bounds = list(rules.objects(properties[0], SH.minInclusive))
    if len(bounds) != 1 or not isinstance(bounds[0], Literal) or bounds[0].datatype != XSD.double:
        raise ValueError("Expected one xsd:double obstacle-clearance bound.")
    bound = bounds[0].toPython()
    if not isinstance(bound, float) or not math.isfinite(bound) or bound < 0:
        raise ValueError("Obstacle-clearance bound must be finite and nonnegative.")
    return bound


class _ExactTurtleSerializer(TurtleSerializer):
    def label(self, node: Node, position: int) -> str:
        # RDFLib's bare scientific notation rounds doubles to seven significant
        # digits. A typed literal retains the value checked by the planner.
        if isinstance(node, Literal) and node.datatype == XSD.double:
            return node.n3(self.store.namespace_manager)
        return super().label(node, position)


class PlanningRecord:
    """One independent RDF graph per test case, including rejected candidates."""

    def __init__(self, case: TestCase, goal: WorldPoint,
                 goal_zones: set[str], rules: Graph):
        clearance_threshold(rules)
        self.rules = rules
        self.graph = Graph()
        self._instances = Namespace(f"urn:hw2:record:{quote(case.id, safe='')}#")
        self.graph.bind("hw2", HW2)
        self.graph.bind("run", self._instances)
        self.graph.bind("xsd", XSD)

        zone_ids = [zone.id for zone in case.restricted_zones]
        person_ids = [person.id for person in case.people]
        region_ids = zone_ids + person_ids
        if (len(set(region_ids)) != len(region_ids) or
                any(not name or "#" in name or "/" in name for name in region_ids)):
            raise ValueError("Region ids must be unique nonempty IRI local names.")
        if not goal_zones <= set(zone_ids):
            raise ValueError("Goal zones must be restricted zones of this case.")
        self._zones = {zone_id: self._instances[zone_id] for zone_id in zone_ids}
        self._people = {person_id: self._instances[person_id] for person_id in person_ids}
        self._issued = set(region_ids)
        self._counters: dict[str, int] = {}

        run = self._next_id("run")
        self.root = self.add_node(case.start_world)
        self.goal = self.add_node(goal)
        self.graph.add((run, RDF.type, HW2.PlanningRun))
        self.graph.add((run, HW2.goalObject, Literal(case.goal_object, datatype=XSD.string)))
        self.graph.add((run, HW2.hasRootNode, self.root))
        self.graph.add((run, HW2.hasGoalNode, self.goal))
        for zone_id, zone in self._zones.items():
            self.graph.add((zone, RDF.type, HW2.RestrictedZone))
            self.graph.add((zone, HW2.containsGoal,
                            Literal(zone_id in goal_zones, datatype=XSD.boolean)))
        for person in self._people.values():
            self.graph.add((person, RDF.type, HW2.PersonalSpace))

    def _next_id(self, prefix: str) -> URIRef:
        number = self._counters.get(prefix, 0) + 1
        while f"{prefix}_{number}" in self._issued:
            number += 1
        self._counters[prefix] = number
        name = f"{prefix}_{number}"
        self._issued.add(name)
        return self._instances[name]

    def add_node(self, point: WorldPoint) -> URIRef:
        x, z = (float(value) for value in point)
        if not (math.isfinite(x) and math.isfinite(z)):
            raise ValueError("Node coordinates must be finite world metres.")
        node = self._next_id("node")
        self.graph.add((node, RDF.type, HW2.Node))
        self.graph.add((node, HW2.worldX, Literal(x, datatype=XSD.double)))
        self.graph.add((node, HW2.worldZ, Literal(z, datatype=XSD.double)))
        return node

    def evaluate_edge(self, start: URIRef, end: URIRef, clearance: float,
                      zone_ids: Iterable[str], person_ids: Iterable[str]) -> tuple[URIRef, bool]:
        """Record one candidate and identify it as a tree edge only if it conforms."""
        if any((node, RDF.type, HW2.Node) not in self.graph for node in (start, end)):
            raise ValueError("An edge must connect two nodes in this planning record.")
        value = float(clearance)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Obstacle clearance must be finite and nonnegative.")
        zones = tuple(self._zones[zone_id] for zone_id in zone_ids)
        people = tuple(self._people[person_id] for person_id in person_ids)
        edge = self._next_id("edge")
        facts = [
            (edge, RDF.type, HW2.Edge),
            (edge, HW2.hasStartNode, start),
            (edge, HW2.hasEndNode, end),
            (edge, HW2.obstacleClearance, Literal(value, datatype=XSD.double)),
        ]
        facts.extend((edge, HW2.entersRestrictedZone, zone) for zone in zones)
        facts.extend((edge, HW2.entersPersonalSpace, person) for person in people)

        # Each candidate sees exactly the same facts it has in the full record;
        # earlier rejected edges would otherwise make the whole graph fail.
        candidate = Graph(bind_namespaces="none")
        for fact in facts:
            self.graph.add(fact)
            candidate.add(fact)
        for resource in (start, end, *zones, *people):
            for fact in self.graph.triples((resource, None, None)):
                candidate.add(fact)
        conforms, _, _ = pyshacl.validate(candidate, shacl_graph=self.rules)
        if conforms:
            self.graph.add((edge, RDF.type, HW2.RRTTreeEdge))
        return edge, conforms

    def mark_path(self, ordered_edges: Iterable[URIRef]) -> None:
        """Mark an existing root-to-goal chain of accepted edges as the final path."""
        edges = tuple(ordered_edges)
        if not edges:
            return
        marked = set(self.graph.subjects(RDF.type, HW2.PathEdge))
        if marked and marked != set(edges):
            raise ValueError("A different final path was already marked.")
        current = self.root
        visited = {current}
        for edge in edges:
            if (edge, RDF.type, HW2.RRTTreeEdge) not in self.graph:
                raise ValueError(f"Final path cannot include rejected edge {edge}.")
            if self.graph.value(edge, HW2.hasStartNode) != current:
                raise ValueError("Final path edges must connect in order from the root.")
            current = self.graph.value(edge, HW2.hasEndNode)
            if current in visited:
                raise ValueError("Final path must not revisit a node.")
            visited.add(current)
        if current != self.goal:
            raise ValueError("Final path must terminate at the selected goal node.")
        for edge in edges:
            self.graph.add((edge, RDF.type, HW2.PathEdge))

    def write(self, path: Union[str, Path]) -> None:
        """Replace the record only after complete serialization to a sibling file."""
        destination = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent,
                                             prefix=f".{destination.name}.", suffix=".tmp",
                                             delete=False) as stream:
                temporary = Path(stream.name)
                _ExactTurtleSerializer(self.graph).serialize(stream, encoding="utf-8")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
