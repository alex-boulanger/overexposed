"""The versioned project format and its render graph."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

CATALOG = json.loads(files("overexposed_studio").joinpath("node_catalog.json").read_text(encoding="utf-8"))
Setting = StrictBool | StrictInt | StrictFloat | StrictStr


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Node(Model):
    id: str = Field(min_length=1, max_length=80)
    kind: str
    x: float = 0
    y: float = 0
    path: Path | None = None
    intensity: float | None = Field(None, ge=0, le=1)  # v1 datamosh parameter
    params: dict[str, Setting] = Field(default_factory=dict)

    def settings(self) -> dict[str, Setting]:
        specs = CATALOG[self.kind].get("settings", {})
        settings = {key: spec["default"] for key, spec in specs.items()}
        if self.kind == "datamosh" and self.intensity is not None:
            settings["intensity"] = self.intensity
        return {**settings, **self.params}

    @model_validator(mode="after")
    def validate_settings(self):
        definition = CATALOG.get(self.kind)
        if definition is None:
            raise ValueError(f"Unknown node type: {self.kind}.")
        specs = definition.get("settings", {})
        for key, value in self.params.items():
            spec = specs.get(key)
            if spec is None:
                raise ValueError(f"{definition['label']} has no {key} setting.")
            kind = spec["type"]
            if kind == "boolean":
                valid = isinstance(value, bool)
            elif kind == "choice":
                valid = isinstance(value, str) and value in spec["choices"]
            else:
                valid = (type(value) in (int, float) and spec["min"] <= value <= spec["max"]
                         and (kind == "number" or value == int(value)))
            if not valid:
                raise ValueError(f"Invalid {spec['label']} for {definition['label']}.")
            if kind == "integer":
                self.params[key] = int(value)
        return self


class Edge(Model):
    source: str
    output: str
    target: str
    input: str


class Project(Model):
    schema_version: Literal[1]
    seed: int = Field(ge=0, le=2**32 - 1, strict=True)
    nodes: list[Node] = Field(max_length=100)
    edges: list[Edge] = Field(max_length=200)

    def plan(self, node_id: str | None = None) -> tuple[list[Node], dict[tuple[str, str], tuple[str, str]]]:
        nodes = {node.id: node for node in self.nodes}
        if len(nodes) != len(self.nodes):
            raise ValueError("Node IDs must be unique.")
        for kind in ("source", "export") if node_id is None else ("source",):
            if sum(node.kind == kind for node in self.nodes) != 1:
                raise ValueError(f"Add exactly one {kind.title()} node.")

        ports: dict[tuple[str, str], tuple[str, str]] = {}
        for edge in self.edges:
            src, dst = nodes.get(edge.source), nodes.get(edge.target)
            if src is None or dst is None:
                raise ValueError("A connection references a missing node.")
            outgoing = CATALOG[src.kind]["outputs"].get(edge.output)
            incoming = CATALOG[dst.kind]["inputs"].get(edge.input)
            if outgoing is None or outgoing != incoming:
                raise ValueError(f"Incompatible connection to {dst.kind}.{edge.input}.")
            target = (dst.id, edge.input)
            if target in ports:
                raise ValueError(f"{dst.kind}.{edge.input} has more than one connection.")
            ports[target] = (src.id, edge.output)

        ordered: list[Node] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: Node) -> None:
            if node.id in visiting:
                raise ValueError("The graph contains a cycle.")
            if node.id in visited:
                return
            visiting.add(node.id)
            for name in CATALOG[node.kind]["inputs"]:
                if (upstream := ports.get((node.id, name))) is not None:
                    visit(nodes[upstream[0]])
            visiting.remove(node.id)
            visited.add(node.id)
            ordered.append(node)

        target = next(node for node in self.nodes if node.kind == "export") if node_id is None else nodes.get(node_id)
        if target is None:
            raise ValueError("Select an existing node to preview.")
        visit(target)
        render_order = ordered.copy()
        if node_id is None:
            for node in self.nodes:
                visit(node)
        for node in render_order:
            definition = CATALOG[node.kind]
            alternatives = definition.get("oneOfInputs", ())
            for name in definition["inputs"]:
                if name not in alternatives and name not in definition.get("optional", ()) and (node.id, name) not in ports:
                    raise ValueError(f"Connect {node.kind}.{name} before rendering.")
            if alternatives and sum((node.id, name) in ports for name in alternatives) != 1:
                ports_label = " or ".join(name.title() for name in alternatives)
                raise ValueError(f"Connect either {ports_label} to {definition['label']} before rendering.")
        active = {node.id for node in render_order}
        return render_order, {target: source for target, source in ports.items() if target[0] in active}


class Job(Model):
    project: Project
    mode: Literal["preview", "still", "export"]
    node_id: str | None = None
    start: float = Field(0, ge=0)
    duration: float = Field(3, gt=0, le=5)
    work: Path
    output: Path

    @model_validator(mode="after")
    def validate_target(self):
        if (self.mode == "still") != bool(self.node_id):
            raise ValueError("Select a node for a still preview.")
        return self
