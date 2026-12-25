"""Versioned anatomical ontology and scheme operations.

There are three separate operations:

* **Aggregate:** a label in a coarser scheme from labels in a finer scheme, by a
  defined rule (default ``any_abnormal``). A finer scheme cannot be derived from
  a coarse label.
* **Project:** the score of a coarse unit is written to its sub-units; a sub-unit
  marked as an exception keeps its own score. Segment-level output is produced
  only this way and is marked as ``projected``.
* **Visibility:** which units are seen in which view; for a coarser scheme it is
  derived from its sub-units.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

from rwma.schema import ABNORMAL, MotionScore

__all__ = [
    "Ontology",
    "OntologyError",
    "Grouping",
    "AGGREGATIONS",
    "load_ontology",
    "aggregate_any_abnormal",
]

_SEVERITY = {
    MotionScore.HYPOKINETIC: 1,
    MotionScore.AKINETIC: 2,
    MotionScore.DYSKINETIC: 3,
}


class OntologyError(ValueError):
    """A scheme, mapping or derivation request is inconsistent with the ontology."""


@dataclass(frozen=True)
class Grouping:
    """Grouping from ``child`` to ``parent`` scheme (parent unit -> child units)."""

    child: str
    parent: str
    members: Mapping[str, tuple[str, ...]]

    def parent_of(self) -> dict[str, str]:
        return {c: p for p, cs in self.members.items() for c in cs}


# --------------------------------------------------------------------- rules
def aggregate_any_abnormal(
    children: list[MotionScore], min_coverage: float
) -> MotionScore:
    """Score of a parent unit from its child scores (``any_abnormal``).

    * If any child is abnormal, the parent is abnormal, with the grade of the worst
      child. An abnormal child of unknown grade makes the result
      ``ABNORMAL_UNGRADED`` unless the worst known grade is dyskinetic.
    * With no abnormal child: ``NORMAL`` if the fraction of normal children is at
      least ``min_coverage``.
    * Otherwise coverage is insufficient: ``NOT_EVALUABLE`` if every non-normal child
      is ``NOT_EVALUABLE``, else ``MISSING``.
    """
    abnormal = [s for s in children if s in ABNORMAL]
    if abnormal:
        graded = [s for s in abnormal if s in _SEVERITY]
        worst = max(graded, key=_SEVERITY.__getitem__) if graded else None
        if MotionScore.ABNORMAL_UNGRADED in abnormal and worst is not (
            MotionScore.DYSKINETIC
        ):
            return MotionScore.ABNORMAL_UNGRADED
        return worst
    if not children:
        return MotionScore.MISSING
    n_normal = sum(s is MotionScore.NORMAL for s in children)
    if n_normal and n_normal / len(children) >= min_coverage:
        return MotionScore.NORMAL
    rest = [s for s in children if s is not MotionScore.NORMAL]
    if all(s is MotionScore.NOT_EVALUABLE for s in rest):
        return MotionScore.NOT_EVALUABLE
    return MotionScore.MISSING


#: Versioned aggregation rules (config: ``anatomy.aggregation``).
AGGREGATIONS: dict[str, Callable[[list[MotionScore], float], MotionScore]] = {
    "any_abnormal": aggregate_any_abnormal,
}


# --------------------------------------------------------------------- ontology
class Ontology:
    """In-memory form of an ontology file."""

    def __init__(self, raw: dict, source: str, sha256: str) -> None:
        self.name = str(raw["name"])
        self.version = int(raw["version"])
        self.source = source
        self.sha256 = sha256
        self.units: dict[str, tuple[str, ...]] = {}
        self.unit_names: dict[str, dict[str, str]] = {}
        self.not_scored: dict[str, frozenset[str]] = {}
        for scheme, spec in raw["schemes"].items():
            names = {str(k): str(v) for k, v in spec["units"].items()}
            self.units[scheme] = tuple(names)
            self.unit_names[scheme] = names
            self.not_scored[scheme] = frozenset(
                str(u) for u in spec.get("not_scored", [])
            )

        self.groupings: dict[tuple[str, str], Grouping] = {}
        for g in raw.get("groupings", []):
            child, parent = str(g["from"]), str(g["to"])
            members = {str(p): tuple(str(c) for c in cs) for p, cs in g["map"].items()}
            self._check_grouping(child, parent, members)
            self.groupings[(child, parent)] = Grouping(child, parent, members)

        self._visibility: dict[str, dict[str, frozenset[str]]] = {}
        for scheme, views in raw.get("visibility", {}).items():
            self._require_scheme(scheme)
            table = {}
            for view, units in views.items():
                units = frozenset(str(u) for u in units)
                unknown = units - set(self.units[scheme])
                if unknown:
                    raise OntologyError(
                        f"visibility {scheme}/{view}: unknown units {sorted(unknown)}"
                    )
                table[str(view)] = units
            self._visibility[scheme] = table

    @property
    def id(self) -> str:
        return f"{self.name}@v{self.version}"

    # ---------------------------------------------------------------- checks
    def _require_scheme(self, scheme: str) -> None:
        if scheme not in self.units:
            raise OntologyError(
                f"no scheme {scheme!r} in {self.id}; defined: {sorted(self.units)}"
            )

    def _check_grouping(self, child: str, parent: str, members) -> None:
        self._require_scheme(child)
        self._require_scheme(parent)
        if set(members) != set(self.units[parent]):
            raise OntologyError(
                f"grouping {child}->{parent} must cover every {parent} unit"
            )
        seen: set[str] = set()
        for cs in members.values():
            for c in cs:
                if c not in self.units[child]:
                    raise OntologyError(
                        f"grouping {child}->{parent}: unknown unit {c!r}"
                    )
                if c in seen:
                    raise OntologyError(
                        f"grouping {child}->{parent}: {c!r} is in two parent units"
                    )
                seen.add(c)

    # ------------------------------------------------------------- derivability
    def path(self, src: str, dst: str) -> list[Grouping] | None:
        """Aggregation chain from scheme ``src`` to ``dst`` (empty list if the same)."""
        self._require_scheme(src)
        self._require_scheme(dst)
        if src == dst:
            return []
        queue: deque[tuple[str, list[Grouping]]] = deque([(src, [])])
        seen = {src}
        while queue:
            node, chain = queue.popleft()
            for (child, parent), g in sorted(self.groupings.items()):
                if child == node and parent not in seen:
                    if parent == dst:
                        return chain + [g]
                    seen.add(parent)
                    queue.append((parent, chain + [g]))
        return None

    def derivable(self, src: str, dst: str) -> bool:
        return self.path(src, dst) is not None

    def require_derivable(self, src: str, dst: str, what: str) -> list[Grouping]:
        chain = self.path(src, dst)
        if chain is None:
            raise OntologyError(
                f"{what}: scheme {dst!r} cannot be derived from scheme {src!r} in "
                f"{self.id} (a finer scheme is not derived from a coarse label; a finer "
                "view is produced only by projection)"
            )
        return chain

    # ---------------------------------------------------------------- aggregation
    def aggregate(
        self,
        values: Mapping[str, MotionScore],
        src: str,
        dst: str,
        rule: str = "any_abnormal",
        min_coverage: float = 1.0,
    ) -> dict[str, MotionScore]:
        """Scores in scheme ``dst`` from scores in scheme ``src``."""
        if rule not in AGGREGATIONS:
            raise OntologyError(
                f"unknown aggregation rule {rule!r}; defined: {sorted(AGGREGATIONS)}"
            )
        fn = AGGREGATIONS[rule]
        current = {u: values.get(u, MotionScore.MISSING) for u in self.units[src]}
        for u in self.not_scored[src]:
            current[u] = MotionScore.NOT_EVALUABLE
        for g in self.require_derivable(src, dst, "aggregation"):
            current = {
                p: fn([current[c] for c in cs], min_coverage)
                for p, cs in g.members.items()
            }
        return current

    # ---------------------------------------------------------------- projection
    def projection_map(self, fine: str, coarse: str) -> dict[str, str | None]:
        """Coarse unit that each unit of the fine scheme belongs to (None if none)."""
        chain = self.require_derivable(fine, coarse, "projection")
        out: dict[str, str | None] = {}
        for u in self.units[fine]:
            cur: str | None = u
            for g in chain:
                cur = g.parent_of().get(cur) if cur is not None else None
            out[u] = cur
        return out

    def project(
        self,
        coarse_values: Mapping[str, MotionScore],
        coarse: str,
        fine: str,
        exceptions: Mapping[str, MotionScore] | None = None,
    ) -> dict[str, tuple[MotionScore, bool]]:
        """Write coarse scores to the fine scheme: ``{unit: (score, projected)}``.

        A unit marked as an exception keeps its own score (``projected=False``); a unit
        that is not scored (e.g. apical cap) is ``NOT_EVALUABLE``; a unit that belongs to
        no coarse unit is ``MISSING``.
        """
        exceptions = exceptions or {}
        unknown = set(exceptions) - set(self.units[fine])
        if unknown:
            raise OntologyError(
                f"exception units not in scheme {fine}: {sorted(unknown)}"
            )
        out: dict[str, tuple[MotionScore, bool]] = {}
        for u, parent in self.projection_map(fine, coarse).items():
            if u in self.not_scored[fine]:
                out[u] = (MotionScore.NOT_EVALUABLE, False)
            elif u in exceptions:
                out[u] = (exceptions[u], False)
            elif parent is None:
                out[u] = (MotionScore.MISSING, False)
            else:
                out[u] = (coarse_values.get(parent, MotionScore.MISSING), True)
        return out

    # ---------------------------------------------------------------- visibility
    def visible_units(self, scheme: str, view: str) -> frozenset[str]:
        """Units of ``scheme`` that are seen in view ``view``."""
        self._require_scheme(scheme)
        if scheme in self._visibility:
            if view not in self._visibility[scheme]:
                raise OntologyError(
                    f"{self.id} has no visibility entry for view {view!r}"
                )
            return self._visibility[scheme][view]
        for base, table in sorted(self._visibility.items()):
            chain = self.path(base, scheme)
            if chain is None or view not in table:
                continue
            mapping = self.projection_map(base, scheme)
            return frozenset(mapping[u] for u in table[view] if mapping[u] is not None)
        raise OntologyError(
            f"visibility of scheme {scheme!r} in view {view!r} is not defined"
        )

    def views(self) -> list[str]:
        return sorted({v for table in self._visibility.values() for v in table})


def load_ontology(ref: str = "rwma-anatomy@v1") -> Ontology:
    """Load from an identifier such as ``rwma-anatomy@v1`` (package data) or a path."""
    if "@v" in ref and not ref.endswith((".yaml", ".yml")):
        name, version = ref.rsplit("@v", 1)
        data = resources.files("rwma.ontology").joinpath(f"{name}-v{version}.yaml")
        if not data.is_file():
            raise OntologyError(f"ontology {ref!r} is not in the rwma package")
        text, source = data.read_text(encoding="utf-8"), f"rwma.ontology/{data.name}"
    else:
        path = Path(ref)
        text, source = path.read_text(encoding="utf-8"), str(path)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    onto = Ontology(yaml.safe_load(text), source=source, sha256=sha)
    if "@v" in ref and not ref.endswith((".yaml", ".yml")) and onto.id != ref:
        raise OntologyError(f"{source} identifies itself as {onto.id}, expected {ref}")
    return onto
