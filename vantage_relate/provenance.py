"""Collapse GO annotation provenance: how many *independent* results back a set
of annotations, once derivation chains are followed.

Three annotations can look like three pieces of support and be one: an ISS
annotation names its source in With/From, and that source may itself be an ISS.
Following the chain to the observations at the end is the whole job.

Scope note: for ISS/ISO/ISA/ISM a With/From entity is resolved to annotations of
that entity for the SAME GO term, which is the normal semantics. A source
annotation on a different term is left unresolved rather than guessed at.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .gaf import Annotation

MAX_DEPTH = 8          # a chain longer than this is a curation problem
FAMILY_PREFIXES = ("PANTHER:", "INTERPRO:", "PFAM:", "TIGRFAMS:", "PIRSF:", "RFAM:")


@dataclass
class Source:
    """One thing the support ultimately rests on."""
    identity: str          # PMID, GO_REF, or an annotation key
    kind: str              # "publication" | "automated" | "family" | "assertion"
    via: int = 1           # how many annotations in the set reach it

    @property
    def is_primary(self) -> bool:
        return self.kind == "publication"


@dataclass
class Provenance:
    sources: dict[str, Source] = field(default_factory=dict)
    unresolved: int = 0            # derivation chains that went nowhere
    truncated: int = 0             # chains hitting MAX_DEPTH
    cycles: int = 0                # chains that looped
    classes: Counter = field(default_factory=Counter)
    annotations: int = 0

    @property
    def independent_primary_sources(self) -> int:
        return sum(1 for s in self.sources.values() if s.is_primary)

    @property
    def primary_publications(self) -> list[str]:
        return sorted(s.identity for s in self.sources.values() if s.is_primary)

    @property
    def collapse_ratio(self) -> float | None:
        """Supporting annotations per independent primary source.

        Above 1 means the apparent support is partly derivative; 5 annotations
        resolving to 1 publication gives 5.0.
        """
        n = self.independent_primary_sources
        if not n:
            return None
        return round(self.annotations / n, 2)

    def as_flags(self) -> dict:
        return {
            "supporting_annotations": self.annotations,
            "independent_primary_sources": self.independent_primary_sources,
            "provenance_collapse_ratio": self.collapse_ratio,
            "provenance_classes": dict(self.classes),
            "provenance_unresolved": self.unresolved,
            "primary_publications": self.primary_publications[:10],
        }


class ProvenanceIndex:
    """Lookup over a GAF, plus the derivation graph implied by With/From."""

    def __init__(self, annotations: Iterable[Annotation]):
        self.annotations: list[Annotation] = []
        self._by_entity_term: dict[tuple[str, str], list[Annotation]] = defaultdict(list)
        self._entity_for: dict[str, set[str]] = defaultdict(set)
        self._by_key: dict[str, Annotation] = {}

        for annotation in annotations:
            self.annotations.append(annotation)
            self._by_key[annotation.key] = annotation
            self._by_entity_term[(annotation.entity, annotation.go_id)].append(annotation)
            for identifier in annotation.identifiers():
                self._entity_for[identifier].add(annotation.entity)
                self._entity_for[identifier.upper()].add(annotation.entity)

    # -- lookup ------------------------------------------------------------

    def entities(self, identifier: str) -> set[str]:
        """Entity ids for a gene named by accession, symbol or synonym."""
        return (
            self._entity_for.get(identifier)
            or self._entity_for.get(identifier.upper())
            or set()
        )

    def for_gene_term(self, gene: str, go_id: str) -> list[Annotation]:
        out: list[Annotation] = []
        for entity in self.entities(gene) or {gene}:
            out.extend(self._by_entity_term.get((entity, go_id), []))
        return out

    # -- derivation --------------------------------------------------------

    def sources_of(self, annotation: Annotation) -> list[tuple[str, str]]:
        """-> [(kind, target)] for one annotation's With/From entries.

        kind is "annotation" when it resolves to annotations in this GAF,
        "family" for a protein-family or tree id, "unresolvable" otherwise.
        """
        out: list[tuple[str, str]] = []
        for raw in annotation.with_from:
            entry = raw.strip()
            if not entry:
                continue
            if entry.upper().startswith(FAMILY_PREFIXES):
                out.append(("family", entry))
                continue
            targets = self._by_entity_term.get((entry, annotation.go_id))
            if not targets:
                for entity in self.entities(entry):
                    targets = self._by_entity_term.get((entity, annotation.go_id))
                    if targets:
                        break
            if targets:
                out.append(("annotation", targets[0].key))
            else:
                out.append(("unresolvable", entry))
        return out

    def derivation_edges(self) -> list[tuple[str, str, str]]:
        """(annotation key, kind, target) for the whole index -- the
        DERIVED_FROM graph, ready to write to a store."""
        edges = []
        for annotation in self.annotations:
            if not annotation.inherits_support:
                continue
            for kind, target in self.sources_of(annotation):
                edges.append((annotation.key, kind, target))
        return edges

    # -- the question ------------------------------------------------------

    def resolve(self, annotations: Sequence[Annotation]) -> Provenance:
        """Follow every chain to what it ultimately rests on."""
        result = Provenance(annotations=len(annotations))

        def add(identity: str, kind: str) -> None:
            existing = result.sources.get(identity)
            if existing:
                existing.via += 1
            else:
                result.sources[identity] = Source(identity, kind)

        for annotation in annotations:
            result.classes[annotation.evidence_class] += 1
            seen: set[str] = set()
            self._walk(annotation, add, result, seen, depth=0)
        return result

    def _walk(self, annotation, add, result, seen, depth) -> None:
        if annotation.key in seen:
            result.cycles += 1
            return
        if depth > MAX_DEPTH:
            result.truncated += 1
            return
        seen.add(annotation.key)

        if annotation.is_observation:
            # The end of a chain: a result someone measured.
            pmids = annotation.pmids
            if pmids:
                for pmid in pmids:
                    add(pmid, "publication")
            else:
                # Experimental but with no citable reference; still distinct
                # evidence, so count it rather than dropping it silently.
                add(annotation.key, "publication")
            return

        if annotation.evidence_class in {"author", "curator"}:
            for pmid in annotation.pmids or (annotation.key,):
                add(pmid, "assertion")
            return

        if annotation.evidence_class == "no_data":
            return

        if not annotation.inherits_support:
            for reference in annotation.references or (annotation.key,):
                add(reference, "assertion")
            return

        # Derived: follow With/From.
        resolved = self.sources_of(annotation)
        if not resolved:
            for go_ref in annotation.go_refs:
                add(go_ref, "automated")
            if not annotation.go_refs:
                result.unresolved += 1
            return

        for kind, target in resolved:
            if kind == "annotation":
                parent = self._by_key.get(target)
                if parent is not None:
                    self._walk(parent, add, result, seen, depth + 1)
                else:
                    result.unresolved += 1
            elif kind == "family":
                add(target, "family")
            else:
                result.unresolved += 1


# ---------------------------------------------------------------------------
# stage-4 flags
# ---------------------------------------------------------------------------

def provenance_flags(
    index: ProvenanceIndex,
    supporting: Sequence[tuple[str, str]],
) -> dict:
    """Flags for one prediction.

    `supporting` is the (gene, term) pairs that make up its neighbourhood
    support -- typically each interaction partner already carrying the term.
    """
    annotations: list[Annotation] = []
    for gene, term in supporting:
        annotations.extend(index.for_gene_term(gene, term))
    if not annotations:
        return {
            "supporting_annotations": 0,
            "independent_primary_sources": 0,
            "provenance_collapse_ratio": None,
            "provenance_classes": {},
            "provenance_unresolved": 0,
            "primary_publications": [],
        }
    return index.resolve(annotations).as_flags()
