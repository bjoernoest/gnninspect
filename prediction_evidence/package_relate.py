"""Write predictions and their explanations into a Relate store.

The context comes from the training SNAPSHOT, never from a fresh Neo4j pull:
the model saw the snapshot, so an explanation has to reference that exact graph
state. Re-reading Neo4j would show edges that did not exist at training time and
quietly make the evidence wrong.

Every value is passed as a Cypher parameter. Labels and relationship types
cannot be parameterised, so they are checked against the snapshot's own schema
and backtick-quoted.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol, Sequence

from .evidence import EvidenceEdge, Prediction, edge_key

SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLUG = re.compile(r"[^a-z0-9]+")


def method_slug(method: str) -> str:
    """Short stable token for an explanation method, for use in an id."""
    return _SLUG.sub("_", str(method).lower()).strip("_") or "unknown"


class Connection(Protocol):
    """Whatever `relate.connect(...)` returns; narrowed to what is used here."""

    def execute(self, query: str, params: dict | None = ...) -> Any: ...


def q(ident: str, allowed: set[str] | None = None) -> str:
    """Backtick-quote a label or relationship type, refusing anything odd."""
    if allowed is not None and ident not in allowed:
        raise ValueError(
            f"{ident!r} is not in the snapshot schema {sorted(allowed)}; "
            f"labels and relationship types cannot be parameters, so only "
            f"names the snapshot declares are accepted"
        )
    if not SAFE_IDENT.match(ident):
        raise ValueError(f"unsafe identifier {ident!r}")
    return f"`{ident}`"


SCHEMA_STATEMENTS = [
    "CREATE CONSTRAINT prediction_id IF NOT EXISTS "
    "FOR (p:Prediction) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT edge_key IF NOT EXISTS "
    "FOR (e:Edge) REQUIRE e.key IS UNIQUE",
    "CREATE CONSTRAINT explanation_id IF NOT EXISTS "
    "FOR (x:Explanation) REQUIRE x.id IS UNIQUE",
]


class EvidenceWriter:
    """Builds the store. Hold one per package; it is not thread-safe."""

    def __init__(
        self,
        conn: Connection,
        *,
        node_labels: set[str],
        rel_types: set[str],
        key_properties: dict[str, str],
    ):
        self.conn = conn
        self.node_labels = set(node_labels)
        # Predicted edges keep their own relationship type and never merge into
        # a curated one, so both are allowed here but written separately.
        self.rel_types = set(rel_types)
        self.key_properties = dict(key_properties)
        self._written_nodes: set[tuple[str, str]] = set()
        self._written_edges: set[str] = set()
        self._written_papers: set[str] = set()

    # -- schema ------------------------------------------------------------

    def create_schema(self) -> None:
        for statement in SCHEMA_STATEMENTS:
            self.conn.execute(statement, {})

    # -- context -----------------------------------------------------------

    def write_node(self, label: str, key: str, properties: dict[str, Any]) -> None:
        """MERGE a real entity from the snapshot (a gene, a term)."""
        if (label, key) in self._written_nodes:
            return
        key_prop = self.key_properties.get(label)
        if not key_prop:
            raise ValueError(f"no key property declared for label {label!r}")
        statement = (
            f"MERGE (n:{q(label, self.node_labels)} {{{q(key_prop)}: $key}}) "
            f"SET n += $props"
        )
        self.conn.execute(statement, {"key": key, "props": _clean(properties)})
        self._written_nodes.add((label, key))

    def write_context_edge(
        self,
        rel_type: str,
        src_label: str,
        src_key: str,
        dst_label: str,
        dst_key: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """A real relationship from the snapshot, in its own type."""
        src_prop = self.key_properties[src_label]
        dst_prop = self.key_properties[dst_label]
        statement = (
            f"MATCH (a:{q(src_label, self.node_labels)} {{{q(src_prop)}: $src}}) "
            f"MATCH (b:{q(dst_label, self.node_labels)} {{{q(dst_prop)}: $dst}}) "
            f"MERGE (a)-[r:{q(rel_type, self.rel_types)}]->(b) "
            f"SET r += $props"
        )
        self.conn.execute(
            statement,
            {"src": src_key, "dst": dst_key, "props": _clean(properties or {})},
        )

    # -- evidence ----------------------------------------------------------

    def write_reified_edge(self, e: EvidenceEdge) -> None:
        """Relate has no relationship-to-relationship edges, so an explained
        edge becomes an (:Edge) node joined to its real endpoints."""
        if e.key in self._written_edges:
            return
        src_prop = self.key_properties[e.src_label]
        dst_prop = self.key_properties[e.dst_label]
        statement = (
            "MERGE (x:Edge {key: $key}) "
            "SET x.rel_type = $rel_type, x.src = $src, x.dst = $dst "
            "WITH x "
            f"MATCH (a:{q(e.src_label, self.node_labels)} {{{q(src_prop)}: $src}}) "
            f"MATCH (b:{q(e.dst_label, self.node_labels)} {{{q(dst_prop)}: $dst}}) "
            "MERGE (x)-[:FROM]->(a) "
            "MERGE (x)-[:TO]->(b)"
        )
        self.conn.execute(
            statement,
            {"key": e.key, "rel_type": e.rel_type, "src": e.src_key, "dst": e.dst_key},
        )
        self._written_edges.add(e.key)

    def write_prediction(self, p: Prediction) -> str:
        src_prop = self.key_properties[p.src_label]
        dst_prop = self.key_properties[p.dst_label]
        statement = (
            "MERGE (pred:Prediction {id: $id}) "
            "SET pred += $props "
            "WITH pred "
            f"MATCH (s:{q(p.src_label, self.node_labels)} {{{q(src_prop)}: $src}}) "
            f"MATCH (o:{q(p.dst_label, self.node_labels)} {{{q(dst_prop)}: $dst}}) "
            "MERGE (pred)-[:PREDICTS_SUBJECT]->(s) "
            "MERGE (pred)-[:PREDICTS_OBJECT]->(o)"
        )
        props = {
            "score": float(p.score),
            "model": p.model,
            "version": p.version,
            "rank": p.rank,
            "src_key": p.src_key,
            "dst_key": p.dst_key,
            **{f"flag_{k}": v for k, v in _clean(p.flags).items()},
        }
        self.conn.execute(
            statement,
            {"id": p.id, "props": _clean(props), "src": p.src_key, "dst": p.dst_key},
        )
        return p.id

    def write_explanation(self, p: Prediction) -> str | None:
        if p.explanation is None:
            return None
        x = p.explanation
        # The method is part of the id: a prediction can carry an explanation
        # from the model AND one from the literature, and they must not
        # overwrite each other's method, fidelity and sparsity.
        xid = f"x_{p.id[2:]}_{method_slug(x.method)}"
        self.conn.execute(
            "MERGE (x:Explanation {id: $id}) SET x += $props "
            "WITH x MATCH (pred:Prediction {id: $pred}) "
            "MERGE (pred)-[:EXPLAINED_BY]->(x)",
            {
                "id": xid,
                "pred": p.id,
                "props": _clean({
                    "method": x.method,
                    "fidelity": x.fidelity,
                    "sparsity": x.sparsity,
                    "threshold": x.threshold,
                    "candidate_edges": x.candidate_edges,
                    "kept_edges": len(x.evidence),
                    "hyperparameters": json.dumps(x.hyperparameters, sort_keys=True),
                }),
            },
        )
        for rank, e in enumerate(
            sorted(x.evidence, key=lambda e: -abs(float(e.weight))), start=1
        ):
            self.write_reified_edge(e)
            self.conn.execute(
                "MATCH (x:Explanation {id: $xid}) "
                "MATCH (e:Edge {key: $key}) "
                "MERGE (x)-[ev:EVIDENCE]->(e) "
                "SET ev.weight = $weight, ev.hop = $hop, ev.rank = $rank",
                {"xid": xid, "key": e.key, "weight": float(e.weight),
                 "hop": int(e.hop), "rank": rank},
            )
        return xid

    # -- annotation provenance ---------------------------------------------

    def write_annotation(self, annotation: Any) -> None:
        """One (:Annotation) node, carrying its evidence code and references."""
        self.conn.execute(
            "MERGE (a:Annotation {key: $key}) SET a += $props",
            {"key": annotation.key, "props": _clean({
                "entity": annotation.entity,
                "symbol": annotation.symbol,
                "go_id": annotation.go_id,
                "evidence": annotation.evidence,
                "evidence_class": annotation.evidence_class,
                "references": list(annotation.references),
                "is_observation": annotation.is_observation,
            })},
        )

    def write_derivation(self, source_key: str, kind: str, target: str) -> None:
        """An annotation inferred from something else.

        kind "annotation" joins two Annotation nodes; "family" and
        "unresolvable" point at a stub, so a chain that goes nowhere stays
        visible rather than looking like an absence of derivation.
        """
        if kind == "annotation":
            self.conn.execute(
                "MATCH (a:Annotation {key: $src}) "
                "MATCH (b:Annotation {key: $dst}) "
                "MERGE (a)-[:DERIVED_FROM]->(b)",
                {"src": source_key, "dst": target},
            )
        else:
            self.conn.execute(
                "MATCH (a:Annotation {key: $src}) "
                "MERGE (s:ProvenanceStub {id: $target}) SET s.kind = $kind "
                "MERGE (a)-[:DERIVED_FROM]->(s)",
                {"src": source_key, "target": target, "kind": kind},
            )

    # -- outside evidence ---------------------------------------------------

    def write_paper(self, paper: dict) -> None:
        """A publication the prediction may already be reported in."""
        reference = paper.get("reference")
        if not reference:
            return
        if reference in self._written_papers:
            return
        self.conn.execute(
            "MERGE (p:Paper {reference: $reference}) SET p += $props",
            {"reference": reference, "props": _clean({
                "title": paper.get("title", ""),
                "journal": paper.get("journal", ""),
                "year": paper.get("year", ""),
                "pmid": paper.get("pmid", ""),
                "doi": paper.get("doi", ""),
                "open_access": paper.get("open_access"),
                "cited_by": paper.get("cited_by"),
            })},
        )
        self._written_papers.add(reference)

    def link_paper(self, prediction_id: str, reference: str,
                   tier: str, rank: int) -> None:
        """Candidate, not confirmation: whether the paper reports the link is
        a judgement nobody has made yet at this point."""
        self.conn.execute(
            "MATCH (pred:Prediction {id: $pred}) "
            "MATCH (paper:Paper {reference: $reference}) "
            "MERGE (pred)-[c:LITERATURE_CANDIDATE]->(paper) "
            "SET c.tier = $tier, c.rank = $rank",
            {"pred": prediction_id, "reference": reference,
             "tier": tier, "rank": int(rank)},
        )

    # -- provenance --------------------------------------------------------

    def write_manifest(self, manifest: dict[str, Any],
                       source: str = "manifest") -> None:
        """One node per source that has written to this store.

        Evidence accumulates -- a model run, then literature, then provenance --
        so provenance is per source rather than one record for the file. Without
        it an added layer is indistinguishable from the original.
        """
        self.conn.execute(
            "MERGE (m:PackageManifest {id: $id}) SET m += $props",
            {"id": source, "props": _clean({
                **manifest,
                "source": source,
                "written_at": datetime.now(timezone.utc).isoformat(),
            })},
        )


def _clean(props: dict[str, Any]) -> dict[str, Any]:
    """Flatten to property-safe values; nested maps become JSON strings."""
    out: dict[str, Any] = {}
    for k, v in props.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            flat = [x for x in v if isinstance(x, (str, int, float, bool))]
            out[k] = flat if len(flat) == len(v) else json.dumps(list(v), default=str)
        else:
            out[k] = json.dumps(v, sort_keys=True, default=str)
    return out


def write_package(
    conn: Connection,
    predictions: Sequence[Prediction],
    *,
    node_labels: set[str],
    rel_types: set[str],
    key_properties: dict[str, str],
    node_properties: dict[tuple[str, str], dict] | None = None,
    context_edges: Iterable[tuple] = (),
    manifest: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Assemble one evidence package. Returns counts for the caller to log."""
    writer = EvidenceWriter(
        conn, node_labels=node_labels, rel_types=rel_types,
        key_properties=key_properties,
    )
    writer.create_schema()
    node_properties = node_properties or {}

    # Entities first: every later MATCH depends on them existing.
    needed: set[tuple[str, str]] = set()
    for p in predictions:
        needed.add((p.src_label, p.src_key))
        needed.add((p.dst_label, p.dst_key))
        for e in (p.explanation.evidence if p.explanation else []):
            needed.add((e.src_label, e.src_key))
            needed.add((e.dst_label, e.dst_key))
    for label, key in sorted(needed):
        writer.write_node(label, key, node_properties.get((label, key), {}))

    for rel_type, src_label, src_key, dst_label, dst_key, props in context_edges:
        writer.write_context_edge(
            rel_type, src_label, src_key, dst_label, dst_key, props
        )

    explained = 0
    for p in predictions:
        writer.write_prediction(p)
        if writer.write_explanation(p):
            explained += 1

    if manifest:
        writer.write_manifest(manifest, source=manifest.get("source", "manifest"))

    return {
        "nodes": len(writer._written_nodes),
        "reified_edges": len(writer._written_edges),
        "predictions": len(predictions),
        "explanations": explained,
    }


# ---------------------------------------------------------------------------
# layering more evidence onto an existing package
# ---------------------------------------------------------------------------

def add_evidence_source(
    conn: Connection,
    predictions: Sequence[Prediction],
    *,
    source: str,
    node_labels: set[str],
    rel_types: set[str],
    key_properties: dict[str, str],
    node_properties: dict[tuple[str, str], dict] | None = None,
    context_edges: Iterable[tuple] = (),
    manifest: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Attach another layer of evidence to predictions already in the store.

    The Prediction id is derived from (subject, object, model, version), so a
    prediction built from a different source resolves to the SAME node as long
    as those four match -- which is what makes layering work. Give each layer
    its own ``source`` name and its own explanation method; the Explanation id
    carries the method, so layers do not overwrite each other.

    Labels and relationship types new to this layer must be named here: the
    writer refuses anything outside the sets it is given, and that check is the
    only thing standing between a typo and a silently mislabelled edge.
    """
    writer = EvidenceWriter(
        conn, node_labels=node_labels, rel_types=rel_types,
        key_properties=key_properties,
    )
    # Constraints are IF NOT EXISTS, so this is safe to repeat and necessary
    # when a layer introduces Paper or another new label.
    writer.create_schema()
    node_properties = node_properties or {}

    needed: set[tuple[str, str]] = set()
    for p in predictions:
        needed.add((p.src_label, p.src_key))
        needed.add((p.dst_label, p.dst_key))
        for e in (p.explanation.evidence if p.explanation else []):
            needed.add((e.src_label, e.src_key))
            needed.add((e.dst_label, e.dst_key))
    for label, key in sorted(needed):
        writer.write_node(label, key, node_properties.get((label, key), {}))

    for rel_type, src_label, src_key, dst_label, dst_key, props in context_edges:
        writer.write_context_edge(rel_type, src_label, src_key,
                                  dst_label, dst_key, props)

    explained = 0
    for p in predictions:
        writer.write_prediction(p)
        if writer.write_explanation(p):
            explained += 1

    writer.write_manifest({**(manifest or {}), "layer": source}, source=source)
    return {
        "source": source,
        "nodes": len(writer._written_nodes),
        "reified_edges": len(writer._written_edges),
        "predictions": len(predictions),
        "explanations": explained,
    }


def write_literature(
    conn: Connection,
    findings: dict[str, dict],
    predictions: Sequence[Prediction],
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Attach Europe PMC candidates to predictions already in the store.

    ``findings`` is keyed by pair, as gnn_pipeline's literature step writes it:
    ``{f"{subject}\x1f{object}": finding.for_brief()}``, with ``papers`` added
    by ``Finding.papers()``.

    Nothing here says a paper reports the link -- the edge is
    LITERATURE_CANDIDATE and carries the tier it was found at. Deciding is a
    judgement, and the store should not pretend one has been made.
    """
    writer = EvidenceWriter(
        conn, node_labels={"Paper"}, rel_types=set(),
        key_properties={"Paper": "reference"},
    )
    writer.create_schema()

    linked = papers = 0
    for p in predictions:
        finding = findings.get(f"{p.src_key}\x1f{p.dst_key}")
        if not finding:
            continue
        # The status belongs on the prediction: "nothing found" is itself a
        # result, and a prediction with no Paper edges is otherwise
        # indistinguishable from one that was never checked.
        conn.execute(
            "MATCH (pred:Prediction {id: $id}) SET pred += $props",
            {"id": p.id, "props": _clean({
                "flag_literature_status": finding.get("status", "not_checked"),
                "flag_literature_hits": finding.get("hit_count", 0),
                "flag_literature_query": finding.get("query", ""),
            })},
        )
        for rank, paper in enumerate(finding.get("papers") or [], start=1):
            writer.write_paper(paper)
            writer.link_paper(p.id, paper.get("reference", ""),
                              finding.get("status", ""), rank)
            linked += 1
        papers = len(writer._written_papers)

    writer.write_manifest(
        {**(manifest or {}), "layer": "literature"}, source="literature"
    )
    return {"source": "literature", "papers": papers, "candidate_edges": linked}
