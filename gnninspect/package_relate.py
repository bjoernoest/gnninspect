"""Write predictions and their explanations into a Relate store.

The context comes from the training SNAPSHOT, never from a fresh Neo4j pull:
the model saw the snapshot, so an explanation has to reference that exact graph
state. Re-reading Neo4j would show edges that did not exist at training time and
quietly make the evidence wrong.

Every value is passed as a Cypher parameter. Labels and relationship types
cannot be parameterised, so they are checked against the snapshot's own schema
and backtick-quoted.

Writes are batched: rows of the same shape go into one `UNWIND` statement
rather than one statement each. A package of a few thousand predictions is
otherwise dominated by statement overhead rather than by the work.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol, Sequence

from .evidence import SCHEMA_VERSION, EvidenceEdge, Prediction, edge_key

SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLUG = re.compile(r"[^a-z0-9]+")

#: Rows per UNWIND statement. Large enough that statement overhead stops
#: mattering, small enough that one statement's parameters stay bounded.
BATCH_SIZE = 500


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


def _chunks(rows: Sequence[dict], size: int = BATCH_SIZE):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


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

    def _run(self, statement: str, rows: Sequence[dict]) -> None:
        """One statement per chunk of rows, each row a map the query UNWINDs."""
        for chunk in _chunks(rows):
            self.conn.execute(statement, {"rows": list(chunk)})

    def _key_prop(self, label: str) -> str:
        key_prop = self.key_properties.get(label)
        if not key_prop:
            raise ValueError(f"no key property declared for label {label!r}")
        return key_prop

    # -- context -----------------------------------------------------------

    def write_nodes(self, label: str, items: Sequence[tuple[str, dict]]) -> None:
        """MERGE real entities from the snapshot (genes, terms) in one batch.

        Keys already written in this writer's lifetime are skipped, so a
        package that names the same gene in fifty explanations still writes it
        once.
        """
        key_prop = self._key_prop(label)
        rows = []
        for key, properties in items:
            if (label, key) in self._written_nodes:
                continue
            rows.append({"key": key, "props": _clean(properties or {})})
            self._written_nodes.add((label, key))
        if not rows:
            return
        self._run(
            f"UNWIND $rows AS row "
            f"MERGE (n:{q(label, self.node_labels)} {{{q(key_prop)}: row.key}}) "
            f"SET n += row.props",
            rows,
        )

    def write_node(self, label: str, key: str, properties: dict[str, Any]) -> None:
        """One entity. Prefer `write_nodes` when you have more than a few."""
        self.write_nodes(label, [(key, properties)])

    def write_context_edges(self, edges: Iterable[tuple]) -> None:
        """Real relationships from the snapshot, each in its own type.

        Takes the same six-tuples as ``write_package``'s ``context_edges``
        and groups them by (type, source label, target label), which is as far
        as one statement can go: the labels and the type are part of the query
        text, not parameters.
        """
        grouped: dict[tuple[str, str, str], list[dict]] = {}
        for rel_type, src_label, src_key, dst_label, dst_key, props in edges:
            grouped.setdefault((rel_type, src_label, dst_label), []).append(
                {"src": src_key, "dst": dst_key, "props": _clean(props or {})}
            )
        for (rel_type, src_label, dst_label), rows in grouped.items():
            src_prop = self._key_prop(src_label)
            dst_prop = self._key_prop(dst_label)
            self._run(
                f"UNWIND $rows AS row "
                f"MATCH (a:{q(src_label, self.node_labels)} "
                f"{{{q(src_prop)}: row.src}}) "
                f"MATCH (b:{q(dst_label, self.node_labels)} "
                f"{{{q(dst_prop)}: row.dst}}) "
                f"MERGE (a)-[r:{q(rel_type, self.rel_types)}]->(b) "
                f"SET r += row.props",
                rows,
            )

    def write_context_edge(
        self,
        rel_type: str,
        src_label: str,
        src_key: str,
        dst_label: str,
        dst_key: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """One relationship. Prefer `write_context_edges` in bulk."""
        self.write_context_edges(
            [(rel_type, src_label, src_key, dst_label, dst_key, properties or {})]
        )

    # -- evidence ----------------------------------------------------------

    def write_reified_edges(self, evidence: Iterable[EvidenceEdge]) -> None:
        """Relate has no relationship-to-relationship edges, so an explained
        edge becomes an (:Edge) node joined to its real endpoints."""
        grouped: dict[tuple[str, str], list[dict]] = {}
        for e in evidence:
            if e.key in self._written_edges:
                continue
            self._written_edges.add(e.key)
            grouped.setdefault((e.src_label, e.dst_label), []).append({
                "key": e.key, "rel_type": e.rel_type,
                "src": e.src_key, "dst": e.dst_key,
            })
        for (src_label, dst_label), rows in grouped.items():
            src_prop = self._key_prop(src_label)
            dst_prop = self._key_prop(dst_label)
            self._run(
                "UNWIND $rows AS row "
                "MERGE (x:Edge {key: row.key}) "
                "SET x.rel_type = row.rel_type, x.src = row.src, x.dst = row.dst "
                "WITH x, row "
                f"MATCH (a:{q(src_label, self.node_labels)} "
                f"{{{q(src_prop)}: row.src}}) "
                f"MATCH (b:{q(dst_label, self.node_labels)} "
                f"{{{q(dst_prop)}: row.dst}}) "
                "MERGE (x)-[:FROM]->(a) "
                "MERGE (x)-[:TO]->(b)",
                rows,
            )

    def write_reified_edge(self, e: EvidenceEdge) -> None:
        """One explained edge. Prefer `write_reified_edges` in bulk."""
        self.write_reified_edges([e])

    @staticmethod
    def _prediction_row(p: Prediction) -> dict:
        props = {
            "score": float(p.score),
            "model": p.model,
            "version": p.version,
            "rank": p.rank,
            "src_key": p.src_key,
            "dst_key": p.dst_key,
            **{f"flag_{k}": v for k, v in _clean(p.flags).items()},
        }
        return {"id": p.id, "props": _clean(props),
                "src": p.src_key, "dst": p.dst_key}

    def write_predictions(self, predictions: Sequence[Prediction]) -> None:
        """MERGE predictions and join them to their subject and object."""
        grouped: dict[tuple[str, str], list[dict]] = {}
        for p in predictions:
            grouped.setdefault((p.src_label, p.dst_label), []).append(
                self._prediction_row(p)
            )
        for (src_label, dst_label), rows in grouped.items():
            src_prop = self._key_prop(src_label)
            dst_prop = self._key_prop(dst_label)
            self._run(
                "UNWIND $rows AS row "
                "MERGE (pred:Prediction {id: row.id}) "
                "SET pred += row.props "
                "WITH pred, row "
                f"MATCH (s:{q(src_label, self.node_labels)} "
                f"{{{q(src_prop)}: row.src}}) "
                f"MATCH (o:{q(dst_label, self.node_labels)} "
                f"{{{q(dst_prop)}: row.dst}}) "
                "MERGE (pred)-[:PREDICTS_SUBJECT]->(s) "
                "MERGE (pred)-[:PREDICTS_OBJECT]->(o)",
                rows,
            )

    def write_prediction(self, p: Prediction) -> str:
        """One prediction. Prefer `write_predictions` in bulk."""
        self.write_predictions([p])
        return p.id

    @staticmethod
    def explanation_id(p: Prediction) -> str | None:
        """The id an explanation of this prediction gets.

        The method is part of it: a prediction can carry an explanation from
        the model AND one from the literature, and they must not overwrite
        each other's method, fidelity and sparsity.
        """
        if p.explanation is None:
            return None
        return f"x_{p.id[2:]}_{method_slug(p.explanation.method)}"

    def write_explanations(self, predictions: Sequence[Prediction]) -> list[str]:
        """Explanations, their reified edges and the EVIDENCE links.

        Returns the ids written. Evidence keeps its rank, which is assigned per
        explanation by descending absolute weight, so batching does not change
        the order a reader sees.
        """
        explanation_rows: list[dict] = []
        evidence_rows: list[dict] = []
        all_evidence: list[EvidenceEdge] = []
        written: list[str] = []

        for p in predictions:
            xid = self.explanation_id(p)
            if xid is None:
                continue
            x = p.explanation
            written.append(xid)
            explanation_rows.append({"id": xid, "pred": p.id, "props": _clean({
                "method": x.method,
                "fidelity": x.fidelity,
                "sparsity": x.sparsity,
                "threshold": x.threshold,
                "candidate_edges": x.candidate_edges,
                "kept_edges": len(x.evidence),
                "hyperparameters": json.dumps(x.hyperparameters, sort_keys=True),
            })})
            for rank, e in enumerate(
                sorted(x.evidence, key=lambda e: -abs(float(e.weight))), start=1
            ):
                all_evidence.append(e)
                evidence_rows.append({
                    "xid": xid, "key": e.key, "weight": float(e.weight),
                    "hop": int(e.hop), "rank": rank,
                })

        if explanation_rows:
            self._run(
                "UNWIND $rows AS row "
                "MERGE (x:Explanation {id: row.id}) "
                "SET x += row.props "
                "WITH x, row "
                "MATCH (pred:Prediction {id: row.pred}) "
                "MERGE (pred)-[:EXPLAINED_BY]->(x)",
                explanation_rows,
            )
        # The edges must exist before the EVIDENCE links MATCH them.
        self.write_reified_edges(all_evidence)
        if evidence_rows:
            self._run(
                "UNWIND $rows AS row "
                "MATCH (x:Explanation {id: row.xid}) "
                "MATCH (e:Edge {key: row.key}) "
                "MERGE (x)-[ev:EVIDENCE]->(e) "
                "SET ev.weight = row.weight, ev.hop = row.hop, ev.rank = row.rank",
                evidence_rows,
            )
        return written

    def write_explanation(self, p: Prediction) -> str | None:
        """One explanation. Prefer `write_explanations` in bulk."""
        written = self.write_explanations([p])
        return written[0] if written else None

    # -- annotation provenance ---------------------------------------------

    def write_annotations(self, annotations: Iterable[Any]) -> None:
        """(:Annotation) nodes, each carrying its evidence code and references."""
        rows = [{"key": a.key, "props": _clean({
            "entity": a.entity,
            "symbol": a.symbol,
            "go_id": a.go_id,
            "evidence": a.evidence,
            "evidence_class": a.evidence_class,
            "references": list(a.references),
            "is_observation": a.is_observation,
        })} for a in annotations]
        if rows:
            self._run(
                "UNWIND $rows AS row "
                "MERGE (a:Annotation {key: row.key}) SET a += row.props",
                rows,
            )

    def write_annotation(self, annotation: Any) -> None:
        """One annotation. Prefer `write_annotations` in bulk."""
        self.write_annotations([annotation])

    def write_derivations(self, derivations: Iterable[tuple[str, str, str]]) -> None:
        """Annotations inferred from something else, as (source, kind, target).

        kind "annotation" joins two Annotation nodes; "family" and
        "unresolvable" point at a stub, so a chain that goes nowhere stays
        visible rather than looking like an absence of derivation.
        """
        resolved: list[dict] = []
        stubs: list[dict] = []
        for source_key, kind, target in derivations:
            if kind == "annotation":
                resolved.append({"src": source_key, "dst": target})
            else:
                stubs.append({"src": source_key, "target": target, "kind": kind})
        if resolved:
            self._run(
                "UNWIND $rows AS row "
                "MATCH (a:Annotation {key: row.src}) "
                "MATCH (b:Annotation {key: row.dst}) "
                "MERGE (a)-[:DERIVED_FROM]->(b)",
                resolved,
            )
        if stubs:
            self._run(
                "UNWIND $rows AS row "
                "MATCH (a:Annotation {key: row.src}) "
                "MERGE (s:ProvenanceStub {id: row.target}) SET s.kind = row.kind "
                "MERGE (a)-[:DERIVED_FROM]->(s)",
                stubs,
            )

    def write_derivation(self, source_key: str, kind: str, target: str) -> None:
        """One derivation. Prefer `write_derivations` in bulk."""
        self.write_derivations([(source_key, kind, target)])

    # -- outside evidence ---------------------------------------------------

    def write_papers(self, papers: Iterable[dict]) -> None:
        """Publications the predictions may already be reported in."""
        rows = []
        for paper in papers:
            reference = paper.get("reference")
            if not reference or reference in self._written_papers:
                continue
            self._written_papers.add(reference)
            rows.append({"reference": reference, "props": _clean({
                "title": paper.get("title", ""),
                "journal": paper.get("journal", ""),
                "year": paper.get("year", ""),
                "pmid": paper.get("pmid", ""),
                "doi": paper.get("doi", ""),
                "open_access": paper.get("open_access"),
                "cited_by": paper.get("cited_by"),
            })})
        if rows:
            self._run(
                "UNWIND $rows AS row "
                "MERGE (p:Paper {reference: row.reference}) SET p += row.props",
                rows,
            )

    def write_paper(self, paper: dict) -> None:
        """One paper. Prefer `write_papers` in bulk."""
        self.write_papers([paper])

    def link_papers(self, links: Iterable[tuple[str, str, str, int]]) -> None:
        """Candidate, not confirmation: whether the paper reports the link is
        a judgement nobody has made yet at this point.

        Each link is (prediction id, paper reference, tier, rank).
        """
        rows = [{"pred": pred, "reference": reference,
                 "tier": tier, "rank": int(rank)}
                for pred, reference, tier, rank in links]
        if rows:
            self._run(
                "UNWIND $rows AS row "
                "MATCH (pred:Prediction {id: row.pred}) "
                "MATCH (paper:Paper {reference: row.reference}) "
                "MERGE (pred)-[c:LITERATURE_CANDIDATE]->(paper) "
                "SET c.tier = row.tier, c.rank = row.rank",
                rows,
            )

    def link_paper(self, prediction_id: str, reference: str,
                   tier: str, rank: int) -> None:
        """One candidate link. Prefer `link_papers` in bulk."""
        self.link_papers([(prediction_id, reference, tier, rank)])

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
                # Stamped by the writer, not taken from the caller: it states
                # what this code wrote, which is the one thing a caller is not
                # in a position to promise.
                "schema": SCHEMA_VERSION,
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


class _Transaction:
    """One transaction around a package write, where the driver has them.

    Relate commits each statement on its own by default, which for a package of
    any size costs more than the writing. A `Protocol`-shaped connection (and
    the fakes in the tests) may have no transactions at all, so this degrades
    to doing nothing rather than refusing to write.
    """

    def __init__(self, conn: Any):
        self.conn = conn
        self.active = False

    def __enter__(self):
        begin = getattr(self.conn, "begin", None)
        if callable(begin) and callable(getattr(self.conn, "commit", None)):
            try:
                begin()
                self.active = True
            except Exception:
                self.active = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.active:
            return False
        if exc_type is None:
            self.conn.commit()
        else:
            rollback = getattr(self.conn, "rollback", None)
            if callable(rollback):
                rollback()
        return False


def _entities(predictions: Sequence[Prediction]) -> dict[str, list[str]]:
    """Every (label, key) the predictions and their evidence name, by label.

    Insertion-ordered, so a package written twice writes its nodes in the same
    order.
    """
    by_label: dict[str, dict[str, None]] = {}
    for p in predictions:
        for label, key in ((p.src_label, p.src_key), (p.dst_label, p.dst_key)):
            by_label.setdefault(label, {})[key] = None
        for e in (p.explanation.evidence if p.explanation else []):
            for label, key in ((e.src_label, e.src_key), (e.dst_label, e.dst_key)):
                by_label.setdefault(label, {})[key] = None
    return {label: list(keys) for label, keys in by_label.items()}


def _write_entities(
    writer: EvidenceWriter,
    predictions: Sequence[Prediction],
    node_properties: dict[tuple[str, str], dict] | None,
) -> None:
    node_properties = node_properties or {}
    for label, keys in sorted(_entities(predictions).items()):
        writer.write_nodes(
            label, [(key, node_properties.get((label, key), {})) for key in keys]
        )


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
    # Constraints are declared outside the transaction: a schema change inside
    # one is not something every store allows.
    writer.create_schema()

    with _Transaction(conn):
        # Entities first: every later MATCH depends on them existing.
        _write_entities(writer, predictions, node_properties)
        writer.write_context_edges(context_edges)
        writer.write_predictions(predictions)
        explained = len(writer.write_explanations(predictions))

        if manifest:
            # The schema definition travels with the package. Without it a
            # store cannot say which property holds a label's key, so it
            # cannot be exported to another encoding and read back without
            # someone guessing -- and a format whose round trip needs a guess
            # is not really a format.
            writer.write_manifest(
                {
                    **manifest,
                    "schema_definition": json.dumps({
                        "node_labels": sorted(node_labels),
                        "rel_types": sorted(rel_types),
                        "key_properties": dict(key_properties),
                    }, sort_keys=True),
                },
                source=manifest.get("source", "manifest"),
            )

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

    with _Transaction(conn):
        _write_entities(writer, predictions, node_properties)
        writer.write_context_edges(context_edges)
        writer.write_predictions(predictions)
        explained = len(writer.write_explanations(predictions))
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

    ``findings`` is keyed by pair, as gnninspect's literature step writes it:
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

    status_rows: list[dict] = []
    papers: list[dict] = []
    links: list[tuple[str, str, str, int]] = []
    for p in predictions:
        finding = findings.get(f"{p.src_key}\x1f{p.dst_key}")
        if not finding:
            continue
        # The status belongs on the prediction: "nothing found" is itself a
        # result, and a prediction with no Paper edges is otherwise
        # indistinguishable from one that was never checked.
        status_rows.append({"id": p.id, "props": _clean({
            "flag_literature_status": finding.get("status", "not_checked"),
            "flag_literature_hits": finding.get("hit_count", 0),
            "flag_literature_query": finding.get("query", ""),
        })})
        for rank, paper in enumerate(finding.get("papers") or [], start=1):
            papers.append(paper)
            links.append((p.id, paper.get("reference", ""),
                          finding.get("status", ""), rank))

    with _Transaction(conn):
        if status_rows:
            writer._run(
                "UNWIND $rows AS row "
                "MATCH (pred:Prediction {id: row.id}) SET pred += row.props",
                status_rows,
            )
        writer.write_papers(papers)
        writer.link_papers(links)
        writer.write_manifest(
            {**(manifest or {}), "layer": "literature"}, source="literature"
        )

    return {"source": "literature",
            "papers": len(writer._written_papers),
            "candidate_edges": len(links)}
