"""The JSON encoding of evidence/v1.

A store is one encoding of the format. It is the encoding that answers
questions -- the traversals a reader actually has are Cypher -- but it needs a
graph engine, and that is a real cost to pay before you have even decided
whether you care. This module is the other encoding: one JSON document, read
and written with the standard library alone, no engine, no driver, no install
beyond this package.

    from gnninspect.json_codec import write_json, read_json

    write_json("evidence/v1.json", predictions, node_labels=..., ...)
    view = read_json("evidence/v1.json")      # validates like a store

The same rules apply to both. `gnninspect-validate` accepts either, and the
conformance suite checks the reference package in both encodings, because a
format with an encoding its own validator cannot read is a format with one
encoding and a rumour.

What this is not: `examples/vantagego/export_evidence_json.py` writes a
viewer-shaped dump with fields that only mean something for that run
(`protein`, `term`, `aspect`). This is the format, and a reader can tell them
apart by `encoding`, which only this one sets.

Round trips, in both directions:

    rl  -> json   from_store(conn)        needs an engine to read the store
    json -> rl    to_store(document, conn)  needs an engine to write one
    json -> json  read_json / write_json    needs neither
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from gnninspect.evidence import (
    SCHEMA_VERSION, EvidenceEdge, Explanation, Prediction,
)
from gnninspect.validate import StoreView

#: The encoding's own version, which moves independently of the format's.
#: A reader that understands json/1 can read any evidence/v1 document written
#: as json/1; a change that breaks that is json/2.
ENCODING_VERSION = "json/1"


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def _edge_document(edge: EvidenceEdge, rank: int) -> dict[str, Any]:
    return {
        "key": edge.key,
        "rel_type": edge.rel_type,
        "src_key": edge.src_key,
        "dst_key": edge.dst_key,
        "src_label": edge.src_label,
        "dst_label": edge.dst_label,
        "weight": edge.weight,
        "rank": rank,
        "hop": edge.hop,
    }


def _explanation_document(prediction: Prediction,
                          explanation: Explanation) -> dict[str, Any]:
    from gnninspect.package_relate import method_slug

    # Ranked here, not left to the writer: the format requires 1..n by
    # descending absolute weight, and a document that disagrees with its own
    # store would fail validation in one encoding and pass in the other.
    ordered = sorted(explanation.evidence, key=lambda e: -abs(e.weight))
    return {
        "id": f"x_{prediction.id[2:]}_{method_slug(explanation.method)}",
        "method": explanation.method,
        "candidate_edges": explanation.candidate_edges,
        "kept_edges": len(explanation.evidence),
        "sparsity": explanation.sparsity,
        "fidelity": explanation.fidelity,
        "threshold": explanation.threshold,
        "hyperparameters": dict(explanation.hyperparameters or {}),
        "evidence": [_edge_document(edge, rank)
                     for rank, edge in enumerate(ordered, start=1)],
    }


def _prediction_document(prediction: Prediction) -> dict[str, Any]:
    explanations = []
    if prediction.explanation is not None:
        explanations.append(_explanation_document(prediction, prediction.explanation))
    return {
        "id": prediction.id,
        "src_key": prediction.src_key,
        "dst_key": prediction.dst_key,
        "src_label": prediction.src_label,
        "dst_label": prediction.dst_label,
        "score": prediction.score,
        "model": prediction.model,
        "version": prediction.version,
        "rank": prediction.rank,
        "flags": dict(prediction.flags or {}),
        # A list even when there is one: the store allows several methods on a
        # prediction, so an encoding that allowed one would not be able to
        # carry every package a store can hold.
        "explanations": explanations,
    }


def build_document(
    predictions: Iterable[Prediction],
    *,
    node_labels: Iterable[str] = (),
    rel_types: Iterable[str] = (),
    key_properties: Mapping[str, str] | None = None,
    node_properties: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    context_edges: Iterable[Sequence] = (),
    manifest: Mapping[str, Any] | None = None,
    manifests: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The document, as a dict. `write_json` is this plus a file."""
    from datetime import datetime, timezone

    built = [_prediction_document(p) for p in predictions]

    layers: list[dict[str, Any]] = [dict(m) for m in (manifests or [])]
    if manifest:
        layers.append(dict(manifest))
    stamped: list[dict[str, Any]] = []
    for layer in layers or [{}]:
        source = layer.get("source") or layer.get("id") or "json"
        stamped.append({
            **layer,
            "id": layer.get("id", source),
            "source": source,
            # As in the store: the writer states the format it wrote, and the
            # encoding it wrote it in.
            "schema": SCHEMA_VERSION,
            "encoding": ENCODING_VERSION,
            "written_at": layer.get(
                "written_at", datetime.now(timezone.utc).isoformat()),
        })

    return {
        "schema": SCHEMA_VERSION,
        "encoding": ENCODING_VERSION,
        "schema_definition": {
            "node_labels": sorted(node_labels),
            "rel_types": sorted(rel_types),
            "key_properties": dict(key_properties or {}),
        },
        "manifests": stamped,
        "predictions": built,
        "nodes": [
            {"label": label, "key": key, "properties": dict(props or {})}
            for (label, key), props in sorted((node_properties or {}).items())
        ],
        "context_edges": [
            {
                "rel_type": edge[0], "src_label": edge[1], "src_key": edge[2],
                "dst_label": edge[3], "dst_key": edge[4],
                "properties": dict(edge[5] if len(edge) > 5 and edge[5] else {}),
            }
            for edge in context_edges
        ],
    }


def write_json(path: str | Path, predictions: Iterable[Prediction],
               **kwargs: Any) -> dict[str, Any]:
    """Write a package as one JSON document. Returns the document."""
    document = build_document(predictions, **kwargs)
    Path(path).write_text(json.dumps(document, indent=2, sort_keys=False) + "\n")
    return document


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def load_document(path: str | Path) -> dict[str, Any]:
    """Read and sanity-check the envelope, before anything trusts the body."""
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict):
        raise ValueError(f"{path}: an evidence document is an object, not a list")
    schema = document.get("schema")
    if not schema:
        raise ValueError(
            f"{path}: no schema field. An evidence document states the format "
            f"version it was written to; a viewer dump does not, which is how "
            f"the two are told apart."
        )
    if not str(schema).startswith("evidence/"):
        raise ValueError(f"{path}: schema is {schema!r}, not an evidence/N version")
    return document


def view_of(document: Mapping[str, Any]) -> StoreView:
    """A document as the rows the rules read, identical in shape to a store's.

    This is the whole point of the encoding: one set of rules, checked the same
    way whichever encoding a package arrived in.
    """
    predictions: list[dict] = []
    explanations: list[dict] = []
    evidence: list[dict] = []
    edges: dict[str, dict] = {}

    for row in document.get("predictions") or []:
        predictions.append({
            "id": row.get("id"),
            "model": row.get("model"),
            "version": row.get("version"),
            "src_key": row.get("src_key"),
            "dst_key": row.get("dst_key"),
            "score": row.get("score"),
            # A document names its endpoints rather than linking to them, so
            # the endpoint rule is satisfied by their being there at all.
            "subjects": 1 if row.get("src_key") else 0,
            "objects": 1 if row.get("dst_key") else 0,
        })
        for explanation in row.get("explanations") or []:
            kept = explanation.get("evidence") or []
            explanations.append({
                "id": explanation.get("id"),
                "method": explanation.get("method"),
                "fidelity": explanation.get("fidelity"),
                "sparsity": explanation.get("sparsity"),
                "candidate_edges": explanation.get("candidate_edges"),
                "kept_edges": explanation.get("kept_edges"),
                "hyperparameters": explanation.get("hyperparameters"),
                "predictions": 1,
                "prediction_ids": [row.get("id")],
            })
            for edge in kept:
                key = edge.get("key") or "|".join(
                    (str(edge.get("src_key")), str(edge.get("rel_type")),
                     str(edge.get("dst_key"))))
                evidence.append({
                    "explanation": explanation.get("id"), "edge": key,
                    "weight": edge.get("weight"), "rank": edge.get("rank"),
                    "hop": edge.get("hop"),
                })
                edges.setdefault(key, {
                    "key": key, "rel_type": edge.get("rel_type"),
                    "src": edge.get("src_key"), "dst": edge.get("dst_key"),
                    "from_count": 1 if edge.get("src_key") else 0,
                    "to_count": 1 if edge.get("dst_key") else 0,
                })

    return StoreView(
        predictions=predictions, explanations=explanations, evidence=evidence,
        edges=list(edges.values()),
        manifests=[dict(m) for m in (document.get("manifests") or [])],
    )


def read_json(path: str | Path) -> StoreView:
    """Read a document straight into the rows the rules check."""
    return view_of(load_document(path))


# ---------------------------------------------------------------------------
# between the encodings
# ---------------------------------------------------------------------------

def from_store(conn: Any, *, manifest_source: str | None = None) -> dict[str, Any]:
    """A store as a document. Needs an engine, because it reads a store."""
    from gnninspect.validate import read_store

    view = read_store(conn)

    # The validator's queries do not carry node labels -- no rule needs them --
    # but an export does, or the document cannot be loaded back. Asked for
    # here rather than added to the rules' own queries, which stay minimal.
    labels: dict[str, tuple[str, str]] = {}
    for row in conn.execute(
        "MATCH (p:Prediction)-[:PREDICTS_SUBJECT]->(s) "
        "MATCH (p)-[:PREDICTS_OBJECT]->(o) "
        "RETURN p.id AS id, labels(s)[0] AS src_label, labels(o)[0] AS dst_label",
        {},
    ):
        row = dict(row)
        labels[row["id"]] = (row.get("src_label") or "", row.get("dst_label") or "")

    edge_labels: dict[str, tuple[str, str]] = {}
    for row in conn.execute(
        "MATCH (e:Edge)-[:FROM]->(a) MATCH (e)-[:TO]->(b) "
        "RETURN e.key AS key, labels(a)[0] AS src_label, labels(b)[0] AS dst_label",
        {},
    ):
        row = dict(row)
        edge_labels[row["key"]] = (row.get("src_label") or "",
                                   row.get("dst_label") or "")

    by_prediction: dict[str, dict] = {}
    for row in view.predictions:
        src_label, dst_label = labels.get(row["id"], ("", ""))
        by_prediction[row["id"]] = {
            **row, "src_label": src_label, "dst_label": dst_label,
            "explanations": [],
        }

    grouped = view.evidence_by_explanation
    edges = {e["key"]: e for e in view.edges}
    for explanation in view.explanations:
        owner = next((i for i in (explanation.get("prediction_ids") or []) if i), None)
        if owner not in by_prediction:
            continue
        ranked = sorted(grouped.get(explanation["id"], []),
                        key=lambda r: int(r.get("rank") or 0))
        by_prediction[owner]["explanations"].append({
            "id": explanation["id"],
            "method": explanation.get("method"),
            "candidate_edges": explanation.get("candidate_edges"),
            "kept_edges": explanation.get("kept_edges"),
            "sparsity": explanation.get("sparsity"),
            "fidelity": explanation.get("fidelity"),
            "threshold": explanation.get("threshold"),
            "hyperparameters": _maybe_json(explanation.get("hyperparameters")),
            "evidence": [
                {
                    "key": row["edge"],
                    "rel_type": (edges.get(row["edge"]) or {}).get("rel_type"),
                    "src_key": (edges.get(row["edge"]) or {}).get("src"),
                    "dst_key": (edges.get(row["edge"]) or {}).get("dst"),
                    "src_label": edge_labels.get(row["edge"], ("", ""))[0],
                    "dst_label": edge_labels.get(row["edge"], ("", ""))[1],
                    "weight": row.get("weight"),
                    "rank": row.get("rank"),
                    "hop": row.get("hop"),
                }
                for row in ranked
            ],
        })

    manifests = [dict(m) for m in view.manifests]
    if manifest_source:
        manifests = [m for m in manifests if m.get("source") == manifest_source]
    for layer in manifests:
        layer.setdefault("schema", SCHEMA_VERSION)
        layer["encoding"] = ENCODING_VERSION

    predictions = []
    for row in by_prediction.values():
        row.pop("subjects", None)
        row.pop("objects", None)
        predictions.append(row)

    # Written into the manifest at packaging time, so a document exported from
    # a store knows which property holds each label's key.
    definition: dict[str, Any] = {}
    for layer in manifests:
        raw = layer.get("schema_definition")
        if raw:
            definition = _maybe_json(raw) or {}
            break

    return {
        "schema": SCHEMA_VERSION,
        "encoding": ENCODING_VERSION,
        "schema_definition": definition,
        "manifests": manifests,
        "predictions": predictions,
        "nodes": [],
        "context_edges": [],
    }


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def to_store(document: Mapping[str, Any], conn: Any) -> dict[str, int]:
    """A document into a store. Needs an engine, because it writes one."""
    from gnninspect.package_relate import write_package

    predictions: list[Prediction] = []
    for row in document.get("predictions") or []:
        explanations = row.get("explanations") or []
        first = explanations[0] if explanations else None
        predictions.append(Prediction(
            src_key=row["src_key"], dst_key=row["dst_key"],
            src_label=row.get("src_label", ""), dst_label=row.get("dst_label", ""),
            score=float(row.get("score") or 0.0), model=row.get("model", ""),
            version=row.get("version", ""), rank=row.get("rank"),
            flags=dict(row.get("flags") or {}),
            explanation=Explanation(
                method=first.get("method", ""),
                evidence=[
                    EvidenceEdge(
                        src_key=e["src_key"], rel_type=e["rel_type"],
                        dst_key=e["dst_key"], weight=float(e.get("weight") or 0.0),
                        hop=int(e.get("hop") or 0),
                        src_label=e.get("src_label", ""),
                        dst_label=e.get("dst_label", ""),
                    )
                    for e in (first.get("evidence") or [])
                ],
                candidate_edges=int(first.get("candidate_edges") or 0),
                fidelity=first.get("fidelity"),
                threshold=first.get("threshold"),
                hyperparameters=dict(first.get("hyperparameters") or {}),
            ) if first else None,
        ))

    definition = document.get("schema_definition") or {}
    node_properties = {
        (node["label"], node["key"]): dict(node.get("properties") or {})
        for node in (document.get("nodes") or [])
    }
    labels = set(definition.get("node_labels") or []) or {
        label for label, _ in node_properties
    } or {p.src_label for p in predictions} | {p.dst_label for p in predictions}
    rel_types = set(definition.get("rel_types") or []) or {
        edge["rel_type"]
        for row in (document.get("predictions") or [])
        for explanation in (row.get("explanations") or [])
        for edge in (explanation.get("evidence") or [])
    }

    manifests = document.get("manifests") or [{}]
    first_manifest = {k: v for k, v in dict(manifests[0]).items()
                      if k not in {"written_at", "encoding"}}

    return write_package(
        conn, predictions,
        node_labels={label for label in labels if label},
        rel_types={rel for rel in rel_types if rel},
        key_properties=dict(definition.get("key_properties") or {}),
        node_properties=node_properties or None,
        context_edges=[
            (edge["rel_type"], edge["src_label"], edge["src_key"],
             edge["dst_label"], edge["dst_key"], dict(edge.get("properties") or {}))
            for edge in (document.get("context_edges") or [])
        ],
        manifest=first_manifest,
    )
