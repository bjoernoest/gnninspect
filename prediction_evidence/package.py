"""Stage 4: assemble the Relate evidence package.

    python -m prediction_evidence.package --snapshot export/gene_go_2026_12 \
        --explanations runs/v1/explanations.json --out evidence/v1.rl

Context is read from the SNAPSHOT, not from Neo4j, so the package shows the
graph the model actually saw.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evidence import EvidenceEdge, Explanation, Prediction, sanity_flags
from .package_relate import write_package


def read_snapshot(root: Path):
    """-> (manifest, {label: {key: props}}, {rel_slug: [(src, dst, props)]})"""
    import pyarrow.parquet as pq

    manifest = json.loads((root / "manifest.json").read_text())

    node_props: dict[str, dict[str, dict]] = {}
    keys_by_label: dict[str, list] = {}
    for label, stats in manifest["nodes"].items():
        kmap = pq.read_table(root / "nodes" / f"{label}.map.parquet").to_pydict()
        order = [None] * len(kmap["index"])
        for key, index in zip(kmap["key"], kmap["index"]):
            order[index] = key
        keys_by_label[label] = order

        props: dict[str, dict] = {}
        path = root / "nodes" / f"{label}.parquet"
        if stats.get("properties") and path.exists():
            table = pq.read_table(path).to_pydict()
            for row in range(len(table["_index"])):
                index = table["_index"][row]
                props[order[index]] = {
                    p: table[p][row] for p in stats["properties"]
                }
        node_props[label] = props

    edges: dict[str, list] = {}
    for slug, stats in manifest["edges"].items():
        table = pq.read_table(root / "edges" / f"{slug}.parquet").to_pydict()
        src_keys = keys_by_label[stats["src"]]
        dst_keys = keys_by_label[stats["dst"]]
        rows = []
        for i in range(len(table.get("src_index", []))):
            rows.append((
                src_keys[table["src_index"][i]],
                dst_keys[table["dst_index"][i]],
                {p: table[p][i] for p in (stats.get("properties") or [])},
            ))
        edges[slug] = rows
    return manifest, node_props, edges


def build_context(manifest, edges, target_rel, evidence_codes_property="evidence"):
    """Indexes the sanity checks need, derived from the snapshot's own edges."""
    neighbour_terms: dict[str, set[str]] = defaultdict(set)
    annotated_terms: dict[str, set[str]] = defaultdict(set)
    annotations: dict[tuple[str, str], str] = {}
    interactions: dict[str, set[str]] = defaultdict(set)

    for slug, stats in manifest["edges"].items():
        rel_type = slug.split("__")[0]
        rows = edges.get(slug, [])
        if rel_type == target_rel:
            for src, dst, props in rows:
                annotated_terms[src].add(dst)
                code = props.get(evidence_codes_property)
                if code is not None:
                    annotations[(src, dst)] = code
        elif stats["src"] == stats["dst"]:
            for src, dst, _ in rows:
                interactions[src].add(dst)
                if stats.get("undirected"):
                    interactions[dst].add(src)

    for gene, partners in interactions.items():
        for partner in partners:
            neighbour_terms[gene] |= annotated_terms.get(partner, set())
    # The gene's own annotations are looked up separately by the flag code.
    for gene, terms in annotated_terms.items():
        neighbour_terms.setdefault(gene, set())

    return {
        "neighbour_terms": dict(neighbour_terms),
        "annotated_terms": dict(annotated_terms),
        "annotations": annotations,
        "interactions": dict(interactions),
    }


def load_predictions(path: Path) -> tuple[list[Prediction], dict]:
    payload = json.loads(Path(path).read_text())
    out = []
    for record in payload["predictions"]:
        explanation = record.get("explanation") or {}
        out.append(Prediction(
            src_key=record["src_key"],
            dst_key=record["dst_key"],
            src_label=record["src_label"],
            dst_label=record["dst_label"],
            score=record["score"],
            model=record["model"],
            version=str(record["version"]),
            rank=record.get("rank"),
            explanation=Explanation(
                method=explanation.get("method", "unknown"),
                evidence=[EvidenceEdge(**e) for e in explanation.get("evidence", [])],
                candidate_edges=explanation.get("candidate_edges", 0),
                fidelity=explanation.get("fidelity"),
                threshold=explanation.get("threshold"),
                hyperparameters=explanation.get("hyperparameters", {}),
            ) if explanation else None,
        ))
    return out, payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--explanations", required=True)
    ap.add_argument("--out", required=True, help="path to the .rl store to create")
    ap.add_argument("--ancestors", default=None,
                    help="optional JSON of {term: [ancestor, ...]}")
    ap.add_argument("--context-hops", type=int, default=1,
                    help="also include snapshot edges among the evidence nodes")
    ap.add_argument("--gaf", default=None,
                    help="GAF file; enables independent_primary_sources and "
                         "writes the DERIVED_FROM graph")
    args = ap.parse_args(argv)

    root = Path(args.snapshot)
    manifest, node_props, edges = read_snapshot(root)
    predictions, payload = load_predictions(Path(args.explanations))
    target_rel = payload["target"][1]

    context = build_context(manifest, edges, target_rel)
    ancestors = (
        {k: set(v) for k, v in json.loads(Path(args.ancestors).read_text()).items()}
        if args.ancestors else None
    )
    training_rel_types = {slug.split("__")[0] for slug in manifest["edges"]}

    provenance_index = None
    if args.gaf:
        from .gaf import parse_file
        from .provenance import ProvenanceIndex
        provenance_index = ProvenanceIndex(parse_file(args.gaf, aspects={"P"}))
        print(f"provenance: {len(provenance_index.annotations)} annotations",
              flush=True)

    for p in predictions:
        p.flags = sanity_flags(
            p,
            neighbour_terms=context["neighbour_terms"],
            annotations=context["annotations"],
            annotated_terms=context["annotated_terms"],
            ancestors=ancestors,
            training_rel_types=training_rel_types,
        )
        if provenance_index is not None:
            from .provenance import provenance_flags
            # The neighbourhood support: partners that already carry the term.
            partners = context["interactions"].get(p.src_key, set())
            supporting = [
                (partner, p.dst_key) for partner in partners
                if p.dst_key in context["annotated_terms"].get(partner, set())
            ]
            p.flags.update(provenance_flags(provenance_index, supporting))

    # Context edges: snapshot relationships among the nodes the evidence names.
    involved = set()
    for p in predictions:
        involved.update({p.src_key, p.dst_key})
        for e in (p.explanation.evidence if p.explanation else []):
            involved.update({e.src_key, e.dst_key})

    context_edges = []
    if args.context_hops > 0:
        for slug, stats in manifest["edges"].items():
            rel_type = slug.split("__")[0]
            for src, dst, props in edges.get(slug, []):
                if src in involved and dst in involved:
                    context_edges.append(
                        (rel_type, stats["src"], src, stats["dst"], dst, props)
                    )

    node_properties = {
        (label, key): props
        for label, by_key in node_props.items()
        for key, props in by_key.items()
        if key in involved
    }

    import relate

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    conn = relate.connect(str(out_path))
    try:
        counts = write_package(
            conn,
            predictions,
            node_labels=set(manifest["nodes"]),
            rel_types=training_rel_types,
            key_properties={
                label: stats["key"] for label, stats in manifest["nodes"].items()
            },
            node_properties=node_properties,
            context_edges=context_edges,
            manifest={
                "snapshot": manifest["snapshot"],
                "snapshot_config_sha256": manifest.get("config_sha256"),
                "run": payload.get("run"),
                "target": "/".join(payload["target"]),
                "explainer": payload.get("args", {}).get("explainer_epochs"),
                "threshold": payload.get("args", {}).get("threshold"),
                "selection_strategy": payload.get("args", {}).get("strategy"),
                "gaf": args.gaf or "",
            },
        )
    finally:
        if hasattr(conn, "close"):
            conn.close()

    print(json.dumps(counts, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
