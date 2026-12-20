"""Package VantageGO zero-shot link predictions into a Relate store.

    python examples/vantagego/package_zero_shot.py \
        --report reports/cafa5stack_ext/zero_shot/v4 \
        --rarity zero --out evidence/zs_v4.rl

Zero-shot is the case that most needs this: a reader cannot check the claim
against the training set, because the term was never in it. What the store
carries instead is the logit broken into its additive parts, the trained terms
closest to the unseen one, and whether the prediction beat the frozen GNN's
best score among the term's parents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

from vantagego_adapters import zero_shot as zs
from prediction_evidence.package_relate import write_package


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True, type=Path,
                    help="reports/cafa5stack_ext/zero_shot/<run_id>")
    ap.add_argument("--out", required=True, type=Path, help="the .rl store to create")
    ap.add_argument("--examples", default="explain_examples.tsv",
                    help="the per-pair table inside --report")
    ap.add_argument("--rarity", nargs="*", default=None,
                    choices=["zero", "rare", "known"])
    ap.add_argument("--aspect", nargs="*", default=None,
                    choices=["BPO", "MFO", "CCO"])
    ap.add_argument("--positives-only", action="store_true",
                    help="keep only pairs the held-out protein actually has")
    ap.add_argument("--min-abs-part", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written, touch no store")
    args = ap.parse_args(argv)

    predictions = zs.build_predictions(
        args.report,
        examples=args.examples,
        rarity=set(args.rarity) if args.rarity else None,
        aspects=set(args.aspect) if args.aspect else None,
        positives_only=args.positives_only,
        min_abs_part=args.min_abs_part,
    )
    if not predictions:
        print("no pairs matched the filters", file=sys.stderr)
        return 1

    node_labels, rel_types, key_properties = zs.schema(predictions)
    context_edges = zs.nearest_term_edges(predictions)

    # The part nodes are not entities of the graph, so they carry their own key
    # and no properties beyond it.
    node_properties = {}
    for p in predictions:
        node_properties[(p.src_label, p.src_key)] = {}
        node_properties[(p.dst_label, p.dst_key)] = {
            "aspect": p.flags.get("aspect", ""),
            "visible_count": p.flags.get("visible_count", 0),
        }
        for e in (p.explanation.evidence if p.explanation else []):
            node_properties[(e.dst_label, e.dst_key)] = {
                "part": e.rel_type.replace("part_", ""),
            }

    summary = {
        "report": str(args.report),
        "pairs": len(predictions),
        "zero_shot": sum(1 for p in predictions if p.flags.get("is_zero_shot")),
        "with_parent_baseline": sum(
            1 for p in predictions if "beats_parent_baseline" in p.flags
        ),
        "beating_parent": sum(
            1 for p in predictions if p.flags.get("beats_parent_baseline")
        ),
        "relation_types": sorted(rel_types),
        "nearest_term_edges": len(context_edges),
    }

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    import relate

    args.out.parent.mkdir(parents=True, exist_ok=True)
    conn = relate.connect(str(args.out))
    try:
        counts = write_package(
            conn, predictions,
            node_labels=node_labels, rel_types=rel_types,
            key_properties=key_properties,
            node_properties=node_properties,
            context_edges=context_edges,
            manifest={
                "source": "vantagego_zero_shot",
                "report": str(args.report),
                "run": args.report.name,
                "rarity_filter": ",".join(args.rarity or []),
                "aspect_filter": ",".join(args.aspect or []),
                "schema_version": 1,
            },
        )
    finally:
        if hasattr(conn, "close"):
            conn.close()

    print(json.dumps({**summary, **counts}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
