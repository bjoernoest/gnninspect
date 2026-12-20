"""Export an evidence package as JSON for the Cytoscape viewer.

Two sources, same output:

    --report reports/cafa5stack_ext/zero_shot/v4    straight from the tables
    --store  evidence/zs_v4.rl                      from a Relate package

The first needs nothing installed and is the one to use while iterating on the
page; the second is the real path once a store exists.

    python examples/vantagego/export_evidence_json.py \
        --report reports/cafa5stack_ext/zero_shot/v4 \
        --rarity zero --out js/evidence-viewer/evidence.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

from vantagego_adapters import zero_shot as zs

VIEWER_SCHEMA = 2

PAIR_SEPARATOR = "\x1f"


def literature_sources(findings: dict, protein: str, term: str) -> list[dict]:
    """A literature finding as a viewer source layer."""
    finding = findings.get(f"{protein}{PAIR_SEPARATOR}{term}")
    if not finding:
        return []
    items = [
        {
            "label": paper.get("reference", ""),
            "detail": ", ".join(
                x for x in (paper.get("journal", ""), str(paper.get("year", "")))
                if x
            ),
            "title": paper.get("title", ""),
        }
        for paper in (finding.get("papers") or [])
    ]
    return [{
        "source": "literature",
        "kind": "papers",
        "label": "Literature candidates",
        # The status matters even with no papers: "nothing found" is a result,
        # and must not look like "not checked".
        "status": finding.get("status", "not_checked"),
        "note": finding.get("summary", ""),
        "items": items,
    }]


def from_report(report: Path, **kwargs) -> dict:
    predictions = zs.build_predictions(report, **kwargs)
    cases = []
    for p in predictions:
        parts = []
        for e in (p.explanation.evidence if p.explanation else []):
            parts.append({
                "part": e.rel_type.replace("part_", ""),
                "weight": round(e.weight, 4),
            })
        parts.sort(key=lambda d: -abs(d["weight"]))

        nearest = []
        terms = p.flags.get("nearest_trained_terms") or []
        sims = p.flags.get("nearest_trained_similarity") or []
        for i, term in enumerate(terms):
            nearest.append({
                "go_id": term,
                "similarity": round(sims[i], 4) if i < len(sims) else None,
                "rank": i + 1,
            })

        cases.append({
            "id": p.id,
            "protein": p.src_key,
            "term": p.dst_key,
            "aspect": p.flags.get("aspect", ""),
            "score": round(p.score, 4),
            "logit": round(p.flags.get("logit", 0.0), 4),
            "rarity": p.flags.get("rarity", ""),
            "visible_count": p.flags.get("visible_count", 0),
            "is_zero_shot": bool(p.flags.get("is_zero_shot")),
            "held_out_label": bool(p.flags.get("held_out_label")),
            "identity_reliance": p.flags.get("identity_reliance"),
            "identity_free_match": p.flags.get("identity_free_match"),
            "beats_parent_baseline": p.flags.get("beats_parent_baseline"),
            "ap_zero_shot": p.flags.get("ap_zero_shot"),
            "ap_parent_gnn": p.flags.get("ap_parent_gnn"),
            "fold": p.flags.get("fold", ""),
            "parts": parts,
            "nearest_trained": nearest,
        })
    cases.sort(key=lambda c: -c["score"])
    return {
        "schema": VIEWER_SCHEMA,
        "source": {"kind": "report", "path": str(report), "run": report.name},
        "cases": cases,
    }


def from_store(store: Path, limit: int) -> dict:
    """Same shape, read back out of a Relate package."""
    import relate

    conn = relate.connect(str(store))
    try:
        rows = [dict(r) for r in conn.execute(
            "MATCH (p:Prediction)-[:PREDICTS_SUBJECT]->(s:Protein) "
            "MATCH (p)-[:PREDICTS_OBJECT]->(t:Term) "
            "RETURN p.id AS id, s.accession AS protein, t.go_id AS term, "
            "       p.score AS score, p.flag_logit AS logit, "
            "       p.flag_aspect AS aspect, p.flag_rarity AS rarity, "
            "       p.flag_visible_count AS visible_count, "
            "       p.flag_is_zero_shot AS is_zero_shot, "
            "       p.flag_identity_reliance AS identity_reliance, "
            "       p.flag_beats_parent_baseline AS beats_parent_baseline "
            "ORDER BY p.score DESC LIMIT $limit",
            {"limit": limit},
        )]
        cases = []
        for row in rows:
            parts = [dict(r) for r in conn.execute(
                "MATCH (p:Prediction {id: $id})-[:EXPLAINED_BY]->(:Explanation)"
                "-[ev:EVIDENCE]->(e:Edge)-[:TO]->(part:LogitPart) "
                "RETURN part.part AS part, ev.weight AS weight ORDER BY ev.rank",
                {"id": row["id"]},
            )]
            nearest = [dict(r) for r in conn.execute(
                "MATCH (t:Term {go_id: $term})-[n:NEAREST_TRAINED]->(o:Term) "
                "RETURN o.go_id AS go_id, n.similarity AS similarity, n.rank AS rank "
                "ORDER BY n.rank",
                {"term": row["term"]},
            )]
            cases.append({**row, "parts": parts, "nearest_trained": nearest})
    finally:
        if hasattr(conn, "close"):
            conn.close()
    return {
        "schema": VIEWER_SCHEMA,
        "source": {"kind": "store", "path": str(store), "run": store.stem},
        "cases": cases,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path)
    source.add_argument("--store", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rarity", nargs="*", default=None,
                    choices=["zero", "rare", "known"])
    ap.add_argument("--aspect", nargs="*", default=None,
                    choices=["BPO", "MFO", "CCO"])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--literature", type=Path, default=None,
                    help="literature.json from the literature step, added as a "
                         "source layer")
    ap.add_argument("--extra", type=Path, default=None,
                    help='JSON of {"<protein>\\x1f<term>": [source, ...]} for any '
                         "other evidence layer")
    ap.add_argument("--bundle", type=Path, default=None,
                    help="also write a single self-contained page: pass the "
                         "viewer's index.html, get <out stem>_viewer.html")
    args = ap.parse_args(argv)

    findings = json.loads(args.literature.read_text()) if args.literature else {}
    extra = json.loads(args.extra.read_text()) if args.extra else {}

    if args.report:
        payload = from_report(
            args.report,
            rarity=set(args.rarity) if args.rarity else None,
            aspects=set(args.aspect) if args.aspect else None,
        )
    else:
        payload = from_store(args.store, args.limit)

    # Layers are attached after the cases are built, so the same JSON can be
    # regenerated with more evidence without rebuilding the predictions.
    for case in payload["cases"]:
        sources = list(case.get("sources") or [])
        sources += literature_sources(findings, case["protein"], case["term"])
        sources += extra.get(f"{case['protein']}{PAIR_SEPARATOR}{case['term']}", [])
        if sources:
            case["sources"] = sources
    payload["source"]["layers"] = sorted(
        {s["source"] for c in payload["cases"] for s in c.get("sources", [])}
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))
    # A script-tag sibling, so the viewer also works opened straight from disk:
    # fetch() of a local JSON file is blocked, a <script> is not.
    args.out.with_suffix(".js").write_text(
        "window.EVIDENCE = " + json.dumps(payload) + ";\n"
    )
    if args.bundle:
        # One file, data inlined: the viewer then works opened straight from
        # disk, emailed, or dropped in a supplementary archive.
        template = args.bundle.read_text()
        inline = ("<script>window.EVIDENCE = "
                  + json.dumps(payload) + ";</script>")
        page = template.replace('<script src="evidence.js"></script>', inline)
        if inline not in page:
            raise SystemExit(
                f"{args.bundle} has no <script src=\"evidence.js\"> to replace"
            )
        bundled = args.out.with_name(args.out.stem + "_viewer.html")
        bundled.write_text(page)
        print(f"self-contained page -> {bundled} "
              f"({bundled.stat().st_size / 1024:.0f} kB)")

    zero = sum(1 for c in payload["cases"] if c["is_zero_shot"])
    print(f"{len(payload['cases'])} case(s), {zero} zero-shot -> {args.out} "
          f"({args.out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
