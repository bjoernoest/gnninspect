"""Export any evidence package as JSON for the viewer.

`examples/vantagego/export_evidence_json.py` writes the zero-shot page's own
shape: logit parts, nearest trained terms, aspects. This writes the shape every
package has -- predictions, flags, explanation quality, evidence edges and
whatever layers were added -- so a package from any adapter can be looked at
without a page of its own.

    python -m gnninspect.view --store evidence/v1.rl --out web/evidence.json

Reading goes through agent/queries.py: the schema reifies explained edges as
(:Edge) nodes, and a hand-written MATCH misses the FROM/TO hop.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent.queries import MANIFEST

VIEW_SCHEMA = "gnninspect/evidence-view/1"

#: Flags worth a badge, and whether a value is reassuring. Anything else the
#: package carries is still shown, just without a verdict attached.
FLAG_DISPLAY: dict[str, dict[str, Any]] = {
    "flag_survives_without_graph": {
        "label": "same answer without the graph",
        "bad": lambda v: v is True,
        "good": lambda v: v is False,
    },
    "flag_score_without_graph": {
        "label": "score without the graph",
        "format": lambda v: f"{v:.2f}",
    },
    "flag_kept_every_reachable_edge": {
        "label": "explanation kept every edge it could",
        "bad": lambda v: v is True,
        "good": lambda v: v is False,
    },
    "flag_support_is_circular": {
        "label": "support is circular",
        "bad": lambda v: v is True,
        "good": lambda v: v is False,
    },
    "flag_hub_concentration": {
        "label": "hub concentration",
        "format": lambda v: f"{v:.0%}",
        "bad": lambda v: isinstance(v, (int, float)) and v >= 0.5,
        "good": lambda v: isinstance(v, (int, float)) and v < 0.5,
    },
    "flag_ancestor_already_annotated": {
        "label": "broader label already recorded",
        "bad": lambda v: v is True,
        "good": lambda v: v is False,
    },
    "flag_neighbours_with_term": {
        "label": "neighbours carrying it",
        "good": lambda v: isinstance(v, int) and v > 0,
    },
    "flag_experimental_neighbours": {
        "label": "experimentally backed neighbours",
        "bad": lambda v: v == 0,
        "good": lambda v: isinstance(v, int) and v > 0,
    },
    "flag_literature_status": {"label": "literature"},
    "flag_object_already_on_subject": {
        "label": "label already recorded",
        "bad": lambda v: v is True,
        "good": lambda v: v is False,
    },
    "flag_independent_support_share": {
        "label": "independent support",
        "format": lambda v: f"{v:.0%}",
        "bad": lambda v: isinstance(v, (int, float)) and v == 0,
        "good": lambda v: isinstance(v, (int, float)) and v > 0,
    },
    "flag_matches_held_out_topic": {
        "label": "matches the held-out label",
        "bad": lambda v: v is False,
        "good": lambda v: v is True,
    },
}

# Every prediction property that is not a flag and not shown in its own right.
_SKIP = {"id", "score", "rank", "model", "version", "src_key", "dst_key"}

CASES = """
MATCH (p:Prediction)
RETURN p AS prediction
ORDER BY p.score DESC
LIMIT $limit
"""

# A prediction can carry an explanation from the model AND one from another
# layer. agent/queries.py returns one row per method; this page shows them all,
# because a page that silently renders whichever came back first would credit
# one method's evidence with another's quality figures.
EXPLANATIONS = """
MATCH (p:Prediction {id: $id})-[:EXPLAINED_BY]->(x:Explanation)
RETURN x.id AS id, x.method AS method, x.fidelity AS fidelity,
       x.sparsity AS sparsity, x.kept_edges AS kept_edges,
       x.candidate_edges AS candidate_edges,
       x.reachable_edges AS reachable_edges, x.threshold AS threshold,
       x.hyperparameters AS hyperparameters
ORDER BY x.method
"""

EXPLANATION_EVIDENCE = """
MATCH (x:Explanation {id: $id})-[ev:EVIDENCE]->(e:Edge)
MATCH (e)-[:FROM]->(a)
MATCH (e)-[:TO]->(b)
RETURN e.key AS edge_key, e.rel_type AS rel_type,
       coalesce(a.symbol, a.paper_id, a.ensembl_id, a.accession, a.go_id,
                a.topic) AS source,
       coalesce(b.name, b.paper_id, b.ensembl_id, b.accession, b.go_id,
                b.topic) AS target,
       ev.weight AS weight, ev.rank AS rank, ev.hop AS hop
ORDER BY ev.rank
LIMIT $limit
"""

# What the snapshot already recorded about the papers an explanation names.
# Only the training split carries a topic, so this is what a reader is allowed
# to check the prediction against -- and seeing which neighbours already carry
# the predicted label is how guilt by association becomes visible rather than
# inferred.
# The subject's own relationships. An explanation's top edges often do not
# touch the subject at all -- the mask lives in the 2-hop neighbourhood -- so
# without these the subject floats unconnected in any drawing of it, which
# hides the thing worth seeing: how far from the subject its evidence sits.
NEIGHBOURHOOD = """
MATCH (s)-[r]-(n)
WHERE coalesce(s.paper_id, s.ensembl_id, s.accession) = $key
  AND coalesce(n.paper_id, n.ensembl_id, n.accession) IS NOT NULL
RETURN DISTINCT coalesce(n.paper_id, n.ensembl_id, n.accession) AS other,
       type(r) AS rel_type
LIMIT 80
"""

NODE_FACTS = """
MATCH (n)-[:HAS_TOPIC]->(t)
WHERE coalesce(n.paper_id, n.ensembl_id, n.accession) IN $keys
RETURN coalesce(n.paper_id, n.ensembl_id, n.accession) AS key,
       coalesce(t.topic, t.go_id, t.name) AS label
"""

LAYER_PAPERS = """
MATCH (p:Prediction {id: $id})-[c:LITERATURE_CANDIDATE]->(paper:Paper)
RETURN paper.reference AS reference, paper.title AS title,
       paper.journal AS journal, paper.year AS year, c.tier AS tier
ORDER BY c.rank
"""


def _is_scalar(value: Any) -> bool:
    """Whether a flag belongs on a chip.

    A flag holding a map arrives here as the JSON string `_clean` made of it
    (the evidence type shares, say). It is still data worth carrying, but it is
    not a chip, so the panel shows it and the badge row does not.
    """
    if isinstance(value, (int, float, bool)):
        return True
    return isinstance(value, str) and not value.startswith(("{", "["))


def _properties(node: Any) -> dict:
    """Properties of a node, whatever the driver hands back."""
    for attribute in ("properties", "_properties"):
        value = getattr(node, attribute, None)
        if isinstance(value, dict):
            return dict(value)
    if isinstance(node, dict):
        return dict(node)
    raise TypeError(f"cannot read properties off {type(node).__name__}")


def badge(name: str, value: Any) -> dict:
    """One flag, rendered: its label, its value and a verdict where there is one."""
    display = FLAG_DISPLAY.get(name, {})
    label = display.get("label", name.removeprefix("flag_").replace("_", " "))
    formatter = display.get("format")
    if formatter and isinstance(value, (int, float)) and not isinstance(value, bool):
        shown = formatter(value)
    elif isinstance(value, bool):
        shown = "yes" if value else "no"
    else:
        shown = str(value)
    kind = ""
    if display.get("bad") and display["bad"](value):
        kind = "warn"
    elif display.get("good") and display["good"](value):
        kind = "good"
    return {"name": name, "label": label, "value": shown, "kind": kind}


def case_from(conn, node: Any, evidence_limit: int = 40) -> dict:
    """One prediction with every explanation it carries, and its layers."""
    props = _properties(node)
    pid = props["id"]

    flags = {k: v for k, v in props.items() if k.startswith("flag_")}
    papers = [dict(r) for r in conn.execute(LAYER_PAPERS, {"id": pid})]

    explanations = []
    endpoints: set[str] = set()
    for row in conn.execute(EXPLANATIONS, {"id": pid}):
        explanation = dict(row)
        # fid- is recorded inside the hyperparameters blob. It answers a
        # different question from fid+ -- whether the kept edges are enough on
        # their own, rather than whether they are needed -- and a reader cannot
        # judge an explanation without both, so lift it out.
        try:
            hyper = json.loads(explanation.get("hyperparameters") or "{}")
        except (TypeError, ValueError):
            hyper = {}
        if isinstance(hyper, dict) and "fidelity_minus" in hyper:
            explanation["fidelity_minus"] = hyper["fidelity_minus"]
        explanation["evidence"] = [
            dict(r) for r in conn.execute(
                EXPLANATION_EVIDENCE, {"id": explanation["id"], "limit": evidence_limit}
            )
        ]
        for edge in explanation["evidence"]:
            endpoints.update(
                str(k) for k in (edge.get("source"), edge.get("target")) if k
            )
        explanations.append(explanation)

    try:
        neighbours = [dict(r) for r in conn.execute(
            NEIGHBOURHOOD, {"key": props.get("src_key", "")})]
    except Exception:
        neighbours = []
    endpoints.update(str(n["other"]) for n in neighbours if n.get("other"))

    # Labels the snapshot already holds for those papers, so the page can draw
    # which of them carry the predicted one.
    known: dict[str, str] = {}
    if endpoints:
        try:
            known = {str(dict(r)["key"]): dict(r)["label"]
                     for r in conn.execute(NODE_FACTS, {"keys": sorted(endpoints)})
                     if dict(r).get("label")}
        except Exception:
            # A package with no label relationship at all: nothing to draw, and
            # not a reason to fail the export.
            known = {}

    layers = []
    if flags.get("flag_literature_status") or papers:
        layers.append({
            "source": "literature",
            "label": "Literature candidates",
            # "nothing found" is a result; it must not read as "not checked".
            "status": flags.get("flag_literature_status", "not_checked"),
            "note": "Candidates only. Whether a paper reports this link is a "
                    "judgement nobody has made yet.",
            "items": [{
                "label": paper.get("reference", ""),
                "title": paper.get("title", ""),
                "detail": ", ".join(
                    str(x) for x in (paper.get("journal"), paper.get("year")) if x
                ),
            } for paper in papers],
        })

    return {
        "id": pid,
        "subject": props.get("src_key", ""),
        "object": props.get("dst_key", ""),
        "score": props.get("score"),
        "rank": props.get("rank"),
        "model": props.get("model", ""),
        "version": props.get("version", ""),
        # Only scalar flags become badges: a flag holding a map (the evidence
        # type shares, say) is data for the panel, not a chip.
        "badges": [badge(k, v) for k, v in sorted(flags.items())
                   if _is_scalar(v)],
        "flags": flags,
        "explanations": explanations,
        "known_labels": known,
        "neighbours": neighbours,
        "layers": layers,
        "extra": {k: v for k, v in props.items()
                  if k not in _SKIP and not k.startswith("flag_")},
    }


def build(conn, limit: int = 200, evidence_limit: int = 40) -> dict:
    """The whole view payload: manifests, then the top `limit` predictions."""
    manifests = [_properties(dict(r)["m"]) for r in conn.execute(MANIFEST, {})]
    cases = [case_from(conn, dict(row)["prediction"], evidence_limit)
             for row in conn.execute(CASES, {"limit": limit})]
    return {
        "schema": VIEW_SCHEMA,
        "source": {
            "manifests": manifests,
            "layers": sorted({m.get("source", "") for m in manifests} - {""}),
            "run": next((m.get("run") or m.get("source", "") for m in manifests), ""),
            "cases": len(cases),
        },
        "cases": cases,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--js", action="store_true",
                    help="also write evidence.js beside it, so the page works "
                         "opened straight from disk (fetch of a local file is "
                         "blocked, a <script> is not)")
    args = ap.parse_args(argv)

    import relate

    conn = relate.connect(str(args.store), read_only=True)
    try:
        payload = build(conn, args.limit)
    finally:
        conn.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))
    if args.js:
        args.out.with_suffix(".js").write_text(
            "window.EVIDENCE = " + json.dumps(payload) + ";\n"
        )
    print(f"{len(payload['cases'])} case(s) -> {args.out} "
          f"({args.out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
