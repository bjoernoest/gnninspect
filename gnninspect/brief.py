"""Render a one-page brief for a bench scientist.

A scientist will not open a .rl file or read a mask weight. They want: what is
being claimed, what it rests on, what would kill it, and whether anyone has
already done it. Everything here is formatting over query results, so the
wording can be checked without a database.
"""
from __future__ import annotations

from typing import Any, Callable

from .feedback import VERDICTS

# ---------------------------------------------------------------------------
# flags in plain words
# ---------------------------------------------------------------------------

#: (flag, section, predicate, sentence). Section is "why" or "caution"; a flag
#: whose predicate is false contributes nothing.
FLAG_RULES: list[tuple[str, str, Callable[[Any], bool], Callable[[Any], str]]] = [
    (
        "flag_support_is_circular", "caution",
        lambda v: v is True,
        lambda v: "Every supporting link is of a kind the model was trained on, "
                  "so this is the model restating its own input rather than "
                  "independent support.",
    ),
    (
        "flag_survives_without_graph", "caution",
        lambda v: v is True,
        lambda v: "The model gives the same answer without the graph, so the "
                  "links below are not the reason for it. Look at the "
                  "subject's own features instead.",
    ),
    (
        "flag_survives_without_graph", "why",
        lambda v: v is False,
        lambda v: "The graph matters here: without it, the model gives a "
                  "different answer.",
    ),
    (
        "flag_kept_every_reachable_edge", "caution",
        lambda v: v is True,
        lambda v: "The explanation kept every link that could influence the "
                  "answer, so it does not say which ones matter.",
    ),
    (
        "flag_ancestor_already_annotated", "caution",
        lambda v: v is True,
        lambda v: "A broader term above this one is already annotated to the "
                  "gene, so the prediction is close to something already "
                  "recorded.",
    ),
    (
        "flag_hub_concentration", "caution",
        lambda v: isinstance(v, (int, float)) and v >= 0.5,
        lambda v: f"Most of the supporting signal ({v:.0%}) runs through a "
                  f"single highly connected gene, which can mean the model is "
                  f"using popularity rather than biology.",
    ),
    (
        "flag_hub_concentration", "why",
        lambda v: isinstance(v, (int, float)) and v < 0.5,
        lambda v: f"Support is spread across several routes rather than one hub "
                  f"({v:.0%} through the largest).",
    ),
    (
        "flag_experimental_neighbours", "why",
        lambda v: isinstance(v, int) and v > 0,
        lambda v: f"{v} interaction partner{'s' if v != 1 else ''} already "
                  f"carr{'y' if v != 1 else 'ies'} this term with experimental "
                  f"evidence.",
    ),
    (
        "flag_experimental_neighbours", "caution",
        lambda v: v == 0,
        lambda v: "No interaction partner carries this term with experimental "
                  "evidence; the surrounding support is itself inferred.",
    ),
    (
        "flag_neighbours_with_term", "why",
        lambda v: isinstance(v, int) and v > 0,
        lambda v: f"{v} interaction partner{'s' if v != 1 else ''} already "
                  f"carr{'y' if v != 1 else 'ies'} this term.",
    ),
    (
        "flag_independent_primary_sources", "why",
        lambda v: isinstance(v, int) and v >= 2,
        lambda v: f"The surrounding annotations trace back to {v} independent "
                  f"published results, not one.",
    ),
    (
        "flag_independent_primary_sources", "caution",
        lambda v: v == 1,
        lambda v: "All the surrounding annotations trace back to a single "
                  "published result, so the support is thinner than the "
                  "number of annotations suggests.",
    ),
    (
        "flag_independent_primary_sources", "caution",
        lambda v: v == 0,
        lambda v: "None of the surrounding annotations trace back to a primary "
                  "experimental result; they are inferred or automated.",
    ),
    (
        "flag_provenance_collapse_ratio", "caution",
        lambda v: isinstance(v, (int, float)) and v >= 3,
        lambda v: f"Apparent support is inflated roughly {v:.0f}-fold: that "
                  f"many annotations per independent result.",
    ),
    (
        "flag_object_already_on_subject", "caution",
        lambda v: v is True,
        lambda v: "This label is already recorded on this subject in the snapshot.",
    ),
]


def interpret_flags(flags: dict[str, Any]) -> dict[str, list[str]]:
    """-> {"why": [...], "caution": [...]} in plain language."""
    out: dict[str, list[str]] = {"why": [], "caution": []}
    for name, section, predicate, sentence in FLAG_RULES:
        if name not in flags:
            continue
        value = flags[name]
        try:
            fires = predicate(value)
        except TypeError:
            continue
        if fires:
            text = sentence(value)
            if text not in out[section]:
                out[section].append(text)
    return out


#: (flag, what it would have checked). A package from a model with no ontology
#: and no curated neighbourhood carries none of these, and a brief that simply
#: omits them reads as though the checks passed.
OPTIONAL_CHECKS: list[tuple[str, str]] = [
    ("flag_support_is_circular",
     "whether the supporting links are of a kind the model trained on"),
    ("flag_neighbours_with_term",
     "whether neighbours already carry the predicted label"),
    ("flag_ancestor_already_annotated",
     "whether something broader is already recorded"),
    ("flag_survives_without_graph",
     "whether the model gives the same answer without the graph"),
]


def missing_checks(flags: dict[str, Any]) -> list[str]:
    """Checks this package carries no answer for.

    A flag that is absent, or present but null, was never computed: the
    adapter did not supply what it needs. Saying so is the difference between
    "nothing was wrong" and "nobody looked".
    """
    return [description for name, description in OPTIONAL_CHECKS
            if flags.get(name) is None]


def disconfirmers(flags: dict[str, Any]) -> list[str]:
    """What observation would move the verdict, stated as something to look for."""
    out = []
    if flags.get("flag_experimental_neighbours") == 0:
        out.append("An experimentally coded annotation on any interaction "
                   "partner would strengthen this considerably.")
    hub = flags.get("flag_hub_concentration")
    if isinstance(hub, (int, float)) and hub >= 0.5:
        out.append("Support that does not route through the dominant hub "
                   "would make this much more convincing.")
    if flags.get("flag_independent_primary_sources") in (0, 1):
        out.append("A second, independent experimental report of this process "
                   "in a partner gene would change the picture.")
    if flags.get("flag_support_is_circular") is True:
        out.append("Any support from a data type the model did not train on "
                   "would turn this from circular into independent.")
    out.append("A published report of this gene in this process would move it "
               "from a bench question to a curation task.")
    return out


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def render_brief(
    prediction: dict,
    evidence: list[dict] | None = None,
    history: list[dict] | None = None,
    quality: dict | None = None,
    literature: dict | None = None,
) -> str:
    """One page of markdown. Inputs are query results; nothing is fetched here."""
    evidence = evidence or []
    history = history or []
    flags = {k: v for k, v in prediction.items() if k.startswith("flag_")}
    reading = interpret_flags(flags)

    gene = prediction.get("gene_label") or prediction.get("gene") or prediction.get("src_key")
    term = prediction.get("term_label") or prediction.get("term") or prediction.get("dst_key")
    term_id = prediction.get("dst_key", "")

    lines = [f"# {gene} → {term}" + (f" ({term_id})" if term_id and term_id != term else "")]

    meta = []
    score = prediction.get("score")
    if isinstance(score, (int, float)):
        meta.append(f"model score {score:.2f}")
    if prediction.get("model"):
        meta.append(str(prediction["model"]))
    if prediction.get("rank"):
        meta.append(f"rank {prediction['rank']}")
    if meta:
        lines += ["", " · ".join(meta)]

    lines += ["", "## Why the model proposes this", ""]
    if reading["why"]:
        lines += [f"- {s}" for s in reading["why"]]
    else:
        lines.append("- No supporting pattern survived the checks; the score is "
                     "the only thing in favour.")

    if evidence:
        lines += ["", "Strongest links in the explanation:", ""]
        for row in evidence[:5]:
            weight = row.get("weight")
            suffix = f" (weight {weight:.2f})" if isinstance(weight, (int, float)) else ""
            lines.append(
                f"- {row.get('source', '?')} –{row.get('rel_type', '?')}→ "
                f"{row.get('target', '?')}{suffix}"
            )

    absent = missing_checks(flags)
    if reading["caution"] or absent:
        lines += ["", "## Treat with caution", ""]
        lines += [f"- {s}" for s in reading["caution"]]
        if absent:
            lines.append(
                "- Not checked here: "
                + "; ".join(absent)
                + ". These need inputs the package does "
                  "not carry, so their absence is not a pass."
            )

    if quality:
        kept = quality.get("kept_edges")
        candidates = quality.get("candidate_edges")
        fidelity = quality.get("fidelity")
        bits = []
        if kept is not None and candidates:
            bits.append(f"the explanation kept {kept} of {candidates} candidate links")
            reachable = quality.get("reachable_edges")
            if reachable:
                bits.append(f"only {reachable} of those could influence the answer")
        if isinstance(fidelity, (int, float)):
            bits.append(f"fidelity {fidelity:.2f}")
        else:
            bits.append("fidelity was not computed for this run")
        lines += ["", "## How good is the explanation", "", "- " + "; ".join(bits) + "."]

    lines += ["", "## What would settle it", ""]
    lines += [f"- {s}" for s in disconfirmers(flags)]

    lines += ["", "## Already reported?", ""]
    if literature:
        status = literature.get("status", "unknown")
        lines.append(f"- {literature.get('summary', status)}")
        for ref in literature.get("references", [])[:5]:
            lines.append(f"  - {ref}")
    else:
        lines.append("- Not checked. Run the literature step before sending "
                     "this to a bench scientist.")

    if history:
        lines += ["", "## History", ""]
        for item in history:
            label = VERDICTS.get(item.get("verdict", ""), item.get("verdict", "?"))
            date = str(item.get("at", ""))[:10]
            note = f" — {item['note']}" if item.get("note") else ""
            lines.append(f"- {date}: **{item.get('verdict')}** ({label}) "
                         f"by {item.get('by', '?')}{note}")

    lines += ["", "---", "",
              "*Generated from an evidence package. A prediction here is a "
              "hypothesis: the model scores it highly given the curated graph, "
              "which is not evidence that it is true.*"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    """Generate briefs from an evidence package.

        python -m gnninspect.brief --store evidence/v1.rl --out briefs/ \
            --feedback feedback.rl --limit 20
    """
    import argparse
    from pathlib import Path

    from agent.queries import EVIDENCE, EXPLANATION_QUALITY, TRIAGE
    from .feedback import FeedbackStore

    ap = argparse.ArgumentParser(description="render scientist-facing briefs")
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feedback", default=None,
                    help="feedback store, to include history and skip settled pairs")
    ap.add_argument("--literature", default=None,
                    help="literature.json from gnninspect.literature")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--max-hub", type=float, default=0.5)
    ap.add_argument("--include-weak", action="store_true",
                    help="do not filter on the flags; brief everything")
    args = ap.parse_args(argv)

    import relate

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = relate.connect(args.store)
    feedback = FeedbackStore(relate.connect(args.feedback)) if args.feedback else None
    settled = feedback.settled() if feedback else set()
    import json as _json
    literature = (
        _json.loads(Path(args.literature).read_text()) if args.literature else {}
    )

    rows = [dict(r) for r in conn.execute(TRIAGE, {
        "limit": args.limit,
        "max_hub": None if args.include_weak else args.max_hub,
        "exclude_circular": not args.include_weak,
        "exclude_tautological": not args.include_weak,
    })]

    written = 0
    for row in rows:
        from .feedback import pair_key as make_pair_key
        if make_pair_key(row["gene"], row["term"]) in settled:
            continue
        prediction = {
            "src_key": row["gene"], "dst_key": row["term"],
            "score": row.get("score"), "model": row.get("model"),
            "flag_hub_concentration": row.get("hub"),
            "flag_support_is_circular": row.get("circular"),
            "flag_ancestor_already_annotated": row.get("tautological"),
            "flag_neighbours_with_term": row.get("neighbours"),
            "flag_experimental_neighbours": row.get("experimental_neighbours"),
            "flag_survives_without_graph": row.get("survives_without_graph"),
            "flag_kept_every_reachable_edge": row.get("kept_every_reachable_edge"),
        }
        evidence = [dict(r) for r in conn.execute(EVIDENCE, {"id": row["id"], "limit": 10})]
        quality_rows = [dict(r) for r in conn.execute(EXPLANATION_QUALITY, {"id": row["id"]})]
        history = feedback.history(row["gene"], row["term"]) if feedback else []

        text = render_brief(
            prediction, evidence=evidence,
            quality=quality_rows[0] if quality_rows else None,
            history=history,
            literature=literature.get(make_pair_key(row["gene"], row["term"])),
        )
        safe = f"{row['gene']}__{row['term']}".replace(":", "_").replace("/", "_")
        (out_dir / f"{safe}.md").write_text(text)
        written += 1

    print(f"wrote {written} brief(s) to {out_dir}"
          + (f", skipped {len(rows) - written} already settled" if settled else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
