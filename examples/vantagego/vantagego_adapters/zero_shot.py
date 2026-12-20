"""Read VantageGO's zero-shot link predictions into the evidence schema.

This is the link predictor: protein–GO pairs scored for terms the model never
saw in training, through term semantics and ontology structure rather than a
fixed label column. It is the model whose evidence most needs packaging,
because a reader cannot check a zero-shot claim by looking at the training set.

Its explanation run writes, per (protein, term) pair, the logit split into
parts that sum to it:

    embed          protein-term match in the learned space
    embed_no_id    the same match with learned term identity removed
    term_bias      the term's own bias
    prior          the hierarchical prior (an unseen term inherits its ancestors')
    nbr_*          neighbour-label features, per graph
    weak_*         weak-label features (IEA, homology, phylogenetic), per group

plus the three trained terms closest to this one in term space, with their
similarities -- which for an unseen term is the evidence that matters: what
known thing is the model treating it as.

Two things here are not in the frozen GNN's explanations and are kept as
first-class facts:

* ``visible_count`` -- training proteins the term had. Zero is the real
  zero-shot case.
* ``beats_parent`` -- whether the prediction beat the frozen GNN's best score
  among the term's parents. A zero-shot prediction that cannot beat "its parent
  is predicted" has added nothing, and this is measured rather than guessed.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterator

from prediction_evidence.evidence import EvidenceEdge, Explanation, Prediction
from .vantagego import PROTEIN_LABEL, TERM_LABEL, _bool, _float, _int, safe_type

log = logging.getLogger(__name__)

PART_LABEL = "LogitPart"

#: Columns of explain_examples.tsv that are additive parts of the logit.
#: Anything matching these prefixes is treated as a part, so a run that adds a
#: new weak-label group needs no change here.
PART_PREFIXES = ("embed", "term_bias", "prior", "nbr_", "weak_")

#: Not parts, despite matching a prefix above.
NOT_PARTS = {"embed_no_id"}

RARITY_ORDER = ("zero", "rare", "known")


def _rows(path: Path) -> Iterator[dict]:
    with open(path, newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def part_columns(header: list[str]) -> list[str]:
    return [
        c for c in header
        if c.startswith(PART_PREFIXES) and c not in NOT_PARTS
        and not c.startswith("lead_")
    ]


# ---------------------------------------------------------------------------
# the parent baseline
# ---------------------------------------------------------------------------

def read_story(report_dir: Path) -> dict[tuple[str, str], dict]:
    """(aspect, go_id) -> the term's row of zero_shot_story_terms.tsv.

    Holds the comparison that matters: average precision of the zero-shot
    model against the frozen GNN and against the best of the term's parents.
    """
    path = report_dir / "zero_shot_story_terms.tsv"
    if not path.exists():
        return {}
    out: dict[tuple[str, str], dict] = {}
    for row in _rows(path):
        key = (row.get("aspect", ""), row.get("go_id", ""))
        # Several folds per term; keep the one with most positives, since a
        # term with three positives in one fold and none in another should be
        # judged on the fold that could show anything.
        existing = out.get(key)
        if existing is None or _float(row.get("n_pos")) > _float(existing.get("n_pos")):
            out[key] = row
    return out


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------

def build_predictions(
    report_dir: str | Path,
    *,
    examples: str = "explain_examples.tsv",
    rarity: set[str] | None = None,
    aspects: set[str] | None = None,
    positives_only: bool = False,
    min_abs_part: float = 0.0,
    run_id: str = "",
) -> list[Prediction]:
    """One Prediction per (protein, term) pair in the explanation table.

    rarity          keep only these buckets, e.g. {"zero"} for true zero-shot
    positives_only  keep only pairs the held-out protein actually has
    min_abs_part    drop logit parts below this magnitude from the evidence
    """
    report_dir = Path(report_dir)
    path = report_dir / examples
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run the explanation step "
            f"(zero_shot --explain-top K --fold N) first"
        )

    story = read_story(report_dir)
    run = run_id or report_dir.name

    with open(path, newline="") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
    parts = part_columns(header)
    if not parts:
        raise ValueError(f"{path} has no recognisable logit-part columns")

    predictions: list[Prediction] = []
    for row in _rows(path):
        if aspects and row.get("aspect") not in aspects:
            continue
        if rarity and row.get("rarity") not in rarity:
            continue
        if positives_only and not _bool(row.get("label")) and row.get("label") != "1":
            continue

        evidence: list[EvidenceEdge] = []
        for column in parts:
            value = _float(row.get(column))
            if abs(value) < min_abs_part:
                continue
            # A logit part is a contribution, not a relationship between two
            # entities, so it is reified as its own node rather than forced
            # into an edge between protein and term.
            evidence.append(EvidenceEdge(
                src_key=row["protein"],
                dst_key=f"{row['protein']}|{row['go_id']}|{column}",
                rel_type=safe_type(f"part_{column}"),
                weight=value,
                src_label=PROTEIN_LABEL,
                dst_label=PART_LABEL,
            ))

        term_key = (row.get("aspect", ""), row.get("go_id", ""))
        term_story = story.get(term_key, {})

        embed = _float(row.get("embed"))
        embed_no_id = _float(row.get("embed_no_id"))

        prediction = Prediction(
            src_key=row["protein"],
            dst_key=row["go_id"],
            src_label=PROTEIN_LABEL,
            dst_label=TERM_LABEL,
            score=_float(row.get("score")),
            model=f"zero_shot/{run}",
            version=run,
            rank=None,
            explanation=Explanation(
                method=f"zero_shot_logit_parts:{run}",
                evidence=evidence,
                candidate_edges=len(parts),
                fidelity=None,      # the parts are exact, not an attribution
                threshold=min_abs_part or None,
                hyperparameters={
                    "parts": parts,
                    "logit": _float(row.get("logit")),
                    "fold": row.get("fold", ""),
                },
            ) if evidence else None,
        )

        prediction.flags = {
            "aspect": row.get("aspect", ""),
            "rarity": row.get("rarity", ""),
            "visible_count": _int(row.get("visible_count"), 0),
            "is_zero_shot": row.get("rarity") == "zero"
                            or _int(row.get("visible_count"), -1) == 0,
            "held_out_label": _bool(row.get("label")) or row.get("label") == "1",
            "in_top": _bool(row.get("in_top")),
            "logit": _float(row.get("logit")),
            # The parts are additive and exact, so this is not an estimate:
            # how much of the match survives removing learned term identity.
            "identity_free_match": embed_no_id,
            "identity_reliance": round(embed - embed_no_id, 4),
            "nearest_trained_terms": [
                row.get(f"nn{i}", "") for i in (1, 2, 3) if row.get(f"nn{i}")
            ],
            "nearest_trained_similarity": [
                _float(row.get(f"nn{i}_sim")) for i in (1, 2, 3)
                if row.get(f"nn{i}_sim")
            ],
            "fold": row.get("fold", ""),
        }

        if term_story:
            prediction.flags.update({
                "beats_parent_baseline": _bool(term_story.get("beats_parent"))
                                         or term_story.get("beats_parent") == "1.0",
                "ap_vs_parent_difference": _float(term_story.get("diff_vs_parent")),
                "ap_zero_shot": _float(term_story.get("ap_raw")),
                "ap_frozen_gnn": _float(term_story.get("ap_frozen_gnn")),
                "ap_parent_gnn": _float(term_story.get("ap_parent_gnn")),
                "term_positives": _int(term_story.get("n_pos"), 0),
            })

        predictions.append(prediction)

    log.info("%s: %d pairs, %d zero-shot", path,
             len(predictions), sum(1 for p in predictions if p.flags.get("is_zero_shot")))
    return predictions


def nearest_term_edges(predictions) -> list[tuple]:
    """(rel_type, src_label, src_key, dst_label, dst_key, props) for the
    Term -> nearest trained Term edges, for the packager's context_edges."""
    seen: set[tuple[str, str]] = set()
    out = []
    for p in predictions:
        terms = p.flags.get("nearest_trained_terms") or []
        sims = p.flags.get("nearest_trained_similarity") or []
        for rank, term in enumerate(terms):
            if not term or (p.dst_key, term) in seen:
                continue
            seen.add((p.dst_key, term))
            out.append((
                "NEAREST_TRAINED", TERM_LABEL, p.dst_key, TERM_LABEL, term,
                {"similarity": sims[rank] if rank < len(sims) else None,
                 "rank": rank + 1},
            ))
    return out


def schema(predictions) -> tuple[set[str], set[str], dict[str, str]]:
    rel_types = {"NEAREST_TRAINED"}
    for p in predictions:
        for e in (p.explanation.evidence if p.explanation else []):
            rel_types.add(e.rel_type)
    return (
        {PROTEIN_LABEL, TERM_LABEL, PART_LABEL},
        rel_types,
        {PROTEIN_LABEL: "accession", TERM_LABEL: "go_id", PART_LABEL: "key"},
    )
