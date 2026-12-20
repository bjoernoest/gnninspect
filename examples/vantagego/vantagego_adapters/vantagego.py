"""Read VantageGO's own explanation tables into the evidence schema.

The VantageGO GNN is multi-label node classification over torch-sparse
products -- not PyTorch Geometric, and not link prediction -- and it already
ships an explanation run that compares integrated gradients, label
contribution and GNNExplainer, with AOPC faithfulness and a model-randomisation
sanity check.

So there is nothing to re-explain. This adapter consumes what the explanation
run already wrote:

    reports/<run>/explain/cases.tsv        one row per (protein, term) case
    reports/<run>/explain/neighbours.tsv   per-neighbour contribution per case
    reports/<run>/explain/faithfulness.tsv AOPC per explanation method
    reports/<run>/explain/sanity.tsv       randomisation Spearman per level
    reports/<run>/explain/channels_exact.tsv  STRING channel shares

A neighbour row carries the contribution split the model actually makes:
``mp`` is the message-passing part, ``label`` the guilt-by-association part,
and ``total`` their sum. That split is kept on the evidence edge rather than
flattened, because "the partners pushed this up" and "the partners already
carry this term" are different claims.
"""
from __future__ import annotations

import csv
import re
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from prediction_evidence.evidence import EvidenceEdge, Explanation, Prediction

log = logging.getLogger(__name__)

PROTEIN_LABEL = "Protein"
TERM_LABEL = "Term"


def _rows(path: Path) -> Iterator[dict]:
    with open(path, newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def _float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: str | None, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bool(value: str | None) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


# ---------------------------------------------------------------------------
# run-level quality
# ---------------------------------------------------------------------------

@dataclass
class RunQuality:
    """Faithfulness and sanity are reported per method and per level for the
    whole run, not per case, so they attach to every explanation from it."""
    faithfulness: dict[str, dict[str, float]]      # method -> metrics
    sanity: dict[str, dict[str, float]]            # level -> metrics
    channel_shares: dict[str, float]               # channel -> share

    def fidelity_for(self, method: str) -> float | None:
        entry = self.faithfulness.get(method)
        if not entry:
            return None
        # AOPC deletion: how far the score falls as the top evidence is removed.
        return entry.get("aopc_deletion")

    def worst_sanity(self) -> float | None:
        """Largest absolute randomisation correlation across levels.

        Near zero is what you want: an explanation that survives randomising
        the model was not explaining the model.
        """
        values = [
            abs(metrics.get("median_spearman", 0.0))
            for metrics in self.sanity.values()
            if "median_spearman" in metrics
        ]
        return max(values) if values else None


def read_quality(explain_dir: Path) -> RunQuality:
    faithfulness: dict[str, dict[str, float]] = {}
    path = explain_dir / "faithfulness.tsv"
    if path.exists():
        for row in _rows(path):
            faithfulness[row["method"]] = {
                "cases": _float(row.get("cases")),
                "aopc_deletion": _float(row.get("aopc_deletion")),
                "aopc_insertion": _float(row.get("aopc_insertion")),
                "lo": _float(row.get("lo")),
                "hi": _float(row.get("hi")),
            }

    sanity: dict[str, dict[str, float]] = {}
    path = explain_dir / "sanity.tsv"
    if path.exists():
        for row in _rows(path):
            sanity[row["level"]] = {
                "cases": _float(row.get("cases")),
                "median_spearman": _float(row.get("median_spearman")),
                "mean_spearman": _float(row.get("mean_spearman")),
            }

    channels: dict[str, float] = {}
    path = explain_dir / "channels_exact.tsv"
    if path.exists():
        for row in _rows(path):
            if row.get("aspect") == "all":
                channels[row["category"]] = _float(row.get("share"))

    return RunQuality(faithfulness, sanity, channels)


# ---------------------------------------------------------------------------
# cases and neighbours
# ---------------------------------------------------------------------------

def read_cases(explain_dir: Path, aspects: set[str] | None = None) -> dict[str, dict]:
    """case_id -> the case row, filtered by aspect if asked."""
    out: dict[str, dict] = {}
    for row in _rows(explain_dir / "cases.tsv"):
        if aspects and row.get("aspect") not in aspects:
            continue
        out[row["case_id"]] = row
    return out


def read_neighbours(
    explain_dir: Path,
    case_ids: Iterable[str],
    model: str = "gnn",
) -> dict[str, list[dict]]:
    """case_id -> its neighbour rows, for one model."""
    wanted = set(case_ids)
    out: dict[str, list[dict]] = defaultdict(list)
    for row in _rows(explain_dir / "neighbours.tsv"):
        if row.get("model") != model:
            continue
        if row["case_id"] in wanted:
            out[row["case_id"]].append(row)
    return out


#: Cypher relationship types cannot be parameters, so they are validated as
#: identifiers downstream. Real channel names contain spaces
#: ("shared partners"), which would be refused there.
_UNSAFE = re.compile(r"[^A-Za-z0-9_]+")


def safe_type(name: str) -> str:
    cleaned = _UNSAFE.sub("_", str(name)).strip("_")
    if not cleaned:
        return "unknown"
    return cleaned if cleaned[0].isalpha() or cleaned[0] == "_" else f"r_{cleaned}"


def relation_type(row: dict, split_channels: bool) -> str:
    """Relationship type for an evidence edge.

    With split_channels the STRING channel becomes part of the type, so a
    prediction resting entirely on text mining is visible as such instead of
    being pooled into one "string" relation.
    """
    relation = (row.get("relation") or "unknown").strip()
    channel = (row.get("channel") or "").strip()
    if split_channels and channel and channel.lower() not in {"", "-", "none"}:
        return safe_type(f"{relation}_{channel}")
    return safe_type(relation)


def build_predictions(
    explain_dir: str | Path,
    *,
    model: str = "gnn",
    aspects: set[str] | None = None,
    min_abs_weight: float = 0.0,
    split_channels: bool = True,
    version: str = "",
) -> list[Prediction]:
    """Turn one explanation run into Prediction objects with their evidence."""
    explain_dir = Path(explain_dir)
    quality = read_quality(explain_dir)
    cases = read_cases(explain_dir, aspects)
    neighbours = read_neighbours(explain_dir, cases, model=model)

    fidelity = quality.fidelity_for(model) or quality.fidelity_for("ig")
    run_name = explain_dir.parent.name or explain_dir.name

    predictions: list[Prediction] = []
    for case_id, case in cases.items():
        rows = neighbours.get(case_id, [])
        candidates = len(rows)

        kept: list[EvidenceEdge] = []
        for row in rows:
            weight = _float(row.get("total"))
            if abs(weight) < min_abs_weight:
                continue
            kept.append(EvidenceEdge(
                src_key=case["protein"],
                dst_key=row["neighbour"],
                rel_type=relation_type(row, split_channels),
                weight=weight,
                src_label=PROTEIN_LABEL,
                dst_label=PROTEIN_LABEL,
            ))

        prediction = Prediction(
            src_key=case["protein"],
            dst_key=case["term"],
            src_label=PROTEIN_LABEL,
            dst_label=TERM_LABEL,
            score=_float(case.get("ref_score")),
            model=f"{run_name}/{model}",
            version=version or run_name,
            rank=_int(case.get("rank")),
            explanation=Explanation(
                method=f"vantagego:{model}",
                evidence=kept,
                candidate_edges=candidates,
                fidelity=fidelity,
                threshold=min_abs_weight or None,
                hyperparameters={
                    "split_channels": split_channels,
                    "aopc_insertion": (quality.faithfulness.get(model) or {}).get(
                        "aopc_insertion"
                    ),
                    "worst_sanity_spearman": quality.worst_sanity(),
                },
            ) if rows else None,
        )

        # Facts the VantageGO run already establishes, kept as flags so the
        # brief and the agent see them next to the computed ones.
        prediction.flags = {
            "aspect": case.get("aspect", ""),
            "term_name": case.get("name", ""),
            "information_accretion": _float(case.get("ia")),
            "has_network_evidence": _bool(case.get("has_network")),
            "case_id": case_id,
            "explanation_fidelity_aopc_deletion": fidelity,
            "randomisation_spearman_worst": quality.worst_sanity(),
        }
        predictions.append(prediction)

    log.info(
        "%s: %d cases, %d with neighbours, fidelity %s",
        explain_dir, len(cases), sum(1 for p in predictions if p.explanation),
        f"{fidelity:.3f}" if fidelity is not None else "unknown",
    )
    return predictions


def contribution_split(explain_dir: str | Path, model: str = "gnn") -> dict[str, float]:
    """Share of absolute contribution from message passing vs label transfer.

    The two are different claims about a prediction, and the ratio says which
    one the model is actually leaning on.
    """
    explain_dir = Path(explain_dir)
    mp_total = label_total = 0.0
    for row in _rows(explain_dir / "neighbours.tsv"):
        if row.get("model") != model:
            continue
        mp_total += abs(_float(row.get("mp")))
        label_total += abs(_float(row.get("label")))
    grand = mp_total + label_total
    if grand == 0:
        return {"message_passing": 0.0, "label_transfer": 0.0}
    return {
        "message_passing": round(mp_total / grand, 4),
        "label_transfer": round(label_total / grand, 4),
    }


def schema(predictions: Iterable[Prediction]) -> tuple[set[str], set[str], dict[str, str]]:
    """(node_labels, rel_types, key_properties) for the packager."""
    rel_types: set[str] = set()
    for p in predictions:
        for e in (p.explanation.evidence if p.explanation else []):
            rel_types.add(e.rel_type)
    return (
        {PROTEIN_LABEL, TERM_LABEL},
        rel_types or {"string"},
        {PROTEIN_LABEL: "accession", TERM_LABEL: "go_id"},
    )
