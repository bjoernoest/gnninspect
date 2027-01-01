"""Adapter: a PyTorch Geometric explanation of a Cora paper's topic.

The example is node classification read as a link: a paper is predicted to
belong to a topic, and the citations around it are the evidence. That is the
same shape as the gene-function case -- subject, object, a mask over the
neighbourhood -- on data anybody can download.

Nothing here imports torch. `run_demo.py` does the model work and hands this a
plain record per case, which is also what `tests/fixture.json` holds, so the
adapter is testable without a model and CI needs no GPU.

A record:

    {"paper": "paper_1842", "topic": "Neural_Networks", "score": 0.97,
     "rank": 1, "true_topic": "Neural_Networks", "split": "test",
     "candidate_edges": 812, "reachable_edges": 96,
     "without_graph": {"topic": "Theory", "score": 0.22}, "fidelity": 0.41, "threshold": 0.2,
     "hyperparameters": {...},
     "evidence": [{"src": "paper_1842", "dst": "paper_9", "weight": 0.83}, ...],
     "neighbour_topics": {"paper_9": ["Neural_Networks"], ...},
     "known_topics": ["Theory"],
     "vocabulary": [{"paper": "paper_31", "shared": 7, "weight": 0.6}, ...]}
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gnninspect.evidence import (
    EvidenceEdge, Explanation, Prediction, sanity_flags,
)

MODEL = "cora_gcn"
#: The only relationship the model message-passes over. Named here because the
#: circularity check needs to know what the model was trained on, and on Cora
#: the answer is "everything it is now citing as support".
TRAINING_REL_TYPES = {"CITES"}

PAPER, TOPIC = "Paper", "Topic"
KEY_PROPERTIES = {PAPER: "paper_id", TOPIC: "topic"}
NODE_LABELS = {PAPER, TOPIC}
REL_TYPES = {"CITES", "HAS_TOPIC", "SHARES_VOCABULARY"}


def _evidence(record: dict) -> list[EvidenceEdge]:
    return [
        EvidenceEdge(
            src_key=e["src"], rel_type="CITES", dst_key=e["dst"],
            weight=float(e["weight"]), hop=int(e.get("hop", 1)),
            src_label=PAPER, dst_label=PAPER,
        )
        for e in record.get("evidence", [])
    ]


def build_predictions(
    records: Iterable[dict],
    version: str,
    *,
    min_abs_weight: float = 0.0,
) -> list[Prediction]:
    """One Prediction per record, with the checks the data supports.

    `version` identifies the training run: the prediction id is derived from
    (subject, object, model, version), so two runs of the same model stay
    separate while a rerun of one run resolves to the same nodes.
    """
    predictions = []
    for record in records:
        evidence = [e for e in _evidence(record)
                    if abs(e.weight) >= min_abs_weight]
        prediction = Prediction(
            src_key=record["paper"], dst_key=record["topic"],
            src_label=PAPER, dst_label=TOPIC,
            score=float(record["score"]), model=MODEL, version=version,
            rank=record.get("rank"),
            explanation=Explanation(
                method="gnnexplainer",
                evidence=evidence,
                candidate_edges=int(record["candidate_edges"]),
                fidelity=record.get("fidelity"),
                threshold=record.get("threshold"),
                hyperparameters=record.get("hyperparameters", {}),
                reachable_edges=record.get("reachable_edges"),
            ),
        )
        alone = record.get("without_graph")
        # neighbour_topics is what the TRAINING split knows about the cited
        # papers. Using the test labels here would be leaking the answer into
        # the evidence, which is the exact failure this package exists to make
        # visible in other people's pipelines.
        neighbour_topics = {
            paper: set(topics)
            for paper, topics in (record.get("neighbour_topics") or {}).items()
        }
        neighbour_topics.setdefault(record["paper"], set(record.get("known_topics") or []))
        prediction.flags = sanity_flags(
            prediction,
            neighbour_terms=neighbour_topics,
            annotated_terms={record["paper"]: set(record.get("known_topics") or [])},
            training_rel_types=TRAINING_REL_TYPES,
            without_graph=(alone["topic"] == record["topic"], alone["score"])
            if alone else None,
        )
        # Cora has a held-out label, which a real prediction task does not.
        # It is recorded as its own flag and never fed to the checks above.
        if record.get("true_topic"):
            prediction.flags["held_out_topic"] = record["true_topic"]
            prediction.flags["matches_held_out_topic"] = (
                record["true_topic"] == record["topic"]
            )
        prediction.flags["split"] = record.get("split", "")
        predictions.append(prediction)
    return predictions


def vocabulary_predictions(
    records: Iterable[dict],
    version: str,
) -> tuple[list[Prediction], list[tuple]]:
    """The same predictions carrying a second, separately named explanation.

    The layer is papers sharing the subject's rarest vocabulary. It is NOT
    independent evidence: the words are the model's input features, so this is
    a different view of the same signal, not a second opinion. It is here
    because it shows what layering does -- the Prediction id is unchanged, the
    Explanation id carries the method, so neither overwrites the other.
    """
    predictions, context = [], []
    for record in records:
        overlaps = record.get("vocabulary") or []
        if not overlaps:
            continue
        evidence = [
            EvidenceEdge(
                src_key=record["paper"], rel_type="SHARES_VOCABULARY",
                dst_key=item["paper"], weight=float(item["weight"]), hop=1,
                src_label=PAPER, dst_label=PAPER,
            )
            for item in overlaps
        ]
        prediction = Prediction(
            src_key=record["paper"], dst_key=record["topic"],
            src_label=PAPER, dst_label=TOPIC,
            score=float(record["score"]), model=MODEL, version=version,
            rank=record.get("rank"),
            explanation=Explanation(
                method="vocabulary_overlap",
                evidence=evidence,
                candidate_edges=int(record.get("vocabulary_candidates", len(overlaps))),
                # No fidelity: this is not an attribution of the model's output,
                # and claiming one would be inventing a number.
                hyperparameters={"derived_from": "bag-of-words features",
                                 "independent_of_model_input": False},
            ),
        )
        predictions.append(prediction)
        context.extend(
            ("SHARES_VOCABULARY", PAPER, record["paper"], PAPER, item["paper"],
             {"shared_words": int(item.get("shared", 0))})
            for item in overlaps
        )
    return predictions, context


def node_properties(records: Sequence[dict]) -> dict[tuple[str, str], dict]:
    """What the store should carry about each paper and topic."""
    props: dict[tuple[str, str], dict] = {}
    for record in records:
        props[(PAPER, record["paper"])] = {
            "split": record.get("split", ""),
            "degree": record.get("degree", 0),
        }
        props[(TOPIC, record["topic"])] = {"source": "cora"}
        for paper, topics in (record.get("neighbour_topics") or {}).items():
            props.setdefault((PAPER, paper), {"split": "train" if topics else ""})
    return props


def context_edges(records: Iterable[dict]) -> list[tuple]:
    """Citations and the topics already known, as real relationships.

    HAS_TOPIC is only ever written for the training split: it is what a reader
    is allowed to check the prediction against.
    """
    edges: list[tuple] = []
    seen: set[tuple] = set()
    for record in records:
        for e in record.get("evidence", []):
            key = ("CITES", e["src"], e["dst"])
            if key not in seen:
                seen.add(key)
                edges.append(("CITES", PAPER, e["src"], PAPER, e["dst"], {}))
        for paper, topics in (record.get("neighbour_topics") or {}).items():
            for topic in topics:
                key = ("HAS_TOPIC", paper, topic)
                if key not in seen:
                    seen.add(key)
                    edges.append(("HAS_TOPIC", PAPER, paper, TOPIC, topic,
                                  {"source": "cora training split"}))
    return edges


def schema() -> dict[str, Any]:
    return {"node_labels": NODE_LABELS, "rel_types": REL_TYPES,
            "key_properties": KEY_PROPERTIES}
