"""Pure logic for turning predictions and explanations into an evidence package.

No torch, no database driver: everything here is data in, data out, so it can
be tested without a GPU or a store. The I/O lives in package_relate.py.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# identifiers
# ---------------------------------------------------------------------------

def prediction_id(src_key: str, dst_key: str, model: str, version: str) -> str:
    """Stable, content-derived id: the same prediction keeps its id on a rerun."""
    blob = f"{model}\x1f{version}\x1f{src_key}\x1f{dst_key}".encode()
    return "p_" + hashlib.sha256(blob).hexdigest()[:16]


def edge_key(src_key: str, rel_type: str, dst_key: str) -> str:
    """Key for a reified edge. Relate has no relationship-to-relationship edges,
    so an explanation's evidence points at these instead."""
    return f"{src_key}|{rel_type}|{dst_key}"


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def select_predictions(
    predictions: Sequence[dict],
    limit: int,
    strategy: str = "stratified",
    bands: int = 4,
    seed: int = 0,
) -> list[dict]:
    """Choose which predictions to explain.

    Explaining everything is not affordable, and explaining only the top scores
    tells you nothing about where the model is wrong. "stratified" spreads the
    sample across score bands so the package contains weak cases too.
    """
    if limit <= 0 or not predictions:
        return []
    ranked = sorted(predictions, key=lambda p: -float(p["score"]))
    if strategy == "top":
        return ranked[:limit]
    if strategy == "random":
        rng = random.Random(seed)
        return rng.sample(ranked, min(limit, len(ranked)))
    if strategy != "stratified":
        raise ValueError(f"unknown strategy {strategy!r}")

    if not ranked:
        return []
    hi = float(ranked[0]["score"])
    lo = float(ranked[-1]["score"])
    span = hi - lo
    buckets: dict[int, list[dict]] = defaultdict(list)
    for p in ranked:
        if span == 0:
            idx = 0
        else:
            frac = (float(p["score"]) - lo) / span
            idx = min(bands - 1, int(frac * bands))
        buckets[idx].append(p)

    rng = random.Random(seed)
    per_band = max(1, limit // max(1, len(buckets)))
    chosen: list[dict] = []
    # Highest band first, so a truncated sample still favours strong cases.
    for idx in sorted(buckets, reverse=True):
        pool = buckets[idx]
        take = min(per_band, len(pool), limit - len(chosen))
        if take <= 0:
            break
        chosen.extend(rng.sample(pool, take) if take < len(pool) else pool[:take])
    # Top up from the strongest remaining if rounding left room.
    if len(chosen) < limit:
        picked = {id(p) for p in chosen}
        for p in ranked:
            if len(chosen) >= limit:
                break
            if id(p) not in picked:
                chosen.append(p)
    return chosen[:limit]


# ---------------------------------------------------------------------------
# the package
# ---------------------------------------------------------------------------

@dataclass
class EvidenceEdge:
    src_key: str
    rel_type: str
    dst_key: str
    weight: float
    hop: int = 0
    src_label: str = ""
    dst_label: str = ""

    @property
    def key(self) -> str:
        return edge_key(self.src_key, self.rel_type, self.dst_key)


@dataclass
class Explanation:
    method: str
    evidence: list[EvidenceEdge]
    candidate_edges: int          # size of the computational subgraph
    fidelity: float | None = None
    threshold: float | None = None
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    # Edges that can influence the output at all. In a 2-layer GCN that is the
    # edges pointing at the subject or at one of its neighbours, which is often
    # far fewer than the subgraph holds. None when the adapter cannot say.
    reachable_edges: int | None = None

    @property
    def sparsity(self) -> float | None:
        """Share of the edges it could have kept that the mask did NOT keep.

        Measured against the edges that can influence the output when that
        count is known, and against the whole subgraph otherwise.
        """
        available = self.reachable_edges or self.candidate_edges
        if not available:
            return None
        return 1.0 - (len(self.evidence) / available)

    @property
    def kept_every_reachable_edge(self) -> bool | None:
        """True when the explanation selected nothing: it is all there was."""
        if not self.reachable_edges:
            return None
        return len(self.evidence) >= self.reachable_edges


@dataclass
class Prediction:
    src_key: str
    dst_key: str
    src_label: str
    dst_label: str
    score: float
    model: str
    version: str
    rank: int | None = None
    explanation: Explanation | None = None
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return prediction_id(self.src_key, self.dst_key, self.model, self.version)


# ---------------------------------------------------------------------------
# sanity flags
# ---------------------------------------------------------------------------

def evidence_type_shares(evidence: Iterable[EvidenceEdge]) -> dict[str, float]:
    """Share of total mask weight carried by each relationship type."""
    totals: Counter[str] = Counter()
    for e in evidence:
        totals[e.rel_type] += abs(float(e.weight))
    grand = sum(totals.values())
    if grand == 0:
        return {t: 0.0 for t in totals}
    return {t: w / grand for t, w in totals.items()}


def hub_concentration(evidence: Iterable[EvidenceEdge], target_keys: set[str]) -> float:
    """Largest share of mask weight routed through any single intermediate node.

    Close to 1.0 means the explanation rests on one hub, which in a PPI graph
    usually means the model found a popularity shortcut rather than biology.
    """
    per_node: Counter[str] = Counter()
    grand = 0.0
    for e in evidence:
        w = abs(float(e.weight))
        grand += w
        for key in (e.src_key, e.dst_key):
            if key not in target_keys:
                per_node[key] += w
    if grand == 0 or not per_node:
        return 0.0
    return max(per_node.values()) / grand


def sanity_flags(
    prediction: Prediction,
    *,
    neighbour_terms: dict[str, set[str]] | None = None,
    experimental_codes: frozenset[str] = frozenset({"IDA", "IMP", "IPI", "IGI", "IEP"}),
    annotations: dict[tuple[str, str], str] | None = None,
    ancestors: dict[str, set[str]] | None = None,
    annotated_terms: dict[str, set[str]] | None = None,
    training_rel_types: set[str] | None = None,
    without_graph: tuple[bool, float] | None = None,
) -> dict[str, Any]:
    """Checks that say how much a prediction is worth believing.

    neighbour_terms   gene key -> terms its interaction partners already carry
    annotations       (gene, term) -> GO evidence code, for the curated graph
    ancestors         term -> its ontology ancestors
    annotated_terms   gene -> terms already annotated to it
    training_rel_types relationship types the model was trained on, for the
                      circularity check
    without_graph     (same answer?, score) from running the model on the
                      subject alone, with no edges and the normalisation
                      recomputed. Masking edges is not the same test: it also
                      scales down the subject's own features.
    """
    ev = prediction.explanation.evidence if prediction.explanation else []
    shares = evidence_type_shares(ev)
    flags: dict[str, Any] = {
        "evidence_type_shares": shares,
        "hub_concentration": round(
            hub_concentration(ev, {prediction.src_key, prediction.dst_key}), 4
        ),
    }

    # Do the gene's interaction partners already carry this term, and is any of
    # that support experimental rather than inferred?
    if neighbour_terms is not None:
        partners = [
            g for g, terms in neighbour_terms.items()
            if prediction.dst_key in terms and g != prediction.src_key
        ]
        same = neighbour_terms.get(prediction.src_key, set())
        flags["neighbours_with_term"] = len(partners)
        # Named for any subject and object: this core is not GO-specific.
        flags["object_already_on_subject"] = prediction.dst_key in same
        if annotations is not None:
            flags["experimental_neighbours"] = sum(
                1 for g in partners
                if annotations.get((g, prediction.dst_key)) in experimental_codes
            )

    # A child term whose parent is already annotated is close to tautological.
    if ancestors is not None and annotated_terms is not None:
        anc = ancestors.get(prediction.dst_key, set())
        have = annotated_terms.get(prediction.src_key, set())
        overlap = anc & have
        flags["ancestor_already_annotated"] = bool(overlap)
        flags["ancestor_overlap"] = sorted(overlap)[:5]

    # If every bit of mass sits on relationship types the model trained on, the
    # "independent support" is the model repeating its input back.
    if training_rel_types is not None and shares:
        outside = sum(w for t, w in shares.items() if t not in training_rel_types)
        flags["independent_support_share"] = round(outside, 4)
        flags["support_is_circular"] = outside == 0.0

    # If the model answers the same without the graph, no set of edges can be
    # the reason for the answer, however good the picture of them looks.
    if without_graph is not None:
        same, score = without_graph
        flags["survives_without_graph"] = bool(same)
        flags["score_without_graph"] = round(float(score), 4)

    if prediction.explanation is not None:
        kept_all = prediction.explanation.kept_every_reachable_edge
        if kept_all is not None:
            flags["kept_every_reachable_edge"] = kept_all

    return flags
