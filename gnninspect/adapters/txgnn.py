"""Adapter: TxGNN's drug-repurposing predictions and GraphMask gates.

TxGNN (Huang et al., *Nature Medicine* 2024; github.com/mims-harvard/TxGNN) is
a zero-shot drug-repurposing model over PrimeKG. It already ships both halves
of what a package needs, so this adapter re-computes nothing:

    SAVED_PATH/graphmask_output_<relation>.pkl   every KG edge with its gate,
                                                 from ``retrieve_save_gates``
    <save_name>.pkl                              ``TxEval.eval_disease_centric``
                                                 with ``save_result=True``

The gate file is a DataFrame with ``x_id, y_id, x_name, y_name, x_type,
y_type, relation`` and two gate columns, ``<relation>_layer1_att`` and
``<relation>_layer2_att``. Because it covers the whole graph, it is also the
adjacency this adapter walks; nothing else has to be loaded.

The evaluation file is ``{'prediction': {relation: {disease_id: {drug_id:
score}}}, 'label': {...}}``, where a label of ``-1`` marks a pair that was in
the training set -- which is exactly the distinction a reader of a repurposing
claim needs and a ranked list does not carry.

Two honest limits, recorded in the package rather than papered over:

**The gates are not per prediction.** GraphMask learns one gate per edge per
layer for a whole relation, so the mask is shared by every drug-disease pair
of that relation. What is specific to a pair is which gated edges lie on a
path between the two nodes. This adapter takes those, and says so in
``gates_are_global``. A reader who thinks a gate was fitted to their pair
would overread it.

**Per-case fidelity is not available.** ``retrieve_gates_scores_penalties``
compares original and updated predictions for the run, not per pair, so there
is no fid+/fid- to attach here. It is declared in ``checks_not_run`` instead
of being left blank.
"""
from __future__ import annotations

import csv
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from gnninspect.adapters.base import AdapterPackage
from gnninspect.evidence import EvidenceEdge, Explanation, Prediction, sanity_flags

log = logging.getLogger(__name__)

NAME = "txgnn"
MODEL = "txgnn"

#: PrimeKG node type -> the label a store should carry. Anything not listed is
#: title-cased through `safe_identifier`, so a newer PrimeKG still loads.
TYPE_LABELS = {
    "drug": "Drug",
    "disease": "Disease",
    "gene/protein": "GeneProtein",
    "effect/phenotype": "Phenotype",
    "biological_process": "BiologicalProcess",
    "molecular_function": "MolecularFunction",
    "cellular_component": "CellularComponent",
    "exposure": "Exposure",
    "pathway": "Pathway",
    "anatomy": "Anatomy",
}

_UNSAFE = re.compile(r"[^A-Za-z0-9_]+")


def safe_identifier(name: str) -> str:
    """Cypher identifiers cannot be parameters, so they are validated as
    identifiers downstream. PrimeKG types contain slashes ("gene/protein")."""
    cleaned = _UNSAFE.sub("_", str(name)).strip("_")
    if not cleaned:
        return "unknown"
    return cleaned if cleaned[0].isalpha() or cleaned[0] == "_" else f"r_{cleaned}"


def node_label(node_type: str) -> str:
    known = TYPE_LABELS.get(str(node_type).strip().lower())
    return known or safe_identifier(str(node_type).title().replace(" ", ""))


# ---------------------------------------------------------------------------
# the gate table
# ---------------------------------------------------------------------------

@dataclass
class GateTable:
    """Every KG edge with its gate, indexed for walking.

    ``edges`` is keyed by the unordered node pair, because PrimeKG stores most
    relations in both directions and a path does not care which way the row
    was written. The stored direction and relation survive on the row itself.
    """

    rows: list[dict[str, Any]]
    relation: str
    labels: dict[str, str] = field(default_factory=dict)   # key -> node label
    names: dict[str, str] = field(default_factory=dict)    # key -> display name
    _adjacency: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _by_pair: dict[tuple[str, str], list[dict]] = field(default_factory=dict)

    def index(self) -> GateTable:
        for row in self.rows:
            src, dst = row["src_key"], row["dst_key"]
            self.labels.setdefault(src, row["src_label"])
            self.labels.setdefault(dst, row["dst_label"])
            if row.get("src_name"):
                self.names.setdefault(src, row["src_name"])
            if row.get("dst_name"):
                self.names.setdefault(dst, row["dst_name"])
            self._adjacency[src].add(dst)
            self._adjacency[dst].add(src)
            self._by_pair.setdefault(_pair(src, dst), []).append(row)
        return self

    def neighbours(self, key: str) -> set[str]:
        return self._adjacency.get(key, set())

    def between(self, a: str, b: str) -> list[dict]:
        return self._by_pair.get(_pair(a, b), [])

    def __len__(self) -> int:
        return len(self.rows)


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _gate(row: dict, relation: str, layer: str) -> float:
    l1 = _float(row.get(f"{relation}_layer1_att"))
    l2 = _float(row.get(f"{relation}_layer2_att"))
    if layer == "layer1":
        return l1
    if layer == "layer2":
        return l2
    if layer == "max":
        return max(l1, l2)
    if layer == "mean":
        return (l1 + l2) / 2.0
    raise ValueError(f"unknown layer {layer!r}; use layer1, layer2, mean or max")


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _raw_rows(path: Path) -> Iterator[dict]:
    """Read the gate file. A .pkl is a pandas DataFrame; .tsv/.csv is stdlib.

    The plain-text route exists so the adapter, and its test, run without
    pandas: `df.to_csv()` on the TxGNN side is a one-liner.
    """
    if path.suffix in {".tsv", ".csv"}:
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with open(path, newline="") as handle:
            yield from csv.DictReader(handle, delimiter=delimiter)
        return
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"reading {path.name} needs pandas. Either install it, or export the "
            f"gate table once on the TxGNN side: df.to_csv('gates.tsv', sep='\\t')"
        ) from exc
    frame = pd.read_pickle(path)
    yield from (dict(record) for record in frame.to_dict("records"))


def read_gates(
    path: str | Path,
    *,
    relation: str = "indication",
    layer: str = "mean",
    min_gate: float = 0.0,
) -> GateTable:
    """Load ``graphmask_output_<relation>.pkl`` (or a .tsv/.csv export)."""
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob(f"graphmask_output_{relation}.*"))
        if not candidates:
            raise FileNotFoundError(
                f"no graphmask_output_{relation}.* in {path}. "
                f"TxGNN writes it from retrieve_save_gates(path)."
            )
        path = candidates[0]

    rows: list[dict[str, Any]] = []
    for raw in _raw_rows(path):
        gate = _gate(raw, relation, layer)
        if gate < min_gate:
            continue
        rows.append({
            "src_key": str(raw["x_id"]),
            "dst_key": str(raw["y_id"]),
            "src_name": str(raw.get("x_name") or ""),
            "dst_name": str(raw.get("y_name") or ""),
            "src_label": node_label(raw.get("x_type", "")),
            "dst_label": node_label(raw.get("y_type", "")),
            "rel_type": safe_identifier(raw.get("relation", "unknown")),
            "gate": gate,
            f"{relation}_layer1_att": _float(raw.get(f"{relation}_layer1_att")),
            f"{relation}_layer2_att": _float(raw.get(f"{relation}_layer2_att")),
        })
    log.info("%s: %d edges kept at min_gate=%s", path.name, len(rows), min_gate)
    return GateTable(rows, relation=relation).index()


# ---------------------------------------------------------------------------
# the predictions
# ---------------------------------------------------------------------------

@dataclass
class Scored:
    disease_key: str
    drug_key: str
    score: float
    rank: int
    label: float | None = None

    @property
    def in_training(self) -> bool:
        return self.label is not None and self.label == -1

    @property
    def held_out_positive(self) -> bool:
        return self.label is not None and self.label == 1


def read_predictions(
    path: str | Path,
    *,
    relation: str = "indication",
    top_k: int = 20,
    include_training_pairs: bool = False,
) -> list[Scored]:
    """Read the TxEval result pickle into the top-k drugs per disease.

    Ranks are assigned over everything scored for the disease, before any
    filtering, so dropping the training pairs does not renumber what is left.

    A .csv/.tsv of ``disease,drug,score,rank,label`` is read as given -- it is
    already a selection, so ``top_k`` is not applied to it a second time. That
    route exists for an environment where the pickle will not load.
    """
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(
            f"{path} is a directory: pass the TxEval result file itself "
            f"(--predictions), or a CSV of disease,drug,score,rank,label."
        )
    if path.suffix in {".csv", ".tsv"}:
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=delimiter))
        scored = read_prediction_rows(rows)
        if not include_training_pairs:
            scored = [s for s in scored if not s.in_training]
        return scored

    try:
        import pickle

        with open(path, "rb") as handle:
            payload = pickle.load(handle)
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ImportError(
            f"unpickling {path.name} needs the modules it was written with "
            f"({exc.name}). Export it as a CSV of disease,drug,score,label instead, "
            f"and pass that to read_prediction_rows()."
        ) from exc

    predictions = (payload.get("prediction") or {}).get(relation, {})
    labels = (payload.get("label") or {}).get(relation, {})
    if not predictions:
        raise KeyError(
            f"no predictions for relation {relation!r} in {path.name}; "
            f"found {sorted((payload.get('prediction') or {}))}"
        )

    out: list[Scored] = []
    for disease_key, scores in predictions.items():
        label_map = labels.get(disease_key, {})
        ranked = sorted(scores.items(), key=lambda kv: -_float(kv[1]))
        kept = 0
        for rank, (drug_key, score) in enumerate(ranked, start=1):
            label = label_map.get(drug_key)
            scored = Scored(
                disease_key=str(disease_key), drug_key=str(drug_key),
                score=_float(score), rank=rank,
                label=None if label is None else _float(label),
            )
            if scored.in_training and not include_training_pairs:
                continue
            out.append(scored)
            kept += 1
            if kept >= top_k:
                break
    return out


def read_prediction_rows(rows: Iterable[dict]) -> list[Scored]:
    """The same thing from plain records: disease, drug, score, rank, label."""
    return [
        Scored(
            disease_key=str(r["disease"]), drug_key=str(r["drug"]),
            score=_float(r["score"]), rank=int(r.get("rank") or 0),
            label=None if r.get("label") in (None, "") else _float(r["label"]),
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# paths between a drug and a disease
# ---------------------------------------------------------------------------

def paths_between(
    gates: GateTable,
    drug_key: str,
    disease_key: str,
    *,
    max_hops: int = 2,
    max_neighbours: int = 4000,
) -> tuple[list[list[str]], int]:
    """Node paths from drug to disease, and the size of the space searched.

    Meet in the middle: expand from both ends and join. The second return value
    is the number of distinct edges examined, which becomes ``candidate_edges``
    -- the denominator for sparsity. Without it a short evidence list looks
    like a decisive explanation instead of a small sample of a large
    neighbourhood.

    ``max_neighbours`` caps a hub: PrimeKG has proteins with tens of thousands
    of edges, and an uncapped walk through one is neither affordable nor
    informative. Hitting the cap is recorded by the caller.
    """
    if max_hops < 1:
        return [], 0

    examined: set[tuple[str, str]] = set()

    def expand(frontier: set[str], seen: dict[str, list[list[str]]], hops: int) -> None:
        for _ in range(hops):
            nxt: dict[str, list[list[str]]] = {}
            for node in frontier:
                neighbours = gates.neighbours(node)
                if len(neighbours) > max_neighbours:
                    neighbours = set(sorted(neighbours)[:max_neighbours])
                for neighbour in neighbours:
                    examined.add(_pair(node, neighbour))
                    if neighbour in seen:
                        continue
                    nxt.setdefault(neighbour, []).extend(
                        route + [neighbour] for route in seen[node]
                    )
            for node, routes in nxt.items():
                seen.setdefault(node, []).extend(routes)
            frontier = set(nxt)

    from_drug: dict[str, list[list[str]]] = {drug_key: [[drug_key]]}
    from_disease: dict[str, list[list[str]]] = {disease_key: [[disease_key]]}
    expand({drug_key}, from_drug, (max_hops + 1) // 2)
    expand({disease_key}, from_disease, max_hops // 2)

    found: list[list[str]] = []
    for node, left_routes in from_drug.items():
        right_routes = from_disease.get(node)
        if not right_routes:
            continue
        for left in left_routes:
            for right in right_routes:
                path = left + list(reversed(right[:-1]))
                if len(path) - 1 <= max_hops and len(set(path)) == len(path):
                    found.append(path)
    found.sort(key=lambda p: (len(p), p))
    return found, len(examined)


# ---------------------------------------------------------------------------
# building the package
# ---------------------------------------------------------------------------

def build(
    source: str | Path,
    *,
    predictions: str | Path | None = None,
    relation: str = "indication",
    layer: str = "mean",
    version: str = "",
    top_k: int = 20,
    max_hops: int = 2,
    min_gate: float = 0.0,
    threshold: float = 0.5,
    max_neighbours: int = 4000,
    include_training_pairs: bool = False,
    scored: Iterable[Scored] | None = None,
    gates: GateTable | None = None,
) -> AdapterPackage:
    """Package one TxGNN run.

    ``source`` is the directory (or file) holding the gate table;
    ``predictions`` the TxEval result. Either may be replaced by passing
    ``gates`` or ``scored`` directly, which is how the test runs without
    either file.
    """
    table = gates if gates is not None else read_gates(
        source, relation=relation, layer=layer, min_gate=min_gate
    )
    cases = list(scored) if scored is not None else read_predictions(
        predictions or source, relation=relation, top_k=top_k,
        include_training_pairs=include_training_pairs,
    )
    run = version or Path(source).name or relation
    target_types = {safe_identifier(relation), safe_identifier(f"rev_{relation}")}

    built: list[Prediction] = []
    node_properties: dict[tuple[str, str], dict] = {}
    context: list[tuple] = []
    seen_context: set[tuple[str, str, str]] = set()
    hub_capped = 0

    for case in cases:
        routes, candidate_edges = paths_between(
            table, case.drug_key, case.disease_key,
            max_hops=max_hops, max_neighbours=max_neighbours,
        )

        kept: dict[str, EvidenceEdge] = {}
        for path in routes:
            for hop, (a, b) in enumerate(zip(path, path[1:]), start=1):
                for row in table.between(a, b):
                    if row["gate"] < threshold:
                        continue
                    edge = EvidenceEdge(
                        src_key=row["src_key"], dst_key=row["dst_key"],
                        rel_type=row["rel_type"], weight=row["gate"], hop=hop,
                        src_label=row["src_label"], dst_label=row["dst_label"],
                    )
                    kept.setdefault(edge.key, edge)

        if len(table.neighbours(case.drug_key)) > max_neighbours or (
            len(table.neighbours(case.disease_key)) > max_neighbours
        ):
            hub_capped += 1

        drug_label = table.labels.get(case.drug_key, "Drug")
        disease_label = table.labels.get(case.disease_key, "Disease")
        prediction = Prediction(
            src_key=case.drug_key, dst_key=case.disease_key,
            src_label=drug_label, dst_label=disease_label,
            score=case.score, model=f"{MODEL}/{relation}", version=run,
            rank=case.rank or None,
            explanation=Explanation(
                method=f"graphmask:{layer}",
                evidence=list(kept.values()),
                candidate_edges=candidate_edges,
                # No per-case fidelity exists upstream. Claiming one here would
                # be inventing a number; it is declared not run instead.
                fidelity=None,
                threshold=threshold,
                hyperparameters={
                    "relation": relation,
                    "layer": layer,
                    "max_hops": max_hops,
                    "max_neighbours": max_neighbours,
                    "gates_are_global": True,
                    "paths_found": len(routes),
                },
            ) if routes else None,
        )

        # The circularity check is deliberately not driven by
        # training_rel_types here: TxGNN message-passes over every PrimeKG
        # relation, so "all support is circular" would be trivially true of
        # every prediction and tell a reader nothing. What does distinguish a
        # mechanism from guilt-by-association is how much of the mass sits on
        # the target relation itself -- other drugs already indicated for this
        # disease -- so that share is reported on its own.
        prediction.flags = sanity_flags(prediction)
        evidence = list(kept.values())
        total = sum(abs(e.weight) for e in evidence)
        on_target = sum(abs(e.weight) for e in evidence if e.rel_type in target_types)
        prediction.flags.update({
            "relation": relation,
            "gates_are_global": True,
            "paths_found": len(routes),
            "shortest_path_hops": (len(routes[0]) - 1) if routes else None,
            "target_relation_share": round(on_target / total, 4) if total else 0.0,
            "support_is_label_transfer": bool(total) and on_target == total,
            "pair_in_training": case.in_training,
            "held_out_positive": case.held_out_positive,
            "drug_name": table.names.get(case.drug_key, ""),
            "disease_name": table.names.get(case.disease_key, ""),
        })
        built.append(prediction)

        node_properties[(drug_label, case.drug_key)] = {
            "name": table.names.get(case.drug_key, ""), "source": "primekg",
        }
        node_properties[(disease_label, case.disease_key)] = {
            "name": table.names.get(case.disease_key, ""), "source": "primekg",
        }
        for edge in evidence:
            key = (edge.rel_type, edge.src_key, edge.dst_key)
            if key in seen_context:
                continue
            seen_context.add(key)
            context.append((
                edge.rel_type, edge.src_label, edge.src_key,
                edge.dst_label, edge.dst_key, {"gate": round(edge.weight, 4)},
            ))
            for node_key, label in ((edge.src_key, edge.src_label),
                                    (edge.dst_key, edge.dst_label)):
                node_properties.setdefault(
                    (label, node_key),
                    {"name": table.names.get(node_key, ""), "source": "primekg"},
                )

    node_labels = {label for label, _ in node_properties} or {"Drug", "Disease"}
    rel_types = {row["rel_type"] for row in table.rows} or {safe_identifier(relation)}

    package = AdapterPackage(
        predictions=built,
        node_labels=node_labels,
        rel_types=rel_types,
        # PrimeKG ids are not all of one namespace, so the key property says
        # what it is rather than implying a vocabulary it does not have.
        key_properties={label: "primekg_id" for label in node_labels},
        node_properties=node_properties,
        context_edges=context,
        manifest={
            "adapter": NAME,
            "source": f"txgnn:{relation}",
            "model": f"{MODEL}/{relation}",
            "version": run,
            "upstream": "https://github.com/mims-harvard/TxGNN",
            "graph": "PrimeKG",
            "gate_layer": layer,
            "gate_threshold": threshold,
            "max_hops": max_hops,
            "predictions": len(built),
            "hub_capped_cases": hub_capped,
        },
        checks_not_run={
            "per_case_fidelity": (
                "GraphMask reports original vs updated predictions for the run, "
                "not per pair: no fid+/fid- exists for a single prediction."
            ),
            "randomisation_sanity": (
                "no model-randomisation run is written by retrieve_save_gates."
            ),
        },
    )
    log.info(
        "txgnn %s: %d predictions, %d explained, %d hub-capped",
        relation, len(built), package.explained, hub_capped,
    )
    return package
