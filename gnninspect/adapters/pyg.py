"""Adapter: a PyTorch Geometric ``Explanation``, straight from the explainer.

This is the one adapter that reads an object rather than a directory, because
for most people a mask never reaches disk: you call
``Explainer(...)(x, edge_index, index=...)``, get an ``Explanation`` back, look
at it, and throw it away. The point of this adapter is to make packaging that
object cost one line.

    from gnninspect.adapters.pyg import from_explanation

    prediction = from_explanation(
        explanation, src="paper_1842", dst="Neural_Networks",
        src_label="Paper", dst_label="Topic", score=0.97,
        model="my_gcn", version="v3", node_keys=paper_ids,
        rel_type="CITES", threshold=0.2,
    )

Nothing here imports torch or torch_geometric. Everything it needs from an
``Explanation`` -- ``edge_mask``, ``edge_index``, ``node_mask``, and the
hetero ``*_dict`` forms -- is read by attribute and converted with ``tolist``,
so a tensor, an ndarray and a plain list all work, and the tests run on
stand-ins. That also means this adapter will keep working across PyG versions
that leave those attribute names alone.

Three things it refuses to guess:

**The denominator.** ``candidate_edges`` is the size of the space the mask
chose from. If the explainer returned a mask over the whole graph, that is the
whole graph, and sparsity computed against it flatters the explanation.
``explain_subgraph_size`` (or the ``edge_filter`` the mask was scored on) is
what should be passed when the explanation was scored on a k-hop subgraph, as
``examples/cora/run_demo.py`` does.

**Fidelity.** PyG's ``fidelity()`` returns a pair, and it has to be computed on
the same thresholded mask whose edges became evidence. This adapter does not
call it -- that would mean running the model -- so it takes the pair if you
pass it and declares the check not run if you do not.

**Node-feature attribution.** A ``node_mask`` over features is an attribution
over inputs, not a set of supporting links. It is summarised into the
explanation's hyperparameters and never turned into evidence edges, because an
evidence edge is a claim that a relationship supported the prediction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from gnninspect.adapters.base import AdapterPackage
from gnninspect.evidence import EvidenceEdge, Explanation, Prediction, sanity_flags

log = logging.getLogger(__name__)

NAME = "pyg"

DEFAULT_NODE_LABEL = "Node"
DEFAULT_REL_TYPE = "EDGE"


# ---------------------------------------------------------------------------
# reading the object
# ---------------------------------------------------------------------------

def _as_list(value: Any) -> list | None:
    """A tensor, an ndarray or a list, as a list. None stays None."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (int, float)):
        return [value]
    return list(value)


def _flat(values: Iterable) -> list[float]:
    """Flatten one level: an edge mask of shape (E, 1) is still one per edge."""
    out: list[float] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            out.extend(float(v) for v in value)
        else:
            out.append(float(value))
    return out


def read_edge_index(explanation: Any, key: Any = None) -> tuple[list[int], list[int]]:
    """``edge_index`` as two lists. ``key`` picks one relation of a hetero
    explanation, whose ``edge_index_dict`` is keyed by the canonical triple."""
    index = None
    if key is not None:
        mapping = getattr(explanation, "edge_index_dict", None)
        if mapping is None and hasattr(explanation, "__getitem__"):
            try:
                index = getattr(explanation[key], "edge_index", None)
            except (KeyError, TypeError):
                index = None
        elif mapping is not None:
            index = mapping.get(key)
    if index is None:
        index = getattr(explanation, "edge_index", None)
    if index is None:
        available = getattr(explanation, "edge_index_dict", None)
        if available:
            raise AttributeError(
                f"this is a hetero explanation: pass relation_key= one of "
                f"{sorted(str(k) for k in available)}"
            )
        raise AttributeError(
            "the explanation has no edge_index; pass edge_index= explicitly "
            "(an Explanation detached from its data sometimes drops it)"
        )
    rows = _as_list(index) or []
    if len(rows) != 2:
        raise ValueError(
            f"edge_index should be 2 x E, got {len(rows)} rows. A transposed "
            f"E x 2 index can be passed as edge_index=index.t()"
        )
    return [int(v) for v in rows[0]], [int(v) for v in rows[1]]


def read_edge_mask(explanation: Any, key: Any = None) -> list[float] | None:
    mask = None
    if key is not None:
        mapping = getattr(explanation, "edge_mask_dict", None)
        if mapping is not None:
            mask = mapping.get(key)
        elif hasattr(explanation, "__getitem__"):
            try:
                mask = getattr(explanation[key], "edge_mask", None)
            except (KeyError, TypeError):
                mask = None
    if mask is None:
        mask = getattr(explanation, "edge_mask", None)
    values = _as_list(mask)
    return _flat(values) if values is not None else None


def node_mask_summary(explanation: Any, key: Any = None) -> dict[str, Any] | None:
    """What a node mask says, as numbers -- never as evidence.

    A PyG node mask is often (N, F): an attribution over input features. That
    is a different claim from "this relationship supported the prediction", so
    it is reported and not packaged as an edge.
    """
    mask = None
    if key is not None:
        mapping = getattr(explanation, "node_mask_dict", None)
        if mapping is not None:
            mask = mapping.get(key)
    if mask is None:
        mask = getattr(explanation, "node_mask", None)
    values = _as_list(mask)
    if values is None:
        return None

    rows = [v if isinstance(v, (list, tuple)) else [v] for v in values]
    width = max((len(r) for r in rows), default=0)
    flat = [float(v) for row in rows for v in row]
    nonzero = sum(1 for v in flat if v != 0.0)
    per_node = [sum(abs(float(v)) for v in row) for row in rows]
    order = sorted(range(len(per_node)), key=lambda i: -per_node[i])
    total = sum(per_node)
    return {
        "nodes": len(rows),
        "features_per_node": width,
        "is_feature_attribution": width > 1,
        "nonzero_share": round(nonzero / len(flat), 4) if flat else 0.0,
        "top_nodes": order[:10],
        "top_node_share": round(per_node[order[0]] / total, 4)
        if total and order else 0.0,
    }


# ---------------------------------------------------------------------------
# one explanation -> one prediction
# ---------------------------------------------------------------------------

def _key_for(index: int, node_keys: Sequence[str] | Mapping[int, str] | None,
             prefix: str) -> str:
    if node_keys is None:
        return f"{prefix}{index}"
    if isinstance(node_keys, Mapping):
        return str(node_keys.get(index, f"{prefix}{index}"))
    if 0 <= index < len(node_keys):
        return str(node_keys[index])
    return f"{prefix}{index}"


def _label_for(index: int, node_labels: Sequence[str] | Mapping[int, str] | None,
               default: str) -> str:
    """A per-node label, for a graph whose nodes are not all one kind.

    Falls back to the default rather than inventing a label from an index:
    a node with no label recorded is a Node, not a `Node_7`.
    """
    if node_labels is None:
        return default
    if isinstance(node_labels, Mapping):
        return str(node_labels.get(index) or default)
    if 0 <= index < len(node_labels):
        return str(node_labels[index] or default)
    return default


def from_explanation(
    explanation: Any,
    *,
    src: str,
    dst: str,
    score: float,
    model: str,
    version: str,
    src_label: str = DEFAULT_NODE_LABEL,
    dst_label: str = DEFAULT_NODE_LABEL,
    node_keys: Sequence[str] | Mapping[int, str] | None = None,
    node_labels: Sequence[str] | Mapping[int, str] | None = None,
    node_label: str = DEFAULT_NODE_LABEL,
    key_prefix: str = "node_",
    rel_type: str = DEFAULT_REL_TYPE,
    relation_key: Any = None,
    edge_index: Any = None,
    threshold: float | None = None,
    candidate_edges: int | None = None,
    explain_subgraph_size: int | None = None,
    fidelity: tuple[float | None, float | None] | None = None,
    method: str | None = None,
    rank: int | None = None,
    hyperparameters: Mapping[str, Any] | None = None,
    flags: Mapping[str, Any] | None = None,
) -> Prediction:
    """One ``Explanation`` as a ``Prediction`` with its evidence.

    ``threshold`` is the edge-mask cut. Passing none keeps every edge with a
    non-zero mask value, which is what a soft mask means; it does not invent a
    cut-off, because the threshold changes what sparsity and fidelity mean and
    is the caller's choice.
    """
    source = explanation if edge_index is None else _WithIndex(explanation, edge_index)
    srcs, dsts = read_edge_index(source, relation_key)
    mask = read_edge_mask(explanation, relation_key)
    if mask is None:
        raise AttributeError(
            "the explanation has no edge_mask. An Explainer built with "
            "edge_mask_type=None explains features only, which this adapter "
            "records but cannot turn into evidence edges."
        )
    if len(mask) != len(srcs):
        raise ValueError(
            f"edge_mask has {len(mask)} values for {len(srcs)} edges. For a "
            f"hetero explanation pass relation_key=('src','rel','dst')."
        )

    cut = 0.0 if threshold is None else float(threshold)
    evidence: list[EvidenceEdge] = []
    for position, weight in enumerate(mask):
        if threshold is None and weight == 0.0:
            continue
        if threshold is not None and weight < cut:
            continue
        a, b = srcs[position], dsts[position]
        evidence.append(EvidenceEdge(
            src_key=_key_for(a, node_keys, key_prefix),
            dst_key=_key_for(b, node_keys, key_prefix),
            rel_type=rel_type, weight=float(weight), hop=1,
            src_label=_label_for(a, node_labels, node_label),
            dst_label=_label_for(b, node_labels, node_label),
        ))

    denominator = candidate_edges or explain_subgraph_size or len(mask)
    nodes = node_mask_summary(explanation, relation_key)
    fid_plus, fid_minus = (fidelity or (None, None))

    parameters: dict[str, Any] = {
        "framework": "pytorch-geometric",
        "relation_key": str(relation_key) if relation_key is not None else None,
        "mask_is_soft": threshold is None,
    }
    if fid_minus is not None:
        # Same convention as the Cora example: `fidelity` carries fid+, and
        # fid- travels beside it under a name that says what it is.
        parameters["fidelity_minus"] = fid_minus
        parameters["fidelity_metric"] = (
            "fid+ at the kept-edge threshold "
            "(torch_geometric.explain.metric.fidelity)"
        )
    if nodes is not None:
        parameters["node_mask"] = nodes
    for attribute in ("target", "index"):
        value = getattr(explanation, attribute, None)
        flat = _as_list(value)
        if flat:
            parameters[f"explanation_{attribute}"] = flat[:10]
    if hyperparameters:
        parameters.update(dict(hyperparameters))

    prediction = Prediction(
        src_key=src, dst_key=dst, src_label=src_label, dst_label=dst_label,
        score=float(score), model=model, version=version, rank=rank,
        explanation=Explanation(
            method=method or _method_name(explanation),
            evidence=evidence,
            candidate_edges=int(denominator),
            fidelity=fid_plus,
            threshold=threshold,
            hyperparameters=parameters,
        ),
    )
    prediction.flags = sanity_flags(prediction)
    if nodes is not None:
        prediction.flags["node_mask_is_feature_attribution"] = nodes[
            "is_feature_attribution"
        ]
    if flags:
        prediction.flags.update(dict(flags))
    return prediction


class _WithIndex:
    """An explanation with an edge_index supplied by the caller."""

    def __init__(self, explanation: Any, edge_index: Any):
        self._explanation = explanation
        self.edge_index = edge_index

    def __getattr__(self, name: str) -> Any:
        return getattr(self._explanation, name)


def _method_name(explanation: Any) -> str:
    """Whatever the explainer called itself, if it left a trace."""
    for attribute in ("algorithm", "explainer", "_algorithm"):
        value = getattr(explanation, attribute, None)
        if value is not None:
            return f"pyg:{type(value).__name__}"
    return "pyg:explanation"


# ---------------------------------------------------------------------------
# a run of them
# ---------------------------------------------------------------------------

@dataclass
class Case:
    """One explained pair, as handed to :func:`build`."""

    explanation: Any
    src: str
    dst: str
    score: float
    src_label: str = DEFAULT_NODE_LABEL
    dst_label: str = DEFAULT_NODE_LABEL
    rank: int | None = None
    fidelity: tuple[float | None, float | None] | None = None
    options: dict[str, Any] = field(default_factory=dict)


def build(
    source: Iterable[Case | Mapping[str, Any]],
    *,
    model: str = "pyg",
    version: str = "",
    node_keys: Sequence[str] | Mapping[int, str] | None = None,
    rel_type: str = DEFAULT_REL_TYPE,
    node_label: str = DEFAULT_NODE_LABEL,
    threshold: float | None = None,
    key_properties: Mapping[str, str] | None = None,
    **shared: Any,
) -> AdapterPackage:
    """Package a run of explanations.

    ``source`` is the cases, not a path: there is no file format for a PyG
    explanation, and inventing one would mean asking everybody to write their
    masks out before they could package them.
    """
    predictions: list[Prediction] = []
    relation_types: set[str] = set()
    labels: set[str] = set()

    for item in source:
        case = item if isinstance(item, Case) else Case(
            explanation=item["explanation"], src=str(item["src"]),
            dst=str(item["dst"]), score=float(item["score"]),
            src_label=str(item.get("src_label", node_label)),
            dst_label=str(item.get("dst_label", node_label)),
            rank=item.get("rank"), fidelity=item.get("fidelity"),
            options={k: v for k, v in item.items()
                     if k not in {"explanation", "src", "dst", "score",
                                  "src_label", "dst_label", "rank", "fidelity"}},
        )
        options: dict[str, Any] = {
            "node_keys": node_keys, "rel_type": rel_type,
            "node_label": node_label, "threshold": threshold, **shared,
        }
        options.update(case.options)
        prediction = from_explanation(
            case.explanation, src=case.src, dst=case.dst, score=case.score,
            src_label=case.src_label, dst_label=case.dst_label,
            model=model, version=version or "unversioned", rank=case.rank,
            fidelity=case.fidelity, **options,
        )
        predictions.append(prediction)
        labels.update({case.src_label, case.dst_label})
        for edge in (prediction.explanation.evidence if prediction.explanation else []):
            relation_types.add(edge.rel_type)
            labels.update({edge.src_label, edge.dst_label})

    scored = sum(1 for p in predictions
                 if p.explanation and p.explanation.fidelity is not None)
    checks_not_run: dict[str, str] = {}
    if scored < len(predictions):
        checks_not_run["per_case_fidelity"] = (
            f"{len(predictions) - scored} of {len(predictions)} explanations were "
            f"packaged without a fidelity pair. Computing it means running the "
            f"model, which an adapter does not do: pass fidelity=(plus, minus) "
            f"from torch_geometric.explain.metric.fidelity, scored on the same "
            f"thresholded mask whose edges became evidence."
        )
    if any(p.explanation and p.explanation.hyperparameters.get("node_mask")
           for p in predictions):
        checks_not_run["node_feature_attribution"] = (
            "a node mask was summarised into the explanation's parameters, not "
            "packaged as evidence: an attribution over input features is not a "
            "claim that a relationship supported the prediction."
        )

    package = AdapterPackage(
        predictions=predictions,
        node_labels=labels or {node_label},
        rel_types=relation_types or {rel_type},
        key_properties=dict(key_properties) if key_properties
        else {label: "node_key" for label in (labels or {node_label})},
        manifest={
            "adapter": NAME,
            "source": "pyg",
            "model": model,
            "version": version or "unversioned",
            "framework": "pytorch-geometric",
            "threshold": threshold,
            "predictions": len(predictions),
            "with_fidelity": scored,
        },
        checks_not_run=checks_not_run,
    )
    log.info("pyg: %d predictions, %d with a fidelity pair", len(predictions), scored)
    return package
