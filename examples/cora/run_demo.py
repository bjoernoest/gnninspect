"""Train a GCN on Cora, explain its predictions, and package the evidence.

    pip install -e ".[demo]"
    python examples/cora/run_demo.py --out web/demo

Writes, into --out:

    demo.rl         the evidence package, written so a page can open it
    evidence.json   the viewer's data (and evidence.js beside it)
    fixture.json    the adapter's input, so the tests run without torch

Everything the model does happens here; the adapter in `cora_adapters/` takes
plain records. Cora downloads itself on first run (~5 MB) and the whole thing
takes a couple of minutes on a laptop CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parents[2])]

# Cora's seven classes, in the order Planetoid encodes them.
TOPICS = [
    "Case_Based", "Genetic_Algorithms", "Neural_Networks",
    "Probabilistic_Methods", "Reinforcement_Learning", "Rule_Learning",
    "Theory",
]


def train(data, hidden: int, epochs: int, seed: int):
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv

    torch.manual_seed(seed)

    class GCN(torch.nn.Module):
        def __init__(self, in_channels, hidden, out_channels):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, out_channels)

        def forward(self, x, edge_index):
            x = F.relu(self.conv1(x, edge_index))
            x = F.dropout(x, p=0.5, training=self.training)
            return self.conv2(x, edge_index)

    model = GCN(data.num_features, hidden, int(data.y.max()) + 1)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(epochs):
        model.train()
        optimiser.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimiser.step()

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        predicted = logits.argmax(dim=1)
        accuracy = float(
            (predicted[data.test_mask] == data.y[data.test_mask]).float().mean()
        )
    return model, logits, accuracy


def vocabulary_neighbours(data, node: int, limit: int = 5):
    """Papers sharing this one's rarest words.

    Rarest by document frequency across the corpus, so a shared word that
    everything contains counts for nothing. Derived from the model's own input
    features -- see the note in the adapter.
    """
    import torch

    words = data.x[node].nonzero(as_tuple=True)[0]
    if words.numel() == 0:
        return []
    frequency = data.x[:, words].sum(dim=0)
    weight = 1.0 / frequency.clamp(min=1.0)
    shared = data.x[:, words] * weight
    scores = shared.sum(dim=1)
    scores[node] = 0.0
    top = torch.topk(scores, k=min(limit, scores.numel() - 1))
    highest = float(top.values[0]) or 1.0
    return [
        {
            "paper": f"paper_{int(index)}",
            "shared": int((data.x[int(index), words] > 0).sum()),
            "weight": round(float(value) / highest, 4),
        }
        for value, index in zip(top.values, top.indices) if float(value) > 0
    ]


def explain_case(explainer, data, node: int, threshold: float):
    """One GNNExplainer run, reduced to the record the adapter takes.

    Returns the kept edges, the size of the subgraph they were kept from, how
    many of those edges can reach the output, and the explanation itself, so the fidelity metric scores the same run rather
    than a second one with a different mask.
    """
    import torch
    from torch_geometric.utils import k_hop_subgraph

    explanation = explainer(data.x, data.edge_index, index=node)
    mask = explanation.edge_mask

    # The denominator: edges in the subgraph the model actually saw. Reporting
    # the kept count without this is the thing briefs are told never to do.
    _, _, _, edge_filter = k_hop_subgraph(
        node, num_hops=2, edge_index=data.edge_index,
        relabel_nodes=False, num_nodes=data.num_nodes,
    )
    candidate_edges = int(edge_filter.sum())

    # Most of that subgraph cannot influence a 2-layer model's output for this
    # node. Only an edge that points at the node or at one of its neighbours
    # carries anything to it, so that is what a selection has to be judged
    # against: "113 of 450" can be every edge there was.
    sources, targets = data.edge_index
    ends = torch.cat([sources[targets == node], torch.tensor([node])])
    reachable_edges = int(torch.isin(targets, ends).sum())

    kept = (mask >= threshold) & edge_filter
    order = torch.argsort(mask[kept], descending=True)
    indices = kept.nonzero(as_tuple=True)[0][order]

    evidence = []
    for position in indices.tolist():
        src, dst = data.edge_index[:, position].tolist()
        evidence.append({
            "src": f"paper_{src}", "dst": f"paper_{dst}",
            "weight": round(float(mask[position]), 4),
            "hop": 1 if node in (src, dst) else 2,
        })
    return evidence, candidate_edges, reachable_edges, explanation


def without_graph(model, data):
    """Class probabilities for every paper on its own, with no citations.

    The control for an edge explanation. Dropping the edges from the input lets
    the GCN recompute its normalisation; masking them, which is what fidelity
    does, keeps the old one and so turns the paper's own words down as well.
    """
    import torch

    with torch.no_grad():
        no_edges = torch.empty((2, 0), dtype=torch.long)
        return model(data.x, no_edges).softmax(dim=1)


def fidelity_of(explainer, explanation, threshold: float):
    """PyG's fidelity, scored on the mask that was actually kept.

    The soft mask straight out of GNNExplainer scores (0.0, 0.0) -- nothing is
    removed, so nothing changes. The figure only means anything once the mask
    is thresholded, and it has to be the same threshold the kept edges were
    chosen with, or the number describes a different explanation than the one
    in the store.

    Returns (fid+, fid-), or (None, None) when the metric cannot be computed.
    None is a real answer: the brief says "fidelity was not computed for this
    run" rather than leaving a blank where a quality figure should be.
    """
    try:
        from torch_geometric.explain.metric import fidelity
        hard = explanation.threshold("hard", threshold)
        positive, negative = fidelity(explainer, hard)
        return round(float(positive), 4), round(float(negative), 4)
    except Exception as exc:
        print(f"    fidelity not computed: {type(exc).__name__}: {exc}")
        return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("web/demo"))
    ap.add_argument("--root", type=Path, default=Path("data/cora"),
                    help="where to download Cora")
    ap.add_argument("--cases", type=int, default=25,
                    help="how many predictions to explain")
    ap.add_argument("--select", default="stratified",
                    choices=["stratified", "top", "random"],
                    help="which predictions to explain. The default spreads "
                         "the sample across score bands: explaining only the "
                         "top scores says nothing about where the model is "
                         "wrong.")
    ap.add_argument("--papers", type=int, nargs="+", default=None,
                    help="explain exactly these papers instead of sampling. "
                         "Scores shift a little between library versions, and "
                         "the sample shifts with them; this keeps a run "
                         "comparable with an earlier one.")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--explainer-epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.2,
                    help="edge-mask threshold for keeping an edge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default=None,
                    help="run id for the prediction ids; defaults to the seed")
    args = ap.parse_args(argv)

    import torch
    from torch_geometric.datasets import Planetoid
    from torch_geometric.explain import Explainer, GNNExplainer

    from cora_adapters import cora
    from gnninspect.evidence import select_predictions
    from gnninspect.store import connect
    from gnninspect.package_relate import add_evidence_source, write_package
    from gnninspect import view

    version = args.version or f"seed{args.seed}"
    data = Planetoid(root=str(args.root), name="Cora")[0]
    model, logits, accuracy = train(data, args.hidden, args.epochs, args.seed)
    print(f"test accuracy {accuracy:.3f}")

    probabilities = logits.softmax(dim=1)
    scores, predicted = probabilities.max(dim=1)
    alone = without_graph(model, data)

    # Which predictions to explain is gnninspect's own decision, made by the
    # same seeded, stratified step the GO pipeline uses.
    pool = [{"node": int(n), "score": float(scores[int(n)])}
            for n in data.test_mask.nonzero(as_tuple=True)[0]]
    chosen = [p["node"] for p in select_predictions(
        pool, args.cases, args.select, seed=args.seed)]
    if args.papers:
        chosen = sorted(args.papers, key=lambda n: -float(scores[n]))

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=args.explainer_epochs),
        explanation_type="model",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node",
                          return_type="raw"),
    )

    degrees = torch.bincount(data.edge_index[0], minlength=data.num_nodes)
    train_nodes = set(data.train_mask.nonzero(as_tuple=True)[0].tolist())

    records = []
    for rank, node in enumerate(chosen, start=1):
        topic_index = int(predicted[node])
        evidence, candidate_edges, reachable_edges, explanation = explain_case(
            explainer, data, node, args.threshold
        )
        fid_plus, fid_minus = fidelity_of(explainer, explanation, args.threshold)

        # What the training split knows about the cited papers. Test labels are
        # deliberately absent: they are the answer, not evidence.
        neighbour_topics = {}
        for e in evidence:
            for key in (e["src"], e["dst"]):
                index = int(key.split("_")[1])
                if index in train_nodes:
                    neighbour_topics[key] = [TOPICS[int(data.y[index])]]
                else:
                    neighbour_topics.setdefault(key, [])
        neighbour_topics.pop(f"paper_{node}", None)

        records.append({
            "paper": f"paper_{node}",
            "topic": TOPICS[topic_index],
            "score": round(float(scores[node]), 4),
            "rank": rank,
            "true_topic": TOPICS[int(data.y[node])],
            "split": "test",
            "degree": int(degrees[node]),
            "candidate_edges": candidate_edges,
            "reachable_edges": reachable_edges,
            "without_graph": {
                "topic": TOPICS[int(alone[node].argmax())],
                # the score of the topic predicted WITH the graph
                "score": round(float(alone[node][topic_index]), 4),
            },
            "evidence": evidence,
            "fidelity": fid_plus,
            "threshold": args.threshold,
            "hyperparameters": {
                "explainer": "GNNExplainer",
                "explainer_epochs": args.explainer_epochs,
                "model": f"GCN(hidden={args.hidden}, epochs={args.epochs})",
                "test_accuracy": round(accuracy, 4),
                "fidelity_metric": "fid+ at the kept-edge threshold "
                                   "(torch_geometric.explain.metric.fidelity)",
                "fidelity_minus": fid_minus,
            },
            "neighbour_topics": neighbour_topics,
            "known_topics": [],
            "vocabulary": vocabulary_neighbours(data, node),
            "vocabulary_candidates": int(data.num_nodes),
        })
        print(f"  [{rank}/{len(chosen)}] paper_{node} -> {TOPICS[topic_index]} "
              f"score {float(scores[node]):.2f}, "
              f"{len(evidence)} of {reachable_edges} reachable edges kept "
              f"({candidate_edges} in the subgraph), without the graph "
              f"{float(alone[node][topic_index]):.2f}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixture.json").write_text(json.dumps(records, indent=1))

    predictions = cora.build_predictions(records, version)
    store = out / "demo.rl"
    if store.exists():
        store.unlink()
    conn = connect(store)
    try:
        counts = write_package(
            conn, predictions,
            node_properties=cora.node_properties(records),
            context_edges=cora.context_edges(records),
            manifest={
                "source": "cora_gcn",
                "run": version,
                "dataset": "Planetoid Cora",
                "model": f"GCN(hidden={args.hidden})",
                "test_accuracy": round(accuracy, 4),
                "explainer": f"GNNExplainer({args.explainer_epochs} epochs)",
                "threshold": args.threshold,
            },
            **cora.schema(),
        )
        print(json.dumps(counts))

        vocabulary, vocabulary_context = cora.vocabulary_predictions(records, version)
        if vocabulary:
            layer = add_evidence_source(
                conn, vocabulary, source="vocabulary_overlap",
                context_edges=vocabulary_context,
                manifest={"derived_from": "bag-of-words features",
                          "independent_of_model_input": False},
                **cora.schema(),
            )
            print(json.dumps(layer))

        payload = view.build(conn, limit=max(args.cases, len(chosen)))
    finally:
        conn.close()

    (out / "evidence.json").write_text(json.dumps(payload, indent=1))
    (out / "evidence.js").write_text(
        "window.EVIDENCE = " + json.dumps(payload) + ";\n"
    )

    print(f"\nwrote {out}/: demo.rl, evidence.json, fixture.json")
    circular = sum(1 for c in payload["cases"]
                   if c["flags"].get("flag_support_is_circular"))
    wrong = sum(1 for c in payload["cases"]
                if c["flags"].get("flag_matches_held_out_topic") is False)
    hubbed = sum(1 for c in payload["cases"]
                 if (c["flags"].get("flag_hub_concentration") or 0) >= 0.5)
    print(f"{len(payload['cases'])} cases: {circular} resting only on the "
          f"relationship the model trained on, {hubbed} routed mostly through "
          f"one neighbour, {wrong} disagreeing with the held-out label")
    same = sum(1 for c in payload["cases"]
               if c["flags"].get("flag_survives_without_graph"))
    kept_all = sum(1 for c in payload["cases"]
                   if c["flags"].get("flag_kept_every_reachable_edge"))
    print(f"{same} get the same label without the graph; {kept_all} "
          f"explanations kept every edge that could matter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
