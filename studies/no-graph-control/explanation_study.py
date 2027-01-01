"""What does removing a GNN explanation tell you, and is the threshold selecting anything?

A two-layer GCN and GNNExplainer on the Planetoid graphs, with the settings of
examples/cora/run_demo.py. Explanations run on the 2-hop subgraph with the
normalisation of the full graph, so the output equals the full model's.

An edge can only influence a 2-layer GCN's output for node n if it points at n
or at one of n's neighbours. Those are the "message" edges below; the other
edges of the 2-hop subgraph carry nothing to n.
Usage: python explanation_study.py --data <folder> --set Cora --out cora.json
"""
import argparse, json, math, time
import torch, torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import k_hop_subgraph

from model import GCN

ap = argparse.ArgumentParser()
for f in ("--data", "--set", "--out"): ap.add_argument(f, required=True)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--nodes", type=int, default=100); a = ap.parse_args()
d = Planetoid(a.data, a.set)[0]; N = d.num_nodes
ei, w = gcn_norm(d.edge_index, None, N, add_self_loops=True); loop = ei[0] == ei[1]
own = torch.zeros(N); own[ei[0, loop]] = w[loop]; E, W = ei[:, ~loop], w[~loop]
rows, acc = [], []
for seed in range(a.seeds):
    torch.manual_seed(seed); m = GCN(d.num_features, 16, int(d.y.max()) + 1); t0 = time.time()
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        m.train(); opt.zero_grad(); F.cross_entropy(m(d.x, E, W, own)[d.train_mask], d.y[d.train_mask]).backward(); opt.step()
    m.eval()
    with torch.no_grad(): full = m(d.x, E, W, own).softmax(1)
    s, y = full.max(1); acc.append(float((y == d.y)[d.test_mask].float().mean()))
    g = torch.Generator().manual_seed(seed); test = d.test_mask.nonzero().view(-1)
    for n in test[torch.randperm(len(test), generator=g)[:a.nodes]].tolist():
        sub, e, c, em = k_hop_subgraph(n, 2, E, relabel_nodes=True, num_nodes=N); c = int(c)
        if e.size(1) == 0: rows.append(dict(seed=seed, node=n, isolated=True)); continue
        x, ww, oo = d.x[sub], W[em], own[sub]
        def prob(keep):
            set_masks(m, keep.float(), e, apply_sigmoid=False)
            with torch.no_grad(): p = m(x, e, ww, oo)[c].softmax(0)
            clear_masks(m); return p
        base = int(y[n]); ones = prob(torch.ones(e.size(1)))
        assert torch.allclose(ones, full[n], atol=1e-4)
        none = prob(torch.zeros(e.size(1)))
        msg = torch.isin(e[1], torch.cat([e[0, e[1] == c], torch.tensor([c])]))
        torch.manual_seed(seed * 100000 + n)
        mask = Explainer(m, GNNExplainer(epochs=100), explanation_type="model", edge_mask_type="object",
                         model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw")
                         )(x, e, index=c, w=ww, own=oo).edge_mask.detach()
        r = dict(seed=seed, node=n, isolated=False, score=float(s[n]), correct=bool(d.y[n] == base), subgraph=e.size(1), message=int(msg.sum()),
                 alone=int(none.argmax()) == base, alone_score=float(none[base]), sel={})
        idx = msg.nonzero().view(-1); order = idx[mask[idx].argsort(descending=True)]; rnd = idx[torch.randperm(len(idx), generator=g)]
        picks = {f"t{t}": (mask >= t).nonzero().view(-1) for t in (0.2, 0.5)}
        for f in (0.1, 0.25, 0.5):
            k = math.ceil(f * len(idx)); picks[f"top{f}"] = order[:k]; picks[f"rnd{f}"] = rnd[:k]
        for name, sel in picks.items():
            k = torch.zeros(e.size(1), dtype=torch.bool); k[sel] = True; drop, keep = prob(~k), prob(k)
            r["sel"][name] = dict(kept=int(k.sum()), kept_msg=int((k & msg).sum()), plus=int(drop.argmax()) != base, minus=int(keep.argmax()) != base,
                                  dplus=float(s[n] - drop[base]), dminus=float(s[n] - keep[base]))
        rows.append(r)
    print(a.set, seed, acc[-1], f"{time.time()-t0:.0f}s", flush=True); json.dump(dict(set=a.set, accuracy=acc, rows=rows), open(a.out, "w"))
