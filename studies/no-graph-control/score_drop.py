"""Label test against score test: what really happens when all edges go?

Two ways to remove every edge:
  masked      messages are dropped, the full graph's normalisation stays (what PyG's fidelity does)
  rebuilt     the paper stands alone in a graph without edges, normalised again
Usage: python score_drop.py <planetoid folder> <folder with n_*.json>
"""
import json, sys, statistics as st
import torch, torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from model import GCN

torch.set_flush_denormal(True)
allr = []
for name in ("Cora", "CiteSeer", "PubMed"):
    d = Planetoid(sys.argv[1], name)[0]; N = d.num_nodes; old = json.load(open(f"{sys.argv[2]}/n_{name}.json"))["rows"]
    ei, w = gcn_norm(d.edge_index, None, N, add_self_loops=True); loop = ei[0] == ei[1]
    own = torch.zeros(N); own[ei[0, loop]] = w[loop]; E, W = ei[:, ~loop], w[~loop]; none = E[:, :0]
    for seed in range(5):
        torch.manual_seed(seed); m = GCN(d.num_features, 16, int(d.y.max()) + 1)
        opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(200):
            m.train(); opt.zero_grad(); F.cross_entropy(m(d.x, E, W, own)[d.train_mask], d.y[d.train_mask]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = m(d.x, E, W, own).softmax(1); q = m(d.x, none, W[:0], own).softmax(1); r = m(d.x, none, W[:0], torch.ones(N)).softmax(1)
        print(name, seed, file=sys.stderr, flush=True)
        for o in old:
            if o["seed"] != seed or o["isolated"]: continue
            n = o["node"]; b = int(p[n].argmax()); C = p.size(1)
            allr.append(dict(o, set=name, chance=1 / C, full=float(p[n, b]), masked=float(q[n, b]), m_same=int(q[n].argmax()) == b,
                             rebuilt=float(r[n, b]), r_same=int(r[n].argmax()) == b, r_correct=int(r[n].argmax()) == int(d.y[n])))
def show(lab, R):
    f = lambda S: f"{len(S)}/{len(R)}={len(S)/len(R):.1%}"; av = lambda S, k: f"{st.mean(x[k] for x in S):.2f}" if S else "-"
    ms = [x for x in R if x["m_same"]]; rs = [x for x in R if x["r_same"]]; hi = [x for x in ms if x["full"] >= .9]
    print(f"{lab:9} masked same {f(ms)} score {av(ms,'full')}->{av(ms,'masked')}; lost half of score {sum(x['masked']<.5*x['full'] for x in ms)}/{len(ms)}={sum(x['masked']<.5*x['full'] for x in ms)/len(ms):.1%};"
          f" same & still>=.5 {f([x for x in ms if x['masked']>=.5])}; high-score(>=.9) {len(hi)} {av(hi,'full')}->{av(hi,'masked')}")
    print(f"{'':9} rebuilt same {f(rs)} score {av(rs,'full')}->{av(rs,'rebuilt')}; lost half {sum(x['rebuilt']<.5*x['full'] for x in rs)}/{len(rs)}={sum(x['rebuilt']<.5*x['full'] for x in rs)/len(rs):.1%}; same & >=.5 {f([x for x in rs if x['rebuilt']>=.5])}; both tests same {f([x for x in R if x['m_same'] and x['r_same']])}; acc full {sum(x['correct'] for x in R)/len(R):.1%} rebuilt {sum(x['r_correct'] for x in R)/len(R):.1%}")
for s in ("Cora", "CiteSeer", "PubMed"): show(s, [x for x in allr if x["set"] == s])
show("All", allr)
for k in ("t0.2", "top0.1", "rnd0.1", "top0.25", "rnd0.25", "top0.5", "rnd0.5"):
    S = [x["sel"][k] for x in allr]; u = [s for s in S if not s["plus"]]
    print(f"{k:8} mean score drop when removed {st.mean(s['dplus'] for s in S):.2f}, when only it is kept {st.mean(s['dminus'] for s in S):.2f} | label unchanged on removal {len(u)}/{len(S)}, of these drop>=0.25 {sum(s['dplus']>=.25 for s in u)/len(u):.1%}, mean {st.mean(s['dplus'] for s in u):.2f}")
json.dump([{k: v for k, v in x.items() if k != "sel"} for x in allr], open(f"{sys.argv[2]}/score_drop.json", "w"))
