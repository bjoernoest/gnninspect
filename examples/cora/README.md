# The runnable example: a GCN on Cora

Cora is 2,708 papers, their citations, and the topic each one belongs to. The
model here is an ordinary two-layer GCN that predicts a paper's topic; read as
a link, that is `paper -> topic`, which is the same shape as the gene-function
case on data anybody can download.

```bash
pip install -e ".[demo]"
python examples/cora/run_demo.py --out web
```

Cora downloads itself on the first run (~5 MB), training takes seconds and the
explanations a couple of minutes on a CPU. You get `web/demo.rl` (the package),
`web/demo.web.rl` (the same thing a browser can open), `web/evidence.json` for
the viewer, and `examples/cora/tests/fixture.json`, which is the model output
the adapter tests run against.

## What the run says

With the committed run (`--seed 0`, 24 predictions spread across the score range
rather than taken from the top):

- **17 of 24 get the same label without the graph.** The model sees the paper
  alone, with no citations, and answers the same. For these, no set of
  citations can be the reason for the label.
- **24 of 24 explanations kept every edge that could matter.** A 2-layer GCN
  only reads edges that point at the paper or at one of its neighbours. At a
  threshold of 0.2 the explainer kept all of them, so it selected nothing.
- **24 of 24 rest only on the relationship the model trained on.** Cora has one
  kind of edge, the model message-passes over it, and the explainer then points
  at it. `support_is_circular` is true for every prediction, and
  `independent_support_share` is 0. That is not a bug in the model; it is what
  a single-relation GNN can offer, and a package that quietly omitted the check
  would read as a clean bill of health.
- **17 of 24 route most of their mask weight through one neighbour.**
- **8 of 24 disagree with the held-out label.** Six of those eight are wrong
  without the graph too. The held-out label is kept out
  of the checks and recorded on its own, so the demo can show what the checks
  caught without the checks having seen the answer.

### The case worth looking at

`paper_2078 -> Genetic_Algorithms`, scored **0.96**. The paper is actually
*Probabilistic_Methods*.

Nothing in the score says so. The evidence does:

| what the package carries | value |
| --- | --- |
| same label without the graph | yes, score 1.00 |
| edges kept, out of those that can influence the paper | 113 of 113 |
| edges in the 2-hop subgraph | 450 |
| mask weight through a single neighbour | 62% |
| independent support | 0% |

The mistake comes from the paper's own words. A reader shown 113 citations,
seven of them to papers already labelled Genetic_Algorithms in the training
data, would have looked in the wrong place.

### Why not fidelity alone?

fid+ is 0.00 for 11 of the 24: masking the explanation leaves the label
unchanged. Since each explanation here is every edge that could matter, that
says nothing about whether the explainer chose well. And masking is not the
same as having no graph. It keeps the normalisation of the full graph, which
also turns the paper's own words down.
[The study](../../studies/no-graph-control) compares both on 1,490 predictions.

### Rerunning it

Scores shift a little between library versions, and the sample shifts with
them. To explain the same papers as the committed run:

```bash
python examples/cora/run_demo.py --out web --papers 1916 2612 2238 2543 2534 \
  2078 2105 2472 2593 2012 2459 2035 1909 1957 1791 1878 1992 1797 2462 1713 \
  2342 2299 2611 2660
```

## Honesty about the second layer

The run adds a `vocabulary_overlap` layer: papers sharing the subject's rarest
words. It demonstrates layering -- same prediction node, its own explanation
node, neither overwriting the other's quality figures -- and it is **not**
independent evidence. Those words are the model's input features. The layer
says so in its own manifest (`independent_of_model_input: false`) and claims no
fidelity, because it explains nothing about the model's output.

## Files

| path | what it is |
| --- | --- |
| `run_demo.py` | all the model work: train, explain, score fidelity, package |
| `cora_adapters/cora.py` | records in, `Prediction`/`Explanation`/`EvidenceEdge` out. No torch |
| `tests/fixture.json` | the recorded output of the committed run |
| `tests/test_adapter.py` | the adapter against that fixture; no torch, no download |

The split is the pattern to copy for your own model: keep the framework in the
runner, hand the adapter plain records, and the adapter stays testable without
a GPU.
