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

With the committed run (`--seed 0`, 24 predictions, chosen across the score
range rather than from the top):

- **24 of 24 rest only on the relationship the model trained on.** Cora has one
  kind of edge, the model message-passes over it, and the explainer then points
  at it. `support_is_circular` is true for every prediction, and
  `independent_support_share` is 0. That is not a bug in the model; it is what
  a single-relation GNN can offer, and a package that quietly omitted the check
  would read as a clean bill of health.
- **17 of 24 route most of their mask weight through one neighbour.**
- **11 of 24 disagree with the held-out label.** The held-out label is kept out
  of the checks and recorded on its own, so the demo can show what the checks
  caught without the checks having seen the answer.

### The case worth looking at

`paper_2078 -> Genetic_Algorithms`, scored **0.95**. The paper is actually
*Probabilistic_Methods*.

Nothing in the score says so. The evidence does:

| what the package carries | value |
| --- | --- |
| mask weight through a single neighbour | 65% |
| edges kept, out of the 2-hop subgraph | 113 of 450 |
| fid+ at that threshold | 0.00 |
| independent support | 0% |

fid+ of 0 means that removing everything the explainer called the explanation
leaves the prediction unchanged. So the picture a reader would have been shown
is not what the model used, the support that remains runs mostly through one
hub, and the confident answer is wrong. Each of those is one query against the
store.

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
