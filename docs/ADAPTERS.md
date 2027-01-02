# Writing an adapter

An adapter reads one model's own output and yields the evidence schema. It is
the only part of gnninspect that knows anything about a particular model, and
it is deliberately the smallest part: `examples/cora/cora_adapters/cora.py` is
150 lines and imports no model framework.

Two rules make that possible, and they are worth stating before the API:

**An adapter reads, it does not run.** Whatever the explanation run already
wrote to disk is the input. No torch, no DGL, no driver, no GPU. An adapter
that needs to re-explain a prediction is not an adapter; it is a second
explanation method, and belongs upstream with the model.

**An absent check is named, never implied.** If the run gives no per-case
fidelity, the package says `per_case_fidelity: not run` and the field stays
empty. A blank that a reader can mistake for a pass is the one failure mode
this whole repository exists to prevent.

## The contract

A module (or object) with a `NAME` and a `build()`:

```python
from gnninspect.adapters.base import AdapterPackage
from gnninspect.evidence import EvidenceEdge, Explanation, Prediction

NAME = "mymodel"

def build(source, **options) -> AdapterPackage:
    ...
```

`AdapterPackage` carries everything `write_package` needs, so a caller never
assembles the schema by hand:

| field | what it is |
| --- | --- |
| `predictions` | `Prediction` objects, each with its `Explanation` and flags |
| `node_labels`, `rel_types`, `key_properties` | the store's schema |
| `node_properties` | `(label, key) -> properties` |
| `context_edges` | the real relationships a reader may check against |
| `manifest` | what this layer is, where it came from, how it was built |
| `checks_not_run` | check name -> why it could not run |

```python
from gnninspect.adapters import load
from gnninspect.store import connect

package = load("txgnn").build("runs/", predictions="eval.pkl")
package.write(connect("evidence/txgnn.rl"))
```

or from the command line:

```bash
python -m gnninspect.adapters                       # what is installed
python -m gnninspect.adapters txgnn runs/ --predictions eval.pkl \
    --out evidence/txgnn.rl --option relation=indication
```

## Getting the denominator right

`Explanation.candidate_edges` is the size of the space the explanation chose
*from*, not the number of edges it kept. Sparsity is derived from it, and a
wrong denominator is how an explanation that selected 113 of 450 candidate
edges gets presented as a tight, decisive story. `check_schema()` refuses a
package whose evidence is larger than its candidate set, which catches the
common mistake of passing `len(evidence)`.

If the explanation method does not define a candidate set, count what your
adapter actually looked at — the bounded neighbourhood it walked — and say in
the adapter's docstring what that number means.

## Evidence types are claims

Keep the relationship type on the evidence edge. "The neighbours pushed this
up" and "the neighbours already carry this label" are different claims about a
prediction, and pooling them into one weight destroys the only signal that
separates a mechanism from guilt-by-association. If your model splits a score
into parts, keep the parts.

## Checking what you wrote

`check_schema()` catches what is wrong with a package before it is written.
After writing, `gnninspect-validate <store>` checks it against
[`evidence/v1`](../spec/evidence-v1.md), which is the contract a reader relies
on. An adapter that sets `checks_not_run` is what keeps a package with
unscored explanations conforming: without the declaration the store fails
`honesty.unscored-fidelity-declared`, and it should.

## Flags

Call `sanity_flags()` for the checks the data supports and pass `None` for the
rest; it omits what it was not given rather than reporting a default. Add your
own flags freely — they land next to the computed ones in the store, the brief
and the agent's view — but keep them factual. A flag is a measurement, not a
verdict.

Two habits worth copying from the adapters here:

- A held-out label is recorded as its own flag and never fed to a check. Using
  it as evidence is the leakage this package exists to make visible.
- A check that would be trivially true is not worth writing. TxGNN message-
  passes over every relation in its graph, so "all support is circular" holds
  for every prediction it makes and tells a reader nothing; the TxGNN adapter
  reports the share of mass on the target relation instead.

## Shipping one

Adapters do not have to live in this repository. Advertise the module under
the `gnninspect.adapters` entry-point group and `load()` will find it:

```toml
[project.entry-points."gnninspect.adapters"]
mymodel = "mypackage.gnninspect_adapter"
```

In a script, `register(adapter)` is enough.

Add a test with a fixture small enough to read — a handful of edges, written
as text, covering one case that should pass a check and one that should fail
it. `tests/test_adapters.py` is four nodes and runs in under a second.

## Built in

| name | reads | notes |
| --- | --- | --- |
| `pyg` | a `torch_geometric.explain.Explanation`, in memory | the common case: package a mask without writing it out first. Library only -- there is no file for the command line to point at |
| `txgnn` | `graphmask_output_<relation>.pkl` + a `TxEval` result | gates are global to the relation, so the per-pair evidence is the gated edges on a path between drug and disease; no per-case fidelity exists upstream |

`examples/cora/` and `examples/vantagego/` hold two more, kept beside the runs
they belong to rather than in the package.

## The PyG case

For most people a mask never reaches disk: you call the explainer, look at the
result, and throw it away. So that adapter takes the object.

```python
from gnninspect.adapters.pyg import from_explanation

explanation = explainer(data.x, data.edge_index, index=node)
prediction = from_explanation(
    explanation, src=paper_ids[node], dst="Neural_Networks", score=0.97,
    src_label="Paper", dst_label="Topic", model="my_gcn", version="v3",
    node_keys=paper_ids, rel_type="CITES", threshold=0.2,
    explain_subgraph_size=candidate_edges,      # the real denominator
    fidelity=fidelity(explainer, explanation.threshold("hard", 0.2)),
)
```

It imports neither torch nor torch_geometric: `edge_mask`, `edge_index`,
`node_mask` and the hetero `*_dict` forms are read by attribute and converted
with `tolist()`, so a tensor, an ndarray and a list all work. Three things it
will not guess:

- **The denominator.** A mask over the whole graph makes sparsity look good.
  Pass `explain_subgraph_size` when the mask was scored on a k-hop subgraph.
- **Fidelity.** Computing it means running the model, which an adapter does
  not do. Pass the pair from `torch_geometric.explain.metric.fidelity`, scored
  on the same thresholded mask whose edges became evidence, or it is declared
  not run. `fidelity` carries fid+, `fidelity_minus` the other.
- **A threshold.** Passing none keeps every non-zero edge, which is what a
  soft mask means. It does not invent a cut-off, because the cut-off changes
  what sparsity and fidelity mean.

A `node_mask` is summarised into the explanation's parameters and never
becomes an evidence edge: an attribution over input features is not a claim
that a relationship supported the prediction.
