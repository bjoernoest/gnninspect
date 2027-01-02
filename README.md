# gnninspect

**A prediction is only useful if someone can check it.**

<img src="docs/images/header.svg" alt="gnninspect: the explanation concentrates 65% of its weight on one neighbour, yet removing every edge it names leaves the prediction unchanged" width="860">


Your model says gene X does Y, with score 0.94. A reader has the number and a
picture. They cannot ask what the score rested on, whether the support was
independent of what the model trained on, whether one popular node carried all
of it, or whether someone published this in 2003.

gnninspect turns a prediction and its explanation into a single file that
answers those questions in Cypher. It does not train or explain anything: it
sits behind a model you already have, you write a small adapter that reads your
model's own output, and everything after that is shared.

```bash
pip install -e ".[store]"
```

## See it before you install it

**[Open the demo](https://bjoernoest.dk/gnninspect/)** — no install. A GCN on
Cora with its predictions packaged: 24 predictions, their evidence, and the
checks that passed or failed on each. Pick a prediction on the left; the panel
draws its citation neighbourhood and shows what the score rested on.

Worth the click: in **11 of the 24**, keeping only the edges the explainer
selected reproduces the prediction (fid− 0.00) *and* deleting every one of them
leaves it unchanged (fid+ 0.00). The explanation is a sufficient story, not the
reason. `paper_2078` is the clearest: 65% of the mask's weight funnels through
one neighbour, 39 of its 45 edges never touch the paper at all, the score is
0.95 — and the paper is actually Probabilistic Methods. A page that showed only
the attribution would have made that prediction look well supported.

The same page is in [`web/`](web), served from there by GitHub Pages. To
rebuild it from the model:

```bash
pip install -e ".[demo]"
python examples/cora/run_demo.py --out web
```

The headline from that run: `paper_2078 -> Genetic_Algorithms`, **scored
0.95**, actually *Probabilistic_Methods*. The store says 65% of the mask weight
runs through one neighbour, 113 of 450 candidate edges were kept, and fid+ at
that threshold is **0.00** -- removing the entire "explanation" leaves the
prediction unchanged. The score says none of that.
[What the whole run says.](examples/cora/README.md)

## What a package holds

| layer | what it holds |
| --- | --- |
| `Prediction` | subject, object, model, version, score. Its id is derived from those four, so a rebuilt prediction resolves to the same node. |
| `Explanation` | one per method (attribution, nearest examples, a score split into parts that sum to it), with its own fidelity and sparsity. |
| `EvidenceEdge` | the supporting links, kept typed: "the neighbours pushed this up" and "the neighbours already carry this label" are different claims. |
| further layers | literature, provenance, other networks, reader verdicts. Added later without rebuilding, each with its own manifest. |

The result is a graph store, so "which part of the score leads for rare
objects" is one query instead of a reread of a report. A static viewer and a
read-only agent read the same store.

## Bring your own model

An adapter yields `Prediction`, `Explanation` and `EvidenceEdge` objects from
whatever your model wrote. `examples/cora/cora_adapters/cora.py` is 150 lines
and imports no model framework; copy its shape.

Adapters for models other than your own live in `gnninspect/adapters/`, behind
a registry. Two ship already. `pyg` takes a
`torch_geometric.explain.Explanation` as it comes out of the explainer, which
is the common case -- a mask that would otherwise never reach disk:

```python
from gnninspect.adapters.pyg import from_explanation

prediction = from_explanation(
    explainer(data.x, data.edge_index, index=node),
    src=paper_ids[node], dst="Neural_Networks", score=0.97,
    src_label="Paper", dst_label="Topic", model="my_gcn", version="v3",
    node_keys=paper_ids, rel_type="CITES", threshold=0.2,
)
```

`txgnn` reads [TxGNN](https://github.com/mims-harvard/TxGNN)'s GraphMask gates
and its evaluation output, so a published drug-repurposing model can be read
without rerunning it.

```bash
python -m gnninspect.adapters                       # what is installed
python -m gnninspect.adapters txgnn runs/ --predictions eval.pkl \
    --out evidence/txgnn.rl --option relation=indication
```

An adapter need not live here: advertise it under the `gnninspect.adapters`
entry-point group and `load()` finds it. [How to write
one](docs/ADAPTERS.md) -- including why the denominator matters and why an
absent check is named rather than left blank.

```python
from gnninspect.evidence import EvidenceEdge, Explanation, Prediction, sanity_flags
from gnninspect.package_relate import write_package
from gnninspect.store import connect

prediction = Prediction(
    src_key="ENSG00000012048", dst_key="GO:0006281",
    src_label="Gene", dst_label="Term",
    score=0.94, model="my_gnn", version="v3",
    explanation=Explanation(
        method="gnnexplainer", evidence=edges,
        candidate_edges=2800,     # the denominator, always
        fidelity=0.73, threshold=0.2,
    ),
)
prediction.flags = sanity_flags(prediction, training_rel_types={"CO_EXPRESSED"})

# gnninspect.store.connect is relate.connect with the checkpoint format
# settled first, so a page can open what you write.
conn = connect("evidence/v1.rl")
write_package(conn, [prediction],
              node_labels={"Gene", "Term"}, rel_types={"INTERACTS_WITH"},
              key_properties={"Gene": "ensembl_id", "Term": "go_id"})
```

The checks a package cannot run -- no ontology, no curated neighbourhood -- are
named as not run. Absence is never reported as a pass.

## Then

```bash
# a one-page brief per prediction, in plain language
python -m gnninspect.brief --store evidence/v1.rl --out briefs/

# the viewer's data, from any package
python -m gnninspect.view --store evidence/v1.rl --out web/evidence.json --js

# a store that already exists, made openable in a page (the browser build
# reads JSON checkpoints, not the Parquet ones Python writes by default)
python -m gnninspect.browser --store evidence/v1.rl --out web/evidence.rl

# a read-only agent over the store
relate serve --mcp stdio --database evidence/v1.rl --read-only
```

An agent reading the store is held to the citations it makes:
`python -m gnninspect.agent.verify_citations --store evidence/v1.rl --text report.md`
fails if an id does not resolve or a quoted number disagrees with what is
stored. It cannot invent a score and have it pass.

## Layout

| path | content |
| --- | --- |
| `gnninspect/evidence.py` | the schema: Prediction, Explanation, EvidenceEdge, sanity flags |
| `gnninspect/package_relate.py`, `package.py` | write a package to a Relate store, and add layers later |
| `gnninspect/view.py` | the viewer's data, from any package |
| `gnninspect/store.py`, `browser.py` | stores a browser can open: when writing one, and for one that exists |
| `gnninspect/adapters/` | the registry and the adapters for other people's models ([how to write one](docs/ADAPTERS.md)) |
| `gnninspect/brief.py`, `feedback.py` | briefs for a bench scientist, and verdicts that outlive a retrain |
| `gnninspect/literature.py` | Europe PMC check: is this already reported? |
| `gnninspect/gaf.py`, `provenance.py` | optional, gene-ontology specific |
| `gnninspect/agent/` | read-only agent instructions, query cookbook, citation verifier |
| `web/`, `js/evidence-viewer/` | the general viewer ([live](https://bjoernoest.dk/gnninspect/)), and the gene-function one |
| `examples/cora/` | the runnable example |
| `examples/vantagego/` | the gene-function adapters ([docs](docs/GENE_FUNCTION.md)) |

Each prediction is stored as a Toulmin-style argument: the claim is the
`Prediction`, the grounds are the evidence edges, the warrant is the
`Explanation` that ties them to the score, the qualifier is the score with
fidelity and sparsity, and the rebuttal is the flags. The frame is there to
make an empty part visible -- a warrant whose fidelity was never computed is a
broken argument, not a silent gap. [Why this
shape](spec/evidence-v1.md#why-this-shape) has the table.

## The format, and checking a package against it

The store is a format, not just whatever this package happens to write:
[`spec/evidence-v1.md`](spec/evidence-v1.md) is the rules in prose,
[`spec/evidence-v1.json`](spec/evidence-v1.json) the same as data, and every
manifest states the version it was written to.

```bash
gnninspect-validate evidence/v1.rl
gnninspect-validate evidence/v1.json   # same rules, no engine needed
gnninspect-validate --rules            # the 18 rules, MUST and SHOULD
```

There are two encodings. The `.rl` store answers questions -- a reader's
questions are traversals -- and needs an engine. The JSON document needs
nothing but a JSON parser, which matters before somebody has decided whether
to care:

```python
from gnninspect.adapters import load

load("pyg").build(cases).write_json("evidence/run.json")
```

Most of the rules are structural -- an id that derives from its own
properties, a denominator that is not smaller than the evidence it divides, a
rank order that follows the weights. One is the reason for the rest:

> If an explanation carries no fidelity, some manifest declares
> `not_run__per_case_fidelity`. An empty field a reader can mistake for a
> passed check is the failure this format exists to prevent.

## Is the explanation worth anything?

Validation asks whether a package is well formed. The audit asks the question
people actually have:

```bash
gnninspect-audit evidence/run.json
gnninspect-audit evidence/v1.rl --fail-on sufficient-and-unnecessary   # for CI
gnninspect-audit --checks                                              # the ten checks
```

```
evidence/v1.rl: 1 of 2 explanations have something to look at

unscored  (1 of 2)
  paper_2 -> Theory (gnnexplainer): no fid+ recorded

hub-carried  (1 of 2)
  paper_2 -> Theory (gnnexplainer): one node holds 100% of the weight

not run, as the package itself declares:
  per_case_fidelity: one of the two explanations was packaged without a fidelity pair
```

The finding it exists for is the one nobody looks for. An explanation can
reproduce a prediction (keep only those edges, the score survives) *and* not be
needed for it (drop them all, the score survives too). Both numbers read well
in a paper. Together they say the mask found *a* sufficient subgraph rather
than the reason — which is the state [11 of the 24 Cora
predictions](examples/cora) are in.

**Try it on Cora without installing anything:**
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bjoernoest/gnninspect/blob/colab-notebook/examples/cora/audit_on_colab.ipynb)
audits a packaged run in seconds, then trains the GCN, explains 24 predictions
and audits your own.

It reads a package and never runs a model, the same rule the adapters keep.
That is what lets it run in CI, on someone else's published run, and on a store
written a year ago. A finding is not a verdict: it says look here, and gives
the number that made it say so. Where a check could not run, it says that too,
rather than letting a clean report stand in for a checked one.

[`spec/conformance/`](spec/conformance) is how a writer proves it conforms: a
reference package as data, a builder that writes it and twelve damaged
versions of it, and `cases.json` saying exactly which rules each one must fail.
The spec also says [what it cannot
check](spec/evidence-v1.md#what-this-cannot-check), which is the part worth
reading before trusting any of it.

## Adding evidence later

Evidence accumulates. A store written from a model run takes further layers
without being rebuilt, because the Prediction id is derived from (subject,
object, model, version):

```python
add_evidence_source(conn, predictions, source="biogrid", ...)
write_literature(conn, findings, predictions)
```

Each layer gets its own `(:PackageManifest {id: <source>})`, so an added layer
is never indistinguishable from the original, and the Explanation id carries
the method, so a literature explanation cannot overwrite the model's fidelity
and sparsity. Literature edges are `LITERATURE_CANDIDATE`, never a
confirmation: whether a paper reports the link is a judgement, and the store
should not imply one has been made. `nothing_found` is recorded, because it
must not read as `not_checked`.

## Tests

```bash
for t in tests/test_*.py examples/*/tests/test_*.py; do python "$t" || break; done
```

`tests/test_relate.py` runs against a real Relate store and skips if
`relate-db` is not installed; everything else runs against fakes. CI runs both,
and opens a package in the real WebAssembly engine.

## Related

The browser side lives in the separate
[`cypher2cytoscape`](https://github.com/bjoernoest/cypher2cytoscape)
repository: `relate-wasm-loader` boots a `.rl` store in a page,
`cypher-to-elements` turns query results into Cytoscape elements, and
`cytoscape-cypher` draws them. The Neo4j -> Parquet -> PyG export tooling is
there too.

## Citing this, and the paper behind it

The gene-function work this came out of is a PhD chapter, in preparation. The
design decisions the package encodes -- the logit split, `identity_reliance`,
the parent baseline -- are described there in full, with the results. Until
the preprint is up, cite the software:

```
Oest Hansen, B. gnninspect (version 0.2.0), 2027.
https://github.com/bjoernoest/gnninspect
```

`CITATION.cff` carries the same thing in a form GitHub and reference managers
read, and has a commented block to point at the paper once it exists.

## License

AGPL-3.0-only.
