# GNNInspect

**A prediction is only useful if someone can check it.**

<img src="docs/images/header.svg" alt="gnninspect: the explanation shows 113 citations, yet the model gives the same wrong answer without any of them" width="860">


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

Worth the click: **17 of the 24 predictions stay the same when the model sees
the paper alone, with no citations at all.** `paper_2078` is the clearest. It is
scored 0.96, its explanation shows 113 citations, and it is wrong: the paper is
actually Probabilistic Methods. Without a single citation the model gives the
same wrong label with a score of 1.00. The mistake comes from the paper's own
words, and no picture of the graph would have said so.

The explanations also select nothing here. At the usual threshold of 0.2, all 24
keep every edge that can influence the paper. "113 of 450 edges" sounds
selective; "113 of 113" is what it was.

The same page is in [`web/`](web), served from there by GitHub Pages. To
rebuild it from the model:

```bash
pip install -e ".[demo]"
python examples/cora/run_demo.py --out web
```

The run above explains the same papers as the committed demo when given
`--papers`; see [the example's README](examples/cora/README.md).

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

## A prediction as an argument

Each prediction is stored as a Toulmin-style argument (Toulmin, *The Uses of
Argument*, 1958). A reader checks an argument by asking for each part in turn:

| Toulmin | question | in the store |
| --- | --- | --- |
| claim | what is proposed? | `Prediction`: subject, object, score |
| grounds | on what evidence? | `EvidenceEdge`: the links the explanation kept, with their weights |
| warrant | why does that evidence bear on the claim? | `Explanation`: the method that ties those links to the score |
| backing | what else supports the warrant? | added layers: literature candidates, annotation provenance, other networks |
| qualifier | how strongly is it claimed? | the score, and the explanation's fidelity and sparsity |
| rebuttal | when would it not hold? | sanity flags (`support_is_circular`, `hub_concentration`, `ancestor_already_annotated`) and `refuted` verdicts |

The frame makes an empty part visible. A prediction with grounds but no
warrant, or a warrant whose fidelity was never computed, shows up as such
rather than as a gap nobody notices. Backing stays a candidate: a literature
edge says a paper may report the link, not that it does.

## Bring your own model

An adapter yields `Prediction`, `Explanation` and `EvidenceEdge` objects from
whatever your model wrote. `examples/cora/cora_adapters/cora.py` is 150 lines
and imports no model framework; copy its shape.

Adapters for models other than your own live in `gnninspect/adapters/`, behind
a registry, and one ships already: `txgnn` reads
[TxGNN](https://github.com/mims-harvard/TxGNN)'s GraphMask gates and its
evaluation output, so a published drug-repurposing model can be read without
rerunning it.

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
        candidate_edges=2800,     # the subgraph, always
        reachable_edges=640,      # the edges that can influence the output
        fidelity=0.73, threshold=0.2,
    ),
)
prediction.flags = sanity_flags(
    prediction, training_rel_types={"CO_EXPRESSED"},
    # the control: run the model on the subject alone, without any edges
    without_graph=(False, 0.31),   # same answer?, score
)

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
`python -m agent.verify_citations --store evidence/v1.rl --text report.md`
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
| `agent/` | read-only agent instructions, query cookbook, citation verifier |
| `web/`, `js/evidence-viewer/` | the general viewer ([live](https://bjoernoest.dk/gnninspect/)), and the gene-function one |
| `examples/cora/` | the runnable example |
| `studies/no-graph-control/` | how often a prediction needs the graph, on three datasets |
| `examples/vantagego/` | the gene-function adapters ([docs](docs/GENE_FUNCTION.md)) |

## Two controls for every edge explanation

| control | what it catches |
| --- | --- |
| **Without the graph** (`without_graph`) | The model gives the same answer for the subject alone, so no set of edges can be the reason for it. |
| **Edges that could matter** (`reachable_edges`) | The explanation kept everything it could, so it does not say which edges matter. |

Use the first one rather than masking alone. In a GCN, masking the edges also
scales down the subject's own features, so the score falls even when the edges
were not needed. Across 1,490 predictions on three public datasets, 79% kept
their label without the graph. [The study, its code and its
results](studies/no-graph-control).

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
Oest Hansen, B. gnninspect (version 0.1.0), 2026.
https://github.com/bjoernoest/gnninspect
```

`CITATION.cff` carries the same thing in a form GitHub and reference managers
read, and has a commented block to point at the paper once it exists.

## License

MIT. The vendored copy of Cytoscape.js under `web/vendor/` is MIT too, with
its own licence file beside it.
