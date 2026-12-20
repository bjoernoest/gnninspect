# prediction-evidence

**A prediction is only useful if someone can check it.** This turns a model's
prediction plus whatever explains it into a portable, queryable evidence package:
what was predicted, which parts of the score came from where, what supports it,
what argues against it, and what a reader still has to verify.

It does not train or explain anything. It sits behind a model you already have.
You write a small adapter that reads your model's own output; everything after
that is shared.

## The idea

| layer | what it holds |
| --- | --- |
| `Prediction` | subject, object, model, version, score. Its id is derived from those four, so a rebuilt prediction resolves to the same node. |
| `Explanation` | one per method (attribution, nearest examples, a score split into parts that sum to it), with its own fidelity and sparsity. |
| `EvidenceEdge` | the supporting links, kept typed: "the neighbours pushed this up" and "the neighbours already carry this label" are different claims. |
| further layers | literature, provenance, other networks, reader verdicts. Added later without rebuilding, each with its own manifest. |

The result is a graph store, so "which part of the score leads for rare
objects" is one query instead of a reread of a report. A static viewer and a
read-only agent read the same store.

## Layout

| path | content |
| --- | --- |
| `prediction_evidence/evidence.py` | the schema: Prediction, Explanation, EvidenceEdge, sanity flags |
| `prediction_evidence/package_relate.py`, `package.py` | write a package to a Relate store, and add layers later |
| `prediction_evidence/literature.py` | Europe PMC check: is this already reported? |
| `prediction_evidence/brief.py` | one-page briefs for a bench scientist |
| `prediction_evidence/feedback.py` | verdicts, keyed on the pair so they outlive a retrain |
| `prediction_evidence/gaf.py`, `provenance.py` | optional, gene-ontology specific: collapse annotation provenance |
| `agent/` | read-only agent instructions, query cookbook, citation verifier |
| `js/evidence-viewer`, `js/relate-wasm-loader` | static viewer, and the browser loader for a store |
| `examples/vantagego/` | the worked example: adapters for a protein-function GNN, with its export and packaging scripts |

## Bring your own model

An adapter yields `Prediction`, `Explanation` and `EvidenceEdge` objects from
whatever your model wrote. `examples/vantagego/vantagego_adapters/` has two:
read them for the pattern. Nothing in `prediction_evidence/` imports them.

## The example: protein function

The demo data is a graph neural network that predicts which Gene Ontology terms
a protein carries, and a zero-shot link predictor for terms never seen in
training. It was chosen because it needs the hard parts: a reader cannot check
a zero-shot prediction against the training set, so the evidence has to carry
the argument.

Run the example from the repository root:

```bash
python examples/vantagego/package_zero_shot.py --report <run dir> --rarity zero --out evidence/zs.rl
python examples/vantagego/export_evidence_json.py --report <run dir> --rarity zero --out js/evidence-viewer/evidence.json
```

The real prediction tables behind it are unpublished and are not in this
repository; the generated `evidence.json`, `evidence.js` and `*_viewer.html`
are git-ignored for that reason.

## Adding evidence later

Evidence accumulates. A store written from a model run takes further layers
without being rebuilt:

```python
from prediction_evidence.package_relate import add_evidence_source, write_literature

add_evidence_source(conn, predictions, source="biogrid",
                    node_labels={"Protein"}, rel_types={"BIOGRID"},
                    key_properties={"Protein": "accession"},
                    context_edges=biogrid_edges)

write_literature(conn, findings, predictions)
```

Layering works because **the Prediction id is derived from (subject, object,
model, version)** — a prediction rebuilt from another source resolves to the
same node as long as those four match.

Each layer gets its own `(:PackageManifest {id: <source>})`, so an added layer
is never indistinguishable from the original. And the Explanation id carries
the method, so a literature explanation cannot overwrite the model's
`fidelity` and `sparsity` — it did in the first version of this, which is a
mistake worth not repeating elsewhere.

Literature edges are `LITERATURE_CANDIDATE`, never a confirmation: whether a
paper reports the link is a judgement, and the store should not imply one has
been made. The status lands on the prediction too, because `nothing_found`
is a result and must not read as `not_checked`.

Shapes the sources want differ:

| source | shape |
| --- | --- |
| other PPI (BioGRID, coexpression) | real `(:Protein)-[:BIOGRID]->(:Protein)` context edges |
| literature | `(:Paper)` nodes plus `LITERATURE_CANDIDATE` edges |
| GOA provenance | `(:Annotation)-[:DERIVED_FROM]->(:Annotation)` |
| scientist verdicts | a separate store, keyed on the pair, so it survives retraining |

In the viewer, layers arrive through `--literature` and `--extra` and render as
their own coloured group — one colour per source name, stable across cases. The
page iterates whatever layers the JSON holds, so a new source needs no change
to it.

## Provenance (optional, gene-ontology specific)

`provenance.py` collapses derivation chains in a GOA GAF — `independent_primary_sources`,
which counts distinct published results behind a set of annotations rather than
distinct rows. The CAFA5 Kaggle `train_terms.tsv` carries no evidence codes, so
this needs a GOA GAF alongside it. `extensions/weak.py` already reads GOA 216
for the weak labels, which is the obvious place to get one.

## Tests

```bash
for t in tests/test_*.py examples/vantagego/tests/test_*.py; do python3 "$t" || break; done
cd js/relate-wasm-loader && npm test
```

The example adapters are tested **against the real tables** when pointed at them:

```bash
VANTAGEGO_EXPLAIN=<run>/explain python3 examples/vantagego/tests/test_adapter.py
VANTAGEGO_ZS=<run>/zero_shot python3 examples/vantagego/tests/test_zero_shot.py
```

Everything else runs against fakes. Nothing here has touched a live Neo4j or a
real `relate.connect`, so run `--dry-run` first on both scripts.

## Related

The Neo4j → Cytoscape.js / Parquet / PyG tooling lives in the separate
`neo4j-to-cytoscape` repository. `js/relate-wasm-loader` uses its
`cypher-to-elements` package as an optional peer.


## Example details

### Zero-shot: the case that needs packaging

```bash
python examples/vantagego/package_zero_shot.py \
    --report reports/cafa5stack_ext/zero_shot/v4 \
    --rarity zero --out evidence/zs_v4.rl
```

A reader cannot check a zero-shot prediction against the training set, because
the term was never in it. What the store carries instead:

- **The logit, split into parts that sum to it** — `embed`, `term_bias`,
  `prior`, `nbr_*`, `weak_*`. Each becomes a `(:LogitPart)` node, so "which
  part leads for zero-count terms" is one query rather than a reread of
  `EXPLAIN.md`.
- **`identity_reliance`** — `embed` minus `embed_no_id`: how much of the match
  depends on learned term identity. For a term with no training proteins, the
  identity-free number is the real one.
- **The three nearest trained terms**, as `(:Term)-[:NEAREST_TRAINED {similarity, rank}]->(:Term)`.
  For an unseen term that is the evidence that matters: what known thing is the
  model treating it as?
- **`beats_parent_baseline`** from the story table — whether it beat the frozen
  GNN's best score among the term's parents. Measured, not guessed. A zero-shot
  prediction that cannot beat "its parent is predicted" has added nothing.

Parts are exact, not an attribution, so no fidelity is claimed for them. The
test suite checks on the real v4 tables that they sum to the logit.

### Frozen GNN

```bash
python -m prediction_evidence.package --snapshot ... --explanations ... --out ...
```

The `vantagego` adapter reads `cases.tsv` and `neighbours.tsv`, keeping the
contribution split the model actually makes: `mp` is message passing, `label`
is guilt by association, and the two are different claims. On the current run
the split is about 61% / 39%.

STRING channels become part of the relationship type
(`string_textmining`, `string_experimental`, …) so a prediction resting
entirely on text mining is visible as such.

