# The gene-function pipeline

> The work described here is a PhD chapter in preparation. The method is set
> out below; the results, the benchmarks and the run behind them are in the
> paper. See [citing this](../README.md#citing-this-and-the-paper-behind-it).

The parts of gnninspect that are specific to proteins, genes and the Gene
Ontology. Nothing in `gnninspect/` imports any of it; the core takes a subject,
an object and a mask.

## The example

`examples/vantagego/` adapts two models: a frozen GNN that predicts which GO
terms a protein carries, and a zero-shot link predictor for terms that were
never in training. The real prediction tables are unpublished and are not in
this repository, so these scripts only run against a local run directory.

```bash
python examples/vantagego/package_zero_shot.py \
    --report reports/<run>/zero_shot/<version> \
    --rarity zero --out evidence/zs.rl
python examples/vantagego/export_evidence_json.py \
    --report reports/<run>/zero_shot/<version> \
    --rarity zero --out js/evidence-viewer/evidence.json
```

Run `--dry-run` on both first: they report what they would write and touch no
store.

## Zero-shot: the case that needs packaging

A reader cannot check a zero-shot prediction against the training set, because
the term was never in it. What the store carries instead:

- **The logit, split into parts that sum to it** -- `embed`, `term_bias`,
  `prior`, `nbr_*`, `weak_*`. Each becomes a `(:LogitPart)` node, so "which
  part leads for zero-count terms" is one query rather than a reread of
  `EXPLAIN.md`. The parts are exact, not an attribution, so no fidelity is
  claimed for them; the test suite checks on the real tables that they sum to
  the logit.
- **`identity_reliance`** -- `embed` minus `embed_no_id`: how much of the match
  depends on learned term identity. For a term with no training proteins, the
  identity-free number is the real one.
- **The three nearest trained terms**, as
  `(:Term)-[:NEAREST_TRAINED {similarity, rank}]->(:Term)`. For an unseen term
  that is the evidence that matters: what known thing is the model treating it
  as?
- **`beats_parent_baseline`** -- whether it beat the frozen GNN's best score
  among the term's parents. Measured, not guessed. A zero-shot prediction that
  cannot beat "its parent is predicted" has added nothing.

## The frozen GNN

```bash
python -m gnninspect.package --snapshot ... --explanations ... --out ...
```

The `vantagego` adapter reads `cases.tsv` and `neighbours.tsv`, keeping the
contribution split the model actually makes: `mp` is message passing, `label`
is guilt by association, and the two are different claims. The split between
them is a property of the run, and the package records it per prediction.
STRING channels become part of the relationship
type (`string_textmining`, `string_experimental`, …), so a prediction resting
entirely on text mining is visible as such.

## Ontology-flavoured checks

Some flags only exist when an ontology and a curated neighbourhood are
supplied, and the brief names them as not checked when they are absent:

| flag | needs |
| --- | --- |
| `ancestor_already_annotated` | a term -> ancestors map |
| `neighbours_with_term`, `experimental_neighbours` | the curated graph and its evidence codes |
| `independent_primary_sources` | a GOA GAF, through `provenance.py` |

`provenance.py` collapses derivation chains in a GOA GAF --
`independent_primary_sources` counts distinct published results behind a set of
annotations rather than distinct rows. The CAFA5 Kaggle `train_terms.tsv`
carries no evidence codes, so this needs a GOA GAF alongside it.

## The GO-specific viewer

`js/evidence-viewer/index.html` is the zero-shot page: logit parts as bars,
nearest trained terms, aspect filters. `web/index.html` is the general one,
which reads any package through `gnninspect.view`.
