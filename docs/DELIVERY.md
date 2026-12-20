# Stage 5: getting predictions to scientists

Two pieces, because the pipeline's output is not yet something a bench
scientist can act on.

## Briefs

```bash
python -m gnn_pipeline.brief --store evidence/v1.rl --out briefs/ \
    --feedback feedback.rl --limit 20
```

One markdown page per prediction: the claim, why the model proposes it, what to
treat with caution, what would settle it, whether it is already reported, and
what anyone has said about it before.

The flags are translated into plain language, which is the point. `flag_hub_concentration: 0.82`
becomes *"Most of the supporting signal (82%) runs through a single highly
connected gene, which can mean the model is using popularity rather than
biology."* Nobody is going to act on the number.

Three things the brief always does:

- **Shows the denominator** — "the explanation kept 3 of 2800 candidate links",
  never just the kept count.
- **States when fidelity was not computed** rather than leaving a blank where a
  quality figure should be.
- **Says the literature step has not run**, if it hasn't. Sending a scientist a
  prediction that turns out to be in a 2003 paper is the fastest way to lose
  their attention.

It ends with the caveat that a prediction is a hypothesis, not a finding. That
line is not decoration — it is the difference between a useful collaboration
and an overclaim.

## Feedback

```bash
python -m gnn_pipeline.feedback --store feedback.rl \
    --gene ENSG00000012048 --term GO:0006281 \
    --verdict refuted --by "A. Scientist" --note "no change in the reporter assay"
```

| verdict | meaning |
| --- | --- |
| `queued` | accepted for testing, not yet done |
| `confirmed` | tested and it held |
| `refuted` | tested and it did not |
| `already_known` | published already — a curation task, not a bench task |
| `not_testable` | no assay available to this group |
| `not_interesting` | outside what this group would pursue |

`already_known` requires a PMID. Without one the claim cannot be checked and
the prediction cannot be promoted to curation, so it is refused.

### Why it is a separate store, keyed on the pair

Prediction ids are derived from gene, term, model and version — so **a
retrained model gives the same biological pair a different id**. Feedback
therefore attaches to `pair_key(gene, term)`, which is model-independent. A
verdict recorded against v1 is still there when v2 proposes the same thing,
which is the entire reason for collecting it.

Evidence packages are immutable per run; feedback accumulates across all of
them. Mixing the two would mean either losing verdicts at each retrain or
making the evidence mutable.

Verdicts are appended, never overwritten. A prediction refuted once and
confirmed later is a fact about the work, not a correction.

### What it gives you

`FeedbackStore.settled()` returns pairs that already carry an informative
verdict, so a later run does not put the same candidate in front of the same
scientist twice. The brief CLI uses it automatically when `--feedback` is
given.

`FeedbackStore.labels()` returns the confirmed and refuted pairs — real
verdicts on real candidates, which is a better evaluation signal than any
public benchmark can give you, and it is yours alone. It costs five minutes a
prediction to collect and compounds for as long as the project runs.

## Tests

```bash
python test_delivery.py     # 50 checks
```

Pair-key identity and separator safety, verdict validation including the PMID
requirement, append-not-overwrite semantics, parameterised writes, history
ordering, settled and label queries, every flag-to-prose rule in both
directions, singular/plural, disconfirmers, and the brief's structure for
strong, weak and literature-checked predictions.

Not covered: `relate.connect`. Both CLIs are untested end to end — the stores
are exercised through a fake connection only.
