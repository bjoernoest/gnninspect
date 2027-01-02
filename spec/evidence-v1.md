# evidence/v1

A format for a prediction, the explanation that is supposed to support it, and
what was and was not checked about it.

It is written as a graph because the questions a reader has are traversals.
Which part of the score leads for rare objects; whether one popular node
carried everything; whether the support is independent of what the model
trained on. Those are one query each against a store, and a reread of a PDF
otherwise.

This document is the format. [`evidence-v1.json`](evidence-v1.json) is the same
thing as data, [`conformance/`](conformance) is a reference package and a set
of packages that must fail, and `gnninspect-validate` is one implementation of
the rules below -- not the definition of them. A writer in another language
conforms by satisfying this document, not by calling that code.

## Why this shape

A prediction with an explanation attached is an argument, and the format's
four node kinds are the parts of one. Toulmin's account of an argument
(*The Uses of Argument*, 1958) names six; a reader checks an argument by
asking for each part in turn.

| Toulmin | the question | in a package |
| --- | --- | --- |
| claim | what is proposed? | `Prediction`: subject, object, score |
| grounds | on what evidence? | the `EVIDENCE` edges the explanation kept, with their weights |
| warrant | why does that evidence bear on the claim? | `Explanation`: the method that ties those edges to the score |
| backing | what else supports the warrant? | layers added later: literature candidates, annotation provenance, other networks |
| qualifier | how strongly is it claimed? | the score, and the explanation's `fidelity` and `sparsity` |
| rebuttal | when would it not hold? | the `flag_*` properties, and a reader's `refuted` verdict |

The frame earns its place by making an empty part visible. A prediction with
grounds but no warrant, or a warrant whose fidelity was never computed, is a
recognisable kind of broken argument rather than a gap nobody notices -- which
is why `not_run__*` sits on the manifest and why
`honesty.unscored-fidelity-declared` is a MUST. A missing qualifier is not a
strong claim; it is an unqualified one, and a reader is entitled to know which
they are being handed.

Backing stays a candidate, and the format keeps it that way: a literature edge
says a paper may report the link, not that it does.

## The shape

Four kinds of node carry the format. Everything else in a store -- genes,
papers, drugs, annotations, publications -- is the reader's own graph, and the
format does not constrain it beyond requiring that evidence resolve into it.

| node | key | holds |
| --- | --- | --- |
| `Prediction` | `id` | subject, object, `model`, `version`, `score`, optional `rank`, and one `flag_*` property per check |
| `Explanation` | `id` | one method's account: `method`, `candidate_edges`, and optionally `fidelity`, `sparsity`, `threshold`, `kept_edges`, `hyperparameters` |
| `Edge` | `key` | a reified relationship, so an explanation can point at one: `rel_type`, `src`, `dst` |
| `PackageManifest` | `id` | one per source that has written to the store: `source`, `written_at`, `schema`, and one `not_run__*` property per check it did not run |

and six relationships:

```
(Prediction)-[:PREDICTS_SUBJECT]->(entity)      exactly one
(Prediction)-[:PREDICTS_OBJECT]->(entity)       exactly one
(Prediction)-[:EXPLAINED_BY]->(Explanation)     zero or more
(Explanation)-[:EVIDENCE {weight, rank, hop}]->(Edge)
(Edge)-[:FROM]->(entity)                        exactly one
(Edge)-[:TO]->(entity)                          exactly one
```

An evidence edge keeps its `rel_type`. "The neighbours pushed this up" and "the
neighbours already carry this label" are different claims about a prediction,
and a format that pools them into one weight throws away the only thing that
separates a mechanism from guilt-by-association.

## Encodings

The format has two encodings, and a package is the same package in either.

| encoding | extension | needs | for |
| --- | --- | --- | --- |
| store | `.rl` | a graph engine | the questions a reader actually has, which are traversals |
| `json/1` | `.json` | the standard library | reading, checking and passing a package on before installing anything |

`gnninspect-validate` accepts both and applies the same rules to both, and the
conformance suite checks the reference package in both, including the round
trip through each. A format with an encoding its own validator cannot read has
one encoding and a rumour.

The store is the encoding to reach for when a reader will ask questions of a
package. The JSON document is the one to reach for when somebody has not yet
decided whether to care, and asking them to install a database first is how
that decision gets made for them.

Two things make the round trip work, and a writer in another language needs
both. A store records its own `schema_definition` on the manifest -- the node
labels, relationship types and which property holds each label's key -- so a
document exported from it can be loaded back without anyone guessing. And a
document states `encoding`, which a viewer-shaped dump of the same data does
not: that field, not the file extension, is what tells a reader it is looking
at the format.

## Identifiers

Ids are derived, not allocated, so the same prediction written twice resolves
to the same node and a layer added later finds it:

```
Prediction.id   p_ + sha256(model US version US src_key US dst_key)[:16]
Explanation.id  x_ + Prediction.id without p_ + _ + slug(method)
Edge.key        src_key | rel_type | dst_key
```

`US` is the unit separator, `\x1f`. The method is part of an explanation's id
because a prediction can carry an attribution from the model *and* one from the
literature, and a literature layer must not be able to overwrite the model's
fidelity and sparsity.

## Layering

Evidence accumulates: a model run, then other networks, then what the
literature already reports, then a reader's verdict. Each source writes its own
manifest, so an added layer is never indistinguishable from the original, and
no layer rewrites another's explanation.

## What was not checked

This is the part of the format that does not exist elsewhere, and it is the
reason for the rest of it.

An explanation that was never scored for fidelity has no fidelity. A package
can either leave that field empty, which a reader will read as a check that
passed quietly, or say so. A conforming package says so: a manifest carries
`not_run__per_case_fidelity`, and its value is the reason in plain language --
not `true`, which tells a reader a check was skipped and nothing about whether
that matters.

The same applies to any check the format or a reader's pipeline knows about:
an ontology that was not available, a curated neighbourhood that was not
consulted, a randomisation that was not run. **Absence is never reported as a
pass.** `honesty.unscored-fidelity-declared` is a MUST for that reason, and a
package that fails it is not evidence/v1 however well-formed the rest of it is.

## The rules

A **MUST** violation means the package is not evidence/v1 and a reader cannot
trust what it says. A **SHOULD** violation means it is readable but worse than
it needs to be.

### MUST

| rule | what it requires |
| --- | --- |
| `prediction.id-derivation` | A Prediction id is p_ plus the first 16 hex of sha256(model US version US src_key US dst_key), so the same prediction from a rerun resolves to the same node. |
| `prediction.endpoints` | Every Prediction points at exactly one subject and one object. |
| `prediction.unique-id` | Prediction ids are unique. |
| `explanation.id-derivation` | An Explanation id is x_ plus its Prediction's id without the p_ prefix, plus a slug of the method, so two methods on one prediction cannot overwrite each other's fidelity and sparsity. |
| `explanation.one-prediction` | Every Explanation hangs off exactly one Prediction. |
| `explanation.denominator` | candidate_edges is the size of the space the mask chose from, so it is present, positive whenever there is evidence, and never smaller than the evidence it is the denominator for. |
| `explanation.kept-edges-match` | A stored kept_edges equals the number of EVIDENCE links. |
| `explanation.sparsity` | A stored sparsity equals 1 - kept_edges / candidate_edges. |
| `evidence.rank-order` | EVIDENCE ranks run 1..n within an explanation, by descending absolute weight, so a reader sees the same order however the writer batched it. |
| `edge.endpoints` | A reified Edge has exactly one FROM and one TO, so an evidence edge always resolves to the two entities it is a claim about. |
| `edge.referenced` | Every EVIDENCE link resolves to an Edge that exists. |
| `manifest.present` | A package carries at least one PackageManifest: a store with no record of who wrote it cannot be read as evidence. |
| `manifest.provenance` | Every manifest names its source and when it was written, so a layer added later is never indistinguishable from the original. |
| `manifest.not-run-reason` | A not_run__<check> entry carries a reason as text. A bare true says a check was skipped without saying why, which a reader cannot act on. |
| `honesty.unscored-fidelity-declared` | If an explanation carries no fidelity, some manifest declares not_run__per_case_fidelity. An empty field a reader can mistake for a passed check is the failure this format exists to prevent. |

### SHOULD

| rule | what it requires |
| --- | --- |
| `manifest.schema-version` | A manifest states the format it was written to, as schema: 'evidence/v1'. |
| `explanation.hyperparameters-json` | Stored hyperparameters parse as JSON, so a reader can get at them without guessing the encoding. |
| `evidence.nonzero-weight` | An evidence edge carries a non-zero weight. A zero-weight edge is a claim of support with no support in it. |

## What this cannot check

A format that claimed more than it can deliver would be making the mistake it
was built to stop, so: these are the things a validator cannot see, and a
reader has to take on trust or establish another way.

- **An understated denominator that is internally consistent.** If a writer
  sets `candidate_edges` to the number of edges it kept and writes a sparsity
  that agrees, the store is consistent and the explanation looks decisive.
  Only the *inconsistent* version of that mistake is detectable. The
  denominator is the number a reader should treat most sceptically.
- **Whether a fidelity was computed on the mask that was packaged.** The
  number is a number. Scoring it on an unthresholded mask and packaging the
  thresholded edges is undetectable from the store.
- **Whether the evidence is the model's reason.** Fidelity and sparsity say
  what a mask does to a score, not why a prediction was made. The demo that
  ships with this repository exists because those two come apart: in 11 of 24
  cases the selected edges both reproduce the prediction and are unnecessary
  to it.
- **Whether a flag means what its name says.** A flag is whatever the writer
  computed. The format fixes where it lives, not what it measures.
- **Whether a held-out label leaked into the evidence.** A package records
  which split a node was in if the writer put it there; nothing in the store
  proves the explainer did not see it.

## Proving a writer conforms

[`conformance/reference.json`](conformance/reference.json) is the reference
package as data: two predictions, one explanation each, one of them
deliberately unscored, with the manifest that declares it. Write that package
your own way, then check it.

```bash
python spec/conformance/build.py --out build/conformance
gnninspect-validate build/conformance/reference.rl
```

[`conformance/cases.json`](conformance/cases.json) gives, for the reference
package and for eight damaged ones, the exact set of rules a validator must
report. Exact in both directions: reporting a rule that is not listed is as
wrong as missing one that is. Each damaged package is written by the ordinary
writer and then broken with one statement, so every case is something a real
writer could produce by getting one thing wrong.

## Versioning

`evidence/v1` is these rules. A change that would make a conforming package
stop conforming -- a new MUST, a renamed property, a different id derivation
-- is `evidence/v2`, and stores keep stating their version on every manifest
so a reader can tell before it starts trusting one. New optional properties,
new node kinds outside the four above, and new SHOULD rules do not need a new
version, since a reader that does not know about them is not misled by them.
