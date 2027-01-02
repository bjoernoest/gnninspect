# Changelog

Versions follow [semantic versioning](https://semver.org). The package's
version and the format's version are separate: `gnninspect` 0.2.0 writes
`evidence/v1`, and a package's own manifest always states which format version
it was written to.

## 0.2.0 - 2027-01-01

First release on PyPI. 0.1.0 was tagged in the repository and never published.

### The format

- **`evidence/v1` is written down.** [`spec/evidence-v1.md`](spec/evidence-v1.md)
  is the format in prose and `spec/evidence-v1.json` the same as data,
  including the queries a reader needs. A writer in another language conforms
  by satisfying the spec, not by calling this code.
- **Every manifest states its format version**, stamped by the writer.
- **`gnninspect-validate`** checks a store against the spec: 18 rules, 14 MUST
  and 4 SHOULD. One of them is the reason for the others -- an explanation
  with no fidelity, in a package that does not declare that none was computed,
  fails. An empty field a reader can mistake for a passed check is the failure
  this format exists to prevent.
- **[`spec/conformance/`](spec/conformance)** is how a writer proves it
  conforms: a reference package as data, a builder that writes it and twelve
  damaged versions of it, and `cases.json` giving the exact set of rules each
  must fail. The sdist carries it, so a release is enough to work from.
- The spec says [what it cannot
  check](spec/evidence-v1.md#what-this-cannot-check). An understated
  denominator that is internally consistent is not detectable from a store,
  and saying so is part of the format.

- **A JSON encoding**, `json/1`. The same format and the same rules, in one
  document that needs no graph engine: `gnninspect-validate` accepts either,
  `AdapterPackage.write_json()` writes one, and the conformance suite checks
  the reference package in both encodings and round trips it through each. A
  store now records its own `schema_definition`, so the trip back does not
  need anyone to guess which property holds a label's key.

- **`gnninspect-audit`** — ten checks on whether the explanations in a package
  are worth anything, as opposed to whether the package is well formed. The
  one it exists for is an explanation that both reproduces a prediction and is
  not needed for it. Reads a package, never runs a model, so it works in CI and
  on somebody else's published run; `--fail-on` makes it a gate. It withholds
  any finding it lacks the numbers for and reports that as `unscored` instead.

### Reading other people's models

- **`gnninspect/adapters/`**, a registry with a written
  [contract](docs/ADAPTERS.md). An adapter resolves by name, by the
  `gnninspect.adapters` entry-point group, or registered in a script, so it
  does not have to live in this repository.
- **`pyg`** takes a `torch_geometric.explain.Explanation` as it comes out of
  the explainer, importing neither torch nor torch_geometric. One adapter
  covers GNNExplainer, PGExplainer and the Captum wrappers.
- **`txgnn`** reads TxGNN's GraphMask gates and its evaluation output without
  rerunning either. Its gates are global to the relation, which the package
  records rather than smooths over.
- `check_schema()` refuses the packages that would be misleading rather than
  broken: an undeclared label, an evidence type that is not in `rel_types`, a
  `candidate_edges` smaller than the evidence it is the denominator for.

### Packaging

- **MIT**, replacing AGPL-3.0-only. A format whose packages a lab cannot read
  or republish without a licence review is not a format anyone adopts.
- `agent/` moved into `gnninspect/agent/`: a top-level `agent` module in
  site-packages collided with the world.
- Published from a GitHub release through PyPI trusted publishing.

## 0.1.0 - 2026-12-23

The evidence package, the Relate writer, the briefs, the Europe PMC
literature check, the read-only agent with its citation verifier, and the Cora
demo. Never published to PyPI.
