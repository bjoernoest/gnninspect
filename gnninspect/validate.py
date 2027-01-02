"""Check a store against the evidence/v1 format.

The rules are deliberately not Cypher. Everything is read out of the store in
six queries and then checked in plain Python over plain rows, so that the same
rules can be implemented by somebody writing packages in R, in Rust, or
straight out of a notebook, and they can prove their writer conforms without
reading any of this code. ``spec/evidence-v1.md`` is the rules in prose and
``spec/evidence-v1.json`` the same list as data; ``spec/conformance/`` holds
a reference package and a set of packages that must fail, each with the rule
it must fail on.

    gnninspect-validate evidence/v1.rl
    gnninspect-validate evidence/v1.json        # no engine needed
    python -m gnninspect.validate evidence/v1.rl --json

A MUST violation means the package is not evidence/v1 and a reader cannot
trust what it says. A SHOULD violation means it is readable but worse than it
needs to be. The exit code is 1 only for the former.

One rule is the reason the others exist. A package whose explanations carry no
fidelity, and whose manifests do not declare that no fidelity was computed,
fails ``honesty.unscored-fidelity-declared``: it presents an absent check as
though nothing was wrong with it. Silence is the failure mode this format is
built against, so it is a MUST, not a warning.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from gnninspect.evidence import SCHEMA_VERSION, prediction_id
from gnninspect.package_relate import method_slug

MUST = "MUST"
SHOULD = "SHOULD"

#: How far a stored sparsity may drift from the recomputed one. Writers store
#: a float; a reader should not fail a package over the last bit of it.
TOLERANCE = 1e-6


@dataclass
class Violation:
    rule: str
    level: str
    detail: str

    def __str__(self) -> str:
        return f"{self.level}  {self.rule}: {self.detail}"


@dataclass
class Rule:
    id: str
    level: str
    summary: str
    check: Callable[[StoreView], Iterable[str]]


RULES: list[Rule] = []


def rule(id: str, level: str, summary: str):
    def register(fn: Callable[[StoreView], Iterable[str]]) -> Callable:
        RULES.append(Rule(id=id, level=level, summary=summary, check=fn))
        return fn
    return register


# ---------------------------------------------------------------------------
# reading the store
# ---------------------------------------------------------------------------

QUERIES = {
    "predictions": """
        MATCH (p:Prediction)
        OPTIONAL MATCH (p)-[:PREDICTS_SUBJECT]->(s)
        OPTIONAL MATCH (p)-[:PREDICTS_OBJECT]->(o)
        RETURN p.id AS id, p.model AS model, p.version AS version,
               p.src_key AS src_key, p.dst_key AS dst_key, p.score AS score,
               count(DISTINCT s) AS subjects, count(DISTINCT o) AS objects
    """,
    "explanations": """
        MATCH (x:Explanation)
        OPTIONAL MATCH (p:Prediction)-[:EXPLAINED_BY]->(x)
        RETURN x.id AS id, x.method AS method, x.fidelity AS fidelity,
               x.sparsity AS sparsity, x.candidate_edges AS candidate_edges,
               x.kept_edges AS kept_edges,
               x.hyperparameters AS hyperparameters,
               count(DISTINCT p) AS predictions,
               collect(DISTINCT p.id) AS prediction_ids
    """,
    "evidence": """
        MATCH (x:Explanation)-[ev:EVIDENCE]->(e:Edge)
        RETURN x.id AS explanation, e.key AS edge, ev.weight AS weight,
               ev.rank AS rank, ev.hop AS hop
    """,
    "edges": """
        MATCH (e:Edge)
        OPTIONAL MATCH (e)-[:FROM]->(a)
        OPTIONAL MATCH (e)-[:TO]->(b)
        RETURN e.key AS key, e.rel_type AS rel_type, e.src AS src, e.dst AS dst,
               count(DISTINCT a) AS from_count, count(DISTINCT b) AS to_count
    """,
    "manifests": "MATCH (m:PackageManifest) RETURN properties(m) AS properties",
}


@dataclass
class StoreView:
    """Everything the rules look at, read once."""

    predictions: list[dict] = field(default_factory=list)
    explanations: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    manifests: list[dict] = field(default_factory=list)

    @property
    def evidence_by_explanation(self) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for row in self.evidence:
            grouped.setdefault(row["explanation"], []).append(row)
        return grouped

    @property
    def declared_not_run(self) -> set[str]:
        """Checks any manifest says were not run."""
        names: set[str] = set()
        for manifest in self.manifests:
            for key in manifest:
                if key.startswith("not_run__"):
                    names.add(key[len("not_run__"):])
        return names

    @property
    def counts(self) -> dict[str, int]:
        return {
            "predictions": len(self.predictions),
            "explanations": len(self.explanations),
            "evidence": len(self.evidence),
            "edges": len(self.edges),
            "manifests": len(self.manifests),
        }


def read_store(conn: Any) -> StoreView:
    """Run the six queries. Anything with ``.execute(query, params)`` works."""
    view = StoreView()
    for name, query in QUERIES.items():
        rows = [dict(row) for row in conn.execute(query, {})]
        if name == "manifests":
            view.manifests = [dict(row["properties"] or {}) for row in rows]
        else:
            setattr(view, name, rows)
    return view


# ---------------------------------------------------------------------------
# the rules
# ---------------------------------------------------------------------------

@rule("prediction.id-derivation", MUST,
      "A Prediction id is p_ plus the first 16 hex of "
      "sha256(model US version US src_key US dst_key), so the same prediction "
      "from a rerun resolves to the same node.")
def _prediction_ids(view: StoreView):
    for p in view.predictions:
        missing = [k for k in ("model", "version", "src_key", "dst_key")
                   if p.get(k) in (None, "")]
        if missing:
            yield f"{p['id']}: cannot be checked, missing {', '.join(missing)}"
            continue
        expected = prediction_id(p["src_key"], p["dst_key"], p["model"], p["version"])
        if p["id"] != expected:
            yield f"{p['id']}: derives to {expected} from its own properties"


@rule("prediction.endpoints", MUST,
      "Every Prediction points at exactly one subject and one object.")
def _prediction_endpoints(view: StoreView):
    for p in view.predictions:
        if int(p.get("subjects") or 0) != 1:
            yield f"{p['id']}: {p.get('subjects')} PREDICTS_SUBJECT, expected 1"
        if int(p.get("objects") or 0) != 1:
            yield f"{p['id']}: {p.get('objects')} PREDICTS_OBJECT, expected 1"


@rule("prediction.unique-id", MUST, "Prediction ids are unique.")
def _prediction_unique(view: StoreView):
    seen: set[str] = set()
    for p in view.predictions:
        if p["id"] in seen:
            yield f"{p['id']}: appears more than once"
        seen.add(p["id"])


@rule("explanation.id-derivation", MUST,
      "An Explanation id is x_ plus its Prediction's id without the p_ prefix, "
      "plus a slug of the method, so two methods on one prediction cannot "
      "overwrite each other's fidelity and sparsity.")
def _explanation_ids(view: StoreView):
    for x in view.explanations:
        ids = [i for i in (x.get("prediction_ids") or []) if i]
        if not ids or not x.get("method"):
            continue
        expected = f"x_{ids[0][2:]}_{method_slug(x['method'])}"
        if x["id"] != expected:
            yield (f"{x['id']}: method {x['method']!r} on {ids[0]} derives to "
                   f"{expected}")


@rule("explanation.one-prediction", MUST,
      "Every Explanation hangs off exactly one Prediction.")
def _explanation_owner(view: StoreView):
    for x in view.explanations:
        count = int(x.get("predictions") or 0)
        if count != 1:
            yield f"{x['id']}: reached from {count} predictions, expected 1"


@rule("explanation.denominator", MUST,
      "candidate_edges is the size of the space the mask chose from, so it is "
      "present, positive whenever there is evidence, and never smaller than "
      "the evidence it is the denominator for.")
def _denominator(view: StoreView):
    evidence = view.evidence_by_explanation
    for x in view.explanations:
        kept = len(evidence.get(x["id"], []))
        candidates = x.get("candidate_edges")
        if candidates is None:
            yield f"{x['id']}: no candidate_edges"
            continue
        if kept and int(candidates) <= 0:
            yield f"{x['id']}: {kept} evidence edges and candidate_edges={candidates}"
        elif int(candidates) < kept:
            yield (f"{x['id']}: candidate_edges={candidates} is smaller than its "
                   f"{kept} evidence edges")


@rule("explanation.kept-edges-match", MUST,
      "A stored kept_edges equals the number of EVIDENCE links.")
def _kept_edges(view: StoreView):
    evidence = view.evidence_by_explanation
    for x in view.explanations:
        stored = x.get("kept_edges")
        if stored is None:
            continue
        actual = len(evidence.get(x["id"], []))
        if int(stored) != actual:
            yield f"{x['id']}: kept_edges={stored}, {actual} EVIDENCE links"


@rule("explanation.sparsity", MUST,
      "A stored sparsity equals 1 - kept_edges / candidate_edges.")
def _sparsity(view: StoreView):
    evidence = view.evidence_by_explanation
    for x in view.explanations:
        stored = x.get("sparsity")
        candidates = x.get("candidate_edges")
        if stored is None or not candidates:
            continue
        kept = len(evidence.get(x["id"], []))
        expected = 1.0 - (kept / int(candidates))
        if not math.isclose(float(stored), expected, abs_tol=TOLERANCE):
            yield (f"{x['id']}: sparsity={stored}, but {kept} of {candidates} "
                   f"edges gives {expected:.6f}")


@rule("evidence.rank-order", MUST,
      "EVIDENCE ranks run 1..n within an explanation, by descending absolute "
      "weight, so a reader sees the same order however the writer batched it.")
def _ranks(view: StoreView):
    for xid, rows in view.evidence_by_explanation.items():
        ranked = [r for r in rows if r.get("rank") is not None]
        if not ranked:
            continue
        ranks = sorted(int(r["rank"]) for r in ranked)
        if ranks != list(range(1, len(ranked) + 1)):
            yield f"{xid}: ranks {ranks} are not 1..{len(ranked)}"
            continue
        by_rank = sorted(ranked, key=lambda r: int(r["rank"]))
        weights = [abs(float(r.get("weight") or 0.0)) for r in by_rank]
        if any(a + TOLERANCE < b for a, b in zip(weights, weights[1:])):
            yield f"{xid}: rank order does not follow descending absolute weight"


@rule("edge.endpoints", MUST,
      "A reified Edge has exactly one FROM and one TO, so an evidence edge "
      "always resolves to the two entities it is a claim about.")
def _edge_endpoints(view: StoreView):
    for e in view.edges:
        if int(e.get("from_count") or 0) != 1 or int(e.get("to_count") or 0) != 1:
            yield (f"{e['key']}: FROM={e.get('from_count')} TO={e.get('to_count')}, "
                   f"expected 1 and 1")


@rule("edge.referenced", MUST,
      "Every EVIDENCE link resolves to an Edge that exists.")
def _edge_referenced(view: StoreView):
    keys = {e["key"] for e in view.edges}
    for row in view.evidence:
        if row["edge"] not in keys:
            yield f"{row['explanation']}: evidence points at missing edge {row['edge']}"


@rule("manifest.present", MUST,
      "A package carries at least one PackageManifest: a store with no record "
      "of who wrote it cannot be read as evidence.")
def _manifest_present(view: StoreView):
    if not view.manifests:
        yield "no PackageManifest node"


@rule("manifest.provenance", MUST,
      "Every manifest names its source and when it was written, so a layer "
      "added later is never indistinguishable from the original.")
def _manifest_provenance(view: StoreView):
    for manifest in view.manifests:
        name = manifest.get("id") or manifest.get("source") or "<unnamed>"
        for key in ("source", "written_at"):
            if not manifest.get(key):
                yield f"manifest {name}: no {key}"


@rule("manifest.not-run-reason", MUST,
      "A not_run__<check> entry carries a reason as text. A bare true says a "
      "check was skipped without saying why, which a reader cannot act on.")
def _not_run_reason(view: StoreView):
    for manifest in view.manifests:
        name = manifest.get("id") or "<unnamed>"
        for key, value in manifest.items():
            if not key.startswith("not_run__"):
                continue
            if not isinstance(value, str) or not value.strip():
                yield f"manifest {name}: {key}={value!r}, expected a reason"


@rule("honesty.unscored-fidelity-declared", MUST,
      "If an explanation carries no fidelity, some manifest declares "
      "not_run__per_case_fidelity. An empty field a reader can mistake for a "
      "passed check is the failure this format exists to prevent.")
def _fidelity_declared(view: StoreView):
    unscored = [x["id"] for x in view.explanations if x.get("fidelity") is None]
    if unscored and "per_case_fidelity" not in view.declared_not_run:
        shown = ", ".join(unscored[:3])
        more = f" and {len(unscored) - 3} more" if len(unscored) > 3 else ""
        plural = "explanation has" if len(unscored) == 1 else "explanations have"
        yield (f"{len(unscored)} {plural} no fidelity ({shown}{more}) and no "
               f"manifest declares not_run__per_case_fidelity")


@rule("manifest.schema-version", SHOULD,
      f"A manifest states the format it was written to, as schema: "
      f"{SCHEMA_VERSION!r}.")
def _schema_version(view: StoreView):
    for manifest in view.manifests:
        name = manifest.get("id") or "<unnamed>"
        stated = manifest.get("schema")
        if not stated:
            yield f"manifest {name}: no schema version"
        elif not str(stated).startswith("evidence/"):
            yield f"manifest {name}: schema={stated!r} is not an evidence/N version"


@rule("explanation.hyperparameters-json", SHOULD,
      "Stored hyperparameters parse as JSON, so a reader can get at them "
      "without guessing the encoding.")
def _hyperparameters(view: StoreView):
    for x in view.explanations:
        raw = x.get("hyperparameters")
        if raw in (None, ""):
            continue
        if isinstance(raw, (dict, list)):
            continue
        try:
            json.loads(raw)
        except (TypeError, ValueError) as exc:
            yield f"{x['id']}: hyperparameters do not parse ({exc})"


@rule("evidence.nonzero-weight", SHOULD,
      "An evidence edge carries a non-zero weight. A zero-weight edge is a "
      "claim of support with no support in it.")
def _nonzero(view: StoreView):
    for row in view.evidence:
        if float(row.get("weight") or 0.0) == 0.0:
            yield f"{row['explanation']}: {row['edge']} has weight 0"


# ---------------------------------------------------------------------------
# running them
# ---------------------------------------------------------------------------

@dataclass
class Report:
    store: str
    counts: dict[str, int]
    violations: list[Violation]
    rules_run: int
    schema: str = SCHEMA_VERSION

    @property
    def failures(self) -> list[Violation]:
        return [v for v in self.violations if v.level == MUST]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.level == SHOULD]

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def failed_rules(self) -> list[str]:
        return sorted({v.rule for v in self.failures})

    def as_dict(self) -> dict[str, Any]:
        return {
            "store": self.store,
            "schema": self.schema,
            "ok": self.ok,
            "rules_run": self.rules_run,
            "counts": self.counts,
            "failed_rules": self.failed_rules,
            "violations": [
                {"rule": v.rule, "level": v.level, "detail": v.detail}
                for v in self.violations
            ],
        }


def validate(conn: Any, *, store: str = "", view: StoreView | None = None) -> Report:
    """Check one store. Pass ``view`` to check rows read some other way."""
    view = view if view is not None else read_store(conn)
    violations: list[Violation] = []
    for item in RULES:
        for detail in item.check(view):
            violations.append(Violation(item.id, item.level, detail))
    return Report(store=store, counts=view.counts, violations=violations,
                  rules_run=len(RULES))


def rule_table() -> list[dict[str, str]]:
    """The rules as data, for the spec and for another implementation."""
    return [{"id": r.id, "level": r.level, "summary": " ".join(r.summary.split())}
            for r in RULES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gnninspect-validate",
        description=f"Check a store against the {SCHEMA_VERSION} format.",
    )
    parser.add_argument("store", nargs="?",
                        help="the package to check: a .rl store or a .json document")
    parser.add_argument("--json", action="store_true", help="report as JSON")
    parser.add_argument("--rules", action="store_true",
                        help="print the rules and exit")
    parser.add_argument("--strict", action="store_true",
                        help="treat SHOULD violations as failures too")
    args = parser.parse_args(argv)

    if args.rules:
        if args.json:
            print(json.dumps({"schema": SCHEMA_VERSION, "rules": rule_table()},
                             indent=2))
        else:
            for item in rule_table():
                print(f"{item['level']:6} {item['id']}\n       {item['summary']}")
        return 0
    if not args.store:
        parser.error("a store is required (or --rules)")

    # Either encoding, same rules. A JSON document needs no engine, which is
    # the point of having it: a reader can check a package before deciding
    # whether to install anything.
    if args.store.endswith(".json"):
        from gnninspect.json_codec import read_json

        report = validate(None, view=read_json(args.store), store=args.store)
    else:
        from gnninspect.store import connect

        conn = connect(args.store)
        try:
            report = validate(conn, store=args.store)
        finally:
            close = getattr(conn, "close", None)
            if close:
                close()

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        counts = ", ".join(f"{k}={v}" for k, v in report.counts.items())
        print(f"{args.store}: {counts}")
        for violation in report.violations:
            print(f"  {violation}")
        verdict = "conforms" if report.ok else "does NOT conform"
        print(f"{args.store} {verdict} to {SCHEMA_VERSION} "
              f"({len(report.failures)} failed, {len(report.warnings)} warnings, "
              f"{report.rules_run} rules)")

    if report.failures:
        return 1
    return 1 if (args.strict and report.warnings) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
