"""Tell someone what is wrong with their explanations.

`gnninspect-validate` asks whether a package is well formed. This asks the
question people actually care about: is the explanation in it worth anything?

    gnninspect-audit evidence/run.json
    gnninspect-audit evidence/v1.rl --fail-on sufficient-and-unnecessary

It reads a package and never runs a model -- the same rule the adapters keep.
Getting from an explainer to a package costs one line (`from_explanation`, then
`write_json`), and keeping the audit on the far side of that line is what lets
it run in CI, on someone else's published run, and on a store that was written
a year ago.

The finding the tool exists for is the one nobody looks for. An explanation
can reproduce a prediction (keep only those edges and the score survives) and
at the same time not be needed for it (drop those edges and the score survives
too). Both numbers look good in a paper. Together they say the mask found
*a* sufficient subgraph, not the reason, and the Cora demo in this repository
has eleven of twenty-four explanations in exactly that state.

A finding is not a verdict. It says: look here, and here is the number that
made me say so. Where a check could not run -- no fidelity was computed, no
training relationship types were recorded -- the audit says that too, rather
than letting a clean report stand in for a checked one.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

#: Defaults, and why each is where it is. All overridable on the command line.
DEFAULTS = {
    # fid+ is how much the prediction moves when the evidence is removed. Near
    # zero means the model did not need it.
    "necessity": 0.05,
    # fid- is how much it moves when only the evidence is kept. Near zero means
    # the evidence alone reproduces the prediction.
    "sufficiency": 0.05,
    # One node holding this much of the absolute mask weight is a hub the
    # explanation leans on rather than a story about the pair.
    "hub": 0.8,
    # Sparsity at or below this means the mask kept most of what it was shown,
    # which explains a prediction the way "the graph" explains it.
    "dense": 0.2,
    # A share of mask weight on the target relationship at or above this is
    # other neighbours' labels, not a mechanism.
    "transfer": 0.95,
}


@dataclass
class Case:
    """One prediction and one explanation of it, flattened for the checks."""

    id: str
    src_key: str = ""
    dst_key: str = ""
    score: float | None = None
    model: str = ""
    version: str = ""
    method: str = ""
    fidelity: float | None = None          # fid+
    fidelity_minus: float | None = None    # fid-
    sparsity: float | None = None
    candidate_edges: int | None = None
    kept_edges: int = 0
    weights: list[float] = field(default_factory=list)
    rel_types: list[str] = field(default_factory=list)
    endpoints: list[tuple[str, str]] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        pair = f"{self.src_key} -> {self.dst_key}" if self.src_key else self.id
        return f"{pair} ({self.method})" if self.method else pair

    def hub_share(self) -> float | None:
        """The largest share of absolute weight on one intermediate node.

        Recomputed rather than read from the flag: an audit that trusted a
        writer's own summary of how concentrated its evidence was would be
        asking the defendant for the verdict.
        """
        if not self.weights or not self.endpoints:
            return None
        ends = {self.src_key, self.dst_key}
        total = sum(abs(w) for w in self.weights)
        if not total:
            return None
        per_node: dict[str, float] = {}
        for (src, dst), weight in zip(self.endpoints, self.weights):
            for node in (src, dst):
                if node and node not in ends:
                    per_node[node] = per_node.get(node, 0.0) + abs(weight)
        return round(max(per_node.values()) / total, 4) if per_node else 0.0

    def type_shares(self) -> dict[str, float]:
        total = sum(abs(w) for w in self.weights)
        if not total:
            return {}
        shares: dict[str, float] = {}
        for rel_type, weight in zip(self.rel_types, self.weights):
            shares[rel_type] = shares.get(rel_type, 0.0) + abs(weight) / total
        return {k: round(v, 4) for k, v in shares.items()}


@dataclass
class Finding:
    case: str
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind:28} {self.case}: {self.detail}"


@dataclass
class Check:
    kind: str
    summary: str
    run: Callable[[Case, Mapping[str, float]], str | None]


CHECKS: list[Check] = []


def check(kind: str, summary: str):
    def register(fn):
        CHECKS.append(Check(kind=kind, summary=" ".join(summary.split()), run=fn))
        return fn
    return register


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------

@check("no-evidence",
       "An explanation that kept no edges. Whatever the score is, nothing in "
       "the package says where it came from.")
def _no_evidence(case: Case, t):
    if case.kept_edges == 0:
        return "no evidence edges"
    return None


@check("unnecessary",
       "Removing the evidence barely moves the prediction, so the model did "
       "not need it.")
def _unnecessary(case: Case, t):
    if case.fidelity is None or case.kept_edges == 0:
        return None
    if abs(case.fidelity) <= t["necessity"]:
        return f"fid+ = {case.fidelity:.3f}, at or below {t['necessity']}"
    return None


@check("sufficient-and-unnecessary",
       "The evidence reproduces the prediction on its own AND removing it "
       "changes nothing: a sufficient subgraph was found, not the reason.")
def _both(case: Case, t):
    if case.fidelity is None or case.fidelity_minus is None:
        return None
    # No evidence is its own finding. An empty mask trivially satisfies both
    # numbers, and reporting that as a pathology of the explanation would put
    # the blame in the wrong place.
    if case.kept_edges == 0:
        return None
    if (abs(case.fidelity) <= t["necessity"]
            and abs(case.fidelity_minus) <= t["sufficiency"]):
        return (f"fid+ = {case.fidelity:.3f} and fid- = {case.fidelity_minus:.3f}, "
                f"both at or below their thresholds")
    return None


@check("unscored",
       "No fidelity was computed, so whether the evidence is necessary or "
       "sufficient is unknown -- not good.")
def _unscored(case: Case, t):
    if case.kept_edges and case.fidelity is None:
        return "no fid+ recorded"
    return None


@check("hub-carried",
       "One intermediate node carries most of the mask weight, so the "
       "explanation leans on a hub rather than on this pair.")
def _hub(case: Case, t):
    share = case.hub_share()
    if share is not None and share >= t["hub"]:
        return f"one node holds {share:.0%} of the weight"
    return None


@check("dense",
       "The mask kept most of the edges it was shown, which explains a "
       "prediction about as well as pointing at the graph.")
def _dense(case: Case, t):
    if case.sparsity is None or not case.kept_edges:
        return None
    if case.sparsity <= t["dense"]:
        kept = f"{case.kept_edges} of {case.candidate_edges}" \
            if case.candidate_edges else f"{case.kept_edges}"
        return f"sparsity {case.sparsity:.2f}, kept {kept} candidate edges"
    return None


@check("label-transfer",
       "Nearly all the weight sits on the relationship being predicted: other "
       "neighbours already carry this label, which is not a mechanism.")
def _transfer(case: Case, t):
    stated = case.flags.get("support_is_label_transfer")
    share = case.flags.get("target_relation_share")
    if stated is True:
        return "every edge is of the target relationship type"
    if share is not None and float(share) >= t["transfer"]:
        return f"{float(share):.0%} of the weight is on the target relationship"
    return None


@check("circular-support",
       "Every edge is of a type the model trained on, so the independent "
       "support is the model repeating its input back.")
def _circular(case: Case, t):
    if case.flags.get("support_is_circular") is True:
        return "no mask weight outside the training relationship types"
    return None


@check("tautological",
       "The object is already attached to the subject, or an ancestor of it "
       "is, so the prediction restates something the graph already says.")
def _tautological(case: Case, t):
    if case.flags.get("object_already_on_subject") is True:
        return "the object is already on the subject in the graph"
    if case.flags.get("ancestor_already_annotated") is True:
        overlap = case.flags.get("ancestor_overlap") or ""
        return f"an ancestor is already annotated{f': {overlap}' if overlap else ''}"
    return None


@check("leakage-risk",
       "The pair was in training, or carries a held-out label: whatever the "
       "explanation shows, the score is not evidence about unseen data.")
def _leakage(case: Case, t):
    for flag in ("pair_in_training", "held_out_label", "held_out_positive"):
        if case.flags.get(flag) is True:
            return f"{flag} is set"
    return None


# ---------------------------------------------------------------------------
# reading a package
# ---------------------------------------------------------------------------

def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parsed(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def cases_from_document(document: Mapping[str, Any]) -> list[Case]:
    """Cases from a json/1 document. No engine."""
    cases: list[Case] = []
    for row in document.get("predictions") or []:
        for explanation in row.get("explanations") or [{}]:
            evidence = explanation.get("evidence") or []
            parameters = _parsed(explanation.get("hyperparameters"))
            cases.append(Case(
                id=explanation.get("id") or row.get("id") or "",
                src_key=row.get("src_key", ""), dst_key=row.get("dst_key", ""),
                score=_as_float(row.get("score")), model=row.get("model", ""),
                version=row.get("version", ""),
                method=explanation.get("method", ""),
                fidelity=_as_float(explanation.get("fidelity")),
                fidelity_minus=_as_float(parameters.get("fidelity_minus")),
                sparsity=_as_float(explanation.get("sparsity")),
                candidate_edges=explanation.get("candidate_edges"),
                kept_edges=len(evidence),
                weights=[_as_float(e.get("weight")) or 0.0 for e in evidence],
                rel_types=[str(e.get("rel_type")) for e in evidence],
                endpoints=[(str(e.get("src_key")), str(e.get("dst_key")))
                           for e in evidence],
                flags=dict(row.get("flags") or {}),
            ))
    return cases


def cases_from_store(conn: Any) -> list[Case]:
    """Cases from a store. Flags come back with their flag_ prefix stripped."""
    rows = [dict(r) for r in conn.execute(
        "MATCH (p:Prediction)-[:EXPLAINED_BY]->(x:Explanation) "
        "RETURN properties(p) AS prediction, properties(x) AS explanation", {})]
    evidence: dict[str, list[dict]] = {}
    for row in conn.execute(
        "MATCH (x:Explanation)-[ev:EVIDENCE]->(e:Edge) "
        "RETURN x.id AS explanation, e.rel_type AS rel_type, e.src AS src, "
        "e.dst AS dst, ev.weight AS weight ORDER BY ev.rank", {},
    ):
        row = dict(row)
        evidence.setdefault(row["explanation"], []).append(row)

    cases: list[Case] = []
    for row in rows:
        prediction = dict(row["prediction"] or {})
        explanation = dict(row["explanation"] or {})
        kept = evidence.get(explanation.get("id"), [])
        parameters = _parsed(explanation.get("hyperparameters"))
        cases.append(Case(
            id=explanation.get("id") or prediction.get("id") or "",
            src_key=prediction.get("src_key", ""),
            dst_key=prediction.get("dst_key", ""),
            score=_as_float(prediction.get("score")),
            model=prediction.get("model", ""), version=prediction.get("version", ""),
            method=explanation.get("method", ""),
            fidelity=_as_float(explanation.get("fidelity")),
            fidelity_minus=_as_float(parameters.get("fidelity_minus")),
            sparsity=_as_float(explanation.get("sparsity")),
            candidate_edges=explanation.get("candidate_edges"),
            kept_edges=len(kept),
            weights=[_as_float(e.get("weight")) or 0.0 for e in kept],
            rel_types=[str(e.get("rel_type")) for e in kept],
            endpoints=[(str(e.get("src")), str(e.get("dst"))) for e in kept],
            flags={k[len("flag_"):]: v for k, v in prediction.items()
                   if k.startswith("flag_")},
        ))
    return cases


def _not_run(manifests: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    declared: dict[str, str] = {}
    for manifest in manifests:
        for key, value in dict(manifest).items():
            if key.startswith("not_run__"):
                declared[key[len("not_run__"):]] = str(value)
    return declared


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------

@dataclass
class Audit:
    package: str
    cases: int
    findings: list[Finding]
    not_run: dict[str, str] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    def by_kind(self) -> dict[str, list[Finding]]:
        grouped: dict[str, list[Finding]] = {}
        for finding in self.findings:
            grouped.setdefault(finding.kind, []).append(finding)
        return grouped

    @property
    def flagged(self) -> int:
        return len({f.case for f in self.findings})

    def headline(self) -> str:
        grouped = self.by_kind()
        both = len(grouped.get("sufficient-and-unnecessary", []))
        if both:
            return (f"{both} of {self.cases} explanations are both sufficient "
                    f"and unnecessary")
        if self.flagged:
            return f"{self.flagged} of {self.cases} explanations have something to look at"
        if not self.cases:
            return "no explanations in this package"
        return f"nothing flagged across {self.cases} explanations"

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "cases": self.cases,
            "flagged": self.flagged,
            "headline": self.headline(),
            "thresholds": self.thresholds,
            "counts": {kind: len(items) for kind, items in self.by_kind().items()},
            "not_run": self.not_run,
            "findings": [
                {"case": f.case, "kind": f.kind, "detail": f.detail}
                for f in self.findings
            ],
        }


def audit(cases: Iterable[Case], *, package: str = "",
          thresholds: Mapping[str, float] | None = None,
          not_run: Mapping[str, str] | None = None) -> Audit:
    limits = {**DEFAULTS, **(thresholds or {})}
    cases = list(cases)
    findings: list[Finding] = []
    for case in cases:
        for item in CHECKS:
            detail = item.run(case, limits)
            if detail:
                findings.append(Finding(case=case.label, kind=item.kind,
                                        detail=detail))
    return Audit(package=package, cases=len(cases), findings=findings,
                 not_run=dict(not_run or {}), thresholds=dict(limits))


def check_table() -> list[dict[str, str]]:
    return [{"kind": c.kind, "summary": c.summary} for c in CHECKS]


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gnninspect-audit",
        description="Say what is wrong with the explanations in a package.")
    parser.add_argument("package", nargs="?",
                        help="a .rl store or a .json document")
    parser.add_argument("--json", action="store_true", help="report as JSON")
    parser.add_argument("--checks", action="store_true",
                        help="print the checks and exit")
    parser.add_argument("--fail-on", metavar="KIND",
                        help="exit 1 if this finding appears; 'any' for all")
    parser.add_argument("--limit", type=int, default=20,
                        help="findings to print per kind (default 20)")
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=float, default=None,
                            help=f"threshold for {name} (default {value})")
    args = parser.parse_args(argv)

    if args.checks:
        if args.json:
            print(json.dumps({"checks": check_table()}, indent=2))
        else:
            for item in check_table():
                print(f"{item['kind']}\n    {item['summary']}")
        return 0
    if not args.package:
        parser.error("a package is required (or --checks)")

    thresholds = {name: getattr(args, name) for name in DEFAULTS
                  if getattr(args, name) is not None}

    if args.package.endswith(".json"):
        from gnninspect.json_codec import load_document

        document = load_document(args.package)
        cases = cases_from_document(document)
        declared = _not_run(document.get("manifests") or [])
    else:
        from gnninspect.store import connect

        conn = connect(args.package)
        try:
            cases = cases_from_store(conn)
            declared = _not_run(
                dict(r)["properties"] for r in conn.execute(
                    "MATCH (m:PackageManifest) RETURN properties(m) AS properties",
                    {}))
        finally:
            close = getattr(conn, "close", None)
            if close:
                close()

    report = audit(cases, package=args.package, thresholds=thresholds,
                   not_run=declared)

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        print(f"{args.package}: {report.headline()}")
        grouped = report.by_kind()
        for kind in (c.kind for c in CHECKS):
            items = grouped.get(kind)
            if not items:
                continue
            print(f"\n{kind}  ({len(items)} of {report.cases})")
            for finding in items[:args.limit]:
                print(f"  {finding.case}: {finding.detail}")
            if len(items) > args.limit:
                print(f"  ... and {len(items) - args.limit} more")
        if report.not_run:
            print("\nnot run, as the package itself declares:")
            for name, reason in report.not_run.items():
                print(f"  {name}: {reason}")
        if not report.findings:
            print("\nNothing flagged. That is not the same as checked: see "
                  "what the audit cannot see in spec/evidence-v1.md.")

    if args.fail_on:
        kinds = report.by_kind()
        if args.fail_on == "any" and report.findings:
            return 1
        if args.fail_on in kinds:
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
