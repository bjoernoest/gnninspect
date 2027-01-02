"""The conformance suite, against real stores.

Builds every package in spec/conformance/ with the ordinary writer and checks
that the validator reports exactly what spec/conformance/cases.json says it
must -- no more and no fewer rules. Exact in both directions, because a
validator that reports a rule the spec does not expect is as wrong as one that
misses a rule the spec does.

    pip install relate-db
    python tests/test_conformance.py

Skips, rather than fails, when relate is not installed.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def skip(name, why):
    print(f"SKIP  {name} ({why})")


try:
    import relate  # noqa: F401
except ImportError:
    skip("every check in this file", "pip install relate-db")
    print("\nnothing to run")
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spec" / "conformance"))

from build import build_all  # noqa: E402

from gnninspect.evidence import SCHEMA_VERSION  # noqa: E402
from gnninspect.store import connect  # noqa: E402
from gnninspect.validate import MUST, SHOULD, validate  # noqa: E402

def prediction_ids(path):
    """Prediction ids in a store, for comparing against a document's."""
    from gnninspect.validate import read_store

    conn = connect(str(path))
    try:
        return {row["id"] for row in read_store(conn).predictions}
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()


SPEC = Path(__file__).resolve().parents[1] / "spec" / "conformance"
CASES = json.loads((SPEC / "cases.json").read_text())

check("the cases file states the version", CASES["schema"] == SCHEMA_VERSION)

with tempfile.TemporaryDirectory() as tmp:
    built = build_all(Path(tmp))
    check("every declared case was built",
          set(CASES["cases"]) == set(built), str(set(CASES["cases"]) ^ set(built)))

    for name, expected in CASES["cases"].items():
        path = built[name]
        check(f"{name}: the store is named as the spec says",
              path.name == expected["store"], f"{path.name} != {expected['store']}")

        conn = connect(str(path))
        try:
            report = validate(conn, store=str(path))
        finally:
            close = getattr(conn, "close", None)
            if close:
                close()

        failed = sorted({v.rule for v in report.violations if v.level == MUST})
        warned = sorted({v.rule for v in report.violations if v.level == SHOULD})
        check(f"{name}: fails exactly the rules the spec says",
              failed == sorted(expected["must_fail"]),
              f"got {failed}, expected {sorted(expected['must_fail'])}")
        check(f"{name}: warns exactly the rules the spec says",
              warned == sorted(expected["should_warn"]),
              f"got {warned}, expected {sorted(expected['should_warn'])}")
        check(f"{name}: the verdict follows the failures",
              report.ok == (not expected["must_fail"]))
        check(f"{name}: every violation says which object is wrong",
              all(v.detail.strip() for v in report.violations))

    # The reference package is the one another implementation writes from, so
    # its contents are checked, not just its verdict.
    conn = connect(str(built["reference"]))
    try:
        report = validate(conn, store="reference")
        rows = list(conn.execute(
            "MATCH (p:Prediction)-[:EXPLAINED_BY]->(x:Explanation) "
            "RETURN p.id AS pid, p.score AS score, x.fidelity AS fidelity, "
            "x.candidate_edges AS candidates, x.kept_edges AS kept "
            "ORDER BY p.score DESC", {}))
        manifests = list(conn.execute(
            "MATCH (m:PackageManifest) RETURN properties(m) AS p", {}))
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()

    check("the reference package holds two explained predictions", len(rows) == 2,
          str(len(rows)))
    check("one explanation is scored and one is not",
          sorted(r["fidelity"] is None for r in rows) == [False, True],
          str([r["fidelity"] for r in rows]))
    check("the denominators survive the round trip",
          sorted(int(r["candidates"]) for r in rows) == [12, 40],
          str([r["candidates"] for r in rows]))
    check("the writer stamped the schema version",
          all(dict(m["p"]).get("schema") == SCHEMA_VERSION for m in manifests))
    check("the unscored explanation is declared in the manifest",
          any("not_run__per_case_fidelity" in dict(m["p"]) for m in manifests))
    check("and that is what keeps the reference conforming", report.ok)

    # --- the same package, the other encoding --------------------------
    # The format's claim is that an encoding is a detail. That is only true if
    # a package survives the trip and the rules say the same thing about it
    # either way, so the trip is part of the suite rather than a footnote.
    from gnninspect.json_codec import from_store, read_json, to_store
    import json as _json

    conn = connect(str(built["reference"]))
    try:
        document = from_store(conn)
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()

    as_json = Path(tmp) / "reference-from-store.json"
    as_json.write_text(_json.dumps(document, indent=2))
    json_report = validate(None, view=read_json(as_json), store=str(as_json))
    check("the reference package conforms after rl -> json",
          json_report.ok, str([str(v) for v in json_report.violations]))
    check("and the rules saw the same number of predictions",
          json_report.counts["predictions"] == report.counts["predictions"])
    check("and the same evidence",
          json_report.counts["evidence"] == report.counts["evidence"])

    back = Path(tmp) / "round-trip.rl"
    conn = connect(str(back))
    try:
        counts = to_store(document, conn)
        round_trip = validate(conn, store=str(back))
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()
    check("the document loads back into a store", counts.get("predictions") == 2,
          str(counts))
    check("and still conforms after json -> rl", round_trip.ok,
          str([str(v) for v in round_trip.violations]))
    check("the ids survived the round trip, so a layer added later still finds them",
          {p["id"] for p in read_json(as_json).predictions} == prediction_ids(back),
          "ids differ")

    # --- the audit, against a real store -------------------------------
    from gnninspect.audit import audit, cases_from_store

    conn = connect(str(built["reference"]))
    try:
        cases = cases_from_store(conn)
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()

    check("the audit reads both explanations out of a store", len(cases) == 2,
          str(len(cases)))
    check("it recovers the flags the writer stored",
          any("hub_concentration" in c.flags for c in cases),
          str([sorted(c.flags) for c in cases]))
    check("it recovers fid+ where there is one",
          sorted(c.fidelity is None for c in cases) == [False, True],
          str([c.fidelity for c in cases]))

    findings = audit(cases, package="reference")
    kinds = set(findings.by_kind())
    check("the unscored explanation is reported as unscored",
          "unscored" in kinds, str(kinds))
    check("the audit finds nothing it was not given grounds for",
          "sufficient-and-unnecessary" not in kinds,
          "no fid- is recorded in the reference package, so the combined "
          "finding must be withheld")
    check("a single-edge explanation through one neighbour reads as hub-carried",
          "hub-carried" in kinds, str(kinds))

    # The same cases through the other encoding must give the same findings.
    from gnninspect.audit import cases_from_document

    document_cases = cases_from_document(document)
    check("the audit says the same thing in either encoding",
          {(f.kind, f.case) for f in audit(document_cases).findings}
          == {(f.kind, f.case) for f in findings.findings},
          str({(f.kind, f.case) for f in audit(document_cases).findings}
              ^ {(f.kind, f.case) for f in findings.findings}))

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
