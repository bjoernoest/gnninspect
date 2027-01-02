"""Tests for the evidence/v1 rules, and for the spec staying in step with them.

The rules read plain rows, so they are tested on plain rows: no store, no
engine, no relate. tests/test_conformance.py is the other half, against real
packages.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.evidence import SCHEMA_VERSION, prediction_id
from gnninspect.validate import (
    MUST, RULES, SHOULD, StoreView, main, rule_table, validate,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


MODEL, VERSION = "m", "v1"
PID = prediction_id("A", "B", MODEL, VERSION)
XID = f"x_{PID[2:]}_gnnexplainer"


def good_view(**overrides) -> StoreView:
    """A two-edge package that conforms, as rows."""
    view = StoreView(
        predictions=[{"id": PID, "model": MODEL, "version": VERSION,
                      "src_key": "A", "dst_key": "B", "score": 0.9,
                      "subjects": 1, "objects": 1}],
        explanations=[{"id": XID, "method": "gnnexplainer", "fidelity": 0.4,
                       "sparsity": 1 - 2 / 40, "candidate_edges": 40,
                       "kept_edges": 2, "hyperparameters": '{"epochs": 200}',
                       "predictions": 1, "prediction_ids": [PID]}],
        evidence=[
            {"explanation": XID, "edge": "A|R|C", "weight": 0.8, "rank": 1, "hop": 1},
            {"explanation": XID, "edge": "A|R|D", "weight": 0.3, "rank": 2, "hop": 1},
        ],
        edges=[
            {"key": "A|R|C", "rel_type": "R", "src": "A", "dst": "C",
             "from_count": 1, "to_count": 1},
            {"key": "A|R|D", "rel_type": "R", "src": "A", "dst": "D",
             "from_count": 1, "to_count": 1},
        ],
        manifests=[{"id": "run", "source": "run", "written_at": "2027-01-01T00:00:00Z",
                    "schema": SCHEMA_VERSION}],
    )
    for field, value in overrides.items():
        setattr(view, field, value)
    return view


def failing(view) -> set[str]:
    return set(validate(None, view=view).failed_rules)


def warning(view) -> set[str]:
    report = validate(None, view=view)
    return {v.rule for v in report.warnings}


# --- the clean case -----------------------------------------------------

report = validate(None, view=good_view(), store="x.rl")
check("a conforming package passes every rule", report.ok and not report.violations,
      str([str(v) for v in report.violations]))
check("all rules ran", report.rules_run == len(RULES) == 18, str(report.rules_run))
check("the counts are reported", report.counts["evidence"] == 2)
check("the report serialises", json.loads(json.dumps(report.as_dict()))["ok"] is True)

# --- one rule at a time -------------------------------------------------

view = good_view()
view.predictions[0]["model"] = "someone_else"
check("a prediction whose id does not derive from its properties fails",
      failing(view) == {"prediction.id-derivation"}, str(failing(view)))

view = good_view()
view.predictions[0]["subjects"] = 0
check("a prediction with no subject fails",
      failing(view) == {"prediction.endpoints"}, str(failing(view)))

view = good_view()
view.predictions.append(dict(view.predictions[0]))
check("a duplicated prediction id fails",
      "prediction.unique-id" in failing(view), str(failing(view)))

view = good_view()
view.explanations[0]["method"] = "другой"
check("an explanation id that does not match its method fails",
      failing(view) == {"explanation.id-derivation"}, str(failing(view)))

view = good_view()
view.explanations[0]["predictions"] = 2
check("an explanation on two predictions fails",
      failing(view) == {"explanation.one-prediction"}, str(failing(view)))

view = good_view()
view.explanations[0]["candidate_edges"] = 1
check("a denominator below the evidence fails both it and sparsity",
      failing(view) == {"explanation.denominator", "explanation.sparsity"},
      str(failing(view)))

view = good_view()
view.explanations[0]["candidate_edges"] = None
check("a missing denominator fails",
      "explanation.denominator" in failing(view), str(failing(view)))

view = good_view()
view.explanations[0]["kept_edges"] = 5
check("a kept_edges that disagrees with the EVIDENCE links fails",
      failing(view) == {"explanation.kept-edges-match"}, str(failing(view)))

view = good_view()
view.explanations[0]["sparsity"] = 0.0
check("a sparsity that disagrees with the counts fails",
      failing(view) == {"explanation.sparsity"}, str(failing(view)))

view = good_view()
view.evidence[0]["rank"], view.evidence[1]["rank"] = 2, 1
check("ranks that do not follow the weights fail",
      failing(view) == {"evidence.rank-order"}, str(failing(view)))

view = good_view()
view.evidence[0]["rank"] = 7
check("ranks that are not 1..n fail",
      failing(view) == {"evidence.rank-order"}, str(failing(view)))

view = good_view()
view.edges[0]["from_count"] = 0
check("an edge with no FROM fails",
      failing(view) == {"edge.endpoints"}, str(failing(view)))

view = good_view()
view.edges.pop()
check("evidence pointing at a missing edge fails",
      failing(view) == {"edge.referenced"}, str(failing(view)))

view = good_view()
view.manifests = []
check("no manifest fails", failing(view) == {"manifest.present"}, str(failing(view)))

view = good_view()
del view.manifests[0]["written_at"]
check("a manifest with no written_at fails",
      failing(view) == {"manifest.provenance"}, str(failing(view)))

# --- the rule the format exists for -------------------------------------

view = good_view()
view.explanations[0]["fidelity"] = None
check("an unscored explanation with no declaration fails",
      failing(view) == {"honesty.unscored-fidelity-declared"}, str(failing(view)))

view = good_view()
view.explanations[0]["fidelity"] = None
view.manifests[0]["not_run__per_case_fidelity"] = "no explainer was rerun for this layer"
check("the same package with the declaration conforms",
      failing(view) == set(), str(failing(view)))

view = good_view()
view.explanations[0]["fidelity"] = None
view.manifests[0]["not_run__per_case_fidelity"] = True
check("a declaration without a reason fails",
      failing(view) == {"manifest.not-run-reason"}, str(failing(view)))

view = good_view()
view.explanations[0]["fidelity"] = None
view.manifests[0]["not_run__per_case_fidelity"] = "   "
check("a blank reason fails too",
      failing(view) == {"manifest.not-run-reason"}, str(failing(view)))

view = good_view()
view.manifests.append({"id": "literature", "source": "literature",
                       "written_at": "2027-01-01T00:00:00Z", "schema": SCHEMA_VERSION,
                       "not_run__per_case_fidelity": "the literature layer scores nothing"})
view.explanations[0]["fidelity"] = None
check("any layer's declaration covers the package", failing(view) == set(),
      str(failing(view)))

# --- warnings -----------------------------------------------------------

view = good_view()
del view.manifests[0]["schema"]
check("an unstamped manifest warns but conforms",
      warning(view) == {"manifest.schema-version"} and not failing(view),
      str(warning(view)))

view = good_view()
view.manifests[0]["schema"] = "something/else"
check("a foreign schema version warns",
      warning(view) == {"manifest.schema-version"}, str(warning(view)))

view = good_view()
view.explanations[0]["hyperparameters"] = "{not json"
check("unparseable hyperparameters warn",
      warning(view) == {"explanation.hyperparameters-json"}, str(warning(view)))

view = good_view()
view.evidence[1]["weight"] = 0.0
check("a zero-weight evidence edge warns",
      warning(view) == {"evidence.nonzero-weight"}, str(warning(view)))

# --- the spec stays in step ---------------------------------------------

ids = {r["id"] for r in rule_table()}
check("every rule has a level", all(r["level"] in {MUST, SHOULD} for r in rule_table()))

spec_json = json.loads(Path("spec/evidence-v1.json").read_text())
check("the machine-readable spec lists exactly the implemented rules",
      {r["id"] for r in spec_json["rules"]} == ids,
      str(ids ^ {r["id"] for r in spec_json["rules"]}))
check("the summaries match the code",
      {r["id"]: r["summary"] for r in spec_json["rules"]}
      == {r["id"]: r["summary"] for r in rule_table()})
check("the spec states the version", spec_json["schema"] == SCHEMA_VERSION)

prose = Path("spec/evidence-v1.md").read_text()
check("the prose spec documents every rule",
      all(f"`{rid}`" in prose for rid in ids),
      str(sorted(rid for rid in ids if f"`{rid}`" not in prose)))
check("the prose spec invents no rule",
      not {line.split("`")[1] for line in prose.splitlines()
           if line.startswith("| `") and "." in line.split("`")[1]} - ids)

cases = json.loads(Path("spec/conformance/cases.json").read_text())
declared = {r for case in cases["cases"].values()
            for r in case["must_fail"] + case["should_warn"]}
check("the conformance cases name only real rules", declared <= ids,
      str(declared - ids))
# The MUST rules with no conformance package, and why: each is something the
# store engine's own constraints stop a writer from producing, so there is no
# package to build. Asserted exactly, in both directions, so that adding a
# rule without a case -- or leaving a stale exemption behind -- shows up here.
UNREACHABLE = {
    "prediction.unique-id",        # a uniqueness constraint on Prediction.id
    "prediction.endpoints",        # MERGE cannot attach a prediction to no node
    "explanation.one-prediction",  # nor an explanation to two
    "edge.referenced",             # deleting an Edge deletes its EVIDENCE links
}
must_ids = {r["id"] for r in rule_table() if r["level"] == MUST}
check("every MUST rule either has a conformance case or a stated reason not to",
      must_ids - declared == UNREACHABLE,
      str((must_ids - declared) ^ UNREACHABLE))

# --- the command line ---------------------------------------------------

check("--rules exits cleanly", main(["--rules"]) == 0)
check("--rules --json exits cleanly", main(["--rules", "--json"]) == 0)

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
