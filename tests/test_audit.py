"""Tests for the audit: the findings, and what it refuses to claim.

Built on documents rather than stores, so none of this needs an engine. The
store path is covered in tests/test_conformance.py, against a real package.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.audit import (
    CHECKS, DEFAULTS, Case, audit, cases_from_document, check_table, main,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def case(**overrides) -> Case:
    """A healthy case: necessary, sufficient, sparse, no hub."""
    fields = dict(
        id="x_1", src_key="paper_0", dst_key="Topic", score=0.9, method="gnnexplainer",
        fidelity=0.42, fidelity_minus=0.01, sparsity=0.95, candidate_edges=40,
        kept_edges=2, weights=[0.8, 0.4],
        rel_types=["CITES", "CITES"],
        endpoints=[("paper_0", "paper_1"), ("paper_0", "paper_2")],
        flags={},
    )
    fields.update(overrides)
    return Case(**fields)


def kinds(*cases) -> set:
    return {f.kind for f in audit(cases).findings}


# --- the healthy case ---------------------------------------------------

clean = audit([case()], package="p")
check("a healthy explanation is not flagged", clean.findings == [],
      str([str(f) for f in clean.findings]))
check("the headline says so", "nothing flagged" in clean.headline(), clean.headline())
check("every check ran", len(CHECKS) == 10, str(len(CHECKS)))

# --- the finding the tool exists for ------------------------------------

both = audit([case(fidelity=0.01, fidelity_minus=0.002)])
check("sufficient and unnecessary is found",
      "sufficient-and-unnecessary" in {f.kind for f in both.findings})
check("and it leads the headline",
      both.headline() == "1 of 1 explanations are both sufficient and unnecessary",
      both.headline())
check("the detail carries both numbers",
      all("fid+" in f.detail and "fid-" in f.detail for f in both.findings
          if f.kind == "sufficient-and-unnecessary"))
check("unnecessary is reported alongside it, not instead",
      {"unnecessary", "sufficient-and-unnecessary"} <= {f.kind for f in both.findings})

check("an unnecessary but non-reproducing explanation is only unnecessary",
      kinds(case(fidelity=0.0, fidelity_minus=0.9)) == {"unnecessary"},
      str(kinds(case(fidelity=0.0, fidelity_minus=0.9))))
check("a sufficient and necessary explanation is clean",
      kinds(case(fidelity=0.6, fidelity_minus=0.01)) == set())

# --- what it will not claim ---------------------------------------------

check("with no fid+, necessity is not judged -- it is reported as unscored",
      kinds(case(fidelity=None, fidelity_minus=None)) == {"unscored"},
      str(kinds(case(fidelity=None))))
check("with fid+ but no fid-, the combined finding is withheld",
      kinds(case(fidelity=0.01, fidelity_minus=None)) == {"unnecessary"},
      str(kinds(case(fidelity=0.01, fidelity_minus=None))))
check("an empty explanation is not also called unnecessary",
      kinds(case(kept_edges=0, weights=[], endpoints=[], rel_types=[],
                 fidelity=0.0)) == {"no-evidence"},
      str(kinds(case(kept_edges=0, weights=[], endpoints=[], rel_types=[],
                     fidelity=0.0))))
check("an empty explanation is not called unscored either",
      "unscored" not in kinds(case(kept_edges=0, weights=[], endpoints=[],
                                   rel_types=[], fidelity=None)))

# --- structural findings -------------------------------------------------

hubbed = case(weights=[0.95, 0.02], endpoints=[("paper_0", "hub"), ("hub", "Topic")])
check("a hub that carries the weight is found", "hub-carried" in kinds(hubbed))
check("the hub share is recomputed, not taken from the writer's flag",
      abs((hubbed.hub_share() or 0) - 1.0) < 1e-9, str(hubbed.hub_share()))
direct = case(weights=[1.0], rel_types=["CITES"],
              endpoints=[("paper_0", "Topic")])
check("weight on the pair's own endpoints is not a hub",
      direct.hub_share() == 0.0, str(direct.hub_share()))
check("an intermediate node below the threshold is measured but not flagged",
      case().hub_share() == 0.6667 and "hub-carried" not in kinds(case()),
      str(case().hub_share()))

check("a dense mask is found", "dense" in kinds(case(sparsity=0.1)))
check("a sparse one is not", "dense" not in kinds(case(sparsity=0.9)))

check("label transfer is found from the share",
      "label-transfer" in kinds(case(flags={"target_relation_share": 0.99})))
check("a mixed share is not label transfer",
      "label-transfer" not in kinds(case(flags={"target_relation_share": 0.3})))
check("label transfer is found when the writer states it",
      "label-transfer" in kinds(case(flags={"support_is_label_transfer": True})))
check("circular support is found",
      "circular-support" in kinds(case(flags={"support_is_circular": True})))
check("a tautology is found",
      "tautological" in kinds(case(flags={"object_already_on_subject": True})))
check("an annotated ancestor is found, with the overlap",
      any("ancestor" in f.detail for f in audit(
          [case(flags={"ancestor_already_annotated": True,
                       "ancestor_overlap": "GO:0008150"})]).findings))
for flag in ("pair_in_training", "held_out_label", "held_out_positive"):
    check(f"{flag} is a leakage risk", "leakage-risk" in kinds(case(flags={flag: True})))
check("a false flag is not a finding",
      kinds(case(flags={"support_is_circular": False, "pair_in_training": False}))
      == set())

# --- thresholds ----------------------------------------------------------

strict = audit([case(fidelity=0.3)], thresholds={"necessity": 0.5})
check("a threshold can be raised", "unnecessary" in {f.kind for f in strict.findings})
check("the thresholds travel in the report",
      strict.as_dict()["thresholds"]["necessity"] == 0.5)
check("unset thresholds keep their defaults",
      strict.as_dict()["thresholds"]["hub"] == DEFAULTS["hub"])

# --- reading a document ---------------------------------------------------

tmp = tempfile.TemporaryDirectory()
path = Path(tmp.name) / "evidence.json"
document = {
    "schema": "evidence/v1", "encoding": "json/1",
    "manifests": [{"source": "run",
                   "not_run__per_case_fidelity": "no explainer was rerun"}],
    "predictions": [{
        "id": "p_abc", "src_key": "paper_0", "dst_key": "Topic", "score": 0.9,
        "model": "m", "version": "v", "flags": {"support_is_circular": True},
        "explanations": [{
            "id": "x_abc_gnnexplainer", "method": "gnnexplainer",
            "candidate_edges": 40, "sparsity": 0.95, "fidelity": None,
            "hyperparameters": {"fidelity_minus": 0.01},
            "evidence": [
                {"src_key": "paper_0", "rel_type": "CITES", "dst_key": "paper_1",
                 "weight": 0.8, "rank": 1},
                {"src_key": "paper_0", "rel_type": "CITES", "dst_key": "paper_2",
                 "weight": 0.4, "rank": 2},
            ],
        }],
    }],
}
path.write_text(json.dumps(document))

cases = cases_from_document(document)
check("a document becomes cases", len(cases) == 1)
check("flags come through", cases[0].flags["support_is_circular"] is True)
check("fid- is read out of the hyperparameters", cases[0].fidelity_minus == 0.01)
check("the method reaches the label", "gnnexplainer" in cases[0].label)

report = audit(cases, package=str(path), not_run={"per_case_fidelity": "not rerun"})
check("the document's findings are found",
      {f.kind for f in report.findings} == {"unscored", "circular-support"},
      str({f.kind for f in report.findings}))
check("what the package says was not run is carried into the report",
      "per_case_fidelity" in report.not_run)
check("the report serialises", json.loads(json.dumps(report.as_dict()))["cases"] == 1)

# --- the command ----------------------------------------------------------

check("--checks exits cleanly", main(["--checks"]) == 0)
check("a clean-ish package exits 0 without --fail-on", main([str(path)]) == 0)
check("--fail-on any exits 1 when something is flagged",
      main([str(path), "--fail-on", "any"]) == 1)
check("--fail-on a kind that is present exits 1",
      main([str(path), "--fail-on", "circular-support"]) == 1)
check("--fail-on a kind that is absent exits 0",
      main([str(path), "--fail-on", "hub-carried"]) == 0)
check("no engine was imported", "relate" not in sys.modules)

tmp.cleanup()

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
