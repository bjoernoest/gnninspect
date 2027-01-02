"""Tests for the JSON encoding of evidence/v1.

No engine anywhere in this file: that is the property under test. If any of it
starts needing relate, the encoding has stopped being the one you can use
before you install anything.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.evidence import SCHEMA_VERSION, EvidenceEdge, Explanation, Prediction
from gnninspect.json_codec import (
    ENCODING_VERSION, build_document, load_document, read_json, view_of,
    write_json,
)
from gnninspect.validate import MUST, validate

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def expect_raises(name, fn, fragment=""):
    try:
        fn()
        check(name, False, "no error raised")
    except Exception as exc:
        check(name, fragment.lower() in str(exc).lower(), f"{type(exc).__name__}: {exc}")


def package(**explanation_overrides):
    """Two predictions, one explanation each, one of them unscored."""
    fields = {"fidelity": 0.37, "threshold": 0.2, "candidate_edges": 40}
    fields.update(explanation_overrides)
    return [
        Prediction(
            src_key="paper_0", dst_key="Neural_Networks", src_label="Paper",
            dst_label="Topic", score=0.91, model="reference_gcn", version="v1",
            rank=1, flags={"hub_concentration": 0.6},
            explanation=Explanation(
                method="gnnexplainer",
                evidence=[
                    EvidenceEdge("paper_0", "CITES", "paper_2", 0.35, 1, "Paper", "Paper"),
                    EvidenceEdge("paper_0", "CITES", "paper_1", 0.80, 1, "Paper", "Paper"),
                ],
                hyperparameters={"epochs": 200}, **fields,
            ),
        ),
        Prediction(
            src_key="paper_2", dst_key="Theory", src_label="Paper",
            dst_label="Topic", score=0.64, model="reference_gcn", version="v1",
            rank=2,
            explanation=Explanation(
                method="gnnexplainer",
                evidence=[EvidenceEdge("paper_2", "CITES", "paper_0", 0.42, 1,
                                       "Paper", "Paper")],
                candidate_edges=12, threshold=0.2,
            ),
        ),
    ]


DECLARED = {
    "source": "reference",
    "not_run__per_case_fidelity":
        "one of the two explanations was packaged without a fidelity pair",
}

tmp = tempfile.TemporaryDirectory()
out = Path(tmp.name)

# --- writing ------------------------------------------------------------

path = out / "evidence.json"
document = write_json(path, package(), node_labels={"Paper", "Topic"},
                      rel_types={"CITES"},
                      key_properties={"Paper": "paper_id", "Topic": "topic"},
                      node_properties={("Paper", "paper_0"): {"split": "test"}},
                      context_edges=[("CITES", "Paper", "paper_0", "Paper",
                                      "paper_1", {})],
                      manifest=dict(DECLARED))

check("the file is written", path.exists())
check("it states the format version", document["schema"] == SCHEMA_VERSION)
check("and the encoding version", document["encoding"] == ENCODING_VERSION)
check("it parses as JSON", isinstance(json.loads(path.read_text()), dict))
check("the manifest carries the declaration",
      "not_run__per_case_fidelity" in document["manifests"][0])
check("the manifest is stamped with both versions",
      document["manifests"][0]["schema"] == SCHEMA_VERSION
      and document["manifests"][0]["encoding"] == ENCODING_VERSION)
check("written_at is set", bool(document["manifests"][0]["written_at"]))
check("the schema definition travels",
      document["schema_definition"]["node_labels"] == ["Paper", "Topic"])
check("node properties travel", document["nodes"][0]["properties"] == {"split": "test"})
check("context edges travel", document["context_edges"][0]["rel_type"] == "CITES")

first = document["predictions"][0]
check("a prediction id is derived, not invented", first["id"].startswith("p_"))
check("explanations are a list, since a store allows several",
      isinstance(first["explanations"], list))

explanation = first["explanations"][0]
check("the explanation id carries the method",
      explanation["id"].endswith("_gnnexplainer"), explanation["id"])
check("kept_edges is the evidence actually written", explanation["kept_edges"] == 2)
check("sparsity is computed, not copied", abs(explanation["sparsity"] - (1 - 2/40)) < 1e-9)
check("evidence is ranked by descending absolute weight, whatever order it came in",
      [e["weight"] for e in explanation["evidence"]] == [0.80, 0.35],
      str([e["weight"] for e in explanation["evidence"]]))
check("ranks are 1..n", [e["rank"] for e in explanation["evidence"]] == [1, 2])
check("an edge key is derived", explanation["evidence"][0]["key"] == "paper_0|CITES|paper_1")
check("an unscored explanation has no fidelity",
      document["predictions"][1]["explanations"][0]["fidelity"] is None)

# --- reading, and the rules -------------------------------------------

report = validate(None, view=read_json(path), store=str(path))
check("the reference package conforms in JSON too", report.ok,
      str([str(v) for v in report.violations]))
check("every rule ran against the document", report.rules_run == 18)
check("the counts come through", report.counts["predictions"] == 2
      and report.counts["evidence"] == 3, str(report.counts))

# the rule the format exists for, in this encoding
silent = out / "silent.json"
write_json(silent, package(), manifest={"source": "reference"})
quiet = validate(None, view=read_json(silent))
check("an undeclared unscored explanation fails here as well",
      quiet.failed_rules == ["honesty.unscored-fidelity-declared"],
      str(quiet.failed_rules))

flattering = json.loads(path.read_text())
flattering["predictions"][0]["explanations"][0]["candidate_edges"] = 1
bad = validate(None, view=view_of(flattering))
check("a denominator below the evidence fails here as well",
      set(bad.failed_rules) == {"explanation.denominator", "explanation.sparsity"},
      str(bad.failed_rules))

scrambled = json.loads(path.read_text())
edges = scrambled["predictions"][0]["explanations"][0]["evidence"]
edges[0]["rank"], edges[1]["rank"] = 2, 1
check("ranks that do not follow the weights fail here as well",
      validate(None, view=view_of(scrambled)).failed_rules == ["evidence.rank-order"])

forged = json.loads(path.read_text())
forged["predictions"][0]["model"] = "someone_else"
check("an id that does not derive from its properties fails here as well",
      validate(None, view=view_of(forged)).failed_rules == ["prediction.id-derivation"])

# --- the envelope -------------------------------------------------------

viewer_dump = out / "viewer.json"
viewer_dump.write_text(json.dumps({"viewer_schema": 2, "predictions": []}))
expect_raises("a viewer dump is not mistaken for an evidence document",
              lambda: load_document(viewer_dump), "states the format version")

listy = out / "list.json"
listy.write_text("[]")
expect_raises("a JSON list is refused", lambda: load_document(listy), "not a list")

foreign = out / "foreign.json"
foreign.write_text(json.dumps({"schema": "something/else"}))
expect_raises("a foreign schema is refused", lambda: load_document(foreign),
              "not an evidence")

empty = build_document([])
check("an empty package still states its versions",
      empty["schema"] == SCHEMA_VERSION and empty["manifests"][0]["source"] == "json")

# --- json -> json round trip, no engine --------------------------------

again = out / "again.json"
write_json(again, package(), manifest=dict(DECLARED))
first_write = json.loads(path.read_text())
second_write = json.loads(again.read_text())
check("the predictions are identical across writes",
      second_write["predictions"] == first_write["predictions"])
check("only the timestamp differs between two writes of the same package",
      {k: v for k, v in second_write["manifests"][0].items() if k != "written_at"}
      == {k: v for k, v in first_write["manifests"][0].items() if k != "written_at"})

check("no engine was imported", "relate" not in sys.modules)

tmp.cleanup()

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
