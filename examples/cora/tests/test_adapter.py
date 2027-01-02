"""Tests for the Cora adapter, against the fixture `run_demo.py` recorded.

No torch, no download: the fixture is the model's output, so these run
anywhere and fail if the adapter stops turning it into what the store expects.

    python examples/cora/tests/test_adapter.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

from cora_adapters import cora
from gnninspect.package_relate import write_package

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


class FakeConn:
    def __init__(self):
        self.calls = []

    def execute(self, query, params=None):
        self.calls.append((" ".join(query.split()), params or {}))
        return []

    def rows(self, fragment):
        return [row for q, params in self.calls if fragment in q
                for row in params.get("rows", [])]


records = json.loads((HERE / "fixture.json").read_text())
check("the fixture holds the recorded run", len(records) >= 10, str(len(records)))

predictions = cora.build_predictions(records, "seed0")
check("one prediction per record", len(predictions) == len(records))

first = predictions[0]
check("the subject is the paper and the object the topic",
      first.src_label == "Paper" and first.dst_label == "Topic")
check("the explanation carries the kept edges",
      len(first.explanation.evidence) == len(records[0]["evidence"]))
check("the denominator is the computational subgraph, not the kept count",
      first.explanation.candidate_edges == records[0]["candidate_edges"]
      and first.explanation.candidate_edges >= len(first.explanation.evidence))
check("the edges that could matter are carried, and never exceed the subgraph",
      all(p.explanation.reachable_edges == r["reachable_edges"]
          <= p.explanation.candidate_edges
          for p, r in zip(predictions, records)))
check("the no-graph control reaches the flags",
      all(p.flags["survives_without_graph"]
          == (r["without_graph"]["topic"] == r["topic"])
          for p, r in zip(predictions, records)))
check("an explanation that kept everything says so",
      all(p.flags["kept_every_reachable_edge"]
          == (len(r["evidence"]) >= r["reachable_edges"])
          for p, r in zip(predictions, records)))
check("sparsity follows from the two", first.explanation.sparsity is not None)

# The id must not move when the same run is packaged again, and must move
# between runs: that is what makes a layer attach to the right prediction.
again = cora.build_predictions(records, "seed0")[0]
other_run = cora.build_predictions(records, "seed1")[0]
check("a rerun of one run keeps the id", first.id == again.id)
check("another run gets its own id", first.id != other_run.id)

check("every evidence edge is a citation",
      {e.rel_type for e in first.explanation.evidence} == {"CITES"})

# Cora's only relationship is the one the model trained on, so the explanation
# cannot be independent support. The package has to say so rather than leave
# it out.
check("support on the trained relationship is flagged circular",
      all(p.flags["support_is_circular"] is True for p in predictions))
check("the independent share is zero, not missing",
      all(p.flags["independent_support_share"] == 0.0 for p in predictions))

check("the held-out label is kept apart from the checks",
      "held_out_topic" in first.flags
      and "matches_held_out_topic" in first.flags)
wrong = [p for p in predictions if p.flags.get("matches_held_out_topic") is False]
check("the sample includes predictions that are wrong", len(wrong) > 0,
      f"{len(wrong)} of {len(predictions)}")
confident_and_wrong = [p for p in wrong if p.score > 0.9]
check("including a confident one, which is the case worth showing",
      len(confident_and_wrong) > 0, str([p.src_key for p in wrong][:3]))

hub = [p for p in predictions
       if (p.flags.get("hub_concentration") or 0) >= 0.5]
check("hub concentration is computed", len(hub) > 0, str(len(hub)))

# The second method must not overwrite the first: same prediction node, its
# own explanation node.
vocabulary, context = cora.vocabulary_predictions(records, "seed0")
check("the vocabulary layer reuses the prediction ids",
      {p.id for p in vocabulary} <= {p.id for p in predictions})
check("it is a different explanation method",
      vocabulary[0].explanation.method != first.explanation.method)
check("it claims no fidelity, because it explains nothing of the model",
      vocabulary[0].explanation.fidelity is None)
check("it says plainly that it is not independent of the model's input",
      vocabulary[0].explanation.hyperparameters["independent_of_model_input"] is False)
check("its context edges are typed as their own relationship",
      {edge[0] for edge in context} == {"SHARES_VOCABULARY"})

edges = cora.context_edges(records)
check("citations and known topics both become context",
      {edge[0] for edge in edges} == {"CITES", "HAS_TOPIC"})
# Test labels are the answer, not evidence: only the training split's topics
# may appear in the store as something a reader can check against.
topics_by_paper = {edge[2] for edge in edges if edge[0] == "HAS_TOPIC"}
subjects = {record["paper"] for record in records}
check("no test paper carries its own topic as context",
      not (topics_by_paper & subjects), str(sorted(topics_by_paper & subjects)[:3]))

conn = FakeConn()
counts = write_package(
    conn, predictions,
    node_properties=cora.node_properties(records),
    context_edges=edges,
    manifest={"source": "cora_gcn", "run": "seed0"},
    **cora.schema(),
)
check("the package writes with the adapter's own schema",
      counts["predictions"] == len(predictions)
      and counts["explanations"] == len(predictions), str(counts))
check("the papers are written under their key property",
      any(row["key"].startswith("paper_") for row in conn.rows("MERGE (n:`Paper`")))

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
