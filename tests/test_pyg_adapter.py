"""Tests for the PyTorch Geometric adapter, without PyTorch Geometric.

The adapter reads an Explanation by attribute and converts with tolist(), so
a stand-in with the same attribute names exercises the same code a real
Explanation would. `FakeTensor` exists to prove the tolist() path is taken:
plain lists would pass even if the conversion were missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.adapters import check_schema, load
from gnninspect.adapters.pyg import (
    Case, build, from_explanation, node_mask_summary, read_edge_index,
    read_edge_mask,
)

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


class FakeTensor:
    """Something with tolist(), like a tensor or an ndarray."""

    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class FakeAlgorithm:
    pass


class FakeExplanation:
    """The attributes this adapter reads off torch_geometric's Explanation."""

    def __init__(self, edge_index, edge_mask, node_mask=None, index=None):
        self.edge_index = FakeTensor(edge_index)
        self.edge_mask = FakeTensor(edge_mask)
        if node_mask is not None:
            self.node_mask = FakeTensor(node_mask)
        if index is not None:
            self.index = FakeTensor(index)
        self.algorithm = FakeAlgorithm()
        self.target = FakeTensor([3])


PAPERS = ["paper_0", "paper_1", "paper_2", "paper_3"]

explanation = FakeExplanation(
    edge_index=[[0, 0, 1, 2], [1, 2, 3, 3]],
    edge_mask=[0.90, 0.05, 0.40, 0.00],
)

# --- reading -----------------------------------------------------------

srcs, dsts = read_edge_index(explanation)
check("edge_index comes back as two lists", srcs == [0, 0, 1, 2] and dsts == [1, 2, 3, 3])
check("tolist() is used", isinstance(srcs[0], int))
check("edge_mask is flattened", read_edge_mask(explanation) == [0.90, 0.05, 0.40, 0.00])
check("a column-shaped mask is still one per edge",
      read_edge_mask(FakeExplanation([[0], [1]], [[0.5]])) == [0.5])

expect_raises("a transposed index is refused with the fix",
              lambda: read_edge_index(FakeExplanation([[0, 1], [1, 2], [2, 3]], [1, 1, 1])),
              "2 x E")


class NoIndex:
    edge_mask = FakeTensor([0.5])


expect_raises("a missing edge_index says what to pass",
              lambda: read_edge_index(NoIndex()), "edge_index=")

# --- one explanation ---------------------------------------------------

prediction = from_explanation(
    explanation, src="paper_0", dst="Neural_Networks", score=0.97,
    src_label="Paper", dst_label="Topic", model="cora_gcn", version="v3",
    node_keys=PAPERS, node_label="Paper", rel_type="CITES", threshold=0.2,
)
evidence = prediction.explanation.evidence
check("only edges at or above the threshold are kept", len(evidence) == 2,
      str([(e.src_key, e.dst_key, e.weight) for e in evidence]))
check("node indices become keys",
      {(e.src_key, e.dst_key) for e in evidence}
      == {("paper_0", "paper_1"), ("paper_1", "paper_3")})
check("the relationship type is kept on the edge",
      all(e.rel_type == "CITES" for e in evidence))
check("the denominator is the whole mask, not the kept edges",
      prediction.explanation.candidate_edges == 4)
check("the threshold is recorded", prediction.explanation.threshold == 0.2)
check("no fidelity is invented", prediction.explanation.fidelity is None)
check("the method names the explainer",
      prediction.explanation.method == "pyg:FakeAlgorithm",
      prediction.explanation.method)
check("the target is carried over",
      prediction.explanation.hyperparameters["explanation_target"] == [3])
check("hub concentration is computed", "hub_concentration" in prediction.flags)

soft = from_explanation(
    explanation, src="paper_0", dst="T", score=0.5, model="m", version="v",
    node_keys=PAPERS,
)
check("without a threshold, a zero-weight edge is still not evidence",
      len(soft.explanation.evidence) == 3)
check("a soft mask is declared soft",
      soft.explanation.hyperparameters["mask_is_soft"] is True)

subgraph = from_explanation(
    explanation, src="paper_0", dst="T", score=0.5, model="m", version="v",
    node_keys=PAPERS, threshold=0.2, explain_subgraph_size=812,
)
check("a scored subgraph can supply the real denominator",
      subgraph.explanation.candidate_edges == 812)
check("sparsity uses it", abs(subgraph.explanation.sparsity - (1 - 2 / 812)) < 1e-9)

scored = from_explanation(
    explanation, src="paper_0", dst="T", score=0.5, model="m", version="v",
    node_keys=PAPERS, threshold=0.2, fidelity=(0.41, 0.02),
)
check("fid+ goes in the fidelity field", scored.explanation.fidelity == 0.41)
check("fid- travels under a name that says what it is",
      scored.explanation.hyperparameters["fidelity_minus"] == 0.02)
check("the metric is named",
      "fid+" in scored.explanation.hyperparameters["fidelity_metric"])

# --- node masks are not evidence ---------------------------------------

features = FakeExplanation(
    edge_index=[[0], [1]], edge_mask=[0.9],
    node_mask=[[0.5, 0.0], [0.1, 0.2], [0.0, 0.0], [0.0, 0.0]],
)
summary = node_mask_summary(features)
check("a feature-shaped node mask is recognised",
      summary["is_feature_attribution"] and summary["features_per_node"] == 2)
check("its nonzero share is measured", summary["nonzero_share"] == 0.375,
      str(summary["nonzero_share"]))
check("the leading node is named", summary["top_nodes"][0] == 0)

with_features = from_explanation(
    features, src="paper_0", dst="T", score=0.5, model="m", version="v",
    node_keys=PAPERS, threshold=0.2,
)
check("a node mask never becomes an evidence edge",
      len(with_features.explanation.evidence) == 1)
check("it is summarised into the parameters instead",
      with_features.explanation.hyperparameters["node_mask"]["nodes"] == 4)
check("and flagged as feature attribution",
      with_features.flags["node_mask_is_feature_attribution"] is True)


class FeaturesOnly:
    edge_index = FakeTensor([[0], [1]])
    node_mask = FakeTensor([[0.5]])


expect_raises("an explainer with no edge mask says why it cannot be packaged",
              lambda: from_explanation(FeaturesOnly(), src="a", dst="b", score=0.1,
                                       model="m", version="v"),
              "edge_mask_type=None")

# --- hetero -------------------------------------------------------------

class HeteroExplanation:
    def __init__(self):
        key = ("drug", "targets", "gene")
        self.edge_index_dict = {key: FakeTensor([[0, 1], [2, 3]])}
        self.edge_mask_dict = {key: FakeTensor([0.8, 0.1])}


hetero = from_explanation(
    HeteroExplanation(), src="DB01", dst="MONDO1", score=0.9,
    src_label="Drug", dst_label="Disease", model="m", version="v",
    relation_key=("drug", "targets", "gene"), rel_type="targets",
    node_label="Gene", threshold=0.5,
)
check("a hetero relation is read from the dicts",
      len(hetero.explanation.evidence) == 1)
check("the relation key is recorded",
      "targets" in hetero.explanation.hyperparameters["relation_key"])
expect_raises(
    "a hetero explanation read without a key lists the keys",
    lambda: from_explanation(HeteroExplanation(), src="a", dst="b", score=0.1,
                             model="m", version="v"),
    "relation_key= one of",
)

# --- mismatched lengths -------------------------------------------------

expect_raises(
    "a mask that does not match the edges points at relation_key",
    lambda: from_explanation(FakeExplanation([[0, 1], [1, 2]], [0.5]),
                             src="a", dst="b", score=0.1, model="m", version="v"),
    "relation_key",
)

# --- a run --------------------------------------------------------------

package = build(
    [
        Case(explanation, src="paper_0", dst="Neural_Networks", score=0.97,
             src_label="Paper", dst_label="Topic", rank=1, fidelity=(0.41, 0.02)),
        {"explanation": explanation, "src": "paper_1", "dst": "Theory",
         "score": 0.72, "src_label": "Paper", "dst_label": "Topic"},
    ],
    model="cora_gcn", version="v3", node_keys=PAPERS, node_label="Paper",
    rel_type="CITES", threshold=0.2,
)
check("both cases are packaged", len(package.predictions) == 2)
check("a dict case works like a Case",
      package.predictions[1].src_key == "paper_1")
check("the labels are collected", package.node_labels == {"Paper", "Topic"})
check("the relationship types are collected", package.rel_types == {"CITES"})
check("every label has a key property",
      set(package.key_properties) == package.node_labels)
check("the manifest counts the scored ones", package.manifest["with_fidelity"] == 1)
check("the unscored one is declared, with the fix",
      "1 of 2" in package.checks_not_run["per_case_fidelity"] and
      "metric.fidelity" in package.checks_not_run["per_case_fidelity"],
      package.checks_not_run.get("per_case_fidelity", ""))
check("the schema is consistent", check_schema(package) == [], str(check_schema(package)))

complete = build(
    [Case(explanation, src="p", dst="t", score=0.9, fidelity=(0.4, 0.0))],
    model="m", threshold=0.2,
)
check("a fully scored run declares nothing not run",
      "per_case_fidelity" not in complete.checks_not_run)

node_masked = build(
    [Case(features, src="p", dst="t", score=0.9, fidelity=(0.4, 0.0))],
    model="m", threshold=0.2,
)
check("a node mask is declared as not packaged",
      "node_feature_attribution" in node_masked.checks_not_run)

check("the registry resolves pyg", load("pyg").NAME == "pyg")

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
