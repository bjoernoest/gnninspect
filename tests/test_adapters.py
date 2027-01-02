"""Tests for the adapter registry and the TxGNN adapter.

Everything runs against a small gate table written to a temporary .tsv, so no
pandas, no pickle from someone else's environment, and no PrimeKG download.
The fixture is four nodes: a drug that reaches the disease through a protein,
and the same drug reaching it through another drug that is already indicated
for it -- which is the label-transfer case the adapter has to tell apart.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.adapters import (
    available, check_schema, load, register, summarise,
)
from gnninspect.adapters.base import AdapterPackage
from gnninspect.adapters.txgnn import (
    Scored, build, node_label, paths_between, read_gates, read_prediction_rows,
    safe_identifier,
)
from gnninspect.evidence import EvidenceEdge, Explanation, Prediction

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


# --- the fixture ------------------------------------------------------------

HEADER = ["x_id", "y_id", "x_name", "y_name", "x_type", "y_type", "relation",
          "indication_layer1_att", "indication_layer2_att"]

ROWS = [
    # the mechanism path: drug -> protein -> disease
    ["DB01", "P1", "Examplatin", "KINASE1", "drug", "gene/protein",
     "drug_protein", "0.90", "0.80"],
    ["P1", "MONDO1", "KINASE1", "example disease", "gene/protein", "disease",
     "disease_protein", "0.70", "0.70"],
    # the label-transfer path: drug -> other drug -> (indication) -> disease
    ["DB01", "DB02", "Examplatin", "Otherazole", "drug", "drug",
     "drug_drug", "0.60", "0.60"],
    ["DB02", "MONDO1", "Otherazole", "example disease", "drug", "disease",
     "indication", "0.95", "0.95"],
    # an edge that is gated off, and one that leads nowhere near the disease
    ["DB01", "P2", "Examplatin", "KINASE2", "drug", "gene/protein",
     "drug_protein", "0.10", "0.05"],
    ["P2", "P3", "KINASE2", "KINASE3", "gene/protein", "gene/protein",
     "protein_protein", "0.99", "0.99"],
]


def write_fixture(directory: Path) -> Path:
    path = directory / "graphmask_output_indication.tsv"
    lines = ["\t".join(HEADER)] + ["\t".join(row) for row in ROWS]
    path.write_text("\n".join(lines) + "\n")
    return path


tmp = tempfile.TemporaryDirectory()
fixture_dir = Path(tmp.name)
write_fixture(fixture_dir)

# --- identifiers ------------------------------------------------------------

check("a PrimeKG type becomes a label", node_label("gene/protein") == "GeneProtein")
check("an unknown type still yields an identifier",
      node_label("new thing") == "NewThing")
check("a relation with a slash is made safe",
      safe_identifier("drug/protein") == "drug_protein")
check("a leading digit is prefixed", safe_identifier("2hop").startswith("r_"))

# --- reading the gates ------------------------------------------------------

gates = read_gates(fixture_dir, relation="indication", layer="mean")
check("every fixture edge is read", len(gates) == len(ROWS))
check("names are indexed", gates.names["DB01"] == "Examplatin")
check("labels are indexed", gates.labels["MONDO1"] == "Disease")
check("adjacency is undirected", "DB01" in gates.neighbours("P1"))
check("mean is the mean of the two layers",
      abs(gates.between("DB01", "P1")[0]["gate"] - 0.85) < 1e-9)

layer1 = read_gates(fixture_dir, relation="indication", layer="layer1")
check("layer1 reads the first gate column",
      abs(layer1.between("DB01", "P1")[0]["gate"] - 0.90) < 1e-9)
expect_raises("an unknown layer is refused",
              lambda: read_gates(fixture_dir, layer="layer9"), "unknown layer")
expect_raises("a missing gate file says where it comes from",
              lambda: read_gates(fixture_dir, relation="contraindication"),
              "retrieve_save_gates")

filtered = read_gates(fixture_dir, relation="indication", min_gate=0.5)
# Only the drug -> P2 edge has a mean gate below 0.5. P2 -> P3 is strongly
# gated and survives even though nothing now reaches it: min_gate prunes
# edges, it does not prune the graph into the reachable part.
check("min_gate drops weak edges before indexing", len(filtered) == 5,
      str(len(filtered)))
check("pruning an edge can orphan a strong one",
      filtered.neighbours("P2") == {"P3"}, str(filtered.neighbours("P2")))

# --- paths ------------------------------------------------------------------

routes, candidates = paths_between(gates, "DB01", "MONDO1", max_hops=2)
check("both two-hop paths are found", len(routes) == 2, str(routes))
check("a path runs drug -> intermediate -> disease",
      all(p[0] == "DB01" and p[-1] == "MONDO1" and len(p) == 3 for p in routes))
check("the candidate count is the edges examined, not the edges kept",
      candidates >= len(routes) and candidates >= 4, str(candidates))
check("no path is returned beyond max_hops",
      paths_between(gates, "DB01", "P3", max_hops=1)[0] == [])
check("a dead end yields no path",
      paths_between(gates, "DB01", "NOPE", max_hops=2)[0] == [])

capped, _ = paths_between(gates, "DB01", "MONDO1", max_hops=2, max_neighbours=1)
check("max_neighbours limits the walk", len(capped) <= len(routes))

# --- building a package -----------------------------------------------------

scored = read_prediction_rows([
    {"disease": "MONDO1", "drug": "DB01", "score": 0.91, "rank": 1, "label": 0},
    {"disease": "MONDO1", "drug": "DB02", "score": 0.88, "rank": 2, "label": -1},
])
check("a training pair is marked", scored[1].in_training)
check("a held-out positive is not invented", not scored[0].held_out_positive)

package = build(fixture_dir, relation="indication", scored=scored[:1],
                gates=gates, threshold=0.5, version="test")
check("one prediction is built", len(package.predictions) == 1)

prediction = package.predictions[0]
check("the prediction keeps the model and relation",
      prediction.model == "txgnn/indication" and prediction.version == "test")
check("an explanation is attached", prediction.explanation is not None)
check("only gated edges on a path are evidence",
      {e.rel_type for e in prediction.explanation.evidence}
      == {"drug_protein", "disease_protein", "drug_drug", "indication"},
      str([e.rel_type for e in prediction.explanation.evidence]))
check("the gated-off branch is excluded",
      not any(e.dst_key == "P2" for e in prediction.explanation.evidence))
check("sparsity has a real denominator",
      prediction.explanation.candidate_edges >= len(prediction.explanation.evidence))
check("fidelity is absent rather than invented",
      prediction.explanation.fidelity is None)
check("per-case fidelity is declared not run",
      "per_case_fidelity" in package.checks_not_run)
check("the global gate is flagged", prediction.flags["gates_are_global"] is True)
check("label transfer is measured, not assumed",
      0.0 < prediction.flags["target_relation_share"] < 1.0,
      str(prediction.flags["target_relation_share"]))
check("a mechanism path means support is not pure label transfer",
      prediction.flags["support_is_label_transfer"] is False)
check("the shortest path length is recorded",
      prediction.flags["shortest_path_hops"] == 2)
check("names travel with the prediction",
      prediction.flags["drug_name"] == "Examplatin")
check("hub concentration is computed", "hub_concentration" in prediction.flags)
check("the manifest names its upstream",
      "TxGNN" in package.manifest["upstream"])
check("context edges carry the gate",
      all("gate" in props for *_, props in package.context_edges))
check("the schema is consistent", check_schema(package) == [], str(check_schema(package)))

# a pair whose only route is through another drug's indication
only_transfer = build(
    fixture_dir, relation="indication", gates=gates, threshold=0.9,
    scored=[Scored(disease_key="MONDO1", drug_key="DB02", score=0.99, rank=1)],
)
flags = only_transfer.predictions[0].flags
check("a direct indication edge reads as pure label transfer",
      flags["support_is_label_transfer"] is True and
      flags["target_relation_share"] == 1.0, str(flags["target_relation_share"]))

empty = build(fixture_dir, relation="indication", gates=gates,
              scored=[Scored("NOPE", "DB01", 0.5, 1)])
check("a pair with no path gets no explanation",
      empty.predictions[0].explanation is None)
check("summarise counts explained separately",
      summarise([package, empty]) ==
      {"packages": 2, "predictions": 2, "explained": 1,
       "checks_not_run": ["per_case_fidelity", "randomisation_sanity"]})

# --- the package's own guards -----------------------------------------------

expect_raises(
    "an unknown skipped check is refused",
    lambda: AdapterPackage(predictions=[], node_labels=set(), rel_types=set(),
                           key_properties={},
                           checks_not_run={"vibes": "none"}),
    "unknown checks",
)

bad = AdapterPackage(
    predictions=[Prediction(
        "A", "B", "Drug", "Disease", 0.5, "m", "1",
        explanation=Explanation("x", [EvidenceEdge("A", "rel", "B", 1.0)], 0),
    )],
    node_labels={"Drug"}, rel_types=set(), key_properties={},
)
problems = check_schema(bad)
check("a missing key property is reported",
      any("key property" in p for p in problems), str(problems))
check("an undeclared label is reported",
      any("not declared" in p for p in problems), str(problems))
check("an undeclared evidence type is reported",
      any("rel_types" in p for p in problems), str(problems))
check("a denominator smaller than the evidence is reported",
      any("denominator" in p for p in problems), str(problems))

# --- the registry -----------------------------------------------------------

check("txgnn is listed", "txgnn" in available())
check("load returns a module with build", hasattr(load("txgnn"), "build"))
expect_raises("an unknown adapter lists what exists",
              lambda: load("nope"), "available")


class Toy:
    NAME = "toy"

    def build(self, source, **options):
        return AdapterPackage(predictions=[], node_labels=set(),
                              rel_types=set(), key_properties={})


register(Toy())
check("a registered adapter is listed and loadable",
      "toy" in available() and load("toy").NAME == "toy")
expect_raises("an adapter without build is refused",
              lambda: register(object(), name="broken"), "no build")

tmp.cleanup()

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
