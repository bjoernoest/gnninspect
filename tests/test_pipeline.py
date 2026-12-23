"""Tests for the parts that do not need torch: selection, sanity flags, and
the Cypher the packager writes (against a fake connection)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.evidence import (
    EvidenceEdge, Explanation, Prediction, edge_key, evidence_type_shares,
    hub_concentration, prediction_id, sanity_flags, select_predictions,
)
from gnninspect.package_relate import (
    BATCH_SIZE, EvidenceWriter, _clean, add_evidence_source, method_slug, q,
    write_literature, write_package,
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


class FakeConn:
    def __init__(self):
        self.calls = []

    def execute(self, query, params=None):
        self.calls.append((" ".join(query.split()), params or {}))
        return []

    def queries(self):
        return [q for q, _ in self.calls]

    def rows(self, fragment):
        """Every UNWIND row of the statements containing `fragment`.

        Writes are batched, so one statement carries many rows; a test about
        what was written wants the rows, not the call count.
        """
        return [row for q, params in self.calls if fragment in q
                for row in params.get("rows", [])]

    def statements(self, fragment):
        return [q for q in self.queries() if fragment in q]


class FakeTxConn(FakeConn):
    """A connection that has transactions, to check they are used."""

    def __init__(self):
        super().__init__()
        self.events = []

    def begin(self):
        self.events.append("begin")

    def commit(self):
        self.events.append("commit")

    def rollback(self):
        self.events.append("rollback")


def ev(src, rel, dst, weight, src_label="Gene", dst_label="Gene"):
    return EvidenceEdge(src_key=src, rel_type=rel, dst_key=dst, weight=weight,
                        src_label=src_label, dst_label=dst_label)


def make_prediction(evidence=(), candidate_edges=100, **kw):
    kw.setdefault("src_key", "ENSG001")
    kw.setdefault("dst_key", "GO:0006281")
    kw.setdefault("src_label", "Gene")
    kw.setdefault("dst_label", "Term")
    kw.setdefault("score", 0.91)
    kw.setdefault("model", "runs/v1")
    kw.setdefault("version", "0")
    return Prediction(
        explanation=Explanation(
            method="GNNExplainer", evidence=list(evidence),
            candidate_edges=candidate_edges, threshold=0.1,
        ),
        **kw,
    )


# --- identifiers ----------------------------------------------------------

a = prediction_id("ENSG001", "GO:1", "m", "1")
check("prediction id is stable", a == prediction_id("ENSG001", "GO:1", "m", "1"))
check("prediction id tracks the model version", a != prediction_id("ENSG001", "GO:1", "m", "2"))
check("prediction id distinguishes pairs", a != prediction_id("ENSG002", "GO:1", "m", "1"))
check("edge key round-trips its parts",
      edge_key("a", "R", "b") == "a|R|b")

# --- selection ------------------------------------------------------------

preds = [{"score": i / 100} for i in range(100)]
check("top strategy takes the strongest",
      [p["score"] for p in select_predictions(preds, 3, "top")] == [0.99, 0.98, 0.97])
check("limit is respected", len(select_predictions(preds, 10, "stratified")) == 10)
check("random selection is seeded and reproducible",
      select_predictions(preds, 5, "random", seed=7) ==
      select_predictions(preds, 5, "random", seed=7))

spread = select_predictions(preds, 8, "stratified", bands=4, seed=1)
bands_hit = {min(3, int(p["score"] * 4)) for p in spread}
check("stratified spans several score bands", len(bands_hit) >= 3, str(sorted(bands_hit)))
check("stratified includes a weak case", min(p["score"] for p in spread) < 0.5)

check("empty input yields nothing", select_predictions([], 5) == [])
check("non-positive limit yields nothing", select_predictions(preds, 0) == [])
check("identical scores do not crash",
      len(select_predictions([{"score": 0.5}] * 5, 3, "stratified")) == 3)
expect_raises("unknown strategy rejected",
              lambda: select_predictions(preds, 3, "nope"), "unknown strategy")

# --- shares and hubs ------------------------------------------------------

shares = evidence_type_shares([
    ev("a", "INTERACTS_WITH", "b", 0.6),
    ev("c", "ANNOTATED_TO", "d", 0.2),
    ev("e", "ANNOTATED_TO", "f", 0.2),
])
check("type shares sum to one", abs(sum(shares.values()) - 1.0) < 1e-9)
check("type shares aggregate by type", abs(shares["ANNOTATED_TO"] - 0.4) < 1e-9)
check("negative weights count by magnitude",
      abs(evidence_type_shares([ev("a", "R", "b", -1.0)])["R"] - 1.0) < 1e-9)
check("zero weights do not divide by zero",
      evidence_type_shares([ev("a", "R", "b", 0.0)]) == {"R": 0.0})

targets = {"ENSG001", "GO:0006281"}
hub = hub_concentration([
    ev("ENSG001", "INTERACTS_WITH", "HUB", 1.0),
    ev("HUB", "ANNOTATED_TO", "GO:0006281", 1.0),
], targets)
check("a single hub concentrates the mass", hub == 1.0, str(hub))
spread_hub = hub_concentration([
    ev("ENSG001", "INTERACTS_WITH", "X", 1.0),
    ev("ENSG001", "INTERACTS_WITH", "Y", 1.0),
    ev("ENSG001", "INTERACTS_WITH", "Z", 1.0),
], targets)
check("spread evidence has low concentration", abs(spread_hub - 1 / 3) < 1e-9)
check("no evidence means no concentration", hub_concentration([], targets) == 0.0)

# --- sparsity -------------------------------------------------------------

check("sparsity is the share not kept",
      abs(make_prediction([ev("a", "R", "b", 1.0)] * 10, 100).explanation.sparsity - 0.9) < 1e-9)
check("sparsity is undefined without candidates",
      make_prediction([], 0).explanation.sparsity is None)

# --- sanity flags ---------------------------------------------------------

flags = sanity_flags(
    make_prediction([ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.9)]),
    neighbour_terms={"ENSG001": set(), "ENSG002": {"GO:0006281"}},
    annotations={("ENSG002", "GO:0006281"): "IDA"},
    annotated_terms={"ENSG001": {"GO:0000001"}},
    ancestors={"GO:0006281": {"GO:0000001"}},
    training_rel_types={"INTERACTS_WITH", "ANNOTATED_TO"},
)
check("counts neighbours already carrying the term", flags["neighbours_with_term"] == 1)
check("counts experimentally backed neighbours", flags["experimental_neighbours"] == 1)
check("spots an already-annotated ancestor", flags["ancestor_already_annotated"] is True)
check("names the overlapping ancestor", flags["ancestor_overlap"] == ["GO:0000001"])
check("flags circular support when all mass is on trained types",
      flags["support_is_circular"] is True and flags["independent_support_share"] == 0.0)

independent = sanity_flags(
    make_prediction([ev("ENSG001", "CO_EXPRESSED", "ENSG002", 1.0)]),
    training_rel_types={"INTERACTS_WITH"},
)
check("independent support is recognised",
      independent["support_is_circular"] is False
      and independent["independent_support_share"] == 1.0)

check("a label already on the subject is reported",
      sanity_flags(make_prediction(), neighbour_terms={"ENSG001": {"GO:0006281"}})
      ["object_already_on_subject"] is True)

# --- identifier safety ----------------------------------------------------

check("known label is quoted", q("Gene", {"Gene"}) == "`Gene`")
expect_raises("unknown label refused", lambda: q("Evil", {"Gene"}), "not in the snapshot schema")
expect_raises("injection in a label refused", lambda: q("Gene` {x:1})--(:X"), "unsafe identifier")
expect_raises("label starting with a digit refused", lambda: q("1Gene"), "unsafe identifier")

# --- writer ---------------------------------------------------------------

LABELS = {"Gene", "Term"}
RELS = {"INTERACTS_WITH", "ANNOTATED_TO", "PREDICTED_ANNOTATION"}
KEYS = {"Gene": "ensembl_id", "Term": "go_id"}


def writer(conn):
    return EvidenceWriter(conn, node_labels=LABELS, rel_types=RELS, key_properties=KEYS)


conn = FakeConn()
w = writer(conn)
w.write_node("Gene", "ENSG001", {"symbol": "BRCA1"})
w.write_node("Gene", "ENSG001", {"symbol": "BRCA1"})
check("a node is written once", len(conn.rows("MERGE (n:")) == 1)
check("node properties travel as parameters",
      conn.rows("MERGE (n:")[0] == {"key": "ENSG001", "props": {"symbol": "BRCA1"}})
expect_raises("a label with no declared key is refused",
              lambda: writer(FakeConn()).write_node("Protein", "P1", {}), "no key property")

# Batching is the point: many nodes of one label are one statement.
conn = FakeConn()
writer(conn).write_nodes("Gene", [(f"ENSG{i:03d}", {}) for i in range(50)])
check("nodes of one label go in a single statement",
      len(conn.statements("MERGE (n:")) == 1 and len(conn.rows("MERGE (n:")) == 50,
      f"{len(conn.statements('MERGE (n:'))} statement(s)")
check("the batched statement UNWINDs its rows",
      conn.statements("MERGE (n:")[0].startswith("UNWIND $rows AS row"))

conn = FakeConn()
writer(conn).write_nodes("Gene", [("ENSG001", {}), ("ENSG001", {})])
check("duplicate keys within one batch are written once",
      len(conn.rows("MERGE (n:")) == 1)

conn = FakeConn()
w = writer(conn)
w.write_nodes("Gene", [(f"G{i}", {}) for i in range(BATCH_SIZE + 10)])
check("an oversized batch is split into chunks",
      len(conn.statements("MERGE (n:")) == 2
      and len(conn.rows("MERGE (n:")) == BATCH_SIZE + 10,
      str(len(conn.statements("MERGE (n:"))))

conn = FakeConn()
w = writer(conn)
e = ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.8)
w.write_reified_edge(e)
w.write_reified_edge(e)
reified = conn.statements("MERGE (x:Edge")
check("a reified edge is written once", len(conn.rows("MERGE (x:Edge")) == 1)
check("the reified edge joins its endpoints",
      "MERGE (x)-[:FROM]->(a)" in reified[0] and "MERGE (x)-[:TO]->(b)" in reified[0])

conn = FakeConn()
w = writer(conn)
p = make_prediction([
    ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.2),
    ev("ENSG002", "ANNOTATED_TO", "GO:0006281", 0.9, "Gene", "Term"),
    ev("ENSG001", "INTERACTS_WITH", "ENSG003", -0.5),
])
p.flags = {"hub_concentration": 0.4, "support_is_circular": True}
w.write_prediction(p)
pred_params = conn.rows("MERGE (pred:Prediction")[0]
check("prediction id is content-derived", pred_params["id"] == p.id)
check("prediction carries score, model and endpoints",
      pred_params["props"]["score"] == 0.91
      and pred_params["props"]["model"] == "runs/v1"
      and pred_params["props"]["src_key"] == "ENSG001")
check("flags are stored with a flag_ prefix",
      pred_params["props"]["flag_hub_concentration"] == 0.4
      and pred_params["props"]["flag_support_is_circular"] is True)

conn = FakeConn()
w = writer(conn)
w.write_explanation(p)
evidence_rows = conn.rows("MERGE (x)-[ev:EVIDENCE]")
ranks = [row["rank"] for row in evidence_rows]
weights = [row["weight"] for row in evidence_rows]
check("evidence is ranked", ranks == [1, 2, 3], str(ranks))
check("evidence is ordered by absolute weight", weights == [0.9, -0.5, 0.2], str(weights))
check("the edges exist before the EVIDENCE links MATCH them",
      next(i for i, s in enumerate(conn.queries()) if "MERGE (x:Edge" in s)
      < next(i for i, s in enumerate(conn.queries()) if "[ev:EVIDENCE]" in s))

# Ranking is per explanation, so batching two must not interleave them.
conn = FakeConn()
second = make_prediction([ev("ENSG009", "INTERACTS_WITH", "ENSG010", 0.4)],
                         src_key="ENSG009")
writer(conn).write_explanations([p, second])
by_xid = {}
for row in conn.rows("MERGE (x)-[ev:EVIDENCE]"):
    by_xid.setdefault(row["xid"], []).append(row["rank"])
check("each explanation ranks its own evidence from one",
      sorted(by_xid.values()) == [[1], [1, 2, 3]], str(by_xid))
check("explanations of several predictions share one statement",
      len(conn.statements("MERGE (x:Explanation")) == 1)

conn = FakeConn()
w = writer(conn)
w.write_explanation(p)
explanation_props = conn.rows("MERGE (x:Explanation")[0]["props"]
check("explanation records the denominator",
      explanation_props["candidate_edges"] == 100 and explanation_props["kept_edges"] == 3)
check("explanation records sparsity", abs(explanation_props["sparsity"] - 0.97) < 1e-9)
check("explainer hyperparameters are serialised",
      isinstance(explanation_props["hyperparameters"], str))
check("a prediction without an explanation is skipped",
      writer(FakeConn()).write_explanation(
          Prediction("a", "b", "Gene", "Term", 0.5, "m", "1")) is None)

# --- annotation provenance --------------------------------------------------

class FakeAnnotation:
    key = "UniProtKB:A|GO:0006281|IDA|PMID:111"
    entity = "UniProtKB:A"
    symbol = "GENEA"
    go_id = "GO:0006281"
    evidence = "IDA"
    evidence_class = "experimental"
    references = ("PMID:111",)
    is_observation = True


conn = FakeConn()
w = writer(conn)
w.write_annotation(FakeAnnotation())
q_ = conn.queries()[-1]
params = conn.rows("MERGE (a:Annotation")[0]
check("an annotation node carries its evidence code",
      params["props"]["evidence"] == "IDA"
      and params["props"]["evidence_class"] == "experimental")
check("annotation references are kept as a list",
      params["props"]["references"] == ["PMID:111"])
check("the annotation key is a parameter", params["key"] == FakeAnnotation.key
      and FakeAnnotation.key not in q_)

conn = FakeConn()
w = writer(conn)
w.write_derivation("child_key", "annotation", "parent_key")
check("a resolved derivation joins two annotations",
      "MERGE (a)-[:DERIVED_FROM]->(b)" in conn.queries()[-1])

conn = FakeConn()
w = writer(conn)
w.write_derivation("child_key", "family", "PANTHER:PTHR1")
q_ = conn.queries()[-1]
params = conn.rows("ProvenanceStub")[0]
check("an unresolved derivation points at a visible stub",
      "MERGE (s:ProvenanceStub" in q_ and params["kind"] == "family")
check("the stub records what kind of dead end it was",
      params["target"] == "PANTHER:PTHR1")

# A mixed batch splits by kind: a resolved derivation and a dead end are
# different statements, and the dead end must not become an absence.
conn = FakeConn()
writer(conn).write_derivations([
    ("a", "annotation", "b"),
    ("c", "family", "PANTHER:PTHR1"),
    ("d", "unresolvable", "?"),
])
check("resolved and stub derivations are batched apart",
      len(conn.rows("MERGE (a)-[:DERIVED_FROM]->(b)")) == 1
      and len(conn.rows("ProvenanceStub")) == 2)

# --- full package ---------------------------------------------------------

conn = FakeConn()
counts = write_package(
    conn,
    [make_prediction([ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.7)])],
    node_labels=LABELS, rel_types=RELS, key_properties=KEYS,
    node_properties={("Gene", "ENSG001"): {"symbol": "BRCA1"}},
    context_edges=[("INTERACTS_WITH", "Gene", "ENSG001", "Gene", "ENSG002", {"score": 0.9})],
    manifest={"snapshot": "gene_go_2026_12"},
)
qs = conn.queries()
first_node = next(i for i, s in enumerate(qs) if "MERGE (n:" in s)
first_context = next(i for i, s in enumerate(qs) if "MERGE (a)-[r:" in s)
first_pred = next(i for i, s in enumerate(qs) if "MERGE (pred:Prediction" in s)
check("constraints are declared first", "CREATE CONSTRAINT" in qs[0])
check("entities precede the edges that MATCH them", first_node < first_context)
check("entities precede the predictions", first_node < first_pred)
check("counts are reported",
      counts == {"nodes": 3, "reified_edges": 1, "predictions": 1, "explanations": 1},
      str(counts))
check("the manifest records the snapshot",
      any("MERGE (m:PackageManifest" in s for s in qs))

# One transaction per package: Relate commits each statement on its own
# otherwise, which for a package of any size costs more than the writing.
tx = FakeTxConn()
write_package(tx, [make_prediction([ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.7)])],
              node_labels=LABELS, rel_types=RELS, key_properties=KEYS)
check("the package is written in one transaction", tx.events == ["begin", "commit"],
      str(tx.events))
first_write = next(i for i, (q_, _) in enumerate(tx.calls) if "MERGE (n:" in q_)
check("constraints are declared before the transaction opens",
      all("CREATE CONSTRAINT" in q_ for q_, _ in tx.calls[:first_write]))


class FailingConn(FakeTxConn):
    def execute(self, query, params=None):
        super().execute(query, params)
        if "MERGE (pred:Prediction" in " ".join(query.split()):
            raise RuntimeError("store full")


failing = FailingConn()
try:
    write_package(failing, [make_prediction()], node_labels=LABELS,
                  rel_types=RELS, key_properties=KEYS)
    check("a failed write propagates", False, "no error raised")
except RuntimeError:
    check("a failed write propagates", True)
check("a failed package is rolled back, not half-committed",
      failing.events == ["begin", "rollback"], str(failing.events))

# A connection without transactions must still write.
check("a driver with no transactions is not refused",
      write_package(FakeConn(), [make_prediction()], node_labels=LABELS,
                    rel_types=RELS, key_properties=KEYS)["predictions"] == 1)

# Values must never be interpolated into query text.
conn = FakeConn()
nasty = "ENSG'001` OR 1=1 //"
write_package(
    conn, [make_prediction(src_key=nasty)],
    node_labels=LABELS, rel_types=RELS, key_properties=KEYS,
)
check("values never reach the query string",
      all(nasty not in s for s in conn.queries()))
check("the value is present as a parameter",
      any(nasty in json.dumps(params, default=str) for _, params in conn.calls))

# --- layering more evidence ---------------------------------------------------

check("a method becomes a stable id token", method_slug("vantagego:gnn") == "vantagego_gnn")
check("an empty method still yields a token", method_slug("") == "unknown")
check("different methods give different tokens",
      method_slug("zero_shot_logit_parts:v4") != method_slug("literature"))

# Two explanations on one prediction must not overwrite each other.
conn = FakeConn()
base = make_prediction([ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.7)])
other = make_prediction([ev("ENSG001", "INTERACTS_WITH", "ENSG002", 0.7)])
other.explanation.method = "literature"
w = writer(conn)
first = w.write_explanation(base)
second = w.write_explanation(other)
check("a second method gets its own explanation node", first != second,
      f"{first} vs {second}")
check("both hang off the same prediction", base.id == other.id)
check("the method is visible in the id",
      "literature" in second and "gnnexplainer" not in second, second)

conn = FakeConn()
counts = add_evidence_source(
    conn, [base], source="biogrid",
    node_labels=LABELS, rel_types=RELS, key_properties=KEYS,
    context_edges=[("INTERACTS_WITH", "Gene", "ENSG001", "Gene", "ENSG002", {})],
    manifest={"release": "4.4.226"},
)
qs = conn.queries()
check("a layer declares its constraints too",
      any("CREATE CONSTRAINT" in x for x in qs))
check("a layer merges the prediction rather than duplicating it",
      any("MERGE (pred:Prediction {id: row.id})" in x for x in qs))
check("a layer records itself as its own manifest node",
      any("MERGE (m:PackageManifest {id: $id})" in x for x in qs))
manifest_params = next(pr for q_, pr in conn.calls if "PackageManifest" in q_)[1]     if False else next(pr for q_, pr in conn.calls if "PackageManifest" in q_)
check("the manifest is keyed by source, not a fixed id",
      manifest_params["id"] == "biogrid"
      and manifest_params["props"]["layer"] == "biogrid")
check("layer counts are reported", counts["source"] == "biogrid"
      and counts["predictions"] == 1)

# --- literature ------------------------------------------------------------------

FINDING = {
    "status": "strong_candidates",
    "summary": "2 candidate paper(s) name both.",
    "hit_count": 7,
    "query": '("BRCA1") AND ("DNA repair")',
    "papers": [
        {"reference": "PMID:111", "pmid": "111", "title": "BRCA1 in DNA repair",
         "journal": "Nature", "year": "2019", "cited_by": 42, "open_access": True},
        {"reference": "PMID:222", "pmid": "222", "title": "Another",
         "journal": "Cell", "year": "2020", "cited_by": 3, "open_access": False},
    ],
}
conn = FakeConn()
result = write_literature(
    conn, {f"{base.src_key}\x1f{base.dst_key}": FINDING}, [base],
)
qs = conn.queries()
check("papers become their own nodes", len(conn.rows("MERGE (p:Paper")) == 2)
check("a paper carries its bibliographic fields",
      conn.rows("MERGE (p:Paper")[0]["props"]["journal"] == "Nature")
check("the link is a candidate, not a confirmation",
      any("MERGE (pred)-[c:LITERATURE_CANDIDATE]->(paper)" in x for x in qs))
check("the candidate edge carries the tier and rank",
      conn.rows("LITERATURE_CANDIDATE")[0]["tier"] == "strong_candidates"
      and [r["rank"] for r in conn.rows("LITERATURE_CANDIDATE")] == [1, 2])
check("the status lands on the prediction",
      conn.rows("SET pred += row.props")[0]["props"]["flag_literature_status"]
      == "strong_candidates")
check("the hit count and query are kept for audit",
      conn.rows("SET pred += row.props")[0]["props"]["flag_literature_hits"] == 7)
check("counts are reported", result == {"source": "literature", "papers": 2,
                                        "candidate_edges": 2})

# "nothing found" must be recorded, or it looks like "never checked".
conn = FakeConn()
write_literature(conn, {f"{base.src_key}\x1f{base.dst_key}":
                        {"status": "nothing_found", "hit_count": 0, "papers": []}},
                 [base])
check("an empty result still sets the status",
      conn.rows("SET pred += row.props")[0]["props"]["flag_literature_status"]
      == "nothing_found")
check("an empty result creates no papers",
      not any("MERGE (p:Paper" in x for x in conn.queries()))

conn = FakeConn()
write_literature(conn, {}, [base])
check("a prediction with no finding is skipped",
      not any("SET pred += row.props" in x for x in conn.queries()))

# --- property cleaning ------------------------------------------------------

cleaned = _clean({
    "s": "x", "i": 1, "f": 1.5, "b": True, "none": None,
    "list": ["a", "b"], "mixed": [{"a": 1}], "nested": {"a": {"b": 1}},
})
check("scalars pass through", cleaned["s"] == "x" and cleaned["i"] == 1)
check("None is dropped", "none" not in cleaned)
check("scalar lists survive", cleaned["list"] == ["a", "b"])
check("non-scalar lists become JSON", isinstance(cleaned["mixed"], str))
check("nested maps become JSON", json.loads(cleaned["nested"]) == {"a": {"b": 1}})

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
