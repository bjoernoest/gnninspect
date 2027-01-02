"""Tests for the feedback store and the scientist-facing brief."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.brief import (
    disconfirmers, interpret_flags, missing_checks, render_brief,
)
from gnninspect.feedback import (
    FeedbackStore, INFORMATIVE, Verdict, VERDICTS, pair_key, split_pair,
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
    def __init__(self, rows=None):
        self.calls = []
        self.rows = rows or {}

    def execute(self, query, params=None):
        q = " ".join(query.split())
        self.calls.append((q, params or {}))
        for fragment, rows in self.rows.items():
            if fragment in q:
                return rows
        return []


# --- pair identity --------------------------------------------------------

k = pair_key("ENSG001", "GO:0006281")
check("pair key round-trips", split_pair(k) == ("ENSG001", "GO:0006281"))
check("pair key ignores the model",
      pair_key("ENSG001", "GO:1") == pair_key("ENSG001", "GO:1"))
check("pair key separates gene and term unambiguously",
      pair_key("A|B", "C") != pair_key("A", "B|C"))

# --- verdict validation ---------------------------------------------------

v = Verdict("ENSG001", "GO:0006281", "queued", by="A. Scientist")
check("a valid verdict is accepted", v.verdict == "queued")
check("a timestamp is stamped automatically", v.at.startswith("20"))
check("the verdict carries its pair key", v.pair_key == k)

expect_raises("an unknown verdict is refused",
              lambda: Verdict("a", "b", "maybe", by="x"), "unknown verdict")
expect_raises("a verdict needs an author",
              lambda: Verdict("a", "b", "queued", by="  "), "needs an author")
expect_raises("already_known needs a reference",
              lambda: Verdict("a", "b", "already_known", by="x"), "needs a reference")
expect_raises("a malformed reference is refused",
              lambda: Verdict("a", "b", "already_known", by="x", reference="doi:10.1/x"),
              "not a PMID")
check("a PMID reference is accepted",
      Verdict("a", "b", "already_known", by="x", reference="PMID:12345678").reference
      == "PMID:12345678")
check("a bare numeric PMID is accepted",
      Verdict("a", "b", "already_known", by="x", reference="12345678").verdict
      == "already_known")

check("informative verdicts are the ones about the model",
      INFORMATIVE == {"confirmed", "refuted", "already_known"})
check("confirmed is informative", Verdict("a", "b", "confirmed", by="x").informative)
check("not_testable is not informative",
      not Verdict("a", "b", "not_testable", by="x").informative)
check("every verdict has a description", set(VERDICTS) >= INFORMATIVE)

# --- store ----------------------------------------------------------------

conn = FakeConn()
store = FeedbackStore(conn)
store.create_schema()
check("the candidate constraint is declared",
      any("CREATE CONSTRAINT candidate_pair" in q for q, _ in conn.calls))

conn = FakeConn()
FeedbackStore(conn).record(
    Verdict("ENSG001", "GO:0006281", "refuted", by="A. Scientist",
            note="no change in the reporter assay", model="runs/v1")
)
q, params = conn.calls[-1]
check("a verdict is appended, not overwritten",
      "CREATE (v:Verdict" in q and "MERGE (c:Candidate" in q)
check("the verdict records who, when and which run",
      params["by"] == "A. Scientist" and params["model"] == "runs/v1"
      and params["at"].startswith("20"))
check("values travel as parameters", params["pair_key"] == k and k not in q)

conn = FakeConn({"HAS_VERDICT]->(v:Verdict) RETURN v.verdict": [
    {"verdict": "queued", "by": "A", "at": "2026-11-02T10:00:00+00:00",
     "note": "", "reference": "", "model": "runs/v1"},
    {"verdict": "refuted", "by": "A", "at": "2026-12-01T10:00:00+00:00",
     "note": "no signal", "reference": "", "model": "runs/v1"},
]})
history = FeedbackStore(conn).history("ENSG001", "GO:0006281")
check("history returns every verdict in order",
      [h["verdict"] for h in history] == ["queued", "refuted"])

conn = FakeConn({"RETURN DISTINCT c.pair_key": [{"pair_key": k}]})
check("settled pairs are reported", FeedbackStore(conn).settled() == {k})
check("settled filters on informative verdicts only",
      conn.calls[-1][1]["verdicts"] == sorted(INFORMATIVE))

conn = FakeConn({"IN ['confirmed', 'refuted']": [
    {"src_key": "ENSG001", "dst_key": "GO:1", "verdict": "confirmed", "at": "2026-12-01"},
]})
labels = FeedbackStore(conn).labels()
check("labels return the evaluation set this work generates",
      labels[0]["verdict"] == "confirmed" and labels[0]["src_key"] == "ENSG001")

# --- flag interpretation --------------------------------------------------

reading = interpret_flags({
    "flag_hub_concentration": 0.82,
    "flag_support_is_circular": True,
    "flag_experimental_neighbours": 0,
})
check("a dominant hub is a caution",
      any("single highly connected gene" in s for s in reading["caution"]))
check("the hub share is stated as a percentage",
      any("82%" in s for s in reading["caution"]), str(reading["caution"]))
check("circular support is a caution",
      any("restating its own input" in s for s in reading["caution"]))
check("no experimental neighbours is a caution",
      any("itself inferred" in s for s in reading["caution"]))
check("nothing lands in 'why' when every check fires", reading["why"] == [])

reading = interpret_flags({
    "flag_hub_concentration": 0.3,
    "flag_experimental_neighbours": 2,
    "flag_neighbours_with_term": 3,
})
check("spread support is a reason in favour",
      any("spread across several routes" in s for s in reading["why"]))
check("experimental partners are a reason in favour",
      any("2 interaction partners already carry" in s for s in reading["why"]),
      str(reading["why"]))
check("good flags produce no cautions", reading["caution"] == [])

check("singular and plural are handled",
      any("1 interaction partner already carries this term with experimental"
          in s for s in interpret_flags({"flag_experimental_neighbours": 1})["why"]))
check("absent flags contribute nothing", interpret_flags({}) == {"why": [], "caution": []})
check("a flag of the wrong type is skipped, not fatal",
      interpret_flags({"flag_hub_concentration": "high"})["why"] == [])

# --- provenance prose -----------------------------------------------------

prov = interpret_flags({"flag_independent_primary_sources": 3})
check("several independent results is a reason in favour",
      any("3 independent published results" in x for x in prov["why"]), str(prov))

prov = interpret_flags({"flag_independent_primary_sources": 1,
                        "flag_provenance_collapse_ratio": 5.0})
check("a single underlying result is a caution",
      any("single published result" in x for x in prov["caution"]))
check("the inflation factor is stated",
      any("5-fold" in x for x in prov["caution"]), str(prov["caution"]))

prov = interpret_flags({"flag_independent_primary_sources": 0})
check("no primary result at all is a caution",
      any("None of the surrounding annotations" in x for x in prov["caution"]))

check("thin provenance suggests what to look for",
      any("second, independent experimental report" in s
          for s in disconfirmers({"flag_independent_primary_sources": 1})))

# --- disconfirmers --------------------------------------------------------

d = disconfirmers({"flag_experimental_neighbours": 0, "flag_hub_concentration": 0.9,
                   "flag_support_is_circular": True})
check("each weakness yields something to look for", len(d) == 4, str(len(d)))
check("publication is always a disconfirmer",
      any("curation task" in s for s in disconfirmers({})))

# --- the brief ------------------------------------------------------------

brief = render_brief(
    {"gene_label": "BRCA1", "term_label": "DNA repair", "dst_key": "GO:0006281",
     "score": 0.913, "model": "runs/v1", "rank": 3,
     "flag_hub_concentration": 0.42, "flag_experimental_neighbours": 1,
     "flag_support_is_circular": False, "flag_neighbours_with_term": 2,
     "flag_ancestor_already_annotated": False,
     "flag_survives_without_graph": False},
    evidence=[
        {"source": "BRCA1", "rel_type": "INTERACTS_WITH", "target": "BARD1", "weight": 0.83},
        {"source": "BARD1", "rel_type": "ANNOTATED_TO", "target": "DNA repair", "weight": 0.61},
    ],
    quality={"kept_edges": 3, "candidate_edges": 2800, "fidelity": None},
    history=[{"verdict": "queued", "by": "A. Scientist", "at": "2026-11-02T10:00:00",
              "note": "assay booked"}],
)
check("the brief leads with the claim", brief.startswith("# BRCA1 → DNA repair (GO:0006281)"))
check("the score is rounded for reading", "model score 0.91" in brief)
check("evidence is listed with real names", "BRCA1 –INTERACTS_WITH→ BARD1" in brief)
check("the denominator is shown", "kept 3 of 2800 candidate links" in brief)
check("missing fidelity is stated, not hidden",
      "fidelity was not computed for this run" in brief)
check("history is rendered with dates", "2026-11-02: **queued**" in brief)
check("the unchecked literature step is called out",
      "Run the literature step before sending" in brief)
check("the brief ends with the hypothesis caveat", "is a hypothesis" in brief)
check("no caution section when nothing fires", "## Treat with caution" not in brief)

# A package from a model with no ontology and no curated neighbourhood carries
# none of the optional flags. Omitting them silently reads as a clean bill.
bare = render_brief({"src_key": "a", "dst_key": "b", "score": 0.7,
                     "flag_hub_concentration": 0.2})
check("checks that did not run are named, not omitted",
      "Not checked here" in bare
      and "whether neighbours already carry the predicted label" in bare, bare)
check("their absence is not presented as a pass",
      "absence is not a pass" in bare)
check("a package carrying every check says nothing about absent ones",
      "Not checked here" not in brief)
check("missing_checks lists exactly the absent ones",
      missing_checks({"flag_support_is_circular": False,
                      "flag_neighbours_with_term": None}) ==
      ["whether neighbours already carry the predicted label",
       "whether something broader is already recorded",
       "whether the model gives the same answer without the graph"])
check("an answer that survives without the graph is a caution",
      "the same answer without the graph" in render_brief(
          {"src_key": "A", "dst_key": "B", "score": 0.9,
           "flag_survives_without_graph": True}))
check("the links that could matter are counted in the brief",
      "only 113 of those could influence the answer" in render_brief(
          {"src_key": "A", "dst_key": "B", "score": 0.9},
          quality={"kept_edges": 113, "candidate_edges": 450,
                   "reachable_edges": 113}))

weak = render_brief({"src_key": "ENSG002", "dst_key": "GO:9", "score": 0.52,
                     "flag_support_is_circular": True,
                     "flag_ancestor_already_annotated": True})
check("a weak prediction says so plainly",
      "No supporting pattern survived the checks" in weak)
check("cautions appear for a weak prediction", "## Treat with caution" in weak)
check("keys stand in when labels are missing", weak.startswith("# ENSG002 → GO:9"))

lit = render_brief({"src_key": "A", "dst_key": "B", "score": 0.8},
                   literature={"status": "reported",
                               "summary": "Reported in two papers, not yet annotated.",
                               "references": ["PMID:12345678"]})
check("literature findings are rendered",
      "Reported in two papers" in lit and "PMID:12345678" in lit)

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
