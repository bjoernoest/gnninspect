"""Tests for the citation verifier, against a fake evidence store."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnninspect.agent.verify_citations import CITATION, Verifier, _is_claim
from gnninspect.agent.queries import ALL, DEFAULTS

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


class FakeStore:
    """A package holding one prediction, two genes, a term and one edge."""

    PRED = "p_1a2b3c4d5e6f7a8b"
    EDGE = "ENSG001|INTERACTS_WITH|ENSG002"

    def __init__(self):
        self.queries = []

    def execute(self, query, params=None):
        params = params or {}
        self.queries.append((" ".join(query.split()), params))
        q = " ".join(query.split())

        if "MATCH (p:Prediction {id: $id}) RETURN p.id" in q:
            return [{"id": params["id"]}] if params["id"] == self.PRED else []
        if "MATCH (e:Edge {key: $key}) RETURN e.key" in q:
            return [{"key": params["key"]}] if params["key"] == self.EDGE else []
        if "RETURN $key AS key" in q:
            known = {"ENSG001", "ENSG002", "GO:0006281"}
            if "`Gene`" in q and params["key"] in {"ENSG001", "ENSG002"}:
                return [{"key": params["key"]}]
            if "`Term`" in q and params["key"] in {"GO:0006281"}:
                return [{"key": params["key"]}]
            return []
        if "OPTIONAL MATCH (p)-[:EXPLAINED_BY]" in q:
            if params["id"] != self.PRED:
                return []
            return [{"score": 0.91, "hub_concentration": 0.42,
                     "fidelity": 0.73, "sparsity": 0.97}]
        if "[ev:EVIDENCE]->(e:Edge {key: $key})" in q:
            return [{"weight": 0.83}] if params["key"] == self.EDGE else []
        return []


KEYS = {"Gene": "ensembl_id", "Term": "go_id"}
P, E = FakeStore.PRED, FakeStore.EDGE


def verify(text, store=None):
    return Verifier(store or FakeStore(), KEYS).verify(text)


# --- citation parsing -----------------------------------------------------

found = CITATION.findall(f"see [pred:{P}] and [node:ENSG001] and [edge:{E}]")
check("all three citation kinds parse",
      found == [("pred", P), ("node", "ENSG001"), ("edge", E)], str(found))
check("an empty citation is not matched", CITATION.findall("[node:]") == [])
check("unknown kinds are ignored", CITATION.findall("[gene:ENSG001]") == [])

# --- resolution -----------------------------------------------------------

r = verify(f"The model scores this pair at 0.91 [pred:{P}], involving [node:ENSG001].")
check("resolvable citations pass", r.ok, r.render())
check("citations are counted", r.citations == 2)

r = verify("A prediction [pred:p_doesnotexist9999] with score 0.5.")
check("an unknown prediction id fails", not r.ok)
check("the unresolved id is named", r.unresolved == [("pred", "p_doesnotexist9999")])

r = verify("The gene [node:ENSG999] has 3 partners.")
check("an unknown node key fails", not r.ok and r.unresolved[0][1] == "ENSG999")

r = verify("Support came through [edge:ENSG001|FAKE_REL|ENSG002] with weight 0.4.")
check("an unknown edge key fails", not r.ok)

r = verify(f"Term [node:GO:0006281] is cited, and so is gene [node:ENSG002].")
check("node keys resolve across labels", r.ok, r.render())

store = FakeStore()
Verifier(store, KEYS).verify(f"[pred:{P}] [pred:{P}] [pred:{P}]")
pred_lookups = [q for q, _ in store.queries if "RETURN p.id" in q]
check("resolution is cached", len(pred_lookups) == 1, str(len(pred_lookups)))

# --- numeric agreement ----------------------------------------------------

r = verify(f"The model gives a score of 0.91 [pred:{P}].")
check("a correct score passes", r.ok, r.render())

r = verify(f"The model gives a score of 0.97 [pred:{P}].")
check("an invented score fails", not r.ok, r.render())
check("the mismatch reports both values",
      r.numeric_mismatches[0]["quoted"] == 0.97
      and r.numeric_mismatches[0]["stored"] == 0.91)

r = verify(f"Hub concentration 0.42 and fidelity 0.73 [pred:{P}].")
check("several fields verify at once", r.ok, r.render())

r = verify(f"Hub concentration is 0.9 [pred:{P}].")
check("a wrong hub concentration fails", not r.ok)

r = verify(f"The strongest edge carried weight 0.83 [edge:{E}].")
check("an edge weight verifies", r.ok, r.render())

r = verify(f"The strongest edge carried weight 0.99 [edge:{E}].")
check("a wrong edge weight fails", not r.ok)

r = verify("Three partners already carry the term [node:ENSG001].")
check("numbers with no matching stored field are left alone", r.ok, r.render())

r = verify("Scores reached 0.91 in this batch.")
check("an uncited number is a claim warning, not a mismatch",
      r.numeric_mismatches == [] and len(r.uncited_claims) == 1)

# --- claim detection ------------------------------------------------------

check("a heading is not a claim", not _is_claim("## Prediction p_1a2b"))
check("a note is exempt", not _is_claim("Note: scores are not calibrated."))
check("a quote is exempt", not _is_claim("> 0.91 was the score"))
check("prose with an accession is a claim", _is_claim("ENSG00000012048 looks plausible"))
check("prose with a number is a claim", _is_claim("Three partners carry it"))
check("bare commentary is not a claim",
      not _is_claim("This looks like a reasonable hypothesis to follow up."))

r = verify(
    "## Verdict\n\n"
    f"Worth checking [pred:{P}].\n\n"
    "Note: weights are not calibrated.\n\n"
    "Two interaction partners already carry GO:0006281.\n"
)
check("only the uncited claim paragraph is flagged",
      len(r.uncited_claims) == 1 and "Two interaction partners" in r.uncited_claims[0],
      str(r.uncited_claims))

# --- causal language ------------------------------------------------------

r = verify(f"This proves the gene is responsible for DNA repair [pred:{P}].")
words = {w for w, _ in r.causal_language}
check("causal language is flagged", {"proves", "is responsible for"} <= words, str(words))
check("causal language is a warning, not a hard failure", r.ok)

r = verify(f"The explanation rests on two interactions [pred:{P}].")
check("permitted phrasing is not flagged", r.causal_language == [])

# --- report ---------------------------------------------------------------

r = verify(f"Score of 0.5 [pred:{P}] and [node:NOPE].")
check("hard failures are counted", r.hard_failures == 2, str(r.hard_failures))
rendered = r.render()
check("the report names each problem",
      "unresolved node: NOPE" in rendered and "score quoted as 0.5" in rendered,
      rendered)
check("a clean report says OK", verify(f"Fine [pred:{P}].").render().endswith("OK"))

# --- query cookbook -------------------------------------------------------

check("every named query is non-empty", all(q.strip() for q in ALL.values()))
check("defaults only name real queries", set(DEFAULTS) <= set(ALL))
placeholders = {
    name: {p for p in ("$limit", "$max_hub", "$id") if p in q}
    for name, q in ALL.items()
}
check("triage exposes its thresholds as parameters",
      {"$limit", "$max_hub"} <= placeholders["triage"])
check("per-prediction queries take an id",
      "$id" in placeholders["evidence"] and "$id" in placeholders["explanation_quality"])
check("defaults cover every parameter of the queries they name",
      all("$" + key in ALL[name] for name, params in DEFAULTS.items() for key in params))

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
