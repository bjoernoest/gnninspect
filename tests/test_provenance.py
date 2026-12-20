"""Tests for the GAF parser and provenance collapse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction_evidence.gaf import (
    Annotation, evidence_class, parse, parse_line,
)
from prediction_evidence.provenance import (
    MAX_DEPTH, ProvenanceIndex, provenance_flags,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def gaf_line(db="UniProtKB", oid="P38398", symbol="BRCA1", qualifier="",
             go_id="GO:0006281", reference="PMID:111", evidence="IDA",
             with_from="", aspect="P", name="Breast cancer 1",
             synonym="BRCAI|ENSG00000012048", otype="protein",
             taxon="taxon:9606", date="20200101", assigned_by="UniProt"):
    return "\t".join([db, oid, symbol, qualifier, go_id, reference, evidence,
                      with_from, aspect, name, synonym, otype, taxon, date,
                      assigned_by, "", ""])


def ann(**kw):
    return parse_line(gaf_line(**kw))


# --- parsing ---------------------------------------------------------------

a = ann()
check("a GAF row parses", a is not None and a.symbol == "BRCA1")
check("columns map to the right fields",
      a.go_id == "GO:0006281" and a.evidence == "IDA" and a.aspect == "P"
      and a.assigned_by == "UniProt")
check("the entity is db-qualified", a.entity == "UniProtKB:P38398")
check("synonyms are split on the pipe", a.synonyms == ("BRCAI", "ENSG00000012048"))
check("a gene is findable by every identifier",
      set(a.identifiers()) >= {"UniProtKB:P38398", "P38398", "BRCA1",
                               "ENSG00000012048"})

check("comment lines are skipped", parse_line("!gaf-version: 2.2") is None)
check("blank lines are skipped", parse_line("") is None)
check("short rows are skipped", parse_line("a\tb\tc") is None)
check("a row with no GO id is skipped", ann(go_id="") is None)
check("a dash means empty", ann(with_from="-").with_from == ())

check("With/From splits on both separators",
      ann(with_from="UniProtKB:Q1|UniProtKB:Q2,UniProtKB:Q3").with_from
      == ("UniProtKB:Q1", "UniProtKB:Q2", "UniProtKB:Q3"))

check("PMIDs are extracted",
      ann(reference="PMID:123|GO_REF:0000107").pmids == ("PMID:123",))
check("GO_REFs are extracted",
      ann(reference="PMID:123|GO_REF:0000107").go_refs == ("GO_REF:0000107",))
check("a non-PMID reference is not a PMID",
      ann(reference="DOI:10.1/x").pmids == ())

check("NOT annotations are detected", ann(qualifier="NOT|involved_in").negated)
rows = list(parse([gaf_line(qualifier="NOT"), gaf_line()]))
check("negated rows are dropped by default", len(rows) == 1)
check("negated rows can be kept",
      len(list(parse([gaf_line(qualifier="NOT")], include_negated=True))) == 1)
check("aspects filter",
      len(list(parse([gaf_line(aspect="P"), gaf_line(aspect="F")], aspects={"P"}))) == 1)

# --- evidence classification -----------------------------------------------

check("IDA is experimental", evidence_class("IDA") == "experimental")
check("HTP is high throughput", evidence_class("HTP") == "high_throughput")
check("ISS is derived", evidence_class("ISS") == "derived")
check("IBA is phylogenetic", evidence_class("IBA") == "phylogenetic")
check("TAS is an author statement", evidence_class("TAS") == "author")
check("IC is curator reasoning", evidence_class("IC") == "curator")
check("IEA is electronic", evidence_class("IEA") == "electronic")
check("ND is no data", evidence_class("ND") == "no_data")
check("an unknown code is not silently experimental",
      evidence_class("XYZ") == "unknown")
check("case is ignored", evidence_class("ida") == "experimental")

check("experimental codes are observations", ann(evidence="IDA").is_observation)
check("high-throughput codes are observations", ann(evidence="HDA").is_observation)
check("ISS is not an observation", not ann(evidence="ISS").is_observation)
check("derived codes inherit their support", ann(evidence="ISS").inherits_support)
check("IEA inherits its support", ann(evidence="IEA").inherits_support)
check("IDA does not inherit support", not ann(evidence="IDA").inherits_support)

# --- the collapse ----------------------------------------------------------

# One experiment on gene A; genes B and C inferred from A by similarity.
A = ann(oid="A", symbol="GENEA", evidence="IDA", reference="PMID:111")
B = ann(oid="B", symbol="GENEB", evidence="ISS", reference="GO_REF:0000024",
        with_from="UniProtKB:A")
C = ann(oid="C", symbol="GENEC", evidence="ISS", reference="GO_REF:0000024",
        with_from="UniProtKB:B")
index = ProvenanceIndex([A, B, C])

prov = index.resolve([A, B, C])
check("three annotations collapse to one publication",
      prov.independent_primary_sources == 1, str(prov.sources))
check("the publication is named", prov.primary_publications == ["PMID:111"])
check("the collapse ratio exposes the inflation", prov.collapse_ratio == 3.0)
check("every annotation is counted", prov.annotations == 3)
check("classes are broken down",
      prov.classes["experimental"] == 1 and prov.classes["derived"] == 2)

# Two genuinely independent experiments.
D = ann(oid="D", symbol="GENED", evidence="IMP", reference="PMID:222")
independent = ProvenanceIndex([A, D]).resolve([A, D])
check("independent experiments stay separate",
      independent.independent_primary_sources == 2)
check("no inflation means a ratio of one", independent.collapse_ratio == 1.0)

# --- chains that go nowhere -------------------------------------------------

orphan = ann(oid="E", evidence="ISS", with_from="UniProtKB:NOTINFILE")
prov = ProvenanceIndex([orphan]).resolve([orphan])
check("an unresolvable source is counted, not invented",
      prov.unresolved == 1 and prov.independent_primary_sources == 0)

family = ann(oid="F", evidence="IBA", with_from="PANTHER:PTHR13763")
prov = ProvenanceIndex([family]).resolve([family])
check("a family inference is not a publication",
      prov.independent_primary_sources == 0
      and prov.sources["PANTHER:PTHR13763"].kind == "family")

automated = ann(oid="G", evidence="IEA", reference="GO_REF:0000107", with_from="")
prov = ProvenanceIndex([automated]).resolve([automated])
check("an IEA with a GO_REF resolves to an automated pipeline",
      prov.sources["GO_REF:0000107"].kind == "automated"
      and prov.independent_primary_sources == 0)

asserted = ann(oid="H", evidence="TAS", reference="PMID:333")
prov = ProvenanceIndex([asserted]).resolve([asserted])
check("an author statement is an assertion, not primary data",
      prov.sources["PMID:333"].kind == "assertion"
      and prov.independent_primary_sources == 0)

experiment_no_ref = ann(oid="I", evidence="IDA", reference="-")
prov = ProvenanceIndex([experiment_no_ref]).resolve([experiment_no_ref])
check("an experiment without a citation still counts once",
      prov.independent_primary_sources == 1)

nd = ann(oid="J", evidence="ND", reference="GO_REF:0000015")
check("ND contributes nothing",
      ProvenanceIndex([nd]).resolve([nd]).independent_primary_sources == 0)

# --- cycles and depth -------------------------------------------------------

X = ann(oid="X", evidence="ISS", with_from="UniProtKB:Y")
Y = ann(oid="Y", evidence="ISS", with_from="UniProtKB:X")
prov = ProvenanceIndex([X, Y]).resolve([X, Y])
check("a derivation cycle terminates", prov.cycles >= 1)
check("a cycle yields no phantom source", prov.independent_primary_sources == 0)

chain = []
for i in range(MAX_DEPTH + 4):
    chain.append(ann(oid=f"C{i}", evidence="ISS", with_from=f"UniProtKB:C{i+1}"))
chain.append(ann(oid=f"C{MAX_DEPTH + 4}", evidence="IDA", reference="PMID:999"))
prov = ProvenanceIndex(chain).resolve([chain[0]])
check("an over-long chain is truncated, not followed forever",
      prov.truncated >= 1, f"truncated={prov.truncated}")

# --- the derivation graph ---------------------------------------------------

edges = ProvenanceIndex([A, B, C, family]).derivation_edges()
kinds = {kind for _, kind, _ in edges}
check("only inheriting annotations get edges", len(edges) == 3, str(len(edges)))
check("resolved and family sources are distinguished",
      kinds == {"annotation", "family"}, str(kinds))
check("an edge points at the source annotation key",
      any(target == A.key for _, kind, target in edges if kind == "annotation"))
check("an observation has no derivation edge",
      all(src != A.key for src, _, _ in edges))

# --- lookup -----------------------------------------------------------------

index = ProvenanceIndex([A, B, C])
check("a gene resolves by symbol", index.entities("GENEA") == {"UniProtKB:A"})
check("a gene resolves by bare accession", index.entities("A") == {"UniProtKB:A"})
check("a gene resolves by synonym",
      index.entities("ENSG00000012048") >= {"UniProtKB:A"})
check("an unknown identifier resolves to nothing", index.entities("NOPE") == set())
check("annotations are found by gene and term",
      [x.key for x in index.for_gene_term("GENEA", "GO:0006281")] == [A.key])
check("the wrong term finds nothing",
      index.for_gene_term("GENEA", "GO:9999999") == [])

# --- stage-4 flags -----------------------------------------------------------

flags = provenance_flags(index, [("GENEA", "GO:0006281"), ("GENEB", "GO:0006281"),
                                 ("GENEC", "GO:0006281")])
check("the flag reports independent sources",
      flags["independent_primary_sources"] == 1)
check("the flag reports the collapse ratio",
      flags["provenance_collapse_ratio"] == 3.0)
check("the flag reports the class breakdown",
      flags["provenance_classes"]["derived"] == 2)
check("the flag names the publications",
      flags["primary_publications"] == ["PMID:111"])

empty = provenance_flags(index, [("UNKNOWN", "GO:0006281")])
check("no supporting annotations gives zeros, not an error",
      empty["supporting_annotations"] == 0
      and empty["independent_primary_sources"] == 0
      and empty["provenance_collapse_ratio"] is None)

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
