# Annotation provenance

```bash
python -m gnn_pipeline.package --snapshot export/gene_go_2026_12 \
    --explanations runs/v1/explanations.json \
    --gaf goa_human.gaf.gz --out evidence/v1.rl
```

`--gaf` adds `independent_primary_sources` to every prediction and writes the
`DERIVED_FROM` graph into the package.

## The question it answers

Three annotations can look like three pieces of support and be one. The GAF
says so in a column almost nobody reads:

| column | what it carries |
| --- | --- |
| DB:Reference | PMIDs and GO_REFs backing the annotation |
| Evidence Code | whether this is observation, inference or assertion |
| **With/From** | for ISS, ISO, ISA, ISM, IBA — **what the inference came from** |

An ISS annotation on gene B names its source in With/From. That source may
itself be an ISS. Following the chain to the observations at the end is the
whole job.

## What counts as a source

| kind | codes | counts as primary? |
| --- | --- | --- |
| observation | IDA, IMP, IPI, IGI, IEP, EXP, HTP, HDA, HMP, HGI, HEP | **yes** |
| derived | ISS, ISO, ISA, ISM, ISC, IGC, RCA | no — follow With/From |
| phylogenetic | IBA, IBD, IKR, IRD | no — a tree or family, not a result |
| assertion | TAS, NAS, IC | no — an author or curator restating |
| automated | IEA with a GO_REF | no — a documented pipeline |
| nothing | ND | no |

`independent_primary_sources` counts distinct publications reached by walking
every chain to its observations. An experimental annotation with no citable
reference still counts once rather than vanishing.

## The flags

| flag | what it tells you |
| --- | --- |
| `flag_supporting_annotations` | how many annotations back the neighbourhood support |
| `flag_independent_primary_sources` | how many distinct published results they reduce to |
| `flag_provenance_collapse_ratio` | annotations per independent result; 5.0 means fivefold inflation |
| `flag_provenance_classes` | breakdown by evidence class |
| `flag_primary_publications` | the PMIDs actually underneath |

The brief renders these in plain words — *"All the surrounding annotations
trace back to a single published result, so the support is thinner than the
number of annotations suggests."*

## For prediction delivery, read it as novelty, not weakness

This is the inversion worth keeping in mind. Deep independent support means the
model is interpolating in well-mapped territory, where a biologist probably
already suspects the answer. Thin derivative support means it is guessing
somewhere nobody has looked — higher risk, and more worth a scientist's time.
So a high collapse ratio is not automatically a reason to drop a prediction.

## In the store

```
(:Annotation {key, entity, symbol, go_id, evidence, evidence_class,
              references, is_observation})
  -[:DERIVED_FROM]-> (:Annotation)        resolved within the GAF
  -[:DERIVED_FROM]-> (:ProvenanceStub {id, kind})   family, or unresolvable
```

Dead ends get a stub rather than nothing, so a chain that went nowhere stays
visible instead of looking like an absence of derivation.

```cypher
// how much of the support is genuinely independent, across the package
MATCH (p:Prediction)
RETURN p.flag_supporting_annotations AS annotations,
       p.flag_independent_primary_sources AS sources,
       p.flag_provenance_collapse_ratio AS inflation
ORDER BY inflation DESC;

// which single papers the most annotations rest on
MATCH (a:Annotation)-[:DERIVED_FROM*1..8]->(src:Annotation)
WHERE src.is_observation
RETURN src.references AS paper, count(DISTINCT a) AS derived_annotations
ORDER BY derived_annotations DESC LIMIT 20;
```

## Edges handled

Gene lookup goes by accession, bare id, symbol or synonym, because a GAF names
genes as `UniProtKB:P38398` while your graph keys on Ensembl — synonyms in
column 11 usually bridge the two.

Derivation cycles terminate and are counted. Chains longer than eight hops are
truncated rather than followed forever; both show up in the result so a strange
GAF does not look like a clean one. A With/From entity is resolved to
annotations for the **same** GO term, which is the normal semantics; a source on
a different term is left unresolved rather than guessed at.

## Tests

```bash
python test_provenance.py     # 65 checks
```

Column mapping, both multi-value separators, PMID and GO_REF extraction, NOT
handling, aspect filtering, every evidence class, the three-annotations-to-one-
paper collapse, genuinely independent experiments staying separate, unresolvable
sources, family inferences, automated pipelines, author statements, experiments
without references, cycles, over-long chains, the derivation graph, and gene
lookup by all four identifier kinds.

Not covered: a real GAF. Download one from geneontology.org and run
`--gaf` on a small slice before trusting the numbers.
