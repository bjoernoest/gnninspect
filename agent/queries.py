"""Named, parameterised queries for reading an evidence package.

Pointing an agent at these beats letting it invent traversals: the schema has
reified Edge nodes, and a hand-written MATCH usually misses the FROM/TO hop.
"""

MANIFEST = "MATCH (m:PackageManifest) RETURN m"

TRIAGE = """
MATCH (p:Prediction)
WHERE ($max_hub IS NULL OR coalesce(p.flag_hub_concentration, 0.0) <= $max_hub)
  AND ($exclude_circular = false
       OR coalesce(p.flag_support_is_circular, false) = false)
  AND ($exclude_tautological = false
       OR coalesce(p.flag_ancestor_already_annotated, false) = false)
RETURN p.id AS id, p.src_key AS gene, p.dst_key AS term, p.score AS score,
       p.flag_hub_concentration AS hub,
       p.flag_support_is_circular AS circular,
       p.flag_ancestor_already_annotated AS tautological,
       p.flag_neighbours_with_term AS neighbours,
       p.flag_experimental_neighbours AS experimental_neighbours,
       p.flag_survives_without_graph AS survives_without_graph,
       p.flag_kept_every_reachable_edge AS kept_every_reachable_edge
ORDER BY p.score DESC
LIMIT $limit
"""

EXPLANATION_QUALITY = """
MATCH (p:Prediction {id: $id})-[:EXPLAINED_BY]->(x:Explanation)
RETURN x.method AS method, x.fidelity AS fidelity, x.sparsity AS sparsity,
       x.kept_edges AS kept_edges, x.candidate_edges AS candidate_edges,
       x.reachable_edges AS reachable_edges, x.threshold AS threshold
"""

EVIDENCE = """
MATCH (p:Prediction {id: $id})-[:EXPLAINED_BY]->(:Explanation)-[ev:EVIDENCE]->(e:Edge)
MATCH (e)-[:FROM]->(a)
MATCH (e)-[:TO]->(b)
RETURN e.key AS edge_key, e.rel_type AS rel_type,
       coalesce(a.symbol, a.ensembl_id, a.go_id) AS source,
       coalesce(b.name, b.go_id, b.ensembl_id) AS target,
       ev.weight AS weight, ev.rank AS rank
ORDER BY ev.rank
LIMIT $limit
"""

CURATED_SUPPORT = """
MATCH (p:Prediction {id: $id})-[:PREDICTS_SUBJECT]->(g)
MATCH (p)-[:PREDICTS_OBJECT]->(t)
MATCH (g)-[:INTERACTS_WITH]-(n)-[a:ANNOTATED_TO]->(t)
RETURN coalesce(n.symbol, n.ensembl_id) AS partner, a.evidence AS evidence_code
ORDER BY partner
"""

UNEXPLAINED = """
MATCH (p:Prediction)
WHERE NOT (p)-[:EXPLAINED_BY]->(:Explanation)
RETURN p.id AS id, p.src_key AS gene, p.dst_key AS term, p.score AS score
ORDER BY p.score DESC LIMIT $limit
"""

TYPE_SHARES = """
MATCH (:Explanation)-[ev:EVIDENCE]->(e:Edge)
RETURN e.rel_type AS rel_type, count(*) AS edges,
       avg(abs(ev.weight)) AS mean_weight
ORDER BY mean_weight DESC
"""

ALL = {
    "manifest": MANIFEST,
    "triage": TRIAGE,
    "explanation_quality": EXPLANATION_QUALITY,
    "evidence": EVIDENCE,
    "curated_support": CURATED_SUPPORT,
    "unexplained": UNEXPLAINED,
    "type_shares": TYPE_SHARES,
}

DEFAULTS = {
    "triage": {"limit": 25, "max_hub": 0.5, "exclude_circular": True,
               "exclude_tautological": True},
    "evidence": {"limit": 20},
    "unexplained": {"limit": 25},
}
