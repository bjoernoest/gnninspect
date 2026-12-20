# Literature check

```bash
python -m gnn_pipeline.literature \
    --explanations runs/v1/explanations.json \
    --snapshot export/gene_go_2026_12 \
    --cache .litcache --contact you@institute.example \
    --out runs/v1/literature.json

python -m gnn_pipeline.brief --store evidence/v1.rl --out briefs/ \
    --literature runs/v1/literature.json --feedback feedback.rl
```

Europe PMC is free and needs no API key. It allows 10 requests per second per IP and asks for a descriptive User-Agent. Pass `--contact` so the
service can reach you; the default rate is 5/s, half the ceiling.

## It does not decide — it tiers

The most important design choice here. Deciding whether a paper *makes* the
claim needs the abstract read, so this layer never says "reported". It builds
an auditable query, retrieves candidates, and sorts them:

| status | meaning |
| --- | --- |
| `strong_candidates` | gene and process both named in a **title** |
| `possible_candidates` | both in title or abstract |
| `co_mentions_only` | both appear somewhere, neither together up front — usually incidental |
| `nothing_found` | no hits |
| `not_checked` | the request failed, or the query could not be built |

`not_checked` is deliberately distinct from `nothing_found`. A rate-limited
request returning nothing must never read as evidence of novelty.

The summary a scientist sees is worded accordingly: candidates say *"Read these
before sending the prediction to a bench scientist: if one reports the link,
this is a curation task, not an experiment."* An empty result says *"No papers
found naming this gene alongside this process. That is weak evidence of
novelty, not proof of it."*

## Query construction

```
((TITLE:"BRCA1" OR ABSTRACT:"BRCA1") OR (TITLE:"FANCS" OR ABSTRACT:"FANCS"))
AND ((TITLE:"DNA repair" OR ABSTRACT:"DNA repair") OR ...)
```

**MeSH synonym expansion is turned off.** Europe PMC expands queries with MeSH
synonyms by default, which helps recall but means the query no longer says what
was actually searched for. Synonyms are expanded explicitly from the snapshot's
own fields instead, so a brief can be audited: `finding.query` is stored
alongside the result.

**Synonyms shorter than three characters are dropped.** A gene aliased `AT` or
`CO` would otherwise match half the corpus. The filter applies to tiering as
well, so a dropped synonym cannot quietly promote an article.

**`title_abstract` is the default scope.** Searching full text finds papers that
name a gene in a methods section and a process in the discussion, which is
noise. Pass `--scope all` when recall matters more than precision.

## Caching and backoff

Results are cached to `--cache` by a hash of the full parameter set, so
re-running a batch costs nothing and iterating on the brief wording does not
re-query. HTTP 429 is retried with doubling backoff, and persistent limiting
raises rather than returning an empty result that would look like novelty.

## Where the agent comes in

This is tier 1 and 2: deterministic search and tiering. Tier 3 is reading the
candidate abstracts to judge whether each paper reports the link, restates
someone else's figure, or merely mentions both. That is the step no query
reaches, and the one worth spending an agent on — pointed at
`finding.references`, with `AGENT.md`'s citation discipline applied to whatever
it concludes.

## Tests

```bash
python test_literature.py     # 54 checks
```

Phrase hygiene, short-synonym filtering, both query scopes, field mapping, the
zero-hit case, all three tiers including synonym matching, synonym expansion
being off, cursor and result-type parameters, request spacing, cache hit and
miss, 429 retry with doubling backoff, persistent-limit failure, non-JSON
handling, the pageSize ceiling, and every status with its wording.

Not covered: a real request. The fetcher is injected throughout, and no call
has been made to Europe PMC from this code.
