# Agent access to an evidence package

```bash
relate serve --mcp stdio --database evidence/v1.rl --read-only
```

Three parts:

| file | role |
| --- | --- |
| `AGENT.md` | the instructions — read order, citation rule, what is out of scope |
| `queries.py` | named parameterised queries, so the agent does not invent traversals |
| `verify_citations.py` | checks the write-up against the store afterwards |

## Why the flags come first

The agent never needs to see a mask weight to do its job. `flag_support_is_circular`,
`flag_hub_concentration` and `flag_ancestor_already_annotated` are computed
deterministically in stage 4, so the arithmetic is done by code and the model
reasons over verdicts rather than inventing them from raw numbers. `AGENT.md`
puts the flags at step 2 and the evidence weights at step 4 for that reason.

## Why there is a query cookbook

The schema reifies explained edges as `(:Edge)` nodes joined to their endpoints
by `FROM` and `TO`. A hand-written `MATCH` almost always misses that hop and
returns nothing, which an agent then reports as "no supporting evidence". The
queries in `queries.py` traverse it correctly.

## Verifying the output

The citation rule is worth stating because it is checkable:

```bash
python -m gnninspect.agent.verify_citations --store evidence/v1.rl --text report.md
```

- **Hard failures** (non-zero exit): a citation that does not resolve, or a
  number quoted that disagrees with what is stored. An agent cannot invent a
  score or a weight and have it pass.
- **Warnings**: a paragraph that asserts something without citing anything, and
  causal language (`proves`, `is responsible for`). `--strict` promotes these
  to failures.

Claim detection is a heuristic — it looks for digits, spelled-out cardinals,
accessions and gene-symbol-shaped tokens — and is deliberately generous, since
a false positive costs a glance and a miss lets an unsupported sentence
through. Headings, `Note:` lines and block quotes are exempt.

## Tests

```bash
python test_agent.py     # 38 checks
```

Citation parsing for all three kinds, resolution against a fake store including
unknown ids, caching, numeric agreement for scores, hub concentration, fidelity
and edge weights, invented numbers failing, claim detection and its exemptions,
causal language as a warning, report rendering, and the cookbook's parameters.

Not covered: a real `relate serve` session, and whether any particular agent
actually follows `AGENT.md`. The verifier is the backstop for the second one —
run it on the output rather than trusting the instructions held.
