# cypher-to-elements

[![test](https://github.com/OWNER/cypher-to-elements/actions/workflows/test.yml/badge.svg)](https://github.com/OWNER/cypher-to-elements/actions/workflows/test.yml)

Cypher results → [Cytoscape.js](https://js.cytoscape.org) elements. No
dependencies, and no driver import: values are recognised by **shape**, so the
same function handles `neo4j-driver` records, Relate's WASM results, and
anything else that returns nodes and relationships.

```bash
npm install cypher-to-elements
```

```js
import cytoscape from "cytoscape";
import { cypherToElements } from "cypher-to-elements";

const { records } = await driver.executeQuery(
  "MATCH (g:Gene)-[r:ANNOTATED_TO]->(t:Term) RETURN g, r, t LIMIT 200"
);

const { elements, stats } = cypherToElements(records);

const cy = cytoscape({ container, elements, style: [
  { selector: "node",  style: { label: "data(label)" } },
  { selector: ".Gene", style: { "background-color": "#4878a8" } },
  { selector: ".Term", style: { "background-color": "#a85c48", shape: "round-rectangle" } },
  { selector: "edge",  style: { "curve-style": "bezier", label: "data(label)" } },
]});
```

Node labels become `classes`, so the stylesheet selects `.Gene` directly.
Relationship type does the same for edges.

## Why

There is no maintained adapter between the two, so everyone writes the same
hundred lines: deduplicate nodes seen across rows, expand paths, unwrap driver
integers, map labels to something the stylesheet can target, and — the one that
actually crashes things — avoid handing Cytoscape an edge whose endpoints are
not in the graph.

## What it handles

- **Deduplication** — the same node across many rows collapses to one element.
- **Paths**, in both driver shapes (`segments`, or `start`/`relationships`/`end`).
- **Nesting** — entities inside `collect()` output, lists of lists, maps.
- **Driver integers** — `{low, high}` unwrapped; values beyond 2^53 become
  strings rather than losing precision silently.
- **Parallel relationships and self-loops**, kept as distinct edges.
- **Row shapes** — driver `Record`, `toObject()`, plain objects, arrays.
- **Both Relate wire shapes** — `{id, kind, labels, properties}` and
  `{elementId, ...}`.

## Dangling edges

Cytoscape throws on an edge whose endpoints are absent, and that is the usual
reason this code crashes: `RETURN r` without both ends, or a `LIMIT` that cuts
the rows carrying them.

```js
cypherToElements(records, { danglingEdges: "drop" })   // default; counted in stats
cypherToElements(records, { danglingEdges: "stub" })   // synthesise a .stub node
cypherToElements(records, { danglingEdges: "error" })  // throw, naming the edges
```

Endpoints are resolved only after every row is read, so a relationship may
safely arrive before the row carrying its end nodes.

Always look at `stats` — dropping is quiet by design:

```js
{ rows: 200, nodes: 143, edges: 198, duplicateNodes: 257,
  duplicateEdges: 0, danglingEdges: 2, stubNodes: 0,
  dangling: [{ id: "5:db:91", missing: ["4:db:77"] }] }
```

## Options

| option | default | meaning |
| --- | --- | --- |
| `nodeId(node)` | `elementId` / `identity` / `id` | stable element id |
| `edgeId(rel)` | `elementId` / `identity` / `id` | stable edge id |
| `nodeLabel(node)` / `edgeLabel(rel)` | derived | display label |
| `classes` | `true` | labels and type into `classes` |
| `properties` | `true` | `true`, `false`, or an allow-list |
| `danglingEdges` | `"drop"` | `"drop"` / `"stub"` / `"error"` |
| `stubPrefix` | `"stub:"` | label prefix for synthesised nodes |

Display labels fall back through `name`, `title`, `label`, `symbol`, `id`, then
the element id.

### Custom ids

Key elements on your own identifiers rather than database ones, which are not
stable across a restore:

```js
cypherToElements(records, { nodeId: (n) => n.properties.ensembl_id })
```

Relationships still report *native* identities, so an alias map rewrites
`source`/`target` to the assigned ids. Without it every edge would look
dangling.

## TypeScript

Declarations ship with the package; no `@types` install needed.

```ts
import { cypherToElements, type ConversionResult } from "cypher-to-elements";
```

## Tests

```bash
npm test                 # unit + integration
npm run test:unit        # unit only, zero dependencies
```

**Unit (26)** — dedup, both path shapes, nested `collect()`, all three dangling
modes, late-arriving endpoints, custom ids, parallel edges, self-loops, integer
coercion and precision, class sanitisation, every row shape, both Relate wire
shapes, and a self-referencing row.

**Integration (6)** — a real headless Cytoscape instance accepts the elements,
keeps the data, exposes labels as selectable classes, loads dropped and stubbed
dangling edges, honours custom ids, and runs a layout. These run in CI.

**Integration, Neo4j (3)** — a live read-only query against your own database.
Needs `neo4j-driver` plus `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`;
skipped otherwise. It writes nothing.

```bash
NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=secret npm test
```

## License

MIT
