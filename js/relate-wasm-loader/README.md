# relate-wasm-loader

> **Status: unverified.** Every test here runs against a fake `RelateDb`. This
> code has never been executed against the real `@relate/relate-wasm` package,
> a browser, or OPFS. Treat it as a starting point, not a dependency.
>
> Unofficial, and not affiliated with Neo4j.

Boots [Relate](https://neo4j.com/labs/genai-ecosystem/relate/)'s WebAssembly
build in a page so a graph can be queried with Cypher client-side — no server,
no credentials in the browser.

```js
import { openRelate } from "relate-wasm-loader";

const relate = await openRelate({
  bundle: "./graph.rl",            // fetched and opened read-only
  persist: "opfs://my-graph",      // optional: writable, survives reloads
});

const { rows } = await relate.query("MATCH (n:Gene) RETURN n LIMIT 50");
```

## Opening modes

| options | what happens |
| --- | --- |
| `{ bundle }` | read-only in-memory view over the bundle's bytes |
| `{ bundle, persist }` | cloned into OPFS on first visit, reopened after |
| `{ opfs }` | open an existing OPFS store |
| `{ seed }` / `{ seedUrl }` | fresh store, Cypher replayed into it |

`seed` is inline Cypher; `seedUrl` is fetched. They are separate options
because a one-line script and a path cannot be told apart.

## Three constraints it exists to handle

**OPFS needs a dedicated worker.** `relate-worker.js` hosts the engine and the
loader talks to it over promise-based RPC. Without workers or OPFS it falls
back to memory and sets `degraded` with the reason, so a page still works.

**The engine rejects re-entrant calls.** Everything goes through one queue. A
seed replay occupies a single slot, so a concurrent query cannot land between
statements and read a half-built graph.

**Engine errors do not throw** — they arrive in the result envelope's `error`
field. They are raised here as `RelateError` carrying the offending query, so a
Cypher typo fails like an exception instead of returning zero rows.

## Serving the wasm asset

Copy the engine binary out of `node_modules` into your public directory at build
time and point the loader at it:

```js
await openRelate({ bundle: "./graph.rl", wasm: "./relate_bg.wasm" });
```

## With Cytoscape

Install the optional peer [`cypher-to-elements`](https://www.npmjs.com/package/cypher-to-elements):

```js
const { elements } = await relate.toElements("MATCH (a)-[r]->(b) RETURN a, r, b");
```

## Tests

```bash
npm test      # 22 checks, against a fake RelateDb
```

Envelope unwrapping, error envelopes and non-JSON output, parameter
serialisation, queue ordering, atomic replay, a failure not stalling the queue,
every open mode, `cloneBundle` falling back to `open` on a second visit, dispose,
and statement splitting with quotes, backticks and both comment styles. The
`toElements` path is covered in both directions: converting when the optional
peer is installed, and failing with a useful message when it is not.

**Not covered:** the real package, a browser, a worker, and OPFS. The call
signatures follow the published `relate.d.ts`, but verify `execute`'s envelope
keys against the version you install before relying on any of this.

## License

MIT
