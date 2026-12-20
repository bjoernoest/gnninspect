/**
 * Boot Relate's WASM engine in a page and query it.
 *
 *   import { openRelate } from "./relate-loader.js";
 *   import { cypherToElements } from "./cypher-to-elements.js";
 *
 *   const relate = await openRelate({ bundle: "./graph.rl", persist: "opfs://contextnet" });
 *   const { rows } = await relate.query("MATCH (g:Gene)-[r]->(t) RETURN g, r, t LIMIT 200");
 *   const { elements } = cypherToElements(rows);
 *
 * Runs the engine in a dedicated worker (required for OPFS) and falls back to
 * the main thread, in memory, when workers or OPFS are unavailable.
 *
 * @module relate-loader
 */
import { createEngine, RelateError } from "./relate-engine.js";

const hasOpfs = () =>
  typeof navigator !== "undefined" &&
  typeof navigator.storage?.getDirectory === "function";

const hasWorker = () => typeof Worker !== "undefined";

async function fetchBytes(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  const response = await fetch(source);
  if (!response.ok) {
    throw new RelateError(
      `could not fetch ${source}: ${response.status} ${response.statusText}`
    );
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function fetchText(source) {
  const response = await fetch(source);
  if (!response.ok) {
    throw new RelateError(
      `could not fetch ${source}: ${response.status} ${response.statusText}`
    );
  }
  return response.text();
}

/** Decide what to open from the caller's options. */
async function buildSpec(options) {
  const { bundle, persist, seed, seedUrl, opfs, readOnly } = options;
  if (seed !== undefined && seedUrl !== undefined) {
    throw new RelateError("pass either seed (inline Cypher) or seedUrl, not both");
  }
  // Explicit, because a one-line script and a path are indistinguishable.
  const seedText = seedUrl !== undefined ? await fetchText(seedUrl) : seed;

  if (bundle !== undefined) {
    const bytes = await fetchBytes(bundle);
    return persist
      ? { kind: "bundle-opfs", bytes, uri: persist, readOnly }
      : { kind: "bundle", bytes, readOnly: true };
  }
  if (opfs || persist) {
    return { kind: "opfs", uri: opfs ?? persist, seed: seedText, readOnly };
  }
  return { kind: "memory", seed: seedText, readOnly };
}

/** Promise-based RPC over a dedicated module worker. */
function connectWorker(workerUrl) {
  const worker = new Worker(workerUrl, { type: "module" });
  const pending = new Map();
  let counter = 0;

  worker.onmessage = (event) => {
    const { id, ok, value, error } = event.data ?? {};
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    if (ok) {
      entry.resolve(value);
    } else {
      const err = new RelateError(error?.message ?? "worker error", {
        query: error?.query, detail: error?.detail,
      });
      err.name = error?.name ?? "RelateError";
      entry.reject(err);
    }
  };

  worker.onerror = (event) => {
    const err = new RelateError(`worker failed: ${event.message ?? "unknown"}`);
    for (const { reject } of pending.values()) reject(err);
    pending.clear();
  };

  const call = (op, args) =>
    new Promise((resolve, reject) => {
      const id = ++counter;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, op, args });
    });

  return { call, terminate: () => worker.terminate() };
}

/**
 * @param {object} options
 * @param {string|URL|Uint8Array} [options.bundle]  a .rl bundle to open
 * @param {string}  [options.persist]  OPFS uri, e.g. "opfs://contextnet"
 * @param {string}  [options.opfs]     open an existing OPFS store
 * @param {string}  [options.seed]     inline Cypher replayed into a new store
 * @param {string|URL} [options.seedUrl] Cypher script to fetch and replay
 * @param {boolean} [options.readOnly]
 * @param {string|URL} [options.wasm]  explicit wasm asset url
 * @param {string|URL} [options.workerUrl]
 * @param {boolean} [options.forceMainThread]
 * @param {object}  [options.pkg]      inject the module namespace (tests, Node)
 */
export async function openRelate(options = {}) {
  const spec = await buildSpec(options);
  const wasm = options.wasm ? await fetchBytes(options.wasm) : undefined;

  const wantsOpfs = spec.kind === "opfs" || spec.kind === "bundle-opfs";
  const inProcess =
    options.pkg !== undefined || options.forceMainThread || !hasWorker();

  // ---- in-process (tests, Node, or no worker available) ----------------
  if (inProcess) {
    if (wantsOpfs && !hasOpfs()) {
      return openFallback(options, spec, wasm, "opfs unavailable");
    }
    const pkg = options.pkg ?? (await import("@relate/relate-wasm"));
    const engine = await createEngine(pkg, { wasm });
    const { source } = await engine.open(spec);
    return wrap({
      query: (c, p) => engine.query(c, p),
      replay: (s) => engine.replay(s),
      close: async () => engine.dispose(),
      source,
      worker: false,
      degraded: null,
    });
  }

  // ---- worker ----------------------------------------------------------
  if (wantsOpfs && !hasOpfs()) {
    return openFallback(options, spec, wasm, "opfs unavailable");
  }

  const workerUrl = options.workerUrl ?? new URL("./relate-worker.js", import.meta.url);
  const client = connectWorker(workerUrl);
  try {
    const { source } = await client.call("open", { spec, wasm });
    return wrap({
      query: (c, p) => client.call("query", { cypher: c, params: p }),
      replay: (s) => client.call("replay", { script: s }).then((r) => r.statements),
      close: async () => {
        await client.call("dispose", {}).catch(() => {});
        client.terminate();
      },
      source,
      worker: true,
      degraded: null,
    });
  } catch (err) {
    client.terminate();
    if (wantsOpfs) {
      return openFallback(options, spec, wasm, err.message);
    }
    throw err;
  }
}

/** Persistence failed; run in memory so the page still works. */
async function openFallback(options, spec, wasm, reason) {
  const pkg = options.pkg ?? (await import("@relate/relate-wasm"));
  const engine = await createEngine(pkg, { wasm });
  const memorySpec =
    spec.bytes !== undefined
      ? { kind: "bundle", bytes: spec.bytes, readOnly: true }
      : { kind: "memory", seed: spec.seed };
  const { source } = await engine.open(memorySpec);
  return wrap({
    query: (c, p) => engine.query(c, p),
    replay: (s) => engine.replay(s),
    close: async () => engine.dispose(),
    source,
    worker: false,
    degraded: reason,
  });
}

function wrap(handle) {
  return {
    ...handle,
    /**
     * Query and convert to Cytoscape.js elements in one step.
     * Needs the optional peer `cypher-to-elements`.
     */
    async toElements(cypher, params, converterOptions) {
      let convert;
      try {
        ({ cypherToElements: convert } = await import("cypher-to-elements"));
      } catch {
        throw new RelateError(
          "toElements needs the optional peer dependency cypher-to-elements; "
          + "install it, or use query() and convert the rows yourself"
        );
      }
      const { rows } = await handle.query(cypher, params);
      return convert(rows, converterOptions);
    },
  };
}

export { RelateError };
export default openRelate;
