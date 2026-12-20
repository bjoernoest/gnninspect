/**
 * Injectable core for the Relate WASM engine.
 *
 * The package is passed in rather than imported, so this runs in a worker, on
 * the main thread, in Node, or against a fake in tests.
 *
 * Three facts about the WASM build shape everything here:
 *   1. `execute` returns a JSON *string* envelope; engine errors arrive in
 *      `error` and do NOT throw.
 *   2. The engine rejects re-entrant calls, so every statement goes through
 *      one queue.
 *   3. OPFS-backed stores open in a dedicated worker only.
 *
 * @module relate-engine
 */

/** @typedef {{ columns: string[], rows: Record<string, any>[], stats?: any, error?: any }} RelateResult */

export class RelateError extends Error {
  constructor(message, { query, params, detail } = {}) {
    super(message);
    this.name = "RelateError";
    this.query = query;
    this.params = params;
    this.detail = detail;
  }
}

/**
 * @param {{ default?: Function, init?: Function, RelateDb: any }} pkg
 *        the @relate/relate-wasm module namespace
 * @param {object} [opts]
 * @param {ArrayBuffer|string} [opts.wasm] passed to init as module_or_path
 */
export async function createEngine(pkg, opts = {}) {
  const init = pkg.init ?? pkg.default;
  if (typeof init === "function") {
    // 1.7 expects { module_or_path }; older builds accept a bare argument.
    await (opts.wasm === undefined ? init() : init({ module_or_path: opts.wasm }));
  }

  const { RelateDb } = pkg;
  if (!RelateDb) throw new RelateError("relate-wasm: RelateDb export missing");

  let db = null;
  let source = null;
  /** @type {Promise<any>} */
  let tail = Promise.resolve();

  /** Serialise every call; the engine rejects re-entrant execution. */
  const enqueue = (fn) => {
    const run = tail.then(fn, fn);
    tail = run.then(() => undefined, () => undefined);
    return run;
  };

  /**
   * @param {object} spec
   * @param {"memory"|"opfs"|"bundle"|"bundle-opfs"} spec.kind
   * @param {string} [spec.uri]      for opfs / bundle-opfs
   * @param {Uint8Array} [spec.bytes] for bundle / bundle-opfs
   * @param {string} [spec.seed]     Cypher replayed into a fresh store
   * @param {boolean} [spec.readOnly]
   */
  async function open(spec) {
    if (db) throw new RelateError("engine already open");

    switch (spec.kind) {
      case "memory":
        db = new RelateDb(spec.readOnly ?? false, null, null);
        source = "memory";
        break;

      case "opfs":
        db = await RelateDb.open(spec.uri, spec.readOnly ?? false, null, null);
        source = `opfs:${spec.uri}`;
        break;

      case "bundle":
        // Read-only in-memory view over the bundle's bytes.
        db = RelateDb.openBundle(spec.bytes, null, null);
        source = "bundle";
        break;

      case "bundle-opfs":
        try {
          db = await RelateDb.cloneBundle(spec.bytes, spec.uri, null, null);
          source = `bundle-opfs:${spec.uri}`;
        } catch (err) {
          // cloneBundle refuses an existing destination, which is the normal
          // case on every visit after the first: adopt what is already there.
          db = await RelateDb.open(spec.uri, spec.readOnly ?? false, null, null);
          source = `opfs:${spec.uri}`;
        }
        break;

      default:
        throw new RelateError(`unknown open kind ${JSON.stringify(spec.kind)}`);
    }

    if (spec.seed) await replay(spec.seed);
    return { source };
  }

  /** Run one statement and unwrap the envelope. @returns {RelateResult} */
  function executeSync(query, params) {
    if (!db) throw new RelateError("engine not open");
    const paramsJson =
      params === undefined || params === null ? null : JSON.stringify(params);

    let raw;
    try {
      raw = db.execute(query, paramsJson, null);
    } catch (err) {
      throw new RelateError(`relate: ${err?.message ?? String(err)}`, {
        query, params, detail: err,
      });
    }

    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new RelateError("relate: result was not valid JSON", {
        query, detail: String(raw).slice(0, 200),
      });
    }

    // Engine errors are reported in the envelope rather than thrown.
    if (parsed && parsed.error) {
      const detail = parsed.error;
      const message =
        typeof detail === "string" ? detail : detail.message ?? JSON.stringify(detail);
      throw new RelateError(`relate: ${message}`, { query, params, detail });
    }

    return {
      columns: parsed?.columns ?? [],
      rows: parsed?.rows ?? [],
      stats: parsed?.stats ?? null,
    };
  }

  /**
   * Split a Cypher script and run it as ONE queue slot, so a concurrent query
   * cannot land between seed statements and observe a half-built graph.
   */
  function replay(script) {
    const statements = splitStatements(script);
    return enqueue(() => {
      for (const statement of statements) executeSync(statement, null);
      return statements.length;
    });
  }

  return {
    open,
    /** @returns {Promise<RelateResult>} */
    query: (cypher, params) => enqueue(() => executeSync(cypher, params)),
    replay,
    get source() {
      return source;
    },
    get isOpen() {
      return db !== null;
    },
    dispose() {
      if (!db) return;
      // No close(); the build exposes free()/[Symbol.dispose].
      if (typeof db.free === "function") db.free();
      else if (typeof db[Symbol.dispose] === "function") db[Symbol.dispose]();
      db = null;
      source = null;
    },
  };
}

/**
 * Split a Cypher script on semicolons, respecting quotes, backticks and both
 * comment styles. Good enough for seed scripts; not a parser.
 */
export function splitStatements(script) {
  const out = [];
  let buf = "";
  let quote = null;      // ' " or `
  let comment = null;    // "line" | "block"

  for (let i = 0; i < script.length; i++) {
    const c = script[i];
    const next = script[i + 1];

    if (comment === "line") {
      if (c === "\n") comment = null;
      continue;
    }
    if (comment === "block") {
      if (c === "*" && next === "/") { comment = null; i++; }
      continue;
    }
    if (!quote && c === "/" && next === "/") { comment = "line"; i++; continue; }
    if (!quote && c === "/" && next === "*") { comment = "block"; i++; continue; }

    if (quote) {
      buf += c;
      if (c === "\\") { buf += next ?? ""; i++; continue; }
      if (c === quote) quote = null;
      continue;
    }
    if (c === "'" || c === '"' || c === "`") { quote = c; buf += c; continue; }
    if (c === ";") {
      if (buf.trim()) out.push(buf.trim());
      buf = "";
      continue;
    }
    buf += c;
  }
  if (buf.trim()) out.push(buf.trim());
  return out;
}
