import test from "node:test";
import assert from "node:assert/strict";
import { createEngine, splitStatements, RelateError } from "../relate-engine.js";
import { openRelate } from "../relate-loader.js";

// --- fake @relate/relate-wasm -------------------------------------------

const envelope = (rows = [{ n: 1 }], columns = ["n"]) =>
  JSON.stringify({ columns, rows, stats: { rows: rows.length }, error: null });

class FakeRelateDb {
  static opfs = new Set();
  static calls = [];
  static responder = () => envelope();
  static reset() {
    FakeRelateDb.opfs = new Set();
    FakeRelateDb.calls = [];
    FakeRelateDb.responder = () => envelope();
  }

  constructor(readOnly = false) {
    this.readOnly = !!readOnly;
    this.origin = "memory";
    this.freed = false;
  }
  static async open(uri, readOnly) {
    FakeRelateDb.calls.push({ op: "open", uri });
    if (!FakeRelateDb.opfs.has(uri)) FakeRelateDb.opfs.add(uri);
    const db = new FakeRelateDb(readOnly);
    db.origin = `open:${uri}`;
    return db;
  }
  static openBundle(bytes) {
    FakeRelateDb.calls.push({ op: "openBundle", bytes: bytes?.length ?? 0 });
    const db = new FakeRelateDb(true);
    db.origin = "bundle";
    return db;
  }
  static async cloneBundle(bytes, uri) {
    FakeRelateDb.calls.push({ op: "cloneBundle", uri });
    if (FakeRelateDb.opfs.has(uri)) throw new Error(`destination ${uri} exists`);
    FakeRelateDb.opfs.add(uri);
    const db = new FakeRelateDb(false);
    db.origin = `clone:${uri}`;
    return db;
  }
  execute(query, paramsJson) {
    FakeRelateDb.calls.push({ op: "execute", query, paramsJson });
    return FakeRelateDb.responder(query, paramsJson);
  }
  free() {
    this.freed = true;
  }
}

let initCalls = [];
const pkg = {
  default: async (arg) => { initCalls.push(arg); },
  RelateDb: FakeRelateDb,
};

const fresh = () => { FakeRelateDb.reset(); initCalls = []; };
const executed = () =>
  FakeRelateDb.calls.filter((c) => c.op === "execute").map((c) => c.query);

// --- engine ---------------------------------------------------------------

test("init runs, with and without an explicit wasm asset", async () => {
  fresh();
  await createEngine(pkg);
  assert.deepEqual(initCalls, [undefined]);
  fresh();
  const bytes = new Uint8Array([0, 1, 2]);
  await createEngine(pkg, { wasm: bytes });
  assert.deepEqual(initCalls, [{ module_or_path: bytes }]);
});

test("missing RelateDb export fails clearly", async () => {
  await assert.rejects(
    () => createEngine({ default: async () => {} }),
    /RelateDb export missing/
  );
});

test("query unwraps the JSON envelope", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  FakeRelateDb.responder = () => envelope([{ name: "Alice" }], ["name"]);
  const result = await engine.query("MATCH (n) RETURN n.name AS name");
  assert.deepEqual(result.columns, ["name"]);
  assert.deepEqual(result.rows, [{ name: "Alice" }]);
});

test("an error in the envelope throws rather than passing through", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  FakeRelateDb.responder = () =>
    JSON.stringify({ columns: [], rows: [], error: { message: "SyntaxError: bad" } });
  await assert.rejects(() => engine.query("MATCH ("), (err) => {
    assert.ok(err instanceof RelateError);
    assert.match(err.message, /SyntaxError: bad/);
    assert.equal(err.query, "MATCH (");
    return true;
  });
});

test("a string error field is reported too", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  FakeRelateDb.responder = () => JSON.stringify({ error: "constraint violated" });
  await assert.rejects(() => engine.query("CREATE (:X)"), /constraint violated/);
});

test("non-JSON output and thrown engine errors are wrapped", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });

  FakeRelateDb.responder = () => "<not json>";
  await assert.rejects(() => engine.query("RETURN 1"), /not valid JSON/);

  FakeRelateDb.responder = () => { throw new Error("panic in wasm"); };
  await assert.rejects(() => engine.query("RETURN 1"), /panic in wasm/);
});

test("params are passed as a JSON string, null when absent", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  await engine.query("RETURN $x", { x: 1 });
  await engine.query("RETURN 1");
  const calls = FakeRelateDb.calls.filter((c) => c.op === "execute");
  assert.equal(calls[0].paramsJson, '{"x":1}');
  assert.equal(calls[1].paramsJson, null);
});

test("a seed script is replayed statement by statement", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({
    kind: "memory",
    seed: "CREATE (:A);\nCREATE (:B);\n// a comment\nCREATE (:C)",
  });
  assert.deepEqual(executed(), ["CREATE (:A)", "CREATE (:B)", "CREATE (:C)"]);
});

test("the queue keeps a concurrent query behind an in-flight replay", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  const replaying = engine.replay("CREATE (:A); CREATE (:B); CREATE (:C)");
  const querying = engine.query("MATCH (n) RETURN n");
  await Promise.all([replaying, querying]);
  assert.deepEqual(executed(), [
    "CREATE (:A)", "CREATE (:B)", "CREATE (:C)", "MATCH (n) RETURN n",
  ]);
});

test("queries stay ordered and a failure does not stall the queue", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  FakeRelateDb.responder = (q) =>
    q === "BOOM" ? JSON.stringify({ error: "boom" }) : envelope();
  const results = await Promise.allSettled([
    engine.query("ONE"), engine.query("BOOM"), engine.query("TWO"),
  ]);
  assert.deepEqual(results.map((r) => r.status),
    ["fulfilled", "rejected", "fulfilled"]);
  assert.deepEqual(executed(), ["ONE", "BOOM", "TWO"]);
});

// --- open modes -----------------------------------------------------------

test("a bundle opens read-only in memory", async () => {
  fresh();
  const engine = await createEngine(pkg);
  const { source } = await engine.open({
    kind: "bundle", bytes: new Uint8Array([1, 2, 3]),
  });
  assert.equal(source, "bundle");
  assert.equal(FakeRelateDb.calls[0].op, "openBundle");
});

test("bundle-opfs clones once, then adopts the existing store", async () => {
  fresh();
  const bytes = new Uint8Array([1, 2, 3]);

  const first = await createEngine(pkg);
  const a = await first.open({ kind: "bundle-opfs", bytes, uri: "opfs://g" });
  assert.equal(a.source, "bundle-opfs:opfs://g");

  // Second visit: cloneBundle refuses an existing destination.
  const second = await createEngine(pkg);
  const b = await second.open({ kind: "bundle-opfs", bytes, uri: "opfs://g" });
  assert.equal(b.source, "opfs:opfs://g");
  assert.deepEqual(
    FakeRelateDb.calls.filter((c) => c.op !== "execute").map((c) => c.op),
    ["cloneBundle", "cloneBundle", "open"]
  );
});

test("opening twice, an unknown kind, and querying when closed all fail", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  await assert.rejects(() => engine.open({ kind: "memory" }), /already open/);

  const other = await createEngine(pkg);
  await assert.rejects(() => other.open({ kind: "nope" }), /unknown open kind/);
  await assert.rejects(() => other.query("RETURN 1"), /not open/);
});

test("dispose frees the handle and closes the engine", async () => {
  fresh();
  const engine = await createEngine(pkg);
  await engine.open({ kind: "memory" });
  assert.equal(engine.isOpen, true);
  engine.dispose();
  assert.equal(engine.isOpen, false);
  assert.equal(engine.source, null);
  await assert.rejects(() => engine.query("RETURN 1"), /not open/);
  engine.dispose(); // idempotent
});

// --- statement splitting ---------------------------------------------------

test("splitStatements respects quotes, comments and backticks", () => {
  assert.deepEqual(splitStatements("CREATE (:A); CREATE (:B)"),
    ["CREATE (:A)", "CREATE (:B)"]);

  assert.deepEqual(
    splitStatements("CREATE (:A {t: 'a;b'}); CREATE (:B)"),
    ["CREATE (:A {t: 'a;b'})", "CREATE (:B)"]
  );
  assert.deepEqual(
    splitStatements('CREATE (:A {t: "x;y"})'),
    ['CREATE (:A {t: "x;y"})']
  );
  assert.deepEqual(
    splitStatements("MATCH (n) RETURN n.`odd;name`"),
    ["MATCH (n) RETURN n.`odd;name`"]
  );
  assert.deepEqual(
    splitStatements("CREATE (:A); // trailing; comment\nCREATE (:B)"),
    ["CREATE (:A)", "CREATE (:B)"]
  );
  assert.deepEqual(
    splitStatements("CREATE (:A); /* block; comment */ CREATE (:B)"),
    ["CREATE (:A)", "CREATE (:B)"]
  );
  assert.deepEqual(
    splitStatements("CREATE (:A {t: 'it\\'s;fine'})"),
    ["CREATE (:A {t: 'it\\'s;fine'})"]
  );
  assert.deepEqual(splitStatements(";;  ;"), []);
  assert.deepEqual(splitStatements(""), []);
});

// --- loader ----------------------------------------------------------------

test("openRelate runs in process when a package is injected", async () => {
  fresh();
  const relate = await openRelate({ pkg });
  assert.equal(relate.source, "memory");
  assert.equal(relate.worker, false);
  const { rows } = await relate.query("RETURN 1 AS n");
  assert.deepEqual(rows, [{ n: 1 }]);
  await relate.close();
});

test("seed and seedUrl are mutually exclusive", async () => {
  fresh();
  await assert.rejects(
    () => openRelate({ pkg, seed: "CREATE (:A)", seedUrl: "./seed.cypher" }),
    /either seed .* or seedUrl/
  );
});

test("openRelate replays an inline seed", async () => {
  fresh();
  const relate = await openRelate({ pkg, seed: "CREATE (:A);\nCREATE (:B)" });
  assert.deepEqual(executed(), ["CREATE (:A)", "CREATE (:B)"]);
  await relate.close();
});

test("a requested OPFS store degrades to memory where OPFS is absent", async () => {
  fresh();
  const relate = await openRelate({ pkg, persist: "opfs://x", seed: "CREATE (:A)" });
  assert.equal(relate.worker, false);
  assert.equal(relate.source, "memory");
  assert.match(relate.degraded, /opfs unavailable/);
  assert.deepEqual(executed(), ["CREATE (:A)"]);
  await relate.close();
});

test("a bundle with persist still opens read-only when OPFS is absent", async () => {
  fresh();
  const relate = await openRelate({
    pkg, bundle: new Uint8Array([1, 2]), persist: "opfs://y",
  });
  assert.equal(relate.source, "bundle");
  assert.ok(relate.degraded);
  await relate.close();
});

// toElements needs the optional peer. Cover both: present, and absent.
let converterInstalled = true;
try {
  await import("cypher-to-elements");
} catch {
  converterInstalled = false;
}

test("toElements queries and converts in one step", {
  skip: converterInstalled ? false : "cypher-to-elements is not installed",
}, async () => {
  fresh();
  const relate = await openRelate({ pkg });
  FakeRelateDb.responder = () =>
    JSON.stringify({
      columns: ["g", "t", "r"],
      rows: [{
        g: { elementId: "n0", labels: ["Gene"], properties: { symbol: "TP53" } },
        t: { elementId: "n1", labels: ["Term"], properties: { name: "apoptosis" } },
        r: { elementId: "r0", type: "ANNOTATED_TO", properties: {},
             startNodeElementId: "n0", endNodeElementId: "n1" },
      }],
      error: null,
    });
  const { elements, stats } = await relate.toElements("MATCH (g)-[r]->(t) RETURN g, r, t");
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges.length, 1);
  assert.equal(stats.danglingEdges, 0);
  assert.equal(elements.nodes[0].classes, "Gene");
  await relate.close();
});

test("toElements says what to install when the peer is missing", {
  skip: converterInstalled ? "cypher-to-elements is installed" : false,
}, async () => {
  fresh();
  const relate = await openRelate({ pkg });
  await assert.rejects(
    () => relate.toElements("RETURN 1"),
    /optional peer dependency cypher-to-elements/
  );
  await relate.close();
});
