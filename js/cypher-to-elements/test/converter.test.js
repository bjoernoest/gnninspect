import test from "node:test";
import assert from "node:assert/strict";
import {
  cypherToElements, coerce, isNodeLike, isRelationshipLike, isPathLike,
} from "../cypher-to-elements.js";

// --- fixtures ------------------------------------------------------------
// neo4j-driver shape: Integer identities, start/end as Integers.
const int = (n) => ({ low: n, high: 0 });

const n4jNode = (id, labels, properties) => ({
  identity: int(id), labels, properties, elementId: `4:db:${id}`,
});
const n4jRel = (id, type, start, end, properties = {}) => ({
  identity: int(id), type, start: int(start), end: int(end), properties,
  elementId: `5:db:${id}`,
  startNodeElementId: `4:db:${start}`, endNodeElementId: `4:db:${end}`,
});
// neo4j-driver Record
const record = (obj) => ({
  keys: Object.keys(obj),
  get: (k) => obj[k],
  toObject: () => obj,
});
// Relate / plain shape: string ids, no Integer wrappers.
const plainNode = (id, labels, properties) => ({
  elementId: id, labels, properties,
});
const plainRel = (id, type, start, end, properties = {}) => ({
  elementId: id, type, properties,
  startNodeElementId: start, endNodeElementId: end,
});

const gene = n4jNode(1, ["Gene"], { symbol: "BRCA1", ensembl_id: "ENSG001" });
const term = n4jNode(2, ["Term", "BiologicalProcess"], { go_id: "GO:0006281", name: "DNA repair" });
const ann = n4jRel(10, "ANNOTATED_TO", 1, 2, { evidence: "IDA" });

// --- shape detection -----------------------------------------------------

test("recognises driver and plain shapes alike", () => {
  assert.ok(isNodeLike(gene));
  assert.ok(isNodeLike(plainNode("g1", ["Gene"], {})));
  assert.ok(isRelationshipLike(ann));
  assert.ok(isRelationshipLike(plainRel("r1", "X", "a", "b")));
  assert.ok(isPathLike({ segments: [] }));
  assert.ok(isPathLike({ start: gene, relationships: [ann], end: term }));
});

test("does not mistake ordinary data for graph entities", () => {
  assert.ok(!isNodeLike({ labels: ["a"] }));                 // no properties
  assert.ok(!isNodeLike({ properties: {}, labels: "Gene" })); // labels not array
  assert.ok(!isRelationshipLike({ type: "x", properties: {} })); // no endpoints
  assert.ok(!isNodeLike("Gene"));
  assert.ok(!isNodeLike(null));
});

// --- core conversion -----------------------------------------------------

test("converts nodes and a relationship", () => {
  const { elements, stats } = cypherToElements([record({ g: gene, t: term, r: ann })]);
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges.length, 1);
  const edge = elements.edges[0];
  assert.equal(edge.data.source, "4:db:1");
  assert.equal(edge.data.target, "4:db:2");
  assert.equal(edge.data.type, "ANNOTATED_TO");
  assert.equal(edge.data.evidence, "IDA");
  assert.equal(stats.danglingEdges, 0);
});

test("deduplicates nodes repeated across rows", () => {
  const rows = [
    record({ a: gene, b: term }),
    record({ a: gene, b: term }),
    record({ a: gene }),
  ];
  const { elements, stats } = cypherToElements(rows);
  assert.equal(elements.nodes.length, 2);
  assert.equal(stats.duplicateNodes, 3);
  assert.equal(stats.rows, 3);
});

test("labels become classes, sanitised", () => {
  const odd = n4jNode(3, ["Gene Product", "GO:Term"], { name: "x" });
  const { elements } = cypherToElements([record({ n: odd })]);
  assert.equal(elements.nodes[0].classes, "Gene_Product GO_Term");
});

test("derives a display label, falling back to the id", () => {
  const { elements } = cypherToElements([record({ g: gene, t: term })]);
  const byId = Object.fromEntries(elements.nodes.map((n) => [n.data.id, n.data.label]));
  assert.equal(byId["4:db:1"], "BRCA1");          // from `symbol`
  assert.equal(byId["4:db:2"], "DNA repair");     // from `name`
  const bare = n4jNode(9, ["Thing"], {});
  const { elements: e2 } = cypherToElements([record({ n: bare })]);
  assert.equal(e2.nodes[0].data.label, "4:db:9");
});

// --- dangling edges ------------------------------------------------------

test("drops dangling edges by default and reports them", () => {
  const { elements, stats } = cypherToElements([record({ r: ann, g: gene })]);
  assert.equal(elements.edges.length, 0);
  assert.equal(stats.danglingEdges, 1);
  assert.deepEqual(stats.dangling[0].missing, ["4:db:2"]);
});

test("stub mode synthesises the missing endpoint", () => {
  const { elements, stats } = cypherToElements(
    [record({ r: ann, g: gene })], { danglingEdges: "stub" }
  );
  assert.equal(elements.edges.length, 1);
  assert.equal(stats.stubNodes, 1);
  const stub = elements.nodes.find((n) => n.data.stub);
  assert.equal(stub.data.id, "4:db:2");
  assert.equal(stub.classes, "stub");
  assert.equal(elements.edges[0].data.source, "4:db:1");
  assert.equal(elements.edges[0].data.target, "4:db:2");
});

test("error mode names the offending relationships", () => {
  assert.throws(
    () => cypherToElements([record({ r: ann })], { danglingEdges: "error" }),
    /reference nodes that were not returned/
  );
});

test("rejects an unknown danglingEdges mode", () => {
  assert.throws(() => cypherToElements([], { danglingEdges: "ignore" }), TypeError);
});

test("an endpoint arriving in a later row is not dangling", () => {
  const { elements, stats } = cypherToElements([
    record({ r: ann, g: gene }),
    record({ t: term }),
  ]);
  assert.equal(elements.edges.length, 1);
  assert.equal(stats.danglingEdges, 0);
});

// --- paths ---------------------------------------------------------------

test("expands a path given as segments", () => {
  const path = { segments: [{ start: gene, relationship: ann, end: term }] };
  const { elements } = cypherToElements([record({ p: path })]);
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges.length, 1);
});

test("expands a path given as start/relationships/end", () => {
  const path = { start: gene, relationships: [ann], end: term };
  const { elements } = cypherToElements([record({ p: path })]);
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges.length, 1);
});

test("finds entities nested in collect() output", () => {
  const row = record({ bundle: { genes: [gene, term], links: [[ann]] } });
  const { elements } = cypherToElements([row]);
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges.length, 1);
});

// --- ids -----------------------------------------------------------------

test("custom nodeId still resolves relationship endpoints", () => {
  const { elements, stats } = cypherToElements(
    [record({ g: gene, t: term, r: ann })],
    { nodeId: (n) => n.properties.ensembl_id ?? n.properties.go_id }
  );
  assert.equal(stats.danglingEdges, 0);
  const ids = elements.nodes.map((n) => n.data.id).sort();
  assert.deepEqual(ids, ["ENSG001", "GO:0006281"]);
  assert.equal(elements.edges[0].data.source, "ENSG001");
  assert.equal(elements.edges[0].data.target, "GO:0006281");
});

test("parallel relationships are kept, self-loops too", () => {
  const second = n4jRel(11, "ANNOTATED_TO", 1, 2, { evidence: "IEA" });
  const loop = n4jRel(12, "INTERACTS_WITH", 1, 1, {});
  const { elements } = cypherToElements([record({ g: gene, t: term, a: ann, b: second, c: loop })]);
  assert.equal(elements.edges.length, 3);
  assert.equal(new Set(elements.edges.map((e) => e.data.id)).size, 3);
});

test("a repeated relationship is counted once", () => {
  const { elements, stats } = cypherToElements([
    record({ g: gene, t: term, r: ann }),
    record({ g: gene, t: term, r: ann }),
  ]);
  assert.equal(elements.edges.length, 1);
  assert.equal(stats.duplicateEdges, 1);
});

// --- properties ----------------------------------------------------------

test("properties can be filtered or dropped", () => {
  const only = cypherToElements([record({ g: gene })], { properties: ["symbol"] });
  assert.equal(only.elements.nodes[0].data.symbol, "BRCA1");
  assert.equal(only.elements.nodes[0].data.ensembl_id, undefined);

  const none = cypherToElements([record({ g: gene })], { properties: false });
  assert.equal(none.elements.nodes[0].data.symbol, undefined);
  assert.equal(none.elements.nodes[0].data.id, "4:db:1");   // id always kept
});

test("coerce unwraps driver integers and protects precision", () => {
  assert.equal(coerce(int(42)), 42);
  assert.equal(coerce({ low: 0, high: 2097152 }), "9007199254740992"); // > 2^53
  assert.equal(coerce(123n), 123);
  assert.equal(coerce(2n ** 70n), "1180591620717411303424");
  assert.deepEqual(coerce([int(1), int(2)]), [1, 2]);
  assert.equal(coerce(null), null);
  assert.equal(coerce("plain"), "plain");
});

test("integer-valued properties are unwrapped in element data", () => {
  const n = n4jNode(4, ["Gene"], { name: "x", degree: int(17) });
  const { elements } = cypherToElements([record({ n })]);
  assert.equal(elements.nodes[0].data.degree, 17);
});

// --- row shapes ----------------------------------------------------------

test("accepts records, plain objects and arrays as rows", () => {
  for (const row of [record({ g: gene }), { g: gene }, [gene]]) {
    const { elements } = cypherToElements([row]);
    assert.equal(elements.nodes.length, 1, JSON.stringify(row).slice(0, 40));
  }
});

test("handles Relate-style string ids with no Integer wrappers", () => {
  const rows = [{
    a: plainNode("g1", ["Gene"], { symbol: "TP53" }),
    b: plainNode("t1", ["Term"], { name: "apoptosis" }),
    r: plainRel("r1", "ANNOTATED_TO", "g1", "t1", { evidence: "IMP" }),
  }];
  const { elements, stats } = cypherToElements(rows);
  assert.equal(stats.danglingEdges, 0);
  assert.equal(elements.edges[0].data.source, "g1");
  assert.equal(elements.nodes[0].data.label, "TP53");
});

test("empty input yields empty elements", () => {
  const { elements, stats } = cypherToElements([]);
  assert.deepEqual(elements, { nodes: [], edges: [] });
  assert.equal(stats.rows, 0);
});

test("survives a self-referencing row object", () => {
  const row = { g: gene };
  row.self = row;
  assert.equal(cypherToElements([row]).elements.nodes.length, 1);
});

// --- Relate's own wire shapes -------------------------------------------

test("handles Relate CLI-style {id, kind} entities", () => {
  const rows = [{
    a: { id: 0, kind: "node", labels: ["Person"], properties: { name: "Alice" } },
    b: { id: 1, kind: "node", labels: ["Person"], properties: { name: "Bob" } },
    r: { id: 7, kind: "relationship", type: "KNOWS",
         startNodeId: 0, endNodeId: 1, properties: { since: 2020 } },
  }];
  const { elements, stats } = cypherToElements(rows);
  assert.equal(stats.danglingEdges, 0);
  assert.equal(elements.nodes.length, 2);
  assert.equal(elements.edges[0].data.source, "0");
  assert.equal(elements.edges[0].data.target, "1");
  assert.equal(elements.edges[0].data.since, 2020);
});

test("handles Query-API elementId entities", () => {
  const rows = [{
    a: { elementId: "4:rl-id:n0", labels: ["City"], properties: { name: "Oslo" } },
    b: { elementId: "4:rl-id:n1", labels: ["City"], properties: { name: "Bergen" } },
    r: { elementId: "5:rl-id:r0", type: "ROAD_TO", properties: {},
         startNodeElementId: "4:rl-id:n0", endNodeElementId: "4:rl-id:n1" },
  }];
  const { elements, stats } = cypherToElements(rows);
  assert.equal(stats.danglingEdges, 0);
  assert.equal(elements.edges[0].data.source, "4:rl-id:n0");
});
