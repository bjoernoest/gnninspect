/**
 * Does a real neo4j-driver result convert?
 *
 * The unit tests build driver-shaped objects by hand from the documented
 * interface. This one uses the driver itself. It is READ-ONLY: it queries
 * whatever is already in the database and writes nothing.
 *
 * Needs neo4j-driver installed and:
 *   NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=... npm test
 */
import test from "node:test";
import assert from "node:assert/strict";
import { cypherToElements } from "../cypher-to-elements.js";

const { NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD } = process.env;

let neo4j = null;
try {
  ({ default: neo4j } = await import("neo4j-driver"));
} catch {
  /* left null */
}

const skip = !neo4j
  ? "neo4j-driver is not installed"
  : !NEO4J_URI || !NEO4J_PASSWORD
    ? "set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD to run"
    : false;

async function query(cypher) {
  const driver = neo4j.driver(
    NEO4J_URI, neo4j.auth.basic(NEO4J_USER || "neo4j", NEO4J_PASSWORD)
  );
  try {
    const { records } = await driver.executeQuery(cypher);
    return records;
  } finally {
    await driver.close();
  }
}

/** No {low, high} wrapper may survive into element data. */
function assertNoDriverIntegers(elements) {
  for (const element of [...elements.nodes, ...elements.edges]) {
    for (const [key, value] of Object.entries(element.data)) {
      assert.ok(
        !(value && typeof value === "object" && "low" in value && "high" in value),
        `${key} on ${element.data.id} is still a driver Integer`
      );
    }
  }
}

test("a real node-and-relationship query converts", { skip }, async () => {
  const records = await query("MATCH (a)-[r]->(b) RETURN a, r, b LIMIT 5");
  if (!records.length) {
    assert.fail("the database returned no relationships; point this at a "
                + "database with some data in it");
  }
  const { elements, stats } = cypherToElements(records);

  assert.ok(elements.nodes.length > 0, "no nodes were extracted");
  assert.ok(elements.edges.length > 0, "no edges were extracted");
  assert.equal(stats.danglingEdges, 0,
    "both endpoints were returned, so nothing should dangle");

  const ids = new Set(elements.nodes.map((n) => n.data.id));
  for (const edge of elements.edges) {
    assert.ok(ids.has(edge.data.source), `unresolved source ${edge.data.source}`);
    assert.ok(ids.has(edge.data.target), `unresolved target ${edge.data.target}`);
    assert.equal(typeof edge.data.id, "string");
  }
  assertNoDriverIntegers(elements);
});

test("a real path query expands", { skip }, async () => {
  const records = await query("MATCH p = (a)-[*1..2]->(b) RETURN p LIMIT 3");
  if (!records.length) return;             // no 2-hop paths: nothing to assert
  const { elements, stats } = cypherToElements(records);
  assert.ok(elements.nodes.length >= 2, "a path should yield its nodes");
  assert.ok(elements.edges.length >= 1, "a path should yield its relationships");
  assert.equal(stats.danglingEdges, 0, "a path carries both endpoints");
  assertNoDriverIntegers(elements);
});

test("returning a relationship alone leaves it dangling, and says so",
  { skip }, async () => {
    const records = await query("MATCH ()-[r]->() RETURN r LIMIT 5");
    if (!records.length) return;
    const { elements, stats } = cypherToElements(records);
    assert.equal(elements.edges.length, 0, "endpoints were not returned");
    assert.ok(stats.danglingEdges > 0, "the drop should be reported");
    assert.ok(stats.dangling[0].missing.length > 0);
  });
