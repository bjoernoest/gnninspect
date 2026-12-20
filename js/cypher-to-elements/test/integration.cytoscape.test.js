/**
 * Does Cytoscape actually accept what we produce?
 *
 * The unit tests check the shape of the elements; only Cytoscape can say
 * whether it will take them. In particular it throws on an edge whose
 * endpoints are absent, which is the failure this library exists to prevent.
 *
 * Skipped if cytoscape is not installed: `npm i -D cytoscape`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { cypherToElements } from "../cypher-to-elements.js";

let cytoscape = null;
try {
  ({ default: cytoscape } = await import("cytoscape"));
} catch {
  /* left null; every test below is skipped */
}
const skip = cytoscape ? false : "cytoscape is not installed (npm i -D cytoscape)";

const node = (id, labels, properties) => ({ elementId: id, labels, properties });
const rel = (id, type, start, end, properties = {}) => ({
  elementId: id, type, properties,
  startNodeElementId: start, endNodeElementId: end,
});

const ROWS = [{
  a: node("n1", ["Gene"], { symbol: "BRCA1", degree: { low: 17, high: 0 } }),
  b: node("n2", ["Term", "BiologicalProcess"], { name: "DNA repair" }),
  r: rel("r1", "ANNOTATED_TO", "n1", "n2", { evidence: "IDA" }),
}];

test("Cytoscape accepts the elements and keeps the data", { skip }, () => {
  const { elements } = cypherToElements(ROWS);
  const cy = cytoscape({ headless: true, elements });

  assert.equal(cy.nodes().length, 2);
  assert.equal(cy.edges().length, 1);
  assert.equal(cy.getElementById("n1").data("symbol"), "BRCA1");
  assert.equal(cy.getElementById("r1").data("evidence"), "IDA");
  // Driver integers must arrive as numbers, not {low, high}.
  assert.equal(cy.getElementById("n1").data("degree"), 17);
});

test("node labels are selectable as classes", { skip }, () => {
  const { elements } = cypherToElements(ROWS);
  const cy = cytoscape({ headless: true, elements });
  assert.equal(cy.$(".Gene").length, 1);
  assert.equal(cy.$(".BiologicalProcess").length, 1);
  assert.equal(cy.$(".ANNOTATED_TO").length, 1);
});

test("a dropped dangling edge leaves a graph Cytoscape will load", { skip }, () => {
  // The endpoint n2 is never returned: Cytoscape throws on such an edge.
  const rows = [{ a: ROWS[0].a, r: ROWS[0].r }];
  const { elements, stats } = cypherToElements(rows);
  assert.equal(stats.danglingEdges, 1);
  const cy = cytoscape({ headless: true, elements });
  assert.equal(cy.edges().length, 0);
  assert.equal(cy.nodes().length, 1);
});

test("a stubbed dangling edge loads with its placeholder", { skip }, () => {
  const rows = [{ a: ROWS[0].a, r: ROWS[0].r }];
  const { elements } = cypherToElements(rows, { danglingEdges: "stub" });
  const cy = cytoscape({ headless: true, elements });
  assert.equal(cy.edges().length, 1);
  assert.equal(cy.$(".stub").length, 1);
  assert.equal(cy.getElementById("r1").target().id(), "n2");
});

test("custom ids survive into the graph", { skip }, () => {
  const { elements } = cypherToElements(ROWS, {
    nodeId: (n) => n.properties.symbol ?? n.properties.name,
  });
  const cy = cytoscape({ headless: true, elements });
  assert.equal(cy.getElementById("BRCA1").length, 1);
  assert.equal(cy.getElementById("r1").source().id(), "BRCA1");
  assert.equal(cy.getElementById("r1").target().id(), "DNA repair");
});

test("a layout runs over the result without error", { skip }, () => {
  const { elements } = cypherToElements(ROWS);
  const cy = cytoscape({ headless: true, elements });
  cy.layout({ name: "grid" }).run();
  assert.ok(cy.nodes().every((n) => Number.isFinite(n.position("x"))));
});
