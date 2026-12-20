/**
 * cypherToElements -- Cypher results to Cytoscape.js elements.
 *
 * Driver-agnostic by design: values are recognised by shape, not by class, so
 * the same function handles neo4j-driver records and Relate's WASM results
 * without importing either.
 *
 *   import { cypherToElements } from "./cypher-to-elements.js";
 *
 *   const { elements, stats } = cypherToElements(records);
 *   const cy = cytoscape({ container, elements });
 *
 * @module cypher-to-elements
 */

/** @typedef {{ data: Record<string, any>, classes?: string }} CyElement */

const DEFAULTS = {
  /** Extract a stable id. Return a string, or null to fall back. */
  nodeId: null,
  edgeId: null,
  /** Pick the display label. Default: name/title/id-ish property, else the id. */
  nodeLabel: null,
  edgeLabel: null,
  /** Put node labels / relationship type into `classes` for styling. */
  classes: true,
  /** true (all), false (none), or an array of property names. */
  properties: true,
  /** "drop" | "stub" | "error" -- edges whose endpoints are absent. */
  danglingEdges: "drop",
  /** Prefix applied to synthesised stub node ids. */
  stubPrefix: "stub:",
};

const LABEL_CANDIDATES = ["name", "title", "label", "symbol", "id"];

// ---------------------------------------------------------------------------
// value coercion
// ---------------------------------------------------------------------------

/** neo4j-driver Integer: {low, high}. Narrow enough not to catch real data. */
const isIntegerLike = (v) =>
  v !== null &&
  typeof v === "object" &&
  typeof v.low === "number" &&
  typeof v.high === "number" &&
  Object.keys(v).length === 2;

/**
 * Turn a driver value into something Cytoscape and JSON can hold.
 * Large integers become strings rather than losing precision silently.
 */
export function coerce(value) {
  if (value === null || value === undefined) return null;
  if (isIntegerLike(value)) {
    const n = value.high * 2 ** 32 + (value.low >>> 0);
    return Number.isSafeInteger(n) ? n : String(n);
  }
  if (typeof value === "bigint") {
    return value >= BigInt(Number.MIN_SAFE_INTEGER) &&
      value <= BigInt(Number.MAX_SAFE_INTEGER)
      ? Number(value)
      : value.toString();
  }
  if (Array.isArray(value)) return value.map(coerce);
  if (value instanceof Date) return value.toISOString();
  if (typeof value === "object") {
    // Temporal / spatial types expose a meaningful toString(); anything else
    // plain is passed through field by field.
    if (typeof value.toString === "function" &&
        value.toString !== Object.prototype.toString) {
      return value.toString();
    }
    return Object.fromEntries(
      Object.entries(value).map(([k, v]) => [k, coerce(v)])
    );
  }
  return value;
}

/** Stringify any identity the drivers use: elementId, identity, or a number. */
function idString(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "bigint") {
    return String(value);
  }
  if (isIntegerLike(value)) return String(coerce(value));
  if (typeof value.toString === "function") return value.toString();
  return null;
}

// ---------------------------------------------------------------------------
// shape detection
// ---------------------------------------------------------------------------

const isObj = (v) => v !== null && typeof v === "object";

export function isNodeLike(v) {
  return (
    isObj(v) &&
    Array.isArray(v.labels) &&
    isObj(v.properties) &&
    (v.elementId !== undefined ||
      v.identity !== undefined ||
      v.id !== undefined)
  );
}

export function isRelationshipLike(v) {
  if (!isObj(v) || typeof v.type !== "string" || !isObj(v.properties)) {
    return false;
  }
  return (
    v.startNodeElementId !== undefined ||
    v.endNodeElementId !== undefined ||
    v.startNodeId !== undefined ||
    v.endNodeId !== undefined ||
    v.startNode !== undefined ||
    v.endNode !== undefined ||
    v.start !== undefined ||
    v.end !== undefined
  );
}

export function isPathLike(v) {
  if (!isObj(v)) return false;
  if (Array.isArray(v.segments)) return true;
  return isNodeLike(v.start) && Array.isArray(v.relationships);
}

// ---------------------------------------------------------------------------
// extraction
// ---------------------------------------------------------------------------

function nodeIdentity(node, opts) {
  const custom = opts.nodeId ? opts.nodeId(node) : null;
  if (custom !== null && custom !== undefined) return String(custom);
  return idString(node.elementId ?? node.identity ?? node.id);
}

function relEndpoints(rel) {
  return {
    source: idString(
      rel.startNodeElementId ?? rel.startNodeId ?? rel.startNode ?? rel.start
    ),
    target: idString(
      rel.endNodeElementId ?? rel.endNodeId ?? rel.endNode ?? rel.end
    ),
  };
}

function pickProperties(properties, opts) {
  if (opts.properties === false) return {};
  const entries = Object.entries(properties);
  const kept = Array.isArray(opts.properties)
    ? entries.filter(([k]) => opts.properties.includes(k))
    : entries;
  return Object.fromEntries(kept.map(([k, v]) => [k, coerce(v)]));
}

function deriveLabel(properties, fallback) {
  for (const key of LABEL_CANDIDATES) {
    const v = properties[key];
    if (typeof v === "string" && v.length) return v;
    if (typeof v === "number") return String(v);
  }
  return fallback;
}

/** Cytoscape classes must be valid identifiers; spaces split them apart. */
function sanitizeClass(name) {
  return String(name).replace(/[^\w-]/g, "_");
}

// ---------------------------------------------------------------------------
// walk
// ---------------------------------------------------------------------------

/**
 * Collect every node and relationship reachable from a record value, however
 * deeply nested -- lists of paths, maps of lists, collect() output.
 */
function walk(value, sink, seen) {
  if (value === null || value === undefined) return;

  if (isNodeLike(value)) {
    sink.node(value);
    return;
  }
  if (isRelationshipLike(value)) {
    sink.rel(value);
    return;
  }
  if (isPathLike(value) && Array.isArray(value.segments)) {
    for (const seg of value.segments) {
      walk(seg.start, sink, seen);
      walk(seg.relationship, sink, seen);
      walk(seg.end, sink, seen);
    }
    return;
  }
  if (isPathLike(value)) {
    walk(value.start, sink, seen);
    for (const r of value.relationships) walk(r, sink, seen);
    if (value.end !== undefined) walk(value.end, sink, seen);
    return;
  }
  if (Array.isArray(value)) {
    for (const v of value) walk(v, sink, seen);
    return;
  }
  if (isObj(value)) {
    // Guard against cycles in driver objects before recursing into a map.
    if (seen.has(value)) return;
    seen.add(value);
    for (const v of Object.values(value)) walk(v, sink, seen);
  }
}

/** Normalise one row into an iterable of values, whatever the driver returns. */
function rowValues(row) {
  if (row === null || row === undefined) return [];
  // neo4j-driver Record
  if (typeof row.get === "function" && Array.isArray(row.keys)) {
    return row.keys.map((k) => row.get(k));
  }
  if (typeof row.toObject === "function") return Object.values(row.toObject());
  if (Array.isArray(row)) return row;
  if (isObj(row)) return Object.values(row);
  return [row];
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

/**
 * @param {Iterable<any>} rows  driver records, or anything row-shaped
 * @param {Partial<typeof DEFAULTS>} [options]
 * @returns {{ elements: { nodes: CyElement[], edges: CyElement[] },
 *             stats: Record<string, any> }}
 */
export function cypherToElements(rows, options = {}) {
  const opts = { ...DEFAULTS, ...options };
  if (!["drop", "stub", "error"].includes(opts.danglingEdges)) {
    throw new TypeError(
      `danglingEdges must be "drop", "stub" or "error", got ${JSON.stringify(opts.danglingEdges)}`
    );
  }

  const nodes = new Map();      // assigned id -> CyElement
  const aliases = new Map();    // native elementId/identity -> assigned id
  const rels = new Map();       // id -> { element, source, target }
  const stats = {
    rows: 0,
    nodes: 0,
    edges: 0,
    duplicateNodes: 0,
    duplicateEdges: 0,
    danglingEdges: 0,
    stubNodes: 0,
    skipped: { nodesWithoutId: 0, edgesWithoutId: 0, edgesWithoutEndpoints: 0 },
  };

  const sink = {
    node(n) {
      const id = nodeIdentity(n, opts);
      if (id === null) {
        stats.skipped.nodesWithoutId++;
        return;
      }
      if (nodes.has(id)) {
        stats.duplicateNodes++;
        return;
      }
      const props = pickProperties(n.properties, opts);
      const label = opts.nodeLabel
        ? opts.nodeLabel(n)
        : deriveLabel(n.properties, id);
      const el = {
        data: { id, label, labels: n.labels.slice(), ...props },
      };
      if (opts.classes && n.labels.length) {
        el.classes = n.labels.map(sanitizeClass).join(" ");
      }
      nodes.set(id, el);

      // Relationships always report native identities. With a custom nodeId
      // the two differ, so remember the mapping or every edge looks dangling.
      const native = idString(n.elementId ?? n.identity ?? n.id);
      if (native !== null && native !== id) aliases.set(native, id);
    },

    rel(r) {
      const custom = opts.edgeId ? opts.edgeId(r) : null;
      const id = custom !== null && custom !== undefined
        ? String(custom)
        : idString(r.elementId ?? r.identity ?? r.id);
      if (id === null) {
        stats.skipped.edgesWithoutId++;
        return;
      }
      if (rels.has(id)) {
        stats.duplicateEdges++;
        return;
      }
      const { source, target } = relEndpoints(r);
      if (source === null || target === null) {
        stats.skipped.edgesWithoutEndpoints++;
        return;
      }
      const props = pickProperties(r.properties, opts);
      const label = opts.edgeLabel ? opts.edgeLabel(r) : r.type;
      const el = {
        data: { id, source, target, label, type: r.type, ...props },
      };
      if (opts.classes) el.classes = sanitizeClass(r.type);
      rels.set(id, { element: el, source, target });
    },
  };

  const seen = new WeakSet();
  for (const row of rows) {
    stats.rows++;
    for (const value of rowValues(row)) walk(value, sink, seen);
  }

  // Resolve endpoints only once every row has been seen: a relationship may
  // arrive before the row that carries its end nodes.
  const resolve = (id) =>
    nodes.has(id) ? id : (aliases.has(id) ? aliases.get(id) : null);

  const edges = [];
  const dangling = [];
  for (const { element, source, target } of rels.values()) {
    const src = resolve(source);
    const tgt = resolve(target);
    const missing = [];
    if (src === null) missing.push(source);
    if (tgt === null) missing.push(target);
    if (!missing.length) {
      element.data.source = src;
      element.data.target = tgt;
      edges.push(element);
      continue;
    }
    stats.danglingEdges++;
    dangling.push({ id: element.data.id, missing });
    if (opts.danglingEdges === "stub") {
      for (const id of missing) {
        if (!nodes.has(id)) {
          nodes.set(id, {
            data: { id, label: `${opts.stubPrefix}${id}`, labels: [], stub: true },
            classes: "stub",
          });
          stats.stubNodes++;
        }
      }
      // Keep whichever endpoint did resolve; stub stands in for the other.
      element.data.source = src ?? source;
      element.data.target = tgt ?? target;
      edges.push(element);
    }
    // "drop": the edge is simply not pushed.
  }

  if (opts.danglingEdges === "error" && dangling.length) {
    const sample = dangling.slice(0, 3)
      .map((d) => `${d.id} -> missing ${d.missing.join(", ")}`)
      .join("; ");
    throw new Error(
      `cypherToElements: ${dangling.length} relationship(s) reference nodes that ` +
      `were not returned (${sample}). Return both endpoints in the query, or ` +
      `set danglingEdges to "drop" or "stub".`
    );
  }

  stats.nodes = nodes.size;
  stats.edges = edges.length;
  stats.dangling = dangling;

  return { elements: { nodes: [...nodes.values()], edges }, stats };
}

export default cypherToElements;
