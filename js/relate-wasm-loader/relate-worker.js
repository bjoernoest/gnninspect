/**
 * Dedicated module worker hosting the Relate WASM engine.
 *
 * OPFS-backed stores open in a dedicated worker only, which is the reason this
 * file exists. Keeping the engine here also keeps a large synchronous query
 * off the main thread.
 *
 * Spawned by relate-loader.js; not meant to be imported directly.
 */
import * as pkg from "@relate/relate-wasm";
import { createEngine } from "./relate-engine.js";

let engine = null;

const serialiseError = (err) => ({
  name: err?.name ?? "Error",
  message: err?.message ?? String(err),
  query: err?.query ?? null,
  detail:
    typeof err?.detail === "string"
      ? err.detail
      : err?.detail
        ? String(err.detail?.message ?? err.detail)
        : null,
});

self.onmessage = async (event) => {
  const { id, op, args = {} } = event.data ?? {};
  try {
    let value = null;

    switch (op) {
      case "open":
        engine = await createEngine(pkg, { wasm: args.wasm });
        value = await engine.open(args.spec);
        break;
      case "query":
        if (!engine) throw new Error("engine not open");
        value = await engine.query(args.cypher, args.params);
        break;
      case "replay":
        if (!engine) throw new Error("engine not open");
        value = { statements: await engine.replay(args.script) };
        break;
      case "dispose":
        engine?.dispose();
        engine = null;
        value = { disposed: true };
        break;
      default:
        throw new Error(`unknown op ${JSON.stringify(op)}`);
    }

    self.postMessage({ id, ok: true, value });
  } catch (err) {
    self.postMessage({ id, ok: false, error: serialiseError(err) });
  }
};
