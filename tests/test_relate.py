"""The checks that need a real Relate, not a fake connection.

Everything else in tests/ runs against fakes, which proves the Cypher is
assembled as intended and nothing about whether the engine accepts it. This
file is the other half: it writes real packages, reads them back through the
named queries, and transcodes one for the browser.

    pip install relate-db
    python tests/test_relate.py

Skips, rather than fails, when relate is not installed.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def skip(name, why):
    print(f"SKIP  {name} ({why})")


try:
    import relate
except ImportError:
    skip("every check in this file", "pip install relate-db")
    print("\nnothing to run")
    sys.exit(0)

from gnninspect.agent.queries import ALL, DEFAULTS
from gnninspect.agent.verify_citations import Verifier
from gnninspect.browser import republish_for_browser
from gnninspect.store import BROWSER_FORMATS, ENVIRONMENT_VARIABLE
from gnninspect.store import connect as connect_store
from gnninspect.evidence import (
    EvidenceEdge, Explanation, Prediction, sanity_flags,
)
from gnninspect.package_relate import (
    add_evidence_source, write_literature, write_package,
)

LABELS = {"Gene", "Term"}
RELS = {"INTERACTS_WITH", "ANNOTATED_TO", "CO_EXPRESSED"}
KEYS = {"Gene": "ensembl_id", "Term": "go_id"}
SCHEMA = dict(node_labels=LABELS, rel_types=RELS, key_properties=KEYS)


def make_predictions(count, *, with_context_flags=True, model="demo", version="1"):
    """`count` predictions, each resting on four interactions.

    With `with_context_flags` false the flags are what an adapter for a model
    with no curated neighbourhood and no ontology produces: hub concentration
    and nothing else.
    """
    predictions = []
    for i in range(count):
        evidence = [
            EvidenceEdge(f"G{i}", "INTERACTS_WITH", f"P{j}", 0.9 - 0.1 * j, 1,
                         "Gene", "Gene")
            for j in range(4)
        ]
        p = Prediction(
            src_key=f"G{i}", dst_key=f"T{i % 5}", src_label="Gene", dst_label="Term",
            score=1.0 - i / (count * 2), model=model, version=version, rank=i + 1,
            explanation=Explanation("gnnexplainer", evidence, 400, 0.7, 0.1),
        )
        if with_context_flags:
            p.flags = sanity_flags(
                p,
                neighbour_terms={f"P0": {f"T{i % 5}"}},
                annotations={("P0", f"T{i % 5}"): "IDA"},
                annotated_terms={f"G{i}": set()},
                ancestors={f"T{i % 5}": set()},
                training_rel_types={"CO_EXPRESSED"},
            )
        else:
            p.flags = sanity_flags(p)
        predictions.append(p)
    return predictions


work = Path(tempfile.mkdtemp(prefix="gnninspect-relate-"))
try:
    # --- a package the engine accepts -------------------------------------

    conn = relate.connect(":memory:")
    predictions = make_predictions(20)
    counts = write_package(
        conn, predictions,
        context_edges=[
            ("INTERACTS_WITH", "Gene", "G0", "Gene", "P0", {"score": 0.8}),
            # The curated support the triage queries look for: a partner that
            # already carries the predicted term, with its evidence code.
            ("ANNOTATED_TO", "Gene", "P0", "Term", "T0", {"evidence": "IDA"}),
        ],
        manifest={"source": "test", "snapshot": "fixture_2026"},
        node_properties={("Gene", "G0"): {"symbol": "BRCA1"}},
        **SCHEMA,
    )
    check("a package writes against a real engine",
          counts["predictions"] == 20 and counts["explanations"] == 20, str(counts))

    stored = list(conn.execute(
        "MATCH (p:Prediction) RETURN count(p) AS c", {}))[0]["c"]
    check("every prediction is in the store", stored == 20, str(stored))
    endpoints = list(conn.execute(
        "MATCH (:Prediction)-[:PREDICTS_SUBJECT]->(g:Gene) RETURN count(g) AS c",
        {}))[0]["c"]
    check("predictions are joined to their subject", endpoints == 20, str(endpoints))
    symbol = list(conn.execute(
        "MATCH (g:Gene {ensembl_id: 'G0'}) RETURN g.symbol AS s", {}))[0]["s"]
    check("node properties survive the batch", symbol == "BRCA1", str(symbol))

    # Writing the same package twice must not duplicate anything: the ids are
    # content-derived, so a rerun is a MERGE.
    write_package(conn, predictions, manifest={"source": "test"}, **SCHEMA)
    again = list(conn.execute(
        "MATCH (p:Prediction) RETURN count(p) AS c", {}))[0]["c"]
    check("rewriting a package is idempotent", again == 20, str(again))

    # --- every named query runs -------------------------------------------

    one = predictions[0].id
    for name, query in ALL.items():
        params = dict(DEFAULTS.get(name, {}))
        if "$id" in query:
            params["id"] = one
        try:
            rows = list(conn.execute(query, params))
            check(f"the {name} query runs and returns rows",
                  name in {"unexplained"} or len(rows) > 0, f"{len(rows)} row(s)")
        except Exception as exc:
            check(f"the {name} query runs and returns rows", False,
                  f"{type(exc).__name__}: {exc}")

    evidence_rows = list(conn.execute(ALL["evidence"], {"id": one, "limit": 20}))
    check("evidence comes back ranked by weight",
          [r["rank"] for r in evidence_rows] == [1, 2, 3, 4],
          str([r["rank"] for r in evidence_rows]))
    quality = list(conn.execute(ALL["explanation_quality"], {"id": one}))[0]
    check("the denominator is readable from the store",
          quality["kept_edges"] == 4 and quality["candidate_edges"] == 400,
          str(dict(quality)))

    # --- triage must not silently drop a model without the GO flags --------

    bare = relate.connect(":memory:")
    bare_predictions = make_predictions(10, with_context_flags=False)
    write_package(bare, bare_predictions, **SCHEMA)
    rows = list(bare.execute(ALL["triage"], DEFAULTS["triage"]))
    check("triage returns a model that carries no ontology flags",
          len(rows) == 10, f"{len(rows)} of 10 rows")
    check("the absent flags come back as null, not as a verdict",
          rows[0]["circular"] is None and rows[0]["neighbours"] is None,
          str(dict(rows[0])))

    hubby = make_predictions(1, with_context_flags=False)
    hubby[0].flags["hub_concentration"] = 0.95
    write_package(bare, hubby, **SCHEMA)
    kept = list(bare.execute(ALL["triage"], DEFAULTS["triage"]))
    check("a flag that IS present still filters",
          all(r["hub"] is None or r["hub"] <= 0.5 for r in kept),
          str([r["hub"] for r in kept]))

    # --- layering ----------------------------------------------------------

    layer = add_evidence_source(
        conn, predictions[:5], source="biogrid",
        context_edges=[("CO_EXPRESSED", "Gene", "G0", "Gene", "P1", {})],
        **SCHEMA,
    )
    check("a layer attaches without rebuilding", layer["predictions"] == 5, str(layer))
    after = list(conn.execute("MATCH (p:Prediction) RETURN count(p) AS c", {}))[0]["c"]
    check("layering adds no duplicate predictions", after == 20, str(after))
    manifests = [r["id"] for r in conn.execute(
        "MATCH (m:PackageManifest) RETURN m.id AS id ORDER BY m.id", {})]
    check("each layer records its own manifest",
          manifests == ["biogrid", "test"], str(manifests))

    lit = write_literature(
        conn,
        {f"{predictions[0].src_key}\x1f{predictions[0].dst_key}": {
            "status": "strong_candidates", "hit_count": 3,
            "query": "(BRCA1) AND (DNA repair)",
            "papers": [{"reference": "PMID:111", "title": "A paper",
                        "journal": "Nature", "year": "2019"}],
        }},
        predictions,
    )
    check("literature lands as candidates", lit["candidate_edges"] == 1, str(lit))
    status = list(conn.execute(
        "MATCH (p:Prediction {id: $id}) RETURN p.flag_literature_status AS s",
        {"id": one}))[0]["s"]
    check("the literature status lands on the prediction",
          status == "strong_candidates", str(status))

    # --- the citation verifier against a real store -------------------------

    verifier = Verifier(conn, KEYS)
    score = predictions[0].score
    report = verifier.verify(f"The model gives a score of {score:.4f} [pred:{one}].")
    check("a true citation verifies against a real store", report.ok, report.render())
    report = verifier.verify(f"The model gives a score of 0.0001 [pred:{one}].")
    check("an invented number fails against a real store", not report.ok)

    # --- a store written browser-ready --------------------------------------

    # The engine reads the format when it creates the store, so choosing it up
    # front is the cheap path; the transcode below is for stores that exist.
    import os

    os.environ.pop(ENVIRONMENT_VARIABLE, None)
    direct = work / "direct.rl"
    conn_direct = connect_store(direct)
    write_package(conn_direct, predictions, manifest={"source": "test"}, **SCHEMA)
    conn_direct.close()
    check("a store written through store.connect holds the package",
          direct.exists() and direct.stat().st_size > 0)
    check("the environment is left as it was found",
          ENVIRONMENT_VARIABLE not in os.environ,
          os.environ.get(ENVIRONMENT_VARIABLE, ""))

    os.environ[ENVIRONMENT_VARIABLE] = "markdown"
    connect_store(work / "restore.rl").close()
    check("an existing setting is restored, not clobbered",
          os.environ.get(ENVIRONMENT_VARIABLE) == "markdown",
          os.environ.get(ENVIRONMENT_VARIABLE, ""))
    os.environ.pop(ENVIRONMENT_VARIABLE, None)

    try:
        connect_store(work / "bad_format.rl", snapshot_format="parquet")
        check("a format the browser cannot read is refused by connect", False,
              "no error raised")
    except ValueError as exc:
        check("a format the browser cannot read is refused by connect",
              "snapshot_format" in str(exc))
    check("the default format is one the browser reads",
          "json" in BROWSER_FORMATS)

    reread = relate.connect(str(direct), read_only=True)
    direct_count = list(reread.execute(
        "MATCH (p:Prediction) RETURN count(p) AS c", {}))[0]["c"]
    reread.close()
    check("and it reopens with every prediction", direct_count == 20,
          str(direct_count))

    # --- a store the browser can open ---------------------------------------

    bundle = work / "package.rl"
    disk = relate.connect(str(bundle))
    write_package(disk, predictions, manifest={"source": "test"}, **SCHEMA)
    disk.close()

    web = republish_for_browser(bundle, work / "web" / "package.rl")
    check("the browser bundle is written", web.exists())
    reopened = relate.connect(str(web), read_only=True)
    count = list(reopened.execute(
        "MATCH (p:Prediction) RETURN count(p) AS c", {}))[0]["c"]
    reopened.close()
    check("the transcoded bundle holds the same predictions", count == 20, str(count))

    try:
        republish_for_browser(bundle, web)
        check("transcoding refuses to overwrite", False, "no error raised")
    except FileExistsError:
        check("transcoding refuses to overwrite", True)

    try:
        republish_for_browser(bundle, work / "bad.rl", snapshot_format="parquet")
        check("a format the browser cannot read is refused", False, "no error raised")
    except ValueError as exc:
        check("a format the browser cannot read is refused",
              "snapshot_format" in str(exc), str(exc))
finally:
    shutil.rmtree(work, ignore_errors=True)

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
