"""Build the conformance packages: one that conforms, several that must not.

    python spec/conformance/build.py --out build/

Every store is written by the ordinary writer and then, for the negative
cases, damaged with Cypher -- so each case is a package a real writer could
plausibly produce by getting one thing wrong, not a hand-crafted file.

`cases.json` beside this script declares what the validator must say about
each one: the exact set of MUST rules it fails and of SHOULD rules it warns
on. A writer in another language can read `reference.json`, write that package
its own way, run its own validator, and compare against the same file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gnninspect.evidence import EvidenceEdge, Explanation, Prediction
from gnninspect.package_relate import write_package

HERE = Path(__file__).resolve().parent

#: The reference package, as data. This is the file another implementation
#: writes from; the .rl store is only one encoding of it.
REFERENCE = json.loads((HERE / "reference.json").read_text())


def _predictions(spec: dict) -> list[Prediction]:
    out = []
    for row in spec["predictions"]:
        explanation = row.get("explanation")
        out.append(Prediction(
            src_key=row["src_key"], dst_key=row["dst_key"],
            src_label=row["src_label"], dst_label=row["dst_label"],
            score=row["score"], model=spec["model"], version=spec["version"],
            rank=row.get("rank"),
            explanation=Explanation(
                method=explanation["method"],
                evidence=[
                    EvidenceEdge(
                        src_key=e["src"], rel_type=e["rel_type"], dst_key=e["dst"],
                        weight=e["weight"], hop=e.get("hop", 1),
                        src_label=e["src_label"], dst_label=e["dst_label"],
                    )
                    for e in explanation["evidence"]
                ],
                candidate_edges=explanation["candidate_edges"],
                fidelity=explanation.get("fidelity"),
                threshold=explanation.get("threshold"),
                hyperparameters=explanation.get("hyperparameters", {}),
            ) if explanation else None,
            flags=row.get("flags", {}),
        ))
    return out


def write_reference(path: Path, *, manifest: dict | None = None):
    """The package every other case starts from."""
    from gnninspect.store import connect

    spec = REFERENCE
    conn = connect(str(path))
    write_package(
        conn, _predictions(spec),
        node_labels=set(spec["node_labels"]),
        rel_types=set(spec["rel_types"]),
        key_properties=spec["key_properties"],
        node_properties={(label, key): props for label, key, props in
                         (tuple(item) for item in spec["node_properties"])},
        context_edges=[tuple(edge) for edge in spec["context_edges"]],
        manifest=dict(spec["manifest"] if manifest is None else manifest),
    )
    return conn


#: Each damage function takes an open connection and breaks exactly what its
#: case name says. The comment on each is the mistake it stands in for.
def _damage_silent_fidelity(conn):
    # A writer that packaged an unscored explanation and said nothing.
    conn.execute("MATCH (m:PackageManifest) REMOVE m.not_run__per_case_fidelity", {})


def _damage_bare_not_run(conn):
    # A writer that recorded the skip as a boolean instead of a reason.
    conn.execute(
        "MATCH (m:PackageManifest) SET m.not_run__per_case_fidelity = true", {})


def _damage_inconsistent_sparsity(conn):
    # The classic denominator mistake -- candidate_edges set to the number of
    # edges kept -- leaves sparsity disagreeing with it. The overstatement
    # itself is NOT detectable from a store (see "What this cannot check" in
    # the spec); the inconsistency it leaves behind is.
    conn.execute("MATCH (x:Explanation) SET x.candidate_edges = x.kept_edges", {})


def _damage_understated_denominator(conn):
    # A denominator smaller than the evidence it is the denominator for.
    conn.execute("MATCH (x:Explanation) SET x.candidate_edges = 1", {})


def _damage_forged_id(conn):
    # A prediction relabelled to another model without being rewritten, so its
    # id no longer derives from its own properties.
    conn.execute("MATCH (p:Prediction) SET p.model = 'someone_elses_model'", {})


def _damage_forged_method(conn):
    # An explanation relabelled to another method in place, so its id no longer
    # says which method's fidelity and sparsity it carries.
    conn.execute("MATCH (x:Explanation) SET x.method = 'pgexplainer'", {})


def _damage_undated_manifest(conn):
    # A layer with no record of when it was written, so a reader cannot tell
    # what came before what.
    conn.execute("MATCH (m:PackageManifest) REMOVE m.written_at", {})


def _damage_miscounted_kept_edges(conn):
    # A stored count that disagrees with the evidence actually linked.
    conn.execute("MATCH (x:Explanation) SET x.kept_edges = x.kept_edges + 3", {})


def _damage_no_manifest(conn):
    conn.execute("MATCH (m:PackageManifest) DETACH DELETE m", {})


def _damage_orphan_edge(conn):
    # An evidence edge that no longer resolves to the entity it is about.
    conn.execute("MATCH (e:Edge)-[r:FROM]->() DELETE r", {})


def _damage_scrambled_ranks(conn):
    # Ranks that do not follow the weights, so the order a reader sees is not
    # the order of the evidence.
    conn.execute(
        "MATCH (:Explanation)-[ev:EVIDENCE]->() "
        "SET ev.rank = CASE ev.rank WHEN 1 THEN 2 WHEN 2 THEN 1 ELSE ev.rank END",
        {})


DAMAGE = {
    "silent-fidelity": _damage_silent_fidelity,
    "bare-not-run": _damage_bare_not_run,
    "inconsistent-sparsity": _damage_inconsistent_sparsity,
    "understated-denominator": _damage_understated_denominator,
    "forged-id": _damage_forged_id,
    "forged-method": _damage_forged_method,
    "undated-manifest": _damage_undated_manifest,
    "miscounted-kept-edges": _damage_miscounted_kept_edges,
    "no-manifest": _damage_no_manifest,
    "orphan-edge": _damage_orphan_edge,
    "scrambled-ranks": _damage_scrambled_ranks,
}


def build_all(out: Path) -> dict[str, Path]:
    """Write every conformance package into `out`. Returns name -> path."""
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    path = out / "reference.rl"
    conn = write_reference(path)
    _close(conn)
    written["reference"] = path

    for name, damage in DAMAGE.items():
        path = out / f"{name}.rl"
        conn = write_reference(path)
        damage(conn)
        _close(conn)
        written[name] = path
    return written


def _close(conn):
    close = getattr(conn, "close", None)
    if close:
        close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="build/conformance",
                        help="where to write the stores")
    args = parser.parse_args(argv)
    for name, path in build_all(Path(args.out)).items():
        print(f"{name:26} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
