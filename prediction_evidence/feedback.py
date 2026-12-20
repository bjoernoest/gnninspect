"""Record what scientists did with a prediction, in a store that outlives runs.

Prediction ids are derived from (gene, term, model, version), so a retrained
model gives the same biological pair a different id. Feedback therefore attaches
to the PAIR, not the prediction: a verdict recorded against v1 is still there
when v2 proposes the same thing, which is the whole point of collecting it.

The feedback store is separate from any evidence package. Packages are
immutable per run; feedback accumulates across all of them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

PAIR_SEPARATOR = "\x1f"

#: What a scientist can say about a candidate. Keep this list short: a
#: vocabulary nobody can remember gets filled in with free text instead.
VERDICTS = {
    "queued": "accepted for testing, not yet done",
    "confirmed": "tested and the prediction held",
    "refuted": "tested and it did not hold",
    "already_known": "published already; a curation task, not a bench task",
    "not_testable": "no assay available to this group",
    "not_interesting": "outside what this group would pursue",
}

#: Verdicts that are evidence about the model rather than about priorities.
INFORMATIVE = frozenset({"confirmed", "refuted", "already_known"})

PMID = re.compile(r"^(?:PMID:)?\d{4,9}$")


def pair_key(src_key: str, dst_key: str) -> str:
    """Model-independent identity for a gene–term candidate."""
    return f"{src_key}{PAIR_SEPARATOR}{dst_key}"


def split_pair(key: str) -> tuple[str, str]:
    src, _, dst = key.partition(PAIR_SEPARATOR)
    return src, dst


class Connection(Protocol):
    def execute(self, query: str, params: dict | None = ...) -> Any: ...


@dataclass
class Verdict:
    src_key: str
    dst_key: str
    verdict: str
    by: str
    note: str = ""
    reference: str = ""      # a PMID, for already_known
    model: str = ""          # which run prompted it, for the record
    at: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(
                f"unknown verdict {self.verdict!r}; expected one of "
                f"{sorted(VERDICTS)}"
            )
        if self.verdict == "already_known" and not self.reference:
            raise ValueError(
                "already_known needs a reference; without one the claim cannot "
                "be checked and the prediction cannot be promoted to curation"
            )
        if self.reference and not PMID.match(self.reference):
            raise ValueError(
                f"reference {self.reference!r} is not a PMID; use PMID:12345678"
            )
        if not self.by.strip():
            raise ValueError("a verdict needs an author: who decided this?")
        self.at = self.at or datetime.now(timezone.utc).isoformat()

    @property
    def pair_key(self) -> str:
        return pair_key(self.src_key, self.dst_key)

    @property
    def informative(self) -> bool:
        return self.verdict in INFORMATIVE


SCHEMA = [
    "CREATE CONSTRAINT candidate_pair IF NOT EXISTS "
    "FOR (c:Candidate) REQUIRE c.pair_key IS UNIQUE",
]


class FeedbackStore:
    def __init__(self, conn: Connection):
        self.conn = conn

    def create_schema(self) -> None:
        for statement in SCHEMA:
            self.conn.execute(statement, {})

    def record(self, verdict: Verdict) -> None:
        """Append a verdict. Earlier ones are kept: a refuted prediction that
        is later confirmed is a fact about the work, not a correction."""
        self.conn.execute(
            "MERGE (c:Candidate {pair_key: $pair_key}) "
            "SET c.src_key = $src_key, c.dst_key = $dst_key "
            "CREATE (v:Verdict {verdict: $verdict, by: $by, at: $at, "
            "                   note: $note, reference: $reference, model: $model}) "
            "CREATE (c)-[:HAS_VERDICT]->(v)",
            {
                "pair_key": verdict.pair_key,
                "src_key": verdict.src_key,
                "dst_key": verdict.dst_key,
                "verdict": verdict.verdict,
                "by": verdict.by,
                "at": verdict.at,
                "note": verdict.note,
                "reference": verdict.reference,
                "model": verdict.model,
            },
        )

    def history(self, src_key: str, dst_key: str) -> list[dict]:
        rows = self.conn.execute(
            "MATCH (c:Candidate {pair_key: $pair_key})-[:HAS_VERDICT]->(v:Verdict) "
            "RETURN v.verdict AS verdict, v.by AS by, v.at AS at, "
            "       v.note AS note, v.reference AS reference, v.model AS model "
            "ORDER BY v.at",
            {"pair_key": pair_key(src_key, dst_key)},
        )
        return [_as_dict(r) for r in (rows or [])]

    def settled(self) -> set[str]:
        """Pair keys that already carry an informative verdict, so a later run
        does not put them back in front of the same scientist."""
        rows = self.conn.execute(
            "MATCH (c:Candidate)-[:HAS_VERDICT]->(v:Verdict) "
            "WHERE v.verdict IN $verdicts "
            "RETURN DISTINCT c.pair_key AS pair_key",
            {"verdicts": sorted(INFORMATIVE)},
        )
        return {_as_dict(r)["pair_key"] for r in (rows or [])}

    def labels(self) -> list[dict]:
        """Confirmed and refuted pairs: the evaluation set this work generates."""
        rows = self.conn.execute(
            "MATCH (c:Candidate)-[:HAS_VERDICT]->(v:Verdict) "
            "WHERE v.verdict IN ['confirmed', 'refuted'] "
            "RETURN c.src_key AS src_key, c.dst_key AS dst_key, "
            "       v.verdict AS verdict, v.at AS at "
            "ORDER BY v.at",
            {},
        )
        return [_as_dict(r) for r in (rows or [])]


def _as_dict(row: Any) -> dict:
    if isinstance(row, dict):
        return row
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    return {}


def main(argv=None):
    """Record a scientist's verdict.

        python -m prediction_evidence.feedback --store feedback.rl \
            --gene ENSG00000012048 --term GO:0006281 \
            --verdict refuted --by "A. Scientist" --note "no change in the assay"
    """
    import argparse

    ap = argparse.ArgumentParser(description="record a verdict on a candidate")
    ap.add_argument("--store", required=True)
    ap.add_argument("--gene", required=True)
    ap.add_argument("--term", required=True)
    ap.add_argument("--verdict", required=True, choices=sorted(VERDICTS))
    ap.add_argument("--by", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--reference", default="", help="PMID, required for already_known")
    ap.add_argument("--model", default="", help="which run prompted this")
    args = ap.parse_args(argv)

    entry = Verdict(
        src_key=args.gene, dst_key=args.term, verdict=args.verdict,
        by=args.by, note=args.note, reference=args.reference, model=args.model,
    )

    import relate

    conn = relate.connect(args.store)
    try:
        store = FeedbackStore(conn)
        store.create_schema()
        store.record(entry)
    finally:
        if hasattr(conn, "close"):
            conn.close()

    print(f"recorded {entry.verdict} for {entry.src_key} -> {entry.dst_key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
