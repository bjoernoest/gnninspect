"""Check an agent's write-up against the evidence package it cites.

The citation rule in AGENT.md is only worth stating because it is mechanically
checkable: every id must resolve, and every number quoted must match what is
stored. This turns "please be careful" into a failing exit code.

    python -m gnninspect.agent.verify_citations --store evidence/v1.rl --text report.md

Claim detection is a heuristic and is reported separately from the hard checks,
which are citation resolution and numeric agreement.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

CITATION = re.compile(r"\[(pred|node|edge):([^\]\s][^\]]*)\]")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
NOTE = re.compile(r"^\s*(note|caveat|method|disclaimer)\s*:", re.IGNORECASE)

# A paragraph asserting something specific: a number (as a digit OR spelled
# out, since a model writing "three partners" would otherwise slip past), an
# accession, or a gene-symbol-shaped token. A heuristic, and deliberately
# generous: uncited claims are warnings, so a false positive costs a glance
# while a miss lets an unsupported sentence through.
CARDINALS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    "|dozens|hundreds|thousands"
)
CLAIMY = re.compile(
    r"\d|\bENS[A-Z]*\d{4,}|\bGO:\d{4,}|\b[A-Z]{2,}\d*\b"
    rf"|\b(?i:{CARDINALS})\b"
)

NUMBER_NEAR = re.compile(
    r"\b(score|weight|fidelity|sparsity|hub[_ ]concentration)\b"
    r"(?:\s+(?:of|is|was|at|=))?\s*:?\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

CAUSAL = [
    "causes", "caused by", "demonstrates", "proves", "proven", "confirms",
    "confirmed that", "is responsible for", "shows that the gene",
    "establishes", "definitively",
]


class Connection(Protocol):
    def execute(self, query: str, params: dict | None = ...) -> Any: ...


@dataclass
class Report:
    citations: int = 0
    unresolved: list[tuple[str, str]] = field(default_factory=list)
    numeric_mismatches: list[dict] = field(default_factory=list)
    uncited_claims: list[str] = field(default_factory=list)
    causal_language: list[tuple[str, str]] = field(default_factory=list)

    @property
    def hard_failures(self) -> int:
        return len(self.unresolved) + len(self.numeric_mismatches)

    @property
    def ok(self) -> bool:
        return self.hard_failures == 0

    def render(self) -> str:
        lines = [f"citations: {self.citations}"]
        for kind, ident in self.unresolved:
            lines.append(f"FAIL  unresolved {kind}: {ident}")
        for m in self.numeric_mismatches:
            lines.append(
                f"FAIL  {m['field']} quoted as {m['quoted']} "
                f"but stored as {m['stored']} ({m['kind']}:{m['id']})"
            )
        for para in self.uncited_claims:
            lines.append(f"WARN  claim without a citation: {para[:70]}...")
        for word, para in self.causal_language:
            lines.append(f"WARN  causal language {word!r}: {para[:60]}...")
        lines.append("OK" if self.ok else f"{self.hard_failures} hard failure(s)")
        return "\n".join(lines)


class Verifier:
    def __init__(self, conn: Connection, key_properties: dict[str, str],
                 tolerance: float = 1e-6):
        self.conn = conn
        self.key_properties = dict(key_properties)
        self.tolerance = tolerance
        self._resolved: dict[tuple[str, str], bool] = {}

    # -- resolution --------------------------------------------------------

    def _rows(self, query: str, params: dict) -> list:
        result = self.conn.execute(query, params)
        return list(result) if result is not None else []

    def resolve(self, kind: str, ident: str) -> bool:
        cached = self._resolved.get((kind, ident))
        if cached is not None:
            return cached
        found = False
        if kind == "pred":
            found = bool(self._rows(
                "MATCH (p:Prediction {id: $id}) RETURN p.id AS id", {"id": ident}))
        elif kind == "edge":
            found = bool(self._rows(
                "MATCH (e:Edge {key: $key}) RETURN e.key AS key", {"key": ident}))
        elif kind == "node":
            for label, key_prop in self.key_properties.items():
                rows = self._rows(
                    f"MATCH (n:`{label}` {{`{key_prop}`: $key}}) RETURN $key AS key",
                    {"key": ident},
                )
                if rows:
                    found = True
                    break
        self._resolved[(kind, ident)] = found
        return found

    # -- stored values ------------------------------------------------------

    def stored_values(self, kind: str, ident: str) -> dict[str, float]:
        """Numbers the write-up is allowed to quote next to this citation."""
        out: dict[str, float] = {}
        if kind == "pred":
            rows = self._rows(
                "MATCH (p:Prediction {id: $id})"
                " OPTIONAL MATCH (p)-[:EXPLAINED_BY]->(x:Explanation)"
                " RETURN p.score AS score,"
                " p.flag_hub_concentration AS hub_concentration,"
                " x.fidelity AS fidelity, x.sparsity AS sparsity",
                {"id": ident},
            )
            if rows:
                row = _as_dict(rows[0])
                for field_name in ("score", "hub_concentration", "fidelity", "sparsity"):
                    value = row.get(field_name)
                    if isinstance(value, (int, float)):
                        out[field_name] = float(value)
        elif kind == "edge":
            rows = self._rows(
                "MATCH (:Explanation)-[ev:EVIDENCE]->(e:Edge {key: $key})"
                " RETURN ev.weight AS weight",
                {"key": ident},
            )
            weights = [
                float(_as_dict(r)["weight"]) for r in rows
                if isinstance(_as_dict(r).get("weight"), (int, float))
            ]
            if weights:
                out["weight"] = weights
        return out

    # -- the check ----------------------------------------------------------

    def verify(self, text: str) -> Report:
        report = Report()
        for paragraph in _paragraphs(text):
            cites = CITATION.findall(paragraph)
            report.citations += len(cites)

            for kind, ident in cites:
                if not self.resolve(kind, ident.strip()):
                    pair = (kind, ident.strip())
                    if pair not in report.unresolved:
                        report.unresolved.append(pair)

            if not cites and _is_claim(paragraph):
                report.uncited_claims.append(paragraph.strip())

            for word in CAUSAL:
                if word in paragraph.lower():
                    report.causal_language.append((word, paragraph.strip()))

            self._check_numbers(paragraph, cites, report)
        return report

    def _check_numbers(self, paragraph: str, cites: list[tuple[str, str]],
                       report: Report) -> None:
        quoted = NUMBER_NEAR.findall(paragraph)
        if not quoted or not cites:
            return
        available: dict[str, list[float]] = {}
        origin: dict[str, tuple[str, str]] = {}
        for kind, ident in cites:
            for field_name, value in self.stored_values(kind, ident.strip()).items():
                values = value if isinstance(value, list) else [value]
                available.setdefault(field_name, []).extend(values)
                origin.setdefault(field_name, (kind, ident.strip()))

        for raw_field, raw_value in quoted:
            field_name = raw_field.lower().replace(" ", "_")
            if field_name not in available:
                continue    # nothing cited in this paragraph carries it
            value = float(raw_value)
            if not any(abs(value - v) <= max(self.tolerance, abs(v) * 1e-3)
                       for v in available[field_name]):
                kind, ident = origin[field_name]
                report.numeric_mismatches.append({
                    "field": field_name, "quoted": value,
                    "stored": available[field_name][0] if len(available[field_name]) == 1
                              else available[field_name],
                    "kind": kind, "id": ident,
                })


def _as_dict(row: Any) -> dict:
    if isinstance(row, dict):
        return row
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    return {}


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def _is_claim(paragraph: str) -> bool:
    stripped = paragraph.strip()
    if HEADING.match(stripped) or NOTE.match(stripped):
        return False
    if stripped.startswith(">"):
        return False
    return bool(CLAIMY.search(stripped))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--labels", default="Gene=ensembl_id,Term=go_id",
                    help="label=key_property pairs, comma separated")
    ap.add_argument("--strict", action="store_true",
                    help="treat uncited claims and causal language as failures")
    args = ap.parse_args(argv)

    key_properties = dict(
        pair.split("=", 1) for pair in args.labels.split(",") if "=" in pair
    )

    import relate

    conn = relate.connect(args.store)
    try:
        report = Verifier(conn, key_properties).verify(Path(args.text).read_text())
    finally:
        if hasattr(conn, "close"):
            conn.close()

    print(report.render())
    if not report.ok:
        return 1
    if args.strict and (report.uncited_claims or report.causal_language):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
