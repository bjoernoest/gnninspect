"""Parse a GO annotation file (GAF 2.0/2.2) with its provenance columns.

The three columns that matter here are usually ignored:

    DB:Reference   (col 6)  PMIDs and GO_REFs backing the annotation
    Evidence Code  (col 7)  whether it is observation, inference or assertion
    With/From      (col 8)  for ISS/ISO/IBA..., WHAT the inference came from

That last one is the point. An ISS annotation on gene B names the source it was
inferred from, so B's annotation and its source are one result, not two.

Specification: https://geneontology.org/docs/go-annotation-file-gaf-format-2.2/
"""
from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

# GAF 2.2 column order, 0-indexed after splitting on tabs.
COL_DB = 0
COL_OBJECT_ID = 1
COL_SYMBOL = 2
COL_QUALIFIER = 3
COL_GO_ID = 4
COL_REFERENCE = 5
COL_EVIDENCE = 6
COL_WITH_FROM = 7
COL_ASPECT = 8
COL_OBJECT_NAME = 9
COL_SYNONYM = 10
COL_OBJECT_TYPE = 11
COL_TAXON = 12
COL_DATE = 13
COL_ASSIGNED_BY = 14
MIN_COLUMNS = 15          # GAF 2.0; 2.2 adds extension and gene-product-form

# --- evidence code classes -------------------------------------------------

#: Direct observation. Only these can be a primary source.
EXPERIMENTAL = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP"})
#: Observation at scale; still observation.
HIGH_THROUGHPUT = frozenset({"HTP", "HDA", "HMP", "HGI", "HEP"})
#: Inferred from another annotation -- With/From names which.
DERIVED = frozenset({"ISS", "ISO", "ISA", "ISM", "ISC", "IGC", "RCA"})
#: Inferred from a phylogenetic tree; also derived, via the reference tree.
PHYLOGENETIC = frozenset({"IBA", "IBD", "IKR", "IRD"})
#: An author's statement, traceable or not. A claim, not data.
AUTHOR = frozenset({"TAS", "NAS"})
#: The curator's own reasoning.
CURATOR = frozenset({"IC"})
#: Explicitly no data.
NO_DATA = frozenset({"ND"})
#: Electronic, uncurated.
ELECTRONIC = frozenset({"IEA"})

CLASSES = {
    "experimental": EXPERIMENTAL,
    "high_throughput": HIGH_THROUGHPUT,
    "derived": DERIVED,
    "phylogenetic": PHYLOGENETIC,
    "author": AUTHOR,
    "curator": CURATOR,
    "no_data": NO_DATA,
    "electronic": ELECTRONIC,
}


def evidence_class(code: str) -> str:
    code = (code or "").strip().upper()
    for name, codes in CLASSES.items():
        if code in codes:
            return name
    return "unknown"


#: Codes whose support comes from elsewhere, so the annotation is not itself
#: independent evidence.
INHERITS_SUPPORT = DERIVED | PHYLOGENETIC | ELECTRONIC

PMID_RE = re.compile(r"^PMID:(\d+)$", re.IGNORECASE)
GO_REF_RE = re.compile(r"^GO_REF:\d+$", re.IGNORECASE)


# --- records ---------------------------------------------------------------

@dataclass(frozen=True)
class Annotation:
    db: str
    object_id: str
    symbol: str
    go_id: str
    evidence: str
    qualifier: str = ""
    references: tuple[str, ...] = ()
    with_from: tuple[str, ...] = ()
    aspect: str = ""
    synonyms: tuple[str, ...] = ()
    taxon: str = ""
    date: str = ""
    assigned_by: str = ""

    @property
    def entity(self) -> str:
        """Canonical entity id as the GAF states it, e.g. UniProtKB:P38398."""
        return f"{self.db}:{self.object_id}" if self.db else self.object_id

    @property
    def key(self) -> str:
        """Identity of this annotation: entity, term, code and reference."""
        refs = ",".join(sorted(self.references))
        return f"{self.entity}|{self.go_id}|{self.evidence}|{refs}"

    @property
    def negated(self) -> bool:
        return "NOT" in self.qualifier.upper()

    @property
    def evidence_class(self) -> str:
        return evidence_class(self.evidence)

    @property
    def pmids(self) -> tuple[str, ...]:
        return tuple(
            f"PMID:{m.group(1)}"
            for m in (PMID_RE.match(r.strip()) for r in self.references)
            if m
        )

    @property
    def go_refs(self) -> tuple[str, ...]:
        return tuple(r for r in self.references if GO_REF_RE.match(r.strip()))

    @property
    def inherits_support(self) -> bool:
        return self.evidence.strip().upper() in INHERITS_SUPPORT

    @property
    def is_observation(self) -> bool:
        return self.evidence_class in {"experimental", "high_throughput"}

    def identifiers(self) -> tuple[str, ...]:
        """Every string this annotation's gene can be looked up by."""
        out = [self.entity, self.object_id]
        if self.symbol:
            out.append(self.symbol)
        out.extend(self.synonyms)
        return tuple(dict.fromkeys(i for i in out if i))


def _split_multi(value: str) -> tuple[str, ...]:
    """GAF uses | for alternatives and , for conjunction; both are separators
    when the question is 'what does this rest on'."""
    if not value or value == "-":
        return ()
    parts = re.split(r"[|,]", value)
    return tuple(p.strip() for p in parts if p.strip() and p.strip() != "-")


def parse_line(line: str) -> Annotation | None:
    """-> Annotation, or None for a comment, blank or malformed line."""
    if not line or line.startswith("!"):
        return None
    fields = line.rstrip("\n\r").split("\t")
    if len(fields) < MIN_COLUMNS:
        return None
    get = lambda i: fields[i].strip() if i < len(fields) else ""
    go_id = get(COL_GO_ID)
    if not go_id:
        return None
    return Annotation(
        db=get(COL_DB),
        object_id=get(COL_OBJECT_ID),
        symbol=get(COL_SYMBOL),
        go_id=go_id,
        evidence=get(COL_EVIDENCE).upper(),
        qualifier=get(COL_QUALIFIER),
        references=_split_multi(get(COL_REFERENCE)),
        with_from=_split_multi(get(COL_WITH_FROM)),
        aspect=get(COL_ASPECT),
        synonyms=_split_multi(get(COL_SYNONYM)),
        taxon=get(COL_TAXON),
        date=get(COL_DATE),
        assigned_by=get(COL_ASSIGNED_BY),
    )


def parse(lines: Iterable[str], aspects: set[str] | None = None,
          include_negated: bool = False) -> Iterator[Annotation]:
    """Stream annotations. `aspects` filters on P/F/C; negated rows are dropped
    by default, since a NOT annotation is not support for anything."""
    for line in lines:
        annotation = parse_line(line)
        if annotation is None:
            continue
        if aspects and annotation.aspect not in aspects:
            continue
        if annotation.negated and not include_negated:
            continue
        yield annotation


def parse_file(path: str | Path, **kwargs) -> Iterator[Annotation]:
    """Reads .gaf or .gaf.gz."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        yield from parse(handle, **kwargs)
