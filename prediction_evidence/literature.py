"""Ask the literature whether a predicted gene–term link is already reported.

Europe PMC: free, no key, 10 requests/second per IP, HTTP 429 when exceeded.

This layer is deliberately not a classifier. It builds an auditable query,
retrieves candidates, and tiers them by where the gene and the process
co-occur. Deciding whether a paper actually makes the claim needs the abstract
read, which is the agent's job -- so the output says "candidates found", never
"reported".
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
USER_AGENT = "gene-function-pipeline/0.1 (evidence packaging; contact: set-me)"

#: Below this length a synonym matches half the corpus ("AT", "CO").
MIN_SYNONYM_LENGTH = 3

#: Europe PMC expands MeSH synonyms by default. Turned off here: the query
#: should say exactly what was searched for, so a brief can be audited.
DEFAULT_SYNONYM_EXPANSION = False


# ---------------------------------------------------------------------------
# query construction
# ---------------------------------------------------------------------------

def clean_phrase(phrase: str) -> str:
    """Strip what would break the query syntax; collapse whitespace."""
    cleaned = re.sub(r'["\\\\]', " ", str(phrase))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def usable_terms(terms: Iterable[str], minimum: int = MIN_SYNONYM_LENGTH) -> list[str]:
    """Deduplicate, drop the too-short, preserve order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        phrase = clean_phrase(raw)
        if len(phrase) < minimum:
            continue
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(phrase)
    return out


def _or_block(terms: Sequence[str], scope: str) -> str:
    if scope == "title_abstract":
        parts = [f'(TITLE:"{t}" OR ABSTRACT:"{t}")' for t in terms]
    else:
        parts = [f'"{t}"' for t in terms]
    return "(" + " OR ".join(parts) + ")"


def build_query(
    gene_terms: Sequence[str],
    process_terms: Sequence[str],
    *,
    scope: str = "all",
    extra: str = "",
) -> str:
    """A Europe PMC query for 'this gene in this process'.

    scope "all" searches everything Europe PMC indexes, including full text.
    scope "title_abstract" is stricter: a paper whose title or abstract names
    both is far more likely to be about the link than one mentioning each
    somewhere in its methods.
    """
    if scope not in {"all", "title_abstract"}:
        raise ValueError(f"unknown scope {scope!r}")
    genes = usable_terms(gene_terms)
    processes = usable_terms(process_terms)
    if not genes or not processes:
        raise ValueError(
            "need at least one usable gene term and one process term; "
            f"got genes={genes}, processes={processes}"
        )
    query = f"{_or_block(genes, scope)} AND {_or_block(processes, scope)}"
    if extra:
        query = f"{query} AND ({extra})"
    return query


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@dataclass
class Article:
    id: str
    source: str = ""
    pmid: str = ""
    doi: str = ""
    title: str = ""
    abstract: str = ""
    journal: str = ""
    year: str = ""
    cited_by: int = 0
    open_access: bool = False

    @property
    def reference(self) -> str:
        if self.pmid:
            return f"PMID:{self.pmid}"
        if self.doi:
            return f"doi:{self.doi}"
        return f"{self.source}:{self.id}" if self.source else self.id

    def citation(self) -> str:
        bits = [self.title.rstrip(".") if self.title else "(untitled)"]
        if self.journal:
            bits.append(self.journal)
        if self.year:
            bits.append(str(self.year))
        return f"{self.reference} — " + ", ".join(bits)


def parse_response(payload: dict) -> tuple[int, list[Article], str]:
    """-> (hitCount, articles, nextCursorMark). A zero-hit search is not an error."""
    results = (payload.get("resultList") or {}).get("result") or []
    articles = []
    for row in results:
        articles.append(Article(
            id=str(row.get("id", "")),
            source=str(row.get("source", "")),
            pmid=str(row.get("pmid", "") or ""),
            doi=str(row.get("doi", "") or ""),
            title=str(row.get("title", "") or ""),
            abstract=str(row.get("abstractText", "") or ""),
            journal=str(row.get("journalTitle", "") or ""),
            year=str(row.get("pubYear", "") or ""),
            cited_by=int(row.get("citedByCount", 0) or 0),
            open_access=str(row.get("isOpenAccess", "")).upper() in {"Y", "TRUE"},
        ))
    return int(payload.get("hitCount", 0) or 0), articles, str(payload.get("nextCursorMark", "") or "")


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------

class LiteratureError(RuntimeError):
    pass


class EuropePMC:
    """Rate-limited, cached client. The fetcher is injected so this is testable
    without network access."""

    def __init__(
        self,
        fetcher: Callable[[str, dict[str, str]], str] | None = None,
        *,
        cache_dir: str | Path | None = None,
        min_interval: float = 0.2,     # 5/s, half the published ceiling
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.monotonic,
        user_agent: str = USER_AGENT,
    ):
        self.fetcher = fetcher or _urllib_fetcher
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._sleep = sleep
        self._now = now
        self.user_agent = user_agent
        self._last_call = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    # -- cache -------------------------------------------------------------

    def _cache_path(self, params: dict[str, str]) -> Path | None:
        if not self.cache_dir:
            return None
        blob = json.dumps(params, sort_keys=True).encode()
        return self.cache_dir / f"{hashlib.sha256(blob).hexdigest()[:24]}.json"

    # -- request -----------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        page_size: int = 25,
        result_type: str = "core",
        cursor: str = "*",
        synonym: bool = DEFAULT_SYNONYM_EXPANSION,
        sort: str = "",
    ) -> tuple[int, list[Article], str]:
        if page_size > 1000:
            raise ValueError("pageSize maxes at 1000; 1001 returns an empty list")
        params = {
            "query": query,
            "format": "json",
            "resultType": result_type,
            "pageSize": str(page_size),
            "cursorMark": cursor,
            "synonym": "true" if synonym else "false",
        }
        if sort:
            params["sort"] = sort

        path = self._cache_path(params)
        if path and path.exists():
            self.cache_hits += 1
            return parse_response(json.loads(path.read_text()))

        payload = self._get(params)
        if path:
            path.write_text(json.dumps(payload))
        return parse_response(payload)

    def _get(self, params: dict[str, str]) -> dict:
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            elapsed = self._now() - self._last_call
            if elapsed < self.min_interval:
                self._sleep(self.min_interval - elapsed)
            try:
                body = self.fetcher(BASE_URL, {**params, "_ua": self.user_agent})
                self._last_call = self._now()
                self.requests_made += 1
                return json.loads(body)
            except RateLimited:
                # 10/s per IP; back off rather than hammering a free service.
                if attempt == self.max_retries:
                    raise LiteratureError(
                        f"Europe PMC rate limit after {attempt} attempts; "
                        f"lower the request rate or raise min_interval"
                    )
                self._sleep(delay)
                delay *= 2
            except json.JSONDecodeError as exc:
                raise LiteratureError(f"Europe PMC returned non-JSON: {exc}") from exc
        raise LiteratureError("unreachable")


class RateLimited(Exception):
    """HTTP 429 from Europe PMC."""


def _urllib_fetcher(url: str, params: dict[str, str]) -> str:
    import urllib.error
    import urllib.request

    user_agent = params.pop("_ua", USER_AGENT)
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": user_agent, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RateLimited() from exc
        raise LiteratureError(f"Europe PMC HTTP {exc.code}") from exc


# ---------------------------------------------------------------------------
# assessment
# ---------------------------------------------------------------------------

#: Tiers, strongest first. "co_mentioned" means both appear somewhere in the
#: record, which is weak: a methods section naming a gene and a review naming a
#: process both land here.
TIERS = ("title_both", "abstract_both", "co_mentioned")


def _mentions(text: str, terms: Sequence[str]) -> bool:
    lowered = (text or "").lower()
    return any(t.lower() in lowered for t in terms)


def tier_article(article: Article, gene_terms: Sequence[str],
                 process_terms: Sequence[str]) -> str:
    genes = usable_terms(gene_terms)
    processes = usable_terms(process_terms)
    if _mentions(article.title, genes) and _mentions(article.title, processes):
        return "title_both"
    haystack = f"{article.title} {article.abstract}"
    if _mentions(haystack, genes) and _mentions(haystack, processes):
        return "abstract_both"
    return "co_mentioned"


@dataclass
class Finding:
    gene: str
    term: str
    query: str
    hit_count: int = 0
    tiers: dict[str, list[Article]] = field(default_factory=dict)
    error: str = ""

    @property
    def status(self) -> str:
        if self.error:
            return "not_checked"
        if self.tiers.get("title_both"):
            return "strong_candidates"
        if self.tiers.get("abstract_both"):
            return "possible_candidates"
        if self.hit_count:
            return "co_mentions_only"
        return "nothing_found"

    @property
    def best(self) -> list[Article]:
        for tier in TIERS:
            if self.tiers.get(tier):
                return self.tiers[tier]
        return []

    def summary(self) -> str:
        """Wording a scientist reads. Never asserts that the link is reported."""
        if self.error:
            return f"Literature check did not run: {self.error}"
        if self.status == "nothing_found":
            return ("No papers found naming this gene alongside this process. "
                    "That is weak evidence of novelty, not proof of it.")
        if self.status == "co_mentions_only":
            return (f"{self.hit_count} paper(s) mention both somewhere, but none "
                    f"in the title or abstract together. Probably incidental "
                    f"co-mention rather than a reported link.")
        n = len(self.best)
        where = "title" if self.status == "strong_candidates" else "abstract"
        return (f"{n} candidate paper(s) name both gene and process in the "
                f"{where}, out of {self.hit_count} hit(s). Read these before "
                f"sending the prediction to a bench scientist: if one reports "
                f"the link, this is a curation task, not an experiment.")

    def papers(self, limit: int = 5) -> list[dict]:
        """Structured, for writing into a store. The brief's `references` are
        human-readable strings; these are the same articles as fields, so
        nothing has to be parsed back out of a citation line."""
        return [
            {
                "reference": a.reference,
                "pmid": a.pmid,
                "doi": a.doi,
                "title": a.title,
                "journal": a.journal,
                "year": a.year,
                "cited_by": a.cited_by,
                "open_access": a.open_access,
            }
            for a in self.best[:limit]
        ]

    def for_brief(self) -> dict:
        return {
            "status": self.status,
            "summary": self.summary(),
            "references": [a.citation() for a in self.best[:5]],
            "papers": self.papers(),
            "query": self.query,
            "hit_count": self.hit_count,
        }


def check_pair(
    client: EuropePMC,
    gene_terms: Sequence[str],
    process_terms: Sequence[str],
    *,
    scope: str = "title_abstract",
    page_size: int = 25,
) -> Finding:
    """One pair, one request. Tiers whatever comes back."""
    gene = usable_terms(gene_terms)[0] if usable_terms(gene_terms) else ""
    process = usable_terms(process_terms)[0] if usable_terms(process_terms) else ""
    try:
        query = build_query(gene_terms, process_terms, scope=scope)
    except ValueError as exc:
        return Finding(gene=gene, term=process, query="", error=str(exc))

    try:
        hit_count, articles, _ = client.search(query, page_size=page_size)
    except LiteratureError as exc:
        return Finding(gene=gene, term=process, query=query, error=str(exc))

    tiers: dict[str, list[Article]] = {}
    for article in articles:
        tiers.setdefault(tier_article(article, gene_terms, process_terms), []).append(article)
    for bucket in tiers.values():
        bucket.sort(key=lambda a: (-a.cited_by, a.year))
    return Finding(gene=gene, term=process, query=query,
                   hit_count=hit_count, tiers=tiers)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _names_from_snapshot(root: str) -> dict[str, dict]:
    """key -> {"label": ..., "synonyms": [...]} from the exported node tables."""
    from .package import read_snapshot

    _, node_props, _ = read_snapshot(Path(root))
    names: dict[str, dict] = {}
    for by_key in node_props.values():
        for key, props in by_key.items():
            label = props.get("symbol") or props.get("name") or key
            synonyms = props.get("synonyms") or props.get("synonym") or []
            if isinstance(synonyms, str):
                synonyms = [s.strip() for s in synonyms.split("|") if s.strip()]
            names[key] = {"label": str(label), "synonyms": list(synonyms)}
    return names


def main(argv=None):
    """Check each predicted pair against Europe PMC.

        python -m prediction_evidence.literature --explanations runs/v1/explanations.json \
            --snapshot export/gene_go_2026_12 --cache .litcache \
            --out runs/v1/literature.json
    """
    import argparse

    ap = argparse.ArgumentParser(description="literature check for predicted pairs")
    ap.add_argument("--explanations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", default=None,
                    help="read gene symbols and term names from the snapshot")
    ap.add_argument("--names", default=None,
                    help='JSON of {key: {"label": ..., "synonyms": [...]}}')
    ap.add_argument("--cache", default=".litcache")
    ap.add_argument("--scope", default="title_abstract",
                    choices=["title_abstract", "all"])
    ap.add_argument("--page-size", type=int, default=25)
    ap.add_argument("--min-interval", type=float, default=0.2,
                    help="seconds between requests; the service allows 10/s")
    ap.add_argument("--contact", default="",
                    help="email or URL for the User-Agent, as the service asks")
    ap.add_argument("--limit", type=int, default=0, help="0 means every pair")
    args = ap.parse_args(argv)

    payload = json.loads(Path(args.explanations).read_text())
    pairs = [(r["src_key"], r["dst_key"]) for r in payload["predictions"]]
    seen: set[tuple[str, str]] = set()
    pairs = [p for p in pairs if not (p in seen or seen.add(p))]
    if args.limit:
        pairs = pairs[: args.limit]

    names: dict[str, dict] = {}
    if args.names:
        names.update(json.loads(Path(args.names).read_text()))
    elif args.snapshot:
        names.update(_names_from_snapshot(args.snapshot))

    user_agent = (
        f"gene-function-pipeline/0.1 (contact: {args.contact})"
        if args.contact else USER_AGENT
    )
    if not args.contact:
        print("note: no --contact given; Europe PMC asks for a descriptive "
              "User-Agent with a contact", flush=True)

    client = EuropePMC(cache_dir=args.cache, min_interval=args.min_interval,
                       user_agent=user_agent)

    findings: dict[str, dict] = {}
    for index, (gene_key, term_key) in enumerate(pairs, start=1):
        gene_entry = names.get(gene_key, {})
        term_entry = names.get(term_key, {})
        gene_terms = [gene_entry.get("label", gene_key), *gene_entry.get("synonyms", [])]
        term_terms = [term_entry.get("label", term_key), *term_entry.get("synonyms", [])]

        finding = check_pair(client, gene_terms, term_terms,
                             scope=args.scope, page_size=args.page_size)
        findings[f"{gene_key}\x1f{term_key}"] = finding.for_brief()
        if index % 20 == 0 or index == len(pairs):
            print(f"  checked {index}/{len(pairs)} "
                  f"({client.requests_made} requests, {client.cache_hits} cached)",
                  flush=True)

    Path(args.out).write_text(json.dumps(findings, indent=2))
    statuses: dict[str, int] = {}
    for entry in findings.values():
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    print(json.dumps(statuses, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
