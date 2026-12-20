"""Tests for the literature check: query building, parsing, tiering, caching,
rate limiting and retry. No network — the fetcher is injected."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction_evidence.literature import (
    Article, EuropePMC, Finding, LiteratureError, RateLimited, build_query,
    check_pair, clean_phrase, parse_response, tier_article, usable_terms,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def expect_raises(name, fn, fragment=""):
    try:
        fn()
        check(name, False, "no error raised")
    except Exception as exc:
        check(name, fragment.lower() in str(exc).lower(), f"{type(exc).__name__}: {exc}")


def payload(results, hit_count=None, cursor="NEXT"):
    return json.dumps({
        "hitCount": hit_count if hit_count is not None else len(results),
        "nextCursorMark": cursor,
        "resultList": {"result": results},
    })


def result(pmid, title, abstract="", cited=0, year="2020"):
    return {"id": pmid, "source": "MED", "pmid": pmid, "title": title,
            "abstractText": abstract, "journalTitle": "J Test",
            "pubYear": year, "citedByCount": cited, "isOpenAccess": "Y"}


class FakeFetcher:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        item = self.responses.pop(0) if self.responses else payload([])
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


GENE = ["BRCA1", "FANCS", "AT"]
PROCESS = ["DNA repair", "DNA damage repair"]

# --- phrase hygiene -------------------------------------------------------

check("quotes are stripped from phrases", clean_phrase('DNA "repair"') == "DNA repair")
check("whitespace is collapsed", clean_phrase("  DNA   repair\n") == "DNA repair")
check("backslashes are stripped", "\\" not in clean_phrase("a\\b"))

terms = usable_terms(GENE)
check("short synonyms are dropped", "AT" not in terms and "BRCA1" in terms, str(terms))
check("duplicates are dropped case-insensitively",
      usable_terms(["BRCA1", "brca1", "Brca1"]) == ["BRCA1"])
check("order is preserved", usable_terms(["b", "alpha", "beta"]) == ["alpha", "beta"])

# --- query building -------------------------------------------------------

q = build_query(GENE, PROCESS, scope="all")
check("both sides are OR blocks joined by AND",
      q == '("BRCA1" OR "FANCS") AND ("DNA repair" OR "DNA damage repair")', q)
check("the too-short synonym never reaches the query", '"AT"' not in q)

q = build_query(["BRCA1"], ["DNA repair"], scope="title_abstract")
check("title_abstract scope restricts both sides",
      q == '((TITLE:"BRCA1" OR ABSTRACT:"BRCA1")) AND '
           '((TITLE:"DNA repair" OR ABSTRACT:"DNA repair"))', q)

check("an extra clause is wrapped",
      build_query(["BRCA1"], ["repair"], extra="PUB_YEAR:>2015")
      .endswith("AND (PUB_YEAR:>2015)"))

expect_raises("an unknown scope is refused",
              lambda: build_query(["A"], ["B"], scope="full_text"), "unknown scope")
expect_raises("no usable gene term is refused",
              lambda: build_query(["AT"], ["DNA repair"]), "at least one usable")
expect_raises("no usable process term is refused",
              lambda: build_query(["BRCA1"], []), "at least one usable")

# --- response parsing -----------------------------------------------------

count, articles, cursor = parse_response(json.loads(payload(
    [result("123", "BRCA1 in DNA repair", "abstract here", cited=42)], hit_count=7)))
check("hit count is read", count == 7)
check("cursor is read", cursor == "NEXT")
check("fields are mapped",
      articles[0].pmid == "123" and articles[0].title == "BRCA1 in DNA repair"
      and articles[0].cited_by == 42 and articles[0].open_access is True)
check("a reference prefers the PMID", articles[0].reference == "PMID:123")
check("a citation reads as a citation",
      articles[0].citation() == "PMID:123 — BRCA1 in DNA repair, J Test, 2020",
      articles[0].citation())

empty_count, empty, _ = parse_response({})
check("a missing resultList is not an error", empty == [] and empty_count == 0)
check("a zero-hit search parses",
      parse_response(json.loads(payload([], hit_count=0)))[0] == 0)
check("a DOI-only record falls back to doi",
      Article(id="x", doi="10.1/y").reference == "doi:10.1/y")

# --- tiering --------------------------------------------------------------

check("both in the title is the strongest tier",
      tier_article(Article(id="1", title="BRCA1 drives DNA repair"), GENE, PROCESS)
      == "title_both")
check("both in the abstract is the middle tier",
      tier_article(Article(id="1", title="A study", abstract="BRCA1 and DNA repair"),
                   GENE, PROCESS) == "abstract_both")
check("one side only is a co-mention",
      tier_article(Article(id="1", title="BRCA1 structure", abstract="crystal"),
                   GENE, PROCESS) == "co_mentioned")
check("tiering uses synonyms too",
      tier_article(Article(id="1", title="FANCS and DNA damage repair"), GENE, PROCESS)
      == "title_both")
check("tiering ignores the dropped short synonym",
      tier_article(Article(id="1", title="AT the clinic, repair of DNA damage"),
                   ["AT"], PROCESS) == "co_mentioned")

# --- client: caching, rate limiting, retry --------------------------------

clock = Clock()
fetcher = FakeFetcher([payload([result("1", "BRCA1 in DNA repair")])])
client = EuropePMC(fetcher, min_interval=0.2, sleep=clock.sleep, now=clock.now)
client.search("q")
check("synonym expansion is off by default",
      fetcher.calls[0][1]["synonym"] == "false")
check("core result type is requested", fetcher.calls[0][1]["resultType"] == "core")
check("the cursor starts at *", fetcher.calls[0][1]["cursorMark"] == "*")
check("a user agent is sent", "gene-function-pipeline" in fetcher.calls[0][1]["_ua"])

clock = Clock()
fetcher = FakeFetcher([payload([]), payload([])])
client = EuropePMC(fetcher, min_interval=0.2, sleep=clock.sleep, now=clock.now)
client.search("a")
client.search("b")
check("consecutive requests are spaced", clock.slept and clock.slept[-1] > 0,
      str(clock.slept))
check("both requests were made", client.requests_made == 2)

with tempfile.TemporaryDirectory() as tmp:
    fetcher = FakeFetcher([payload([result("1", "BRCA1 in DNA repair")])])
    client = EuropePMC(fetcher, cache_dir=tmp, min_interval=0,
                       sleep=lambda s: None, now=lambda: 0.0)
    first = client.search("same query")
    second = client.search("same query")
    check("a repeated query is served from cache",
          client.requests_made == 1 and client.cache_hits == 1)
    check("the cached result matches", first[1][0].pmid == second[1][0].pmid)
    check("a different query is not served from cache",
          (client.search("other"), client.requests_made)[1] == 2)

clock = Clock()
fetcher = FakeFetcher([RateLimited(), RateLimited(), payload([result("9", "ok")])])
client = EuropePMC(fetcher, min_interval=0, max_retries=3,
                   sleep=clock.sleep, now=clock.now)
_, articles, _ = client.search("q")
check("a 429 is retried", articles[0].pmid == "9")
check("backoff doubles", clock.slept[:2] == [1.0, 2.0], str(clock.slept))

clock = Clock()
client = EuropePMC(FakeFetcher([RateLimited(), RateLimited()]), min_interval=0,
                   max_retries=2, sleep=clock.sleep, now=clock.now)
expect_raises("persistent rate limiting raises", lambda: client.search("q"),
              "rate limit")

client = EuropePMC(FakeFetcher(["<html>not json</html>"]), min_interval=0,
                   sleep=lambda s: None, now=lambda: 0.0)
expect_raises("non-JSON raises a clear error", lambda: client.search("q"), "non-JSON")

expect_raises("an oversized pageSize is refused",
              lambda: EuropePMC(FakeFetcher([]), min_interval=0).search("q", page_size=1001),
              "maxes at 1000")

# --- findings -------------------------------------------------------------

client = EuropePMC(
    FakeFetcher([payload([
        result("1", "BRCA1 is required for DNA repair", cited=100),
        result("2", "A survey", "mentions BRCA1 and DNA repair", cited=5),
        result("3", "BRCA1 crystal structure", "unrelated", cited=50),
    ], hit_count=3)]),
    min_interval=0, sleep=lambda s: None, now=lambda: 0.0,
)
finding = check_pair(client, GENE, PROCESS)
check("the strongest tier decides the status", finding.status == "strong_candidates")
check("only the strongest tier is surfaced",
      [a.pmid for a in finding.best] == ["1"], str([a.pmid for a in finding.best]))
check("the hit count is carried", finding.hit_count == 3)
check("the query is recorded for audit", "BRCA1" in finding.query)
check("the summary says to read them, not that it is reported",
      "Read these before" in finding.summary()
      and "reported" not in finding.summary().split("curation")[0].replace(
          "reports the link", ""))
brief = finding.for_brief()
check("the brief payload has what the renderer wants",
      set(brief) >= {"status", "summary", "references"}
      and brief["references"][0].startswith("PMID:1 —"))
papers = finding.papers()
check("papers are structured, not citation strings",
      papers[0]["reference"] == "PMID:1" and papers[0]["title"].startswith("BRCA1")
      and papers[0]["cited_by"] == 100)
check("the brief payload carries the structured papers too",
      brief["papers"] == papers)
check("only the strongest tier is offered as papers",
      [p["reference"] for p in papers] == ["PMID:1"])

client = EuropePMC(FakeFetcher([payload([], hit_count=0)]), min_interval=0,
                   sleep=lambda s: None, now=lambda: 0.0)
nothing = check_pair(client, GENE, PROCESS)
check("an empty result is 'nothing found'", nothing.status == "nothing_found")
check("novelty is hedged, not asserted",
      "weak evidence of novelty, not proof" in nothing.summary())

client = EuropePMC(FakeFetcher([payload(
    [result("4", "BRCA1 structure", "crystallography")], hit_count=1)]),
    min_interval=0, sleep=lambda s: None, now=lambda: 0.0)
weak = check_pair(client, GENE, PROCESS)
check("co-mentions only is its own status", weak.status == "co_mentions_only")
check("co-mention wording calls it incidental", "incidental" in weak.summary())

client = EuropePMC(FakeFetcher([RateLimited(), RateLimited(), RateLimited()]),
                   min_interval=0, max_retries=2,
                   sleep=lambda s: None, now=lambda: 0.0)
failed = check_pair(client, GENE, PROCESS)
check("a failed check is not silently a null result", failed.status == "not_checked")
check("the failure reason is carried", "rate limit" in failed.summary().lower())
check("a failed check surfaces no references", failed.for_brief()["references"] == [])
check("a failed check surfaces no papers", failed.papers() == [])

unusable = check_pair(EuropePMC(FakeFetcher([]), min_interval=0), ["AT"], PROCESS)
check("an unbuildable query is reported, not raised",
      unusable.status == "not_checked" and "usable" in unusable.error)

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
