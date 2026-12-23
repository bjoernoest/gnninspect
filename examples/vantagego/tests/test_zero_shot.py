"""Zero-shot adapter tests. Runs against a real report directory when
VANTAGEGO_ZS points at one, otherwise a fixture."""
import os
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3])]

from vantagego_adapters.zero_shot import (
    build_predictions, nearest_term_edges, part_columns, read_story, schema,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


HEADER = ("protein\tgo_id\tscore_col\tembed\tterm_bias\tprior\tnbr_string\t"
          "nbr_shared_partners\tweak_iea\tembed_no_id\tlogit\tscore\tfacet\t"
          "in_top\tvisible_count\tlabel\taspect\tfold\trarity\t"
          "nn1_sim\tnn2_sim\tnn3_sim\tnn1\tnn2\tnn3")


def fixture(root: Path) -> Path:
    d = root / "v4"
    d.mkdir(parents=True)
    (d / "explain_examples.tsv").write_text(
        HEADER + "\n"
        # a true zero-shot positive
        "Q0TEST1\tGO:0000011\t437\t3.1216\t1.3932\t-6.4023\t0.0\t0.0\t1.3967\t"
        "3.2582\t1.8146\t0.8554\t1\tTrue\t0\t1\tMFO\t1\tzero\t"
        "0.8189\t0.7920\t0.7583\tGO:0004654\tGO:0008879\tGO:0034061\n"
        # a known-term negative
        "Q00001\tGO:0065007\t1\t2.0\t-1.0\t-2.1\t0.15\t0.06\t0.39\t"
        "2.1\t0.08\t0.49\t1\tTrue\t4500\t0\tBPO\t0\tknown\t"
        "0.5\t0.4\t0.3\tGO:0000001\tGO:0000002\tGO:0000003\n"
    )
    (d / "zero_shot_story_terms.tsv").write_text(
        "aspect\tscore_col\tterm_col\tn_pos\tprevalence\tap_raw\tap_cal\t"
        "visible_count\tgo_id\tgroup\tap_frozen_gnn\tap_parent_gnn\tfold\t"
        "lift\tbeats_parent\tdiff_vs_parent\n"
        "MFO\t437\t437\t3\t0.0004\t0.75\t0.75\t0\tGO:0000011\tzero\t"
        "0.0004\t0.20\t1\t1800.0\t1.0\t0.55\n"
        # the same term in a thinner fold: must not win over the richer one
        "MFO\t437\t437\t1\t0.0001\t0.10\t0.10\t0\tGO:0000011\tzero\t"
        "0.0001\t0.90\t2\t100.0\t0.0\t-0.80\n"
    )
    return d


tmp = Path(tempfile.mkdtemp())
d = fixture(tmp)

# --- part columns ----------------------------------------------------------

parts = part_columns(HEADER.split("\t"))
check("logit parts are detected by prefix",
      set(parts) == {"embed", "term_bias", "prior", "nbr_string",
                     "nbr_shared_partners", "weak_iea"}, str(parts))
check("embed_no_id is not treated as a part", "embed_no_id" not in parts)
check("lead_ columns are not parts",
      part_columns(["embed", "lead_embed"]) == ["embed"])
check("a new weak group needs no code change",
      "weak_newthing" in part_columns(["weak_newthing"]))

# --- story -----------------------------------------------------------------

story = read_story(d)
check("the story table is keyed by aspect and term",
      ("MFO", "GO:0000011") in story)
check("the fold with most positives wins",
      story[("MFO", "GO:0000011")]["fold"] == "1",
      story[("MFO", "GO:0000011")]["fold"])
check("a missing story file is not fatal", read_story(tmp) == {})

# --- predictions ------------------------------------------------------------

preds = build_predictions(d)
check("one prediction per pair", len(preds) == 2)
zs = next(p for p in preds if p.src_key == "Q0TEST1")

check("the protein is the subject, the term the object",
      zs.src_label == "Protein" and zs.dst_label == "Term" and zs.dst_key == "GO:0000011")
check("score comes from the score column", abs(zs.score - 0.8554) < 1e-9)
check("the model names the run", zs.model == "zero_shot/v4")

check("every logit part becomes evidence",
      len(zs.explanation.evidence) == 6, str(len(zs.explanation.evidence)))
check("the denominator is the number of parts", zs.explanation.candidate_edges == 6)
check("a part keeps its sign",
      any(e.weight < 0 and "prior" in e.rel_type for e in zs.explanation.evidence))
check("parts are reified, not forced into protein-term edges",
      all(e.dst_label == "LogitPart" for e in zs.explanation.evidence))
check("a part node key is unique per pair and part",
      any(e.dst_key == "Q0TEST1|GO:0000011|embed" for e in zs.explanation.evidence))
check("no fidelity is claimed for an exact decomposition",
      zs.explanation.fidelity is None)
check("the logit is recorded", abs(zs.explanation.hyperparameters["logit"] - 1.8146) < 1e-9)

# --- the zero-shot facts ----------------------------------------------------

check("zero rarity is recognised", zs.flags["is_zero_shot"] is True)
check("visible_count is carried", zs.flags["visible_count"] == 0)
check("the held-out label is carried", zs.flags["held_out_label"] is True)
check("identity reliance is the difference embed minus embed_no_id",
      abs(zs.flags["identity_reliance"] - (3.1216 - 3.2582)) < 1e-9,
      str(zs.flags["identity_reliance"]))
check("the identity-free match is kept",
      abs(zs.flags["identity_free_match"] - 3.2582) < 1e-9)
check("the nearest trained terms are carried",
      zs.flags["nearest_trained_terms"] == ["GO:0004654", "GO:0008879", "GO:0034061"])
check("their similarities are carried",
      abs(zs.flags["nearest_trained_similarity"][0] - 0.8189) < 1e-9)

check("the parent baseline comes from the story table",
      zs.flags["beats_parent_baseline"] is True
      and abs(zs.flags["ap_vs_parent_difference"] - 0.55) < 1e-9)
check("the frozen GNN's score on the term is kept",
      abs(zs.flags["ap_frozen_gnn"] - 0.0004) < 1e-9)

known = next(p for p in preds if p.src_key == "Q00001")
check("a known term is not marked zero-shot", known.flags["is_zero_shot"] is False)
check("a term with no story row has no parent-baseline flags",
      "beats_parent_baseline" not in known.flags)

# --- filters ----------------------------------------------------------------

check("rarity filters", len(build_predictions(d, rarity={"zero"})) == 1)
check("aspects filter", len(build_predictions(d, aspects={"BPO"})) == 1)
check("positives_only filters", len(build_predictions(d, positives_only=True)) == 1)

thin = build_predictions(d, min_abs_part=1.0)[0] if build_predictions(d, min_abs_part=1.0) else None
thin = next(p for p in build_predictions(d, min_abs_part=1.0) if p.src_key == "Q0TEST1")
check("a part threshold drops small parts",
      len(thin.explanation.evidence) == 4, str(len(thin.explanation.evidence)))
check("the denominator survives the threshold", thin.explanation.candidate_edges == 6)

# --- nearest-term edges and schema -------------------------------------------

edges = nearest_term_edges(preds)
check("nearest-trained edges are produced", len(edges) == 6, str(len(edges)))
check("an edge joins two terms and carries the similarity",
      edges[0][0] == "NEAREST_TRAINED" and edges[0][1] == "Term"
      and edges[0][5]["rank"] == 1)
check("edges are deduplicated",
      len(nearest_term_edges(preds + preds)) == 6)

labels, rels, keys = schema(preds)
check("the schema includes the part node label", "LogitPart" in labels)
check("the schema includes the nearest-trained relation", "NEAREST_TRAINED" in rels)
check("part relation types are valid identifiers",
      all(r.replace("_", "a").isalnum() for r in rels), str(rels))
check("the part key property is declared", keys["LogitPart"] == "key")

# --- missing input ------------------------------------------------------------

try:
    build_predictions(tmp / "nope")
    check("a missing explanation table is reported clearly", False, "no error")
except FileNotFoundError as exc:
    check("a missing explanation table is reported clearly",
          "explanation step" in str(exc))

# --- the real run ---------------------------------------------------------------

real = os.environ.get("VANTAGEGO_ZS")
if real and Path(real, "explain_examples.tsv").exists():
    rd = Path(real)
    rp = build_predictions(rd)
    check("real run: pairs are built", len(rp) > 5, str(len(rp)))
    check("real run: all have evidence", all(p.explanation for p in rp))
    zs_real = [p for p in rp if p.flags["is_zero_shot"]]
    check("real run: zero-shot pairs are present", len(zs_real) > 0, str(len(zs_real)))
    check("real run: nearest trained terms look like GO ids",
          all(t.startswith("GO:") for p in zs_real for t in p.flags["nearest_trained_terms"]))
    check("real run: parts sum close to the logit",
          all(abs(sum(e.weight for e in p.explanation.evidence)
                  - p.flags["logit"]) < 0.01 for p in rp[:5]),
          str([(round(sum(e.weight for e in p.explanation.evidence), 3),
                round(p.flags["logit"], 3)) for p in rp[:5]]))
    labels_r, rels_r, _ = schema(rp)
    print(f"   parts seen: {sorted(r for r in rels_r if r.startswith('part_'))}")
    print(f"   zero-shot pairs: {len(zs_real)}/{len(rp)}")
    print(f"   with parent baseline: {sum(1 for p in rp if 'beats_parent_baseline' in p.flags)}")
else:
    print("SKIP  real-run checks (set VANTAGEGO_ZS to a zero_shot report dir)")

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
