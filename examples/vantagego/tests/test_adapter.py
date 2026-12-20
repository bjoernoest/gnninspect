"""Adapter tests. Runs against the real explanation tables when they are
present (set VANTAGEGO_EXPLAIN), otherwise against a small fixture."""
import os
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3])]

from vantagego_adapters.vantagego import (
    RunQuality, build_predictions, contribution_split, read_cases,
    read_quality, relation_type, schema,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


def write_fixture(root: Path) -> Path:
    d = root / "reports" / "run_x" / "explain"
    d.mkdir(parents=True)
    (d / "cases.tsv").write_text(
        "case_id\tprotein\taspect\tterm\tname\trank\tref_score\tia\thas_network\n"
        "0\tQ0TEST2\tBPO\tGO:0000012\tbiological regulation\t1\t0.79\t1.1269\tTrue\n"
        "1\tQ0TEST2\tBPO\tGO:0000013\tresponse to stimulus\t2\t0.559\t1.3536\tTrue\n"
        "2\tQ0TEST3\tMFO\tGO:0000014\tprotein binding\t1\t0.42\t0.2\tFalse\n"
    )
    (d / "neighbours.tsv").write_text(
        "model\tcase_id\tneighbour\trelation\tmp\tlabel\tweight\ttotal\tchannel\n"
        "gnn\t0\tQ0TEST4\tstring\t-0.0672\t0.0712\t0.0476\t0.00396\ttextmining\n"
        "gnn\t0\tQ0TEST5\tstring\t-0.0005\t0.0\t0.0418\t-0.0005\ttextmining\n"
        "gnn\t0\tP12345\tstring\t0.4\t0.3\t0.5\t0.7\texperiments\n"
        "gnn\t1\tQ0TEST4\tprofile\t0.2\t0.0\t0.1\t0.2\t-\n"
        "mlp\t0\tZZZZZZ\tstring\t9.9\t9.9\t9.9\t9.9\texperiments\n"
    )
    (d / "faithfulness.tsv").write_text(
        "method\tcases\taopc_deletion\tlo\thi\taopc_insertion\n"
        "ig\t2086\t0.5473\t0.5244\t0.5729\t0.7419\n"
        "gnn\t2086\t0.3100\t0.3000\t0.3200\t0.5000\n"
    )
    (d / "sanity.tsv").write_text(
        "level\tcases\tmedian_spearman\tmean_spearman\tmedian_spearman_weight\n"
        "output\t1496\t-0.0032\t0.0130\t0.0387\n"
        "message passing\t1496\t0.0012\t0.0045\t0.0387\n"
    )
    (d / "channels_exact.tsv").write_text(
        "aspect\tcategory\tshare\tcontribution\n"
        "all\tcoexpression\t0.0618\t253.17\n"
        "all\tdatabase\t0.1542\t631.75\n"
        "BPO\tdatabase\t0.9\t1.0\n"
    )
    return d


tmp = Path(tempfile.mkdtemp())
fixture = write_fixture(tmp)

# --- quality --------------------------------------------------------------

q = read_quality(fixture)
check("faithfulness is read per method",
      abs(q.faithfulness["ig"]["aopc_deletion"] - 0.5473) < 1e-9)
check("fidelity is looked up by method", abs(q.fidelity_for("gnn") - 0.31) < 1e-9)
check("an unknown method has no fidelity", q.fidelity_for("nope") is None)
check("the worst randomisation correlation is the largest absolute one",
      abs(q.worst_sanity() - 0.0032) < 1e-9, str(q.worst_sanity()))
check("only the all-aspect channel shares are kept",
      set(q.channel_shares) == {"coexpression", "database"}
      and abs(q.channel_shares["database"] - 0.1542) < 1e-9)
check("missing files degrade to empty",
      read_quality(tmp).faithfulness == {} and read_quality(tmp).worst_sanity() is None)

# --- cases ----------------------------------------------------------------

check("every case is read", len(read_cases(fixture)) == 3)
check("aspects filter", set(read_cases(fixture, {"BPO"})) == {"0", "1"})

# --- relation types -------------------------------------------------------

check("the channel becomes part of the relation type",
      relation_type({"relation": "string", "channel": "textmining"}, True)
      == "string_textmining")
check("channels can be pooled",
      relation_type({"relation": "string", "channel": "textmining"}, False) == "string")
check("a dash channel is not appended",
      relation_type({"relation": "profile", "channel": "-"}, True) == "profile")
check("a missing relation is not silently empty",
      relation_type({}, True) == "unknown")
check("a channel with a space becomes a valid identifier",
      relation_type({"relation": "profile", "channel": "shared partners"}, True)
      == "profile_shared_partners")
check("a type starting with a digit is prefixed",
      relation_type({"relation": "2hop"}, False) == "r_2hop")

# --- predictions ----------------------------------------------------------

preds = build_predictions(fixture, model="gnn")
check("one prediction per case", len(preds) == 3)
by_key = {(p.src_key, p.dst_key): p for p in preds}
p0 = by_key[("Q0TEST2", "GO:0000012")]
check("score comes from ref_score", abs(p0.score - 0.79) < 1e-9)
check("rank is carried", p0.rank == 1)
check("the protein is the subject and the term the object",
      p0.src_label == "Protein" and p0.dst_label == "Term")
check("only the requested model's neighbours are used",
      len(p0.explanation.evidence) == 3
      and all(e.dst_key != "ZZZZZZ" for e in p0.explanation.evidence))
check("the candidate count is every neighbour row for the case",
      p0.explanation.candidate_edges == 3)
check("fidelity comes from the run", abs(p0.explanation.fidelity - 0.31) < 1e-9)
check("the method names the source", p0.explanation.method == "vantagego:gnn")
check("channels reach the relation types",
      {e.rel_type for e in p0.explanation.evidence}
      == {"string_textmining", "string_experiments"},
      str({e.rel_type for e in p0.explanation.evidence}))
check("negative contributions are kept as evidence",
      any(e.weight < 0 for e in p0.explanation.evidence))

check("VantageGO's own facts become flags",
      p0.flags["aspect"] == "BPO" and p0.flags["term_name"] == "biological regulation"
      and abs(p0.flags["information_accretion"] - 1.1269) < 1e-9
      and p0.flags["has_network_evidence"] is True)
check("the sanity check travels with the prediction",
      abs(p0.flags["randomisation_spearman_worst"] - 0.0032) < 1e-9)
check("the case id is kept for tracing back", p0.flags["case_id"] == "0")

p2 = by_key[("Q0TEST3", "GO:0000014")]
check("a case with no neighbours has no explanation", p2.explanation is None)
check("a case with no network evidence says so",
      p2.flags["has_network_evidence"] is False)

filtered = build_predictions(fixture, model="gnn", min_abs_weight=0.1)
f0 = {(p.src_key, p.dst_key): p for p in filtered}[("Q0TEST2", "GO:0000012")]
check("a weight threshold drops weak evidence", len(f0.explanation.evidence) == 1)
check("the denominator survives the threshold", f0.explanation.candidate_edges == 3)
check("sparsity becomes computable", abs(f0.explanation.sparsity - 2/3) < 1e-9)
check("the threshold is recorded", f0.explanation.threshold == 0.1)

pooled = build_predictions(fixture, model="gnn", split_channels=False)
pooled0 = {(p.src_key, p.dst_key): p for p in pooled}[("Q0TEST2", "GO:0000012")]
check("pooling channels collapses the relation types",
      {e.rel_type for e in pooled0.explanation.evidence} == {"string"})

check("ids are stable across runs of the adapter",
      build_predictions(fixture, model="gnn")[0].id == preds[0].id)

# --- contribution split ----------------------------------------------------

split = contribution_split(fixture, model="gnn")
check("the message-passing and label parts are separated",
      abs(split["message_passing"] + split["label_transfer"] - 1.0) < 1e-9, str(split))
check("the split ignores other models",
      abs(split["message_passing"] - (0.0672 + 0.0005 + 0.4 + 0.2)
          / (0.0672 + 0.0005 + 0.4 + 0.2 + 0.0712 + 0.0 + 0.3 + 0.0)) < 1e-3,
      str(split))

# --- schema ----------------------------------------------------------------

labels, rels, keys = schema(preds)
check("the schema names both node labels", labels == {"Protein", "Term"})
check("the schema collects the relation types",
      rels == {"string_textmining", "string_experiments", "profile"}, str(rels))
check("the key properties match the loader",
      keys == {"Protein": "accession", "Term": "go_id"})

# --- against the real tables, when available --------------------------------

real = os.environ.get("VANTAGEGO_EXPLAIN")
if real and Path(real, "cases.tsv").exists():
    real_dir = Path(real)
    rq = read_quality(real_dir)
    check("real run: faithfulness has the three methods",
          {"ig", "label", "gnnexplainer"} <= set(rq.faithfulness), str(set(rq.faithfulness)))
    check("real run: integrated gradients is the most faithful",
          rq.faithfulness["ig"]["aopc_deletion"]
          > rq.faithfulness["gnnexplainer"]["aopc_deletion"])
    check("real run: randomisation correlation is near zero",
          rq.worst_sanity() < 0.05, str(rq.worst_sanity()))

    real_preds = build_predictions(real_dir, model="gnn", aspects={"BPO"})
    check("real run: predictions are built", len(real_preds) > 100, str(len(real_preds)))
    explained = [p for p in real_preds if p.explanation]
    check("real run: most cases carry evidence",
          len(explained) > 0.5 * len(real_preds),
          f"{len(explained)}/{len(real_preds)}")
    check("real run: evidence has real accessions",
          all(e.dst_key and not e.dst_key.isdigit()
              for p in explained[:50] for e in p.explanation.evidence))
    check("real run: relation types are non-empty",
          all(e.rel_type and e.rel_type != "unknown"
              for p in explained[:50] for e in p.explanation.evidence))
    import re as _re
    labels_r, rels_r, _ = schema(explained)
    check("real run: every relation type is a valid Cypher identifier",
          all(_re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", r) for r in rels_r),
          str([r for r in rels_r if not _re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", r)]))
    labels, rels, _ = schema(explained)
    print(f"   relation types seen: {sorted(rels)[:8]}")
    print(f"   contribution split: {contribution_split(real_dir)}")
else:
    print("SKIP  real-table checks (set VANTAGEGO_EXPLAIN to the explain dir)")

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)
