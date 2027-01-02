"""Write the Cora fixture as an evidence/v1 JSON document, no torch needed.

    python examples/cora/package_fixture.py                # -> examples/cora/cora.json

`cora.json` is what the Colab notebook audits first, so a reader sees the
finding in seconds before deciding to train anything. It is written with the
committed writer rather than by hand, so it stays a conforming document
instead of a fixture that drifts: `gnninspect-validate` checks it in CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from cora_adapters import cora
from gnninspect.json_codec import write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixture", type=Path, default=HERE / "tests" / "fixture.json")
    ap.add_argument("--out", type=Path, default=HERE / "cora.json")
    ap.add_argument("--version", default="seed0")
    args = ap.parse_args(argv)

    records = json.loads(args.fixture.read_text())
    write_json(
        args.out, cora.build_predictions(records, args.version),
        node_properties=cora.node_properties(records),
        context_edges=cora.context_edges(records),
        manifest={"source": "cora_gcn", "run": args.version,
                  "dataset": "Planetoid Cora", "explainer": "GNNExplainer",
                  "threshold": records[0].get("threshold") if records else None},
        **cora.schema(),
    )
    print(f"wrote {args.out} ({len(records)} predictions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
