"""List adapters, or run one into a store.

    python -m gnninspect.adapters
    python -m gnninspect.adapters txgnn runs/ --predictions eval.pkl \
        --out evidence/txgnn.rl --option relation=indication --option top_k=50

Options are passed through to the adapter's own ``build()``, so this stays
useful for an adapter that does not ship here. They are parsed as JSON and
fall back to the literal string, which is why ``top_k=50`` arrives as an int
and ``relation=indication`` as text.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from gnninspect.adapters import available, check_schema, load


def _option(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--option wants key=value, got {text!r}")
    key, _, value = text.partition("=")
    try:
        return key.strip(), json.loads(value)
    except json.JSONDecodeError:
        return key.strip(), value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gnninspect.adapters")
    parser.add_argument("adapter", nargs="?", help="adapter name; omit to list")
    parser.add_argument("source", nargs="?", help="what the adapter reads")
    parser.add_argument("--predictions", help="the model's prediction file, if separate")
    parser.add_argument("--out", help="store to write; omit for a dry run")
    parser.add_argument("--option", action="append", type=_option, default=[],
                        metavar="KEY=VALUE", help="passed to the adapter's build()")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
    )

    if not args.adapter:
        for name in available():
            print(name)
        return 0
    if not args.source:
        parser.error("a source is required when an adapter is named")

    options = dict(args.option)
    if args.predictions:
        options["predictions"] = args.predictions

    package = load(args.adapter).build(args.source, **options)

    problems = check_schema(package)
    for problem in problems:
        print(f"schema: {problem}", file=sys.stderr)

    print(f"{len(package.predictions)} predictions, {package.explained} explained")
    for name, reason in package.checks_not_run.items():
        print(f"not run: {name} -- {reason}")
    if problems:
        return 1

    if not args.out:
        print("dry run: pass --out to write a store")
        return 0

    if args.out.endswith(".json"):
        package.write_json(args.out)
        print(f"wrote {args.out}: {len(package.predictions)} predictions")
        return 0

    from gnninspect.store import connect

    conn = connect(args.out)
    try:
        counts = package.write(conn)
    finally:
        close = getattr(conn, "close", None)
        if close:
            close()
    print(f"wrote {args.out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
