"""Republish a package so a browser can open it.

Relate's browser (wasm32) build does not carry the Parquet checkpoint codec,
which is what the Python and CLI builds write by default. Handing the viewer a
store straight from `package.py` therefore fails at the open with

    parquet snapshot codec is not compiled into this build

and no amount of loader work fixes it: the bytes have to be transcoded. This
module is that step.

    python -m gnninspect.browser --store evidence/v1.rl --out web/v1.rl

The result is a normal `.rl` bundle that every build reads. Its size can go
either way -- JSON does not compress like Parquet, but it also avoids
Parquet's per-column overhead on a small store. Serve it beside the viewer, or
hand the bytes to `openRelate({ bundle })`.

This is the fix for a store that already exists. For one you are about to
write, `gnninspect.store.connect` chooses the format up front and saves the
round trip.
"""
from __future__ import annotations

import argparse
from pathlib import Path

#: What the wasm build can read. "json" is the sane default; "markdown" also
#: works and is far larger, and is only worth it if a human will read the store.
SNAPSHOT_FORMATS = ("json", "markdown")


def republish_for_browser(
    store: str | Path,
    out: str | Path,
    snapshot_format: str = "json",
) -> Path:
    """Transcode a `.rl` bundle into a checkpoint format the browser reads.

    `store` must be a bundle, not a directory store: the transcode goes through
    the bundle's bytes. `out` must not exist -- the clone is an exclusive
    create, so a stale copy is never silently kept.
    """
    if snapshot_format not in SNAPSHOT_FORMATS:
        raise ValueError(
            f"snapshot_format must be one of {SNAPSHOT_FORMATS}, "
            f"not {snapshot_format!r}"
        )
    store, out = Path(store), Path(out)
    if store.is_dir():
        raise ValueError(
            f"{store} is a directory store; this needs a .rl bundle. Write the "
            f"package to a .rl path, or copy the directory into one first."
        )
    if not store.exists():
        raise FileNotFoundError(store)
    if out.exists():
        raise FileExistsError(
            f"{out} already exists; the transcode will not overwrite it"
        )

    import relate

    out.parent.mkdir(parents=True, exist_ok=True)
    relate.Database.clone_from_bytes(
        store.read_bytes(), str(out), to_snapshot_format=snapshot_format
    )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", required=True, type=Path,
                    help="the .rl package to republish")
    ap.add_argument("--out", required=True, type=Path,
                    help="the browser-readable .rl bundle to write")
    ap.add_argument("--format", default="json", choices=SNAPSHOT_FORMATS,
                    dest="snapshot_format")
    args = ap.parse_args(argv)

    out = republish_for_browser(args.store, args.out, args.snapshot_format)
    before = args.store.stat().st_size / 1024
    after = out.stat().st_size / 1024
    print(f"{args.store} ({before:.0f} kB) -> {out} ({after:.0f} kB, "
          f"{args.snapshot_format} checkpoints)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
