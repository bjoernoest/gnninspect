"""Open a Relate store that a browser will be able to read.

Relate's browser (wasm32) build carries no Parquet checkpoint codec, and
Parquet is what the Python build writes by default. A store written without
thinking about it therefore fails at the open in a page, with

    parquet snapshot codec is not compiled into this build

The engine reads `RELATE_SNAPSHOT_FORMAT` when it creates a store, so the fix
is to choose the format up front rather than transcode afterwards:

    from gnninspect.store import connect

    conn = connect("evidence/v1.rl")      # JSON checkpoints, opens anywhere

For a store that already exists, `gnninspect.browser` transcodes it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

#: Formats the browser build can read. The Python and CLI builds read all
#: three, so choosing one of these costs nothing but the file's size, which
#: goes up or down depending on the data.
BROWSER_FORMATS = ("json", "markdown")

ENVIRONMENT_VARIABLE = "RELATE_SNAPSHOT_FORMAT"


def connect(
    path: str | Path,
    *,
    snapshot_format: str | None = "json",
    read_only: bool = False,
    **kwargs: Any,
):
    """`relate.connect`, with the checkpoint format settled first.

    `snapshot_format` None leaves the engine's default alone, which is the
    right choice for a store nothing will open in a page. Anything else is
    passed through the environment variable the engine reads when it creates
    the store; an existing store keeps the format it was created with, so
    this changes nothing when reopening one.
    """
    if snapshot_format is not None and snapshot_format not in BROWSER_FORMATS:
        raise ValueError(
            f"snapshot_format must be None or one of {BROWSER_FORMATS}, "
            f"not {snapshot_format!r}"
        )

    import relate

    if snapshot_format is None:
        return relate.connect(str(path), read_only=read_only, **kwargs)

    # Set only for the duration of the open: the variable is process-wide, and
    # a caller who opens one store for a page and another for a pipeline
    # should get what each asked for.
    previous = os.environ.get(ENVIRONMENT_VARIABLE)
    os.environ[ENVIRONMENT_VARIABLE] = snapshot_format
    try:
        return relate.connect(str(path), read_only=read_only, **kwargs)
    finally:
        if previous is None:
            os.environ.pop(ENVIRONMENT_VARIABLE, None)
        else:
            os.environ[ENVIRONMENT_VARIABLE] = previous
