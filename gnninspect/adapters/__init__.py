"""Adapters: other people's model output, read into the evidence schema.

Built-in adapters are listed in :data:`BUILTIN` and imported only when asked
for, so a missing optional dependency in one adapter cannot stop the others
from loading. Adapters shipped by someone else register through the
``gnninspect.adapters`` entry-point group:

    [project.entry-points."gnninspect.adapters"]
    mymodel = "mypackage.gnninspect_adapter"

The target module needs a ``NAME`` and a ``build()``; see ``base.Adapter`` and
``docs/ADAPTERS.md``. Nothing about an adapter has to live in this repository
for it to be loadable here, which is the point.
"""
from __future__ import annotations

import importlib
from typing import Any

from gnninspect.adapters.base import (
    KNOWN_CHECKS, Adapter, AdapterPackage, check_schema, summarise,
)

__all__ = [
    "Adapter", "AdapterPackage", "KNOWN_CHECKS", "available", "check_schema",
    "load", "register", "summarise",
]

#: name -> import path of the adapters that ship here.
BUILTIN: dict[str, str] = {
    "pyg": "gnninspect.adapters.pyg",
    "txgnn": "gnninspect.adapters.txgnn",
}

_REGISTRY: dict[str, Any] = {}

#: The entry-point group third-party adapters advertise themselves under.
ENTRY_POINT_GROUP = "gnninspect.adapters"


def register(adapter: Any, name: str | None = None) -> None:
    """Add an adapter at runtime, for a script that does not want a package."""
    key = name or getattr(adapter, "NAME", None)
    if not key:
        raise ValueError("an adapter needs a NAME, or register(name=...)")
    if not hasattr(adapter, "build"):
        raise TypeError(f"adapter {key!r} has no build()")
    _REGISTRY[key] = adapter


def _entry_points() -> dict[str, Any]:
    from importlib.metadata import entry_points

    found: dict[str, Any] = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        found[entry.name] = entry
    return found


def available() -> list[str]:
    """Every adapter name that :func:`load` would resolve, sorted.

    Names are listed without importing anything: a broken third-party adapter
    shows up here and fails on load, rather than being invisible.
    """
    return sorted({*BUILTIN, *_REGISTRY, *_entry_points()})


def load(name: str) -> Adapter:
    """Resolve an adapter by name. Registered first, then built in, then installed."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in BUILTIN:
        module = importlib.import_module(BUILTIN[name])
        if not hasattr(module, "build"):
            raise TypeError(f"built-in adapter {name!r} has no build()")
        return module  # type: ignore[return-value]
    entry = _entry_points().get(name)
    if entry is not None:
        loaded = entry.load()
        if not hasattr(loaded, "build"):
            raise TypeError(
                f"adapter {name!r} from entry point {entry.value!r} has no build()"
            )
        return loaded
    raise KeyError(
        f"no adapter {name!r}. Available: {', '.join(available()) or 'none'}"
    )
