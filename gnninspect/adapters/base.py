"""What an adapter is, and what it hands back.

An adapter reads one model's own output and yields the evidence schema. It
does not train, explain, or score anything, and it imports no model framework:
everything it needs is already written to disk by the run it is reading. That
constraint is what keeps adapters testable against a small fixture, and it is
the reason CI here needs no GPU.

The contract is two things: a module-level ``NAME``, and a ``build()`` that
returns an :class:`AdapterPackage`. Everything else -- which files it reads,
what it calls its options -- is the adapter's own business.

    from gnninspect.adapters import load
    from gnninspect.store import connect

    package = load("txgnn").build("runs/indication", relation="indication")
    package.write(connect("evidence/txgnn.rl"))

``docs/ADAPTERS.md`` is the long version, with the rules about denominators
and about never reporting an absent check as a pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

from gnninspect.evidence import Prediction

#: Checks a package may declare it did not run. Writing one of these into
#: ``checks_not_run`` is how an adapter says "no ontology was available" rather
#: than letting a reader infer that nothing was wrong.
KNOWN_CHECKS = (
    "per_case_fidelity",
    "ancestor_already_annotated",
    "neighbours_with_term",
    "experimental_neighbours",
    "independent_support_share",
    "randomisation_sanity",
    "node_feature_attribution",
)


@dataclass
class AdapterPackage:
    """One model run, ready for the packager.

    The fields mirror ``write_package``'s arguments, so an adapter never has to
    know the Cypher and a caller never has to remember which schema goes with
    which predictions.
    """

    predictions: list[Prediction]
    node_labels: set[str]
    rel_types: set[str]
    key_properties: dict[str, str]
    node_properties: dict[tuple[str, str], dict] = field(default_factory=dict)
    context_edges: list[tuple] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)
    #: Names from KNOWN_CHECKS that this run could not run, and why.
    checks_not_run: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.checks_not_run) - set(KNOWN_CHECKS)
        if unknown:
            raise ValueError(
                f"checks_not_run names unknown checks: {sorted(unknown)}. "
                f"Add them to gnninspect.adapters.base.KNOWN_CHECKS first, so a "
                f"reader can tell a skipped check from a typo."
            )

    @property
    def explained(self) -> int:
        return sum(1 for p in self.predictions if p.explanation)

    def write(self, conn, *, source: str | None = None) -> dict[str, int]:
        """Write this package to a Relate store.

        Imported here rather than at module scope: reading an adapter should
        not require a database driver.
        """
        from gnninspect.package_relate import write_package

        manifest = dict(self.manifest)
        if source:
            manifest["source"] = source
        manifest.setdefault("source", manifest.get("adapter", "adapter"))
        # The skipped checks travel with the package. A store that does not
        # carry them lets a later reader mistake silence for a pass.
        for name, reason in self.checks_not_run.items():
            manifest[f"not_run__{name}"] = reason

        return write_package(
            conn,
            self.predictions,
            node_labels=self.node_labels,
            rel_types=self.rel_types,
            key_properties=self.key_properties,
            node_properties=self.node_properties or None,
            context_edges=self.context_edges,
            manifest=manifest,
        )


    def write_json(self, path, *, source: str | None = None) -> dict:
        """Write this package as a JSON document instead of a store.

        Same format, other encoding, and no engine: an adapter's output can be
        checked and handed on before anybody installs a database.
        """
        from gnninspect.json_codec import write_json

        manifest = dict(self.manifest)
        if source:
            manifest["source"] = source
        manifest.setdefault("source", manifest.get("adapter", "adapter"))
        for name, reason in self.checks_not_run.items():
            manifest[f"not_run__{name}"] = reason

        return write_json(
            path, self.predictions,
            node_labels=self.node_labels, rel_types=self.rel_types,
            key_properties=self.key_properties,
            node_properties=self.node_properties or None,
            context_edges=self.context_edges, manifest=manifest,
        )


@runtime_checkable
class Adapter(Protocol):
    """A module (or object) exposing ``NAME`` and ``build``."""

    NAME: str

    def build(self, source: Any, **options: Any) -> AdapterPackage: ...


def check_schema(package: AdapterPackage) -> list[str]:
    """Problems that would make a package unreadable or misleading.

    Returns a list of complaints rather than raising: a caller packaging forty
    runs wants all of them at once. Empty means nothing obvious is wrong, which
    is not the same as the evidence being any good.
    """
    problems: list[str] = []
    for label in package.node_labels:
        if label not in package.key_properties:
            problems.append(f"node label {label!r} has no key property")

    for prediction in package.predictions:
        for label in (prediction.src_label, prediction.dst_label):
            if label and label not in package.node_labels:
                problems.append(f"prediction uses label {label!r}, not declared")
        explanation = prediction.explanation
        if explanation is None:
            continue
        if explanation.candidate_edges < len(explanation.evidence):
            problems.append(
                f"{prediction.id}: {len(explanation.evidence)} evidence edges out of "
                f"{explanation.candidate_edges} candidates -- the denominator is wrong"
            )
        for edge in explanation.evidence:
            if edge.rel_type not in package.rel_types:
                problems.append(
                    f"evidence edge type {edge.rel_type!r} is not in rel_types"
                )
    return sorted(set(problems))


def summarise(packages: Sequence[AdapterPackage]) -> dict[str, Any]:
    """Counts across packages, for a run log or a registry page."""
    return {
        "packages": len(packages),
        "predictions": sum(len(p.predictions) for p in packages),
        "explained": sum(p.explained for p in packages),
        "checks_not_run": sorted({c for p in packages for c in p.checks_not_run}),
    }
