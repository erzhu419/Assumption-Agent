"""Discovery-only leaf support. A fit is never evidence of release approval."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from math import fsum, isfinite
from types import MappingProxyType

import numpy as np

from .guard import (
    RegularizedKnowledgeGuard, SupportRegion, SupportSample, _finite, fit_regularized_support,
)
from .tree_compile import CompiledTree
from .tree_identity import canonical_leaf_uid


@dataclass(frozen=True, slots=True)
class LeafGuardSample(SupportSample):
    """One observation from a scenario variant of a physical corridor."""

    family_uid: str


class LeafSupportStatus(str, Enum):
    ACTIVE_ELIGIBLE = "ACTIVE_ELIGIBLE"
    SHADOW_SPARSE = "SHADOW_SPARSE"
    INHERIT_PARENT = "INHERIT_PARENT"


@dataclass(frozen=True, slots=True)
class LeafGuardEntry:
    """The leaf's support and its separately verified fallback, if any."""

    leaf_id: str
    status: LeafSupportStatus
    n_families: int
    n_towns: int
    training_roots: frozenset[str]
    training_families: frozenset[str]
    region: SupportRegion | None
    tree_sha256: str
    compiled_bytecode_digest: str
    leaf_uid: str = field(init=False)
    parent_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "leaf_uid", canonical_leaf_uid(self.tree_sha256, self.leaf_id))

    @property
    def n_independent_roots(self) -> int:
        return self.n_families

    @property
    def n_distinct_towns(self) -> int:
        return self.n_towns

    @property
    def eligible(self) -> bool:
        return (self.status == LeafSupportStatus.ACTIVE_ELIGIBLE and self.region is not None
                and self.n_families >= 4 and self.n_towns >= 2)

    @property
    def fallback(self) -> str:
        return LeafSupportStatus.INHERIT_PARENT if self.parent_id is not None else "PASS"

    def as_guard(self, dimensions: Iterable[str], *, radii: tuple[float, float]
                 ) -> RegularizedKnowledgeGuard:
        """Convert raw Mahalanobis radii to the existing guard's unit ellipsoid."""
        if not self.eligible:
            raise ValueError("sparse leaves cannot authorize a guard")
        enter, exit = radii
        if not _finite(enter) or not _finite(exit) or not 0 < enter <= exit:
            raise ValueError("expected positive ordered calibration radii")
        scaled = replace(self.region, covariance=np.asarray(self.region.covariance) * exit**2)
        return RegularizedKnowledgeGuard(tuple(dimensions), (scaled,), enter=enter / exit, exit=1.)


@dataclass(frozen=True, slots=True)
class TreeGuardTable(Mapping[str, LeafGuardEntry]):
    """Immutable path-indexed support for a single compiled tree."""

    tree_sha256: str
    compiled_bytecode_digest: str
    entries: Mapping[str, LeafGuardEntry]

    def __post_init__(self):
        entries = dict(self.entries)
        if any(path != entry.leaf_id or entry.tree_sha256 != self.tree_sha256
               or entry.compiled_bytecode_digest != self.compiled_bytecode_digest
               for path, entry in entries.items()):
            raise ValueError("inconsistent guard table binding")
        object.__setattr__(self, "entries", MappingProxyType(entries))

    def __getitem__(self, path):
        return self.entries[path]

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def verify(self, compiled: CompiledTree) -> None:
        compiled.verify_identity()
        if (compiled.tree_sha256 != self.tree_sha256
                or compiled.compiled_bytecode_digest != self.compiled_bytecode_digest
                or not self.keys() <= set(compiled.leaf_paths)):
            raise ValueError("guard table does not match compiled tree")


def _root_set(roots: Iterable[str]) -> frozenset[str]:
    if isinstance(roots, str):
        raise ValueError("expected a collection of root IDs")
    ids = frozenset(roots)
    if not ids or any(type(root) is not str or not root.strip() for root in ids):
        raise ValueError("expected nonempty root IDs")
    return ids


def _check_sample(sample: SupportSample, allowed: frozenset[str]) -> None:
    if sample.root_id not in allowed:
        raise ValueError("sample outside declared root set")
    # The empty path is the unsplit tree's root.
    if (type(sample.region_id) is not str or sample.region_id and not sample.region_id.strip()
            or type(sample.category) is not tuple or not sample.category
            or any(type(c) is not str or not c.strip() for c in sample.category)
            or not len(sample.point) or not all(map(_finite, sample.point))):
        raise ValueError("expected a leaf, category and finite support vector")


def _samples_by_family(samples, allowed) -> list[LeafGuardSample]:
    """Resolve a root's family once, even when only some of its rows identify it."""
    rows = []
    families = {}
    absent = object()
    for sample in samples:
        if isinstance(sample, Mapping):
            uid = sample.get("family_uid", absent)
            sample = SupportSample(sample["root_id"], sample["category"],
                                   sample["region_id"], tuple(sample["point"]))
        else:
            uid = getattr(sample, "family_uid", absent)
            sample = SupportSample(sample.root_id, sample.category,
                                   sample.region_id, tuple(sample.point))
        _check_sample(sample, allowed)
        if uid is not absent:
            if type(uid) is not str or not uid.strip():
                raise ValueError("invalid corridor family UID")
            if families.setdefault(sample.root_id, uid) != uid:
                raise ValueError("conflicting corridor families for a scenario root")
        rows.append(sample)
    return [LeafGuardSample(s.root_id, s.category, s.region_id, s.point,
                            families.get(s.root_id, s.root_id)) for s in rows]


def fit_leaf_guards(
    samples: Iterable[SupportSample | Mapping], *, compiled: CompiledTree,
    training_roots: Iterable[str], root_to_town: Mapping[str, str],
    min_roots: int = 4, min_towns: int = 2,
    verified_parents: Mapping[str, str] | None = None,
    shrinkage: float = .2, epsilon: float = 1e-6,
) -> TreeGuardTable:
    """Use SupportSample.region_id as a leaf ID after categorical partitioning.

    The minimum is four observed physical families in two towns. Legacy
    samples without family metadata use the root ID. Fit and calibration
    weight each physical family equally across its scenario variants.
    """
    compiled.verify_identity()
    if any(type(n) is not int or n < 1 for n in (min_roots, min_towns)):
        raise ValueError("support thresholds must be positive integers")
    if not _finite(shrinkage) or not 0 <= shrinkage <= 1 or not _finite(epsilon) or epsilon <= 0:
        raise ValueError("invalid covariance regularization")
    allowed = _root_set(training_roots)
    leaves = defaultdict(list)
    observations = _samples_by_family(samples, allowed)
    training_families = frozenset(s.family_uid for s in observations)
    for sample in observations:
        if sample.region_id not in compiled.leaf_paths:
            raise ValueError("sample does not identify a compiled leaf")
        rows = leaves[sample.region_id]
        if rows and (rows[0].category != sample.category or len(rows[0].point) != len(sample.point)):
            raise ValueError("inconsistent category or feature dimension in a leaf")
        rows.append(sample)
    if not leaves:
        raise ValueError("no training data")

    entries = {}
    for leaf, rows in sorted(leaves.items()):
        families = {row.family_uid for row in rows}
        towns = {root_to_town.get(row.root_id) for row in rows}
        if any(type(town) is not str or not town.strip() for town in towns):
            raise ValueError("each training sample needs a declared town")
        status, region, parent = LeafSupportStatus.SHADOW_SPARSE, None, None
        if len(families) >= max(4, min_roots) and len(towns) >= max(2, min_towns):
            # The support fitter groups vectors by root ID and requires a nonempty region.
            physical = (SupportSample(r.family_uid, r.category, leaf or "root", r.point)
                        for r in rows)
            region, = fit_regularized_support(physical, training_roots=families,
                                              shrinkage=shrinkage, epsilon=epsilon)
            status = LeafSupportStatus.ACTIVE_ELIGIBLE
        elif verified_parents is not None and leaf in verified_parents:
            parent = verified_parents[leaf]
            if type(parent) is not str or parent == leaf or (parent and not parent.strip()):
                raise ValueError("invalid verified parent")
            if set(leaf + parent) <= {"0", "1"} and not leaf.startswith(parent):
                raise ValueError("verified parent path must be an ancestor of the leaf")
        entries[leaf] = LeafGuardEntry(
            leaf_id=leaf, status=status, n_families=len(families), n_towns=len(towns),
            training_roots=allowed, training_families=training_families, region=region,
            tree_sha256=compiled.tree_sha256, parent_id=parent,
            compiled_bytecode_digest=compiled.compiled_bytecode_digest,
        )
    return TreeGuardTable(compiled.tree_sha256, compiled.compiled_bytecode_digest, entries)


def calibrate_radii(
    entry: LeafGuardEntry, held_out_samples: Iterable[SupportSample | Mapping], *,
    calibration_roots: Iterable[str], enter_quantile: float = .7, exit_quantile: float = .9,
) -> tuple[float, float]:
    """Quantiles of mean anchor distance per held-out discovery family.

    All families get equal mass regardless of their tick count. Quantiles refer
    to raw distances, so the fitted radii can exceed one. A degenerate radius
    cannot authorize a maneuver.
    """
    if not entry.eligible:
        raise ValueError("cannot calibrate a sparse leaf")
    allowed = _root_set(calibration_roots)
    if allowed & entry.training_roots:
        raise ValueError("calibration and training roots must be disjoint")
    if (not _finite(enter_quantile) or not _finite(exit_quantile)
            or not 0 <= enter_quantile <= exit_quantile <= 1):
        raise ValueError("invalid entry and exit quantiles")
    region = entry.region
    whitener = np.asarray(region.whitener)
    distances = defaultdict(list)
    for sample in _samples_by_family(held_out_samples, allowed):
        if sample.family_uid in entry.training_families:
            raise ValueError("calibration and training families must be disjoint")
        if (sample.region_id != entry.leaf_id or sample.category != region.category
                or len(sample.point) != len(region.center)):
            raise ValueError("calibration sample does not match the fitted leaf")
        delta = np.asarray(sample.point, dtype=float) - region.center
        distance = float(np.linalg.norm(whitener @ delta))
        if not isfinite(distance):
            raise ValueError("nonfinite Mahalanobis distance")
        distances[sample.family_uid].append(distance)
    if not distances:
        raise ValueError("no calibration anchors")
    means = [fsum(group) / len(group) for group in distances.values()]
    enter, exit = np.quantile(means, [enter_quantile, exit_quantile])
    if enter <= 0:
        raise ValueError("degenerate calibration radius")
    return float(enter), float(exit)
