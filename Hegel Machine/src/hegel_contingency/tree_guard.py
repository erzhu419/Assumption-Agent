"""Discovery-only leaf support. A fit is never evidence of release approval."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from math import fsum, isfinite

import numpy as np

from .guard import RegularizedKnowledgeGuard, SupportRegion, SupportSample, _finite, fit_regularized_support


class LeafSupportStatus(str, Enum):
    ACTIVE_ELIGIBLE = "ACTIVE_ELIGIBLE"
    SHADOW_SPARSE = "SHADOW_SPARSE"
    INHERIT_PARENT = "INHERIT_PARENT"


@dataclass(frozen=True, slots=True)
class LeafGuardEntry:
    """The leaf's support and its separately verified fallback, if any."""

    leaf_id: str
    status: LeafSupportStatus
    n_independent_roots: int
    n_distinct_towns: int
    training_roots: frozenset[str]
    region: SupportRegion | None
    parent_id: str | None = None

    @property
    def eligible(self) -> bool:
        return self.status == LeafSupportStatus.ACTIVE_ELIGIBLE and self.region is not None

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


def fit_leaf_guards(
    samples: Iterable[SupportSample], *, training_roots: Iterable[str],
    root_to_town: Mapping[str, str], min_roots: int = 4, min_towns: int = 2,
    verified_parents: Mapping[str, str] | None = None,
    shrinkage: float = .2, epsilon: float = 1e-6,
) -> dict[str, LeafGuardEntry]:
    """Use SupportSample.region_id as a leaf ID after categorical partitioning.

    Only roots actually observed in a leaf count toward its eligibility. The
    caller can supply separately verified parent actions for sparse leaves.
    Never infer permission from a tree path or copy a parent's support region.
    """
    if any(type(n) is not int or n < 1 for n in (min_roots, min_towns)):
        raise ValueError("support thresholds must be positive integers")
    if not _finite(shrinkage) or not 0 <= shrinkage <= 1 or not _finite(epsilon) or epsilon <= 0:
        raise ValueError("invalid covariance regularization")
    allowed = _root_set(training_roots)
    leaves = defaultdict(list)
    for sample in samples:
        _check_sample(sample, allowed)
        rows = leaves[sample.region_id]
        if rows and (rows[0].category != sample.category or len(rows[0].point) != len(sample.point)):
            raise ValueError("inconsistent category or feature dimension in a leaf")
        rows.append(sample)
    if not leaves:
        raise ValueError("no training data")

    entries = {}
    for leaf, rows in sorted(leaves.items()):
        roots = {row.root_id for row in rows}
        towns = {root_to_town.get(root) for root in roots}
        if any(type(town) is not str or not town.strip() for town in towns):
            raise ValueError("each training sample needs a declared town")
        status, region, parent = LeafSupportStatus.SHADOW_SPARSE, None, None
        if len(roots) >= min_roots and len(towns) >= min_towns:
            # guard.py requires nonempty region names, even for the root leaf.
            if not leaf:
                rows = [replace(row, region_id="root") for row in rows]
            region, = fit_regularized_support(rows, training_roots=allowed,
                                              shrinkage=shrinkage, epsilon=epsilon)
            status = LeafSupportStatus.ACTIVE_ELIGIBLE
        elif verified_parents is not None and leaf in verified_parents:
            parent = verified_parents[leaf]
            if type(parent) is not str or parent == leaf or (parent and not parent.strip()):
                raise ValueError("invalid verified parent")
            if set(leaf + parent) <= {"0", "1"} and not leaf.startswith(parent):
                raise ValueError("verified parent path must be an ancestor of the leaf")
        entries[leaf] = LeafGuardEntry(leaf, status, len(roots), len(towns), allowed, region, parent)
    return entries


def calibrate_radii(
    entry: LeafGuardEntry, held_out_samples: Iterable[SupportSample], *,
    calibration_roots: Iterable[str], enter_quantile: float = .7, exit_quantile: float = .9,
) -> tuple[float, float]:
    """Quantiles of mean anchor distance per held-out discovery root.

    All roots get equal mass regardless of their tick count. Quantiles refer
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
    for sample in held_out_samples:
        _check_sample(sample, allowed)
        if (sample.region_id != entry.leaf_id or sample.category != region.category
                or len(sample.point) != len(region.center)):
            raise ValueError("calibration sample does not match the fitted leaf")
        delta = np.asarray(sample.point, dtype=float) - region.center
        distance = float(np.linalg.norm(whitener @ delta))
        if not isfinite(distance):
            raise ValueError("nonfinite Mahalanobis distance")
        distances[sample.root_id].append(distance)
    if not distances:
        raise ValueError("no calibration anchors")
    means = [fsum(group) / len(group) for group in distances.values()]
    enter, exit = np.quantile(means, [enter_quantile, exit_quantile])
    if enter <= 0:
        raise ValueError("degenerate calibration radius")
    return float(enter), float(exit)
