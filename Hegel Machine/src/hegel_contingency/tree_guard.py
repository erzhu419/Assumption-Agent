"""Discovery-only leaf support. A fit is never evidence of release approval."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from math import fsum, isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np

from .guard import (
    RegularizedKnowledgeGuard, SupportRegion, SupportSample, _finite,
    _validate_covariance_options, fit_regularized_support,
)
from .receipts import canonical_digest
from .tree_compile import CompiledTree
from .tree_identity import canonical_leaf_uid
from .tree_schema import cuts_for_version


PHASE_LOCAL_GRID_BP = 500
PHASE_LOCAL_BANDWIDTH = (500.0, 250.0)
PHASE_LOCAL_EXIT_SCALE = 1.25
PHASE_LOCAL_MIN_FAMILIES = 4
PHASE_LOCAL_MIN_TOWNS = 2
PHASE_LOCAL_ENTER_Q = 0.95
PHASE_LOCAL_EXIT_Q = 0.99
_PHASE_VERSION = "phase-local-support/1"
_PHASE_DIMENSIONS = ("overlap_bp", "edge_proximity_bp")


@dataclass(frozen=True, slots=True)
class LeafGuardSample(SupportSample):
    """One observation from a scenario variant of a physical corridor."""

    family_uid: str


class LeafSupportStatus(str, Enum):
    ACTIVE_ELIGIBLE = "ACTIVE_ELIGIBLE"
    SHADOW_SPARSE = "SHADOW_SPARSE"
    INHERIT_PARENT = "INHERIT_PARENT"


def build_calibrated_leaf_guard(dimensions: Iterable[str], region: SupportRegion,
                                radii: tuple[float, float]) -> RegularizedKnowledgeGuard:
    """Convert raw Mahalanobis thresholds into fractions of the exit ellipsoid."""
    enter, exit = radii
    if not _finite(enter) or not _finite(exit) or not 0 < enter <= exit:
        raise ValueError("expected positive ordered calibration radii")
    scaled = replace(region, covariance=np.asarray(region.covariance, dtype=float) * exit**2)
    return RegularizedKnowledgeGuard(tuple(dimensions), (scaled,), enter=enter / exit, exit=1.)


def load_leaf_guards(compiled: CompiledTree, support: dict):
    """Load the calibrated geometry once. Legacy count-only authority has no guard."""
    if (support.get("tree_sha256") != compiled.tree_sha256
            or support.get("compiled_bytecode_digest") != compiled.compiled_bytecode_digest):
        raise ValueError("leaf support belongs to a different tree")
    leaves = support.get("leaves", support)
    if support.get("geometry_version") == _PHASE_VERSION:
        compiled.verify_identity()
        guard = PhaseLocalLeafGuard(support)
        if (not leaves.keys() <= set(compiled.leaf_paths)
                or guard.min_families < PHASE_LOCAL_MIN_FAMILIES
                or guard.min_towns < PHASE_LOCAL_MIN_TOWNS):
            raise ValueError("invalid phase-local worker authority")
        return {path: guard for path in leaves}
    if not any(isinstance(row, dict) and any(k in row for k in (
            "status", "dimensions", "covariance", "calibration_version", "enter_radius", "exit_radius"))
               for row in leaves.values()):
        return None
    paths = {canonical_leaf_uid(compiled.tree_sha256, path): path for path in compiled.leaf_paths}
    cuts = cuts_for_version(compiled.library_version)
    guards = {}
    for key, entry in leaves.items():
        path = paths.get(key, key)
        if path not in compiled.leaf_paths or not isinstance(entry, dict):
            raise ValueError("invalid leaf support path")
        if entry.get("status") != "ACTIVE_ELIGIBLE":
            continue
        dims = tuple(entry.get("dimensions", ()))
        families, towns = entry.get("n_families"), entry.get("n_towns")
        if (entry.get("eligible") is not True or type(families) is not int or type(towns) is not int
                or families < 4 or towns < 2 or families != entry.get("n_independent_roots")
                or towns != entry.get("n_distinct_towns") or not dims or not set(dims).issubset(cuts)
                or entry.get("category") != ["tree"]):
            raise ValueError("invalid active leaf support")
        region = SupportRegion(("tree",), entry["center"], path or "root", families,
                               entry["shrinkage"], entry["covariance"])
        if any(k in entry for k in ("enter_radius", "exit_radius", "calibration_version")):
            guards[path] = build_calibrated_leaf_guard(
                dims, region, (entry.get("enter_radius"), entry.get("exit_radius")))
        else:
            guards[path] = RegularizedKnowledgeGuard(dims, (region,))
    return guards


def assess_leaf_guard(guards, route, snapshot, active_region):
    """Apply hysteresis only within the same reached leaf, including PASS anchors."""
    if guards is None:
        return route, None, None
    guard = guards.get(route.path)
    state, active = "OUT", None
    if guard is not None and route.status != "UNKNOWN":
        key = route.path if isinstance(guard, PhaseLocalLeafGuard) else ("tree",)
        state, active, _ = guard.assess(key, snapshot, active_region)
    if route.status == "REQUEST" and state != "ACTIVE":
        route = replace(route, mask=0, status="UNSUPPORTED_LEAF_PASS")
    return route, state, active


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
        return build_calibrated_leaf_guard(dimensions, self.region, radii)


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


def _fit_region(rows, leaf_id, *, shrinkage, epsilon, covariance_mode, measurement_floor):
    families = {row.family_uid for row in rows}
    if len(families) < 2:
        raise ValueError("leaf geometry requires at least two families")
    # Collapse scenario variants to their physical family for the support fit.
    physical = (SupportSample(r.family_uid, r.category, leaf_id or "root", r.point)
                for r in rows)
    region, = fit_regularized_support(
        physical, training_roots=families, shrinkage=shrinkage, epsilon=epsilon,
        covariance_mode=covariance_mode, measurement_floor=measurement_floor)
    return region


def fit_leaf_geometry(
    samples: Iterable[SupportSample | Mapping], *, leaf_id: str, training_roots: Iterable[str],
    shrinkage: float = .2, epsilon: float = 1e-6, covariance_mode: str = "anchor",
    measurement_floor: Sequence[float] | None = None,
) -> SupportRegion:
    """Estimate a fold's geometry only. Runtime eligibility requires fit_leaf_guards."""
    rows = [row for row in _samples_by_family(samples, _root_set(training_roots))
            if row.region_id == leaf_id]
    return _fit_region(rows, leaf_id, shrinkage=shrinkage, epsilon=epsilon,
                       covariance_mode=covariance_mode, measurement_floor=measurement_floor)


def fit_leaf_guards(
    samples: Iterable[SupportSample | Mapping], *, compiled: CompiledTree,
    training_roots: Iterable[str], root_to_town: Mapping[str, str],
    min_roots: int = 4, min_towns: int = 2,
    verified_parents: Mapping[str, str] | None = None,
    shrinkage: float = .2, epsilon: float = 1e-6,
    covariance_mode: str = "family_mean", measurement_floor: Sequence[float] | None = None,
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
        _validate_covariance_options(covariance_mode, measurement_floor, len(rows[0].point))
        families = {row.family_uid for row in rows}
        towns = {root_to_town.get(row.root_id) for row in rows}
        if any(type(town) is not str or not town.strip() for town in towns):
            raise ValueError("each training sample needs a declared town")
        status, region, parent = LeafSupportStatus.SHADOW_SPARSE, None, None
        if len(families) >= max(4, min_roots) and len(towns) >= max(2, min_towns):
            region = _fit_region(rows, leaf, shrinkage=shrinkage, epsilon=epsilon,
                                 covariance_mode=covariance_mode, measurement_floor=measurement_floor)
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


def _check_quantiles(enter_quantile, exit_quantile):
    if (not _finite(enter_quantile) or not _finite(exit_quantile)
            or not 0 <= enter_quantile <= exit_quantile <= 1):
        raise ValueError("invalid entry and exit quantiles")


def _anchor_distance(leaf_id, region, row):
    if (row.region_id != leaf_id or row.category != region.category
            or len(row.point) != len(region.center)):
        raise ValueError("calibration sample does not match the fitted leaf")
    delta = np.asarray(row.point, dtype=float) - region.center
    distance = float(np.linalg.norm(region.whitener @ delta))
    if not isfinite(distance):
        raise ValueError("nonfinite Mahalanobis distance")
    return distance


def crossfit_leaf_radii(
    samples: Iterable[SupportSample | Mapping], *, compiled: CompiledTree, leaf_id: str,
    training_roots: Iterable[str], enter_quantile: float = .7, exit_quantile: float = .9,
    shrinkage: float = .2, epsilon: float = 1e-6, covariance_mode: str = "anchor",
    measurement_floor: Sequence[float] | None = None,
) -> dict:
    """Calibrate on one out-of-fold mean distance per physical family."""
    compiled.verify_identity()
    if leaf_id not in compiled.leaf_paths:
        raise ValueError("unknown compiled leaf")
    _check_quantiles(enter_quantile, exit_quantile)
    groups = defaultdict(list)
    anchors = []
    for row in _samples_by_family(samples, _root_set(training_roots)):
        if row.region_id == leaf_id:
            groups[row.family_uid].append(row)
            point = tuple(x.item() if isinstance(x, np.generic) else x for x in row.point)
            anchors.append((row.family_uid, row.root_id, point))
    if len(groups) < 4:
        raise ValueError("cross-fitting requires at least four families")

    folds, scores = [], []
    for family, held in sorted(groups.items()):
        fit_families = sorted(groups.keys() - {family})
        fit = [row for uid in fit_families for row in groups[uid]]
        fit_roots = {row.root_id for row in fit}
        val_roots = {row.root_id for row in held}
        if family in fit_families or not val_roots.isdisjoint(fit_roots):
            raise ValueError("overlapping fit and validation folds")
        folds.append((family, fit_families))
        geometry = fit_leaf_geometry(
            fit, leaf_id=leaf_id, training_roots=fit_roots, shrinkage=shrinkage,
            epsilon=epsilon, covariance_mode=covariance_mode, measurement_floor=measurement_floor)
        scores.append(fsum(_anchor_distance(leaf_id, geometry, row) for row in held) / len(held))
    enter, exit = map(float, np.quantile(scores, [enter_quantile, exit_quantile]))
    # Coincident anchors can give exact zero quantiles. Use a numerical
    # radius to represent the center alone on the integer feature lattice.
    if enter == 0.:
        exit = exit or float(np.finfo(float).eps)
        enter = min(exit, float(np.finfo(float).eps))
    return dict(calibration_version="family-oof-anchor/1",
                geometry_version="anchor-covariance/1" if covariance_mode == "anchor" else "family-mean/1",
                enter_quantile=enter_quantile, exit_quantile=exit_quantile,
                enter_radius=enter, exit_radius=exit, oof_family_scores=scores,
                fold_manifest_sha256=canonical_digest(folds),
                anchor_manifest_sha256=canonical_digest(sorted(anchors)))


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
    _check_quantiles(enter_quantile, exit_quantile)
    distances = defaultdict(list)
    for sample in _samples_by_family(held_out_samples, allowed):
        if sample.family_uid in entry.training_families:
            raise ValueError("calibration and training families must be disjoint")
        distances[sample.family_uid].append(_anchor_distance(entry.leaf_id, entry.region, sample))
    if not distances:
        raise ValueError("no calibration anchors")
    means = [fsum(group) / len(group) for group in distances.values()]
    enter, exit = np.quantile(means, [enter_quantile, exit_quantile])
    if enter <= 0:
        raise ValueError("degenerate calibration radius")
    return float(enter), float(exit)


def _phase_point(point):
    if isinstance(point, np.ndarray) and point.ndim != 1:
        return False
    return (isinstance(point, (tuple, list, np.ndarray)) and len(point) == 2
            and all(isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= 10000 for x in point))


def _phase_cell(point, grid_bp):
    return tuple(min(19, int(x) // grid_bp) for x in point)


def _check_phase_options(options):
    if (options.get("geometry_version") != _PHASE_VERSION
            or options.get("dimensions") != list(_PHASE_DIMENSIONS)
            or options.get("exit_scale") != PHASE_LOCAL_EXIT_SCALE
            or any(type(options.get(k)) is not int or options[k] < 1
                   for k in ("grid_bp", "min_families", "min_towns"))):
        raise ValueError("invalid phase-local support options")
    for key in ("bandwidth", "measurement_floor"):
        values = options.get(key)
        if (not isinstance(values, list) or len(values) != 2
                or not all(_finite(x) and x >= 0 for x in values)
                or (key == "bandwidth" and min(values) <= 0)):
            raise ValueError("invalid phase-local " + key)
    _check_quantiles(options.get("enter_quantile"), options.get("exit_quantile"))


def _cell_representatives(points):
    """One mean and up to four observed coordinate extremes per distinct-point set."""
    mean = tuple(fsum(values) / len(points) for values in zip(*points))
    result = {mean}
    for axis in range(2):
        for extreme in (min, max):
            result.add(extreme(points, key=lambda p: (p[axis], p)))
    return [list(point) for point in sorted(result)]


def _family_weights(points, grid_bp):
    cells = [_phase_cell(p, grid_bp) for p in points]
    counts = Counter(cells)
    return [1. / (len(counts) * counts[cell]) for cell in cells]


class _PhaseGeometry:
    """A family-balanced anchor metric. Only observed neighborhoods get votes."""

    def __init__(self, family_points, family_towns, options):
        families = sorted(family_points)
        self.towns = tuple(family_towns[f] for f in families)
        self.bandwidth = np.array(options["bandwidth"])
        self.starts = np.cumsum([0] + [len(family_points[f]) for f in families[:-1]])
        self.points = np.array([p for f in families for p in family_points[f]], dtype=float)
        weights = np.array([w for f in families
                            for w in _family_weights(family_points[f], options["grid_bp"])])
        weights /= len(families)
        residuals = self.points - weights @ self.points
        scatter = (residuals.T * weights) @ residuals
        # Match the anchor fit's 20% diagonal shrinkage and variance floor.
        cov = .8 * scatter + np.diag(.2 * np.diag(scatter) + options["measurement_floor"])
        self.whitener = np.linalg.inv(np.linalg.cholesky(cov + 1e-6 * np.eye(2)))

    def distances(self, point):
        """Return each family's Chebyshev minimum and the nearest anchor Mahalanobis residual."""
        delta = self.points - np.asarray(point, dtype=float)
        chebyshev = np.max(np.abs(delta) / self.bandwidth, axis=1)
        nearest = np.linalg.norm(delta @ self.whitener.T, axis=1).min()
        return np.minimum.reduceat(chebyshev, self.starts), float(nearest)

    def quorum(self, distances, scale, min_families, min_towns):
        nearby = np.flatnonzero(distances <= scale)
        return len(nearby) >= min_families and len({self.towns[i] for i in nearby}) >= min_towns

    def quorum_cells(self, grid_bp, min_families, min_towns):
        """Require a local quorum at a retained point in each occupied cell."""
        cells = set()
        for point in self.points:
            cell = _phase_cell(point, grid_bp)
            if cell not in cells and self.quorum(self.distances(point)[0], 1., min_families, min_towns):
                cells.add(cell)
        return cells


def _phase_calibration(family_points, family_towns, options):
    """Hold out whole families and invert the weighted pointwise empirical CDF."""
    folds, scores, weighted = [], {}, []
    if len(family_points) >= 2:
        for held, points in sorted(family_points.items()):
            fit = {f: xs for f, xs in family_points.items() if f != held}
            folds.append((held, sorted(fit)))
            geometry = _PhaseGeometry(fit, family_towns, options)
            weights = _family_weights(points, options["grid_bp"])
            scores[held] = []
            for point, weight in zip(points, weights):
                local, radius = geometry.distances(point)
                mass = weight / len(family_points)
                scores[held].append(dict(chebyshev=float(local.min()), mahalanobis=radius, weight=mass))
                weighted.append((radius, mass))

    def quantile(q):
        if not weighted:
            return 0.
        cumulative = 0.
        for radius, weight in weighted:
            cumulative += weight
            if cumulative >= q - 1e-14:
                return radius
        return weighted[-1][0]

    weighted.sort()
    return dict(enter_radius=quantile(options["enter_quantile"]),
                exit_radius=quantile(options["exit_quantile"]),
                oof_family_scores=scores, fold_manifest_sha256=canonical_digest(folds))


def fit_phase_local_leaf_support(
    samples: Iterable[SupportSample | Mapping], *, compiled: CompiledTree,
    training_roots: Iterable[str], root_to_town: Mapping[str, str],
    dimensions=_PHASE_DIMENSIONS, measurement_floor=(250.**2, 250.**2),
    min_families=PHASE_LOCAL_MIN_FAMILIES, min_towns=PHASE_LOCAL_MIN_TOWNS,
    grid_bp=PHASE_LOCAL_GRID_BP, bandwidth=PHASE_LOCAL_BANDWIDTH,
    enter_quantile=PHASE_LOCAL_ENTER_Q, exit_quantile=PHASE_LOCAL_EXIT_Q,
) -> dict:
    """Build a JSON support bank for a compiled tree from intervention-free samples.

    Each row names a compiled path in region_id and a physical corridor in
    family_uid (root_id by default). The top level records the tree binding
    and calibration settings. For each path in leaves, family_points contains
    representative [overlap_bp, edge_proximity_bp] pairs in grid order.
    oof_family_scores records one held-out distance pair and probability mass
    per representative in that same order. Families have equal total mass,
    divided equally among occupied cells and then among representatives.
    """
    compiled.verify_identity()
    options = dict(geometry_version=_PHASE_VERSION, dimensions=list(dimensions),
                   grid_bp=grid_bp, bandwidth=list(bandwidth), exit_scale=PHASE_LOCAL_EXIT_SCALE,
                   measurement_floor=list(measurement_floor), min_families=min_families,
                   min_towns=min_towns, enter_quantile=enter_quantile, exit_quantile=exit_quantile)
    _check_phase_options(options)
    by_leaf = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    towns = {}
    for row in _samples_by_family(samples, _root_set(training_roots)):
        if (row.region_id not in compiled.leaf_paths or row.category != ("tree",)
                or not _phase_point(row.point)):
            raise ValueError("expected a compiled tree leaf and two basis point measurements")
        town = root_to_town.get(row.root_id)
        if type(town) is not str or not town.strip() or towns.setdefault(row.family_uid, town) != town:
            raise ValueError("expected one declared town per physical family")
        cell = _phase_cell(row.point, grid_bp)
        by_leaf[row.region_id][row.family_uid][cell].add(tuple(map(float, row.point)))

    leaves = {}
    for path in compiled.leaf_paths:
        family_points = {
            family: [point for _, group in sorted(cells.items()) for point in _cell_representatives(group)]
            for family, cells in sorted(by_leaf[path].items())}
        family_towns = {f: towns[f] for f in family_points}
        n_families, n_towns = len(family_points), len(set(family_towns.values()))
        quorum = set()
        if n_families >= min_families and n_towns >= min_towns:
            geometry = _PhaseGeometry(family_points, family_towns, options)
            quorum = geometry.quorum_cells(grid_bp, min_families, min_towns)
        leaves[path] = dict(
            status="ACTIVE_ELIGIBLE" if quorum else "SHADOW_SPARSE", eligible=bool(quorum),
            n_families=n_families, n_towns=n_towns, n_independent_roots=n_families,
            n_distinct_towns=n_towns, family_points=family_points, family_towns=family_towns,
            occupied_quorum_cells=[list(cell) for cell in sorted(quorum)],
            **_phase_calibration(family_points, family_towns, options))
    return dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                leaves=leaves, **options)


class PhaseLocalLeafGuard:
    """Load the document returned by fit_phase_local_leaf_support.

    The worker also verifies the tree binding and minimum quorum through
    load_leaf_guards. Sparse leaves can never grant maneuver authority.
    """

    def __init__(self, support: Mapping):
        _check_phase_options(support)
        self.grid_bp = support["grid_bp"]
        self.min_families = support["min_families"]
        self.min_towns = support["min_towns"]
        self._leaves = {}
        if not isinstance(support.get("leaves"), Mapping):
            raise ValueError("missing phase-local leaves")
        for path, row in support["leaves"].items():
            if type(path) is not str or not isinstance(row, Mapping):
                raise ValueError("invalid phase-local leaf")
            points, towns = row.get("family_points"), row.get("family_towns")
            if (not isinstance(points, Mapping) or not isinstance(towns, Mapping)
                    or points.keys() != towns.keys()
                    or any(type(s) is not str or not s.strip() for s in (*points, *towns.values()))
                    or any(not isinstance(xs, list) or not xs or not all(map(_phase_point, xs))
                           for xs in points.values())):
                raise ValueError("invalid phase-local families")
            enter, exit = row.get("enter_radius"), row.get("exit_radius")
            families, ntowns = len(points), len(set(towns.values()))
            if (not _finite(enter) or not _finite(exit) or not 0 <= enter <= exit
                    or families != row.get("n_families") or ntowns != row.get("n_towns")
                    or families != row.get("n_independent_roots") or ntowns != row.get("n_distinct_towns")):
                raise ValueError("invalid phase-local counts or radii")
            geometry = _PhaseGeometry(points, towns, support) if points else None
            cells = set()
            if families >= self.min_families and ntowns >= self.min_towns:
                cells = geometry.quorum_cells(self.grid_bp, self.min_families, self.min_towns)
            if (row.get("occupied_quorum_cells") != [list(cell) for cell in sorted(cells)]
                    or row.get("eligible") is not bool(cells)
                    or row.get("status") != ("ACTIVE_ELIGIBLE" if cells else "SHADOW_SPARSE")):
                raise ValueError("inconsistent phase-local authority")
            if geometry is not None:
                self._leaves[path] = geometry, cells, enter, exit

    def assess(self, leaf_id: str, point, previous_active=None) -> tuple[str, str | None, float]:
        """Return state, active path and nearest normalized Chebyshev distance.

        Read only overlap and edge proximity from a snapshot or ordered pair.
        Entry requires local family and town quorums plus the calibrated
        nearest-anchor Mahalanobis radius. Only a previously active path
        may use the wider exit thresholds next to a quorum cell.
        """
        if isinstance(point, Mapping):
            point = tuple(point.get(name) for name in _PHASE_DIMENSIONS)
        if type(leaf_id) is not str or leaf_id not in self._leaves or not _phase_point(point):
            return "OUT", None, float("inf")
        geometry, cells, enter, exit = self._leaves[leaf_id]
        distances, radius = geometry.distances(point)
        nearest = float(distances.min())
        retaining = previous_active == leaf_id
        scale = PHASE_LOCAL_EXIT_SCALE if retaining else 1.
        if (cells and radius <= (exit if retaining else enter)
                and geometry.quorum(distances, scale, self.min_families, self.min_towns)):
            i, j = _phase_cell(point, self.grid_bp)
            if not retaining or any(max(abs(i - a), abs(j - b)) <= 1 for a, b in cells):
                return "ACTIVE", leaf_id, nearest
        return ("GRAY" if nearest <= PHASE_LOCAL_EXIT_SCALE else "OUT"), None, nearest
