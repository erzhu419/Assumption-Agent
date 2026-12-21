"""Train-only structural priors. No dev-selected scorer or runtime approval lives here."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
import re
from types import MappingProxyType

import numpy as np

from .locus_features import FEATURE_INDEX, MAX_LOCI, extract_causal_locus_tensor
from .receipts import canonical_digest
from .tree_identity import canonical_leaf_uid
from .tree_runtime import quantize_snapshot
from . import tree_proposer as dsl


FORBIDDEN_EXECUTABLE_FIELDS = frozenset((
    "scene_mechanism", "contact_type", "outcome", "t_critical", "event_peak_sec",
    "bvid", "episode", "clip_num", "record_id", "elapsed", "remaining", "hud_clock",
    "hud_speed", "town", "regime", "mechanism", "script_id", "trigger_clock",
    "ep", "video_key", "pair_id", "split", "split_group", "event_id", "partition_root",
    "source_evidence", "future_frames", "future_boxes",
    "filename", "actor_id", "t_decision", "y",
))


def assert_causal_prefix_clean(record):
    """Check nested observations as well as field references such as test.feature."""
    if isinstance(record, Mapping):
        for key, value in record.items():
            if type(key) is not str or key.casefold() in FORBIDDEN_EXECUTABLE_FIELDS:
                raise ValueError("forbidden causal prefix field")
            assert_causal_prefix_clean(value)
    elif isinstance(record, (list, tuple)):
        for item in record:
            assert_causal_prefix_clean(item)
    elif isinstance(record, str) and record.casefold() in FORBIDDEN_EXECUTABLE_FIELDS:
        raise ValueError("forbidden executable reference")


def _train(row):
    if not isinstance(row, Mapping) or row.get("split") != "train":
        raise ValueError("offline synthesis requires explicit train rows only")


def _check_annotation_split(value):
    if isinstance(value, Mapping):
        if "split" in value:
            _train(value)
        for nested in value.values():
            _check_annotation_split(nested)
    elif isinstance(value, (tuple, list)):
        for nested in value:
            _check_annotation_split(nested)


BVID_PATTERN = re.compile(r"BV[A-Za-z0-9]{10}")


def physical_bvid(row):
    """G5a may store a case-sensitive BVID in a media or record name."""
    for key in ("bvid", "BVID", "clip_id", "episode", "record_id", "media", "filename", "video_key"):
        match = BVID_PATTERN.search(str(row.get(key, "")))
        if match:
            return match[0]
    return None


def physical_episode(row):
    """Parse the episode number from an integer, a legacy key or a media basename."""
    for field in ("ep", "episode", "video_key", "filename", "media", "clip_id", "bvid", "BVID"):
        value = row.get(field)
        if type(value) not in (str, int) or not str(value).strip():
            continue
        name = re.split(r"[/\\]", str(value).strip())[-1]
        match = re.match(r"^(?:ep(?:isode)?[:_-]?)?(\d+)(?:\D|$)", name, re.I)
        if match:
            return int(match[1])
    return None


def physical_video_keys(rows):
    """Resolve numeric aliases only when they identify a unique upload.

    Two BVIDs can legitimately share an episode number. A legacy row lacking
    a BVID must not silently form a third, independent video in that case.
    """
    videos, aliases = [], {}
    for row in rows:
        ep = physical_episode(row)
        bvid = physical_bvid(row)
        if bvid is not None and ep is not None:
            aliases.setdefault(ep, set()).add(bvid)
        videos.append((ep, bvid))
    keys = []
    for ep, bvid in videos:
        ids = aliases.get(ep, ())
        if bvid is None and len(ids) > 1:
            raise ValueError(f"ambiguous episode {ep}: BVID required")
        fallback = f"ep:{ep}" if ep is not None else None
        keys.append(bvid if bvid is not None else next(iter(ids), fallback))
    return keys


def physical_window(video_key, t_decision):
    if video_key is None or t_decision is None or not math.isfinite(float(t_decision)):
        raise ValueError("invalid physical window")
    return video_key, round(float(t_decision), 4)


def lineage_roots(rows, *, link_pairs=True):
    """Audit lineage on a frozen panel and group linked observations for synthesis.

    A video is indivisible. This includes every pair of overlapping windows
    [t - 1.5, t + 3.5] (decision times less than 5 seconds apart), even when
    the records, cache keys and pair memberships are all different.
    """
    rows = list(rows)
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    aliases = {"partition_root": "split_group", "repost_component_id": "repost_component",
               "video_key": "video"}
    keys = ("split_group", "partition_root", "event_id", "record_id",
            *(("pair_id", "control_id") if link_pairs else ()),
            "window_id", "proposer_id", "detection_key",
            "repost_component", "repost_component_id", "video_key", "video", "episode")
    for i, (row, video) in enumerate(zip(rows, physical_video_keys(rows), strict=True)):
        if not isinstance(row.get("split_group"), str) or not row["split_group"].strip():
            raise ValueError("missing split_group")
        if "partition_root" in row and not isinstance(row["partition_root"], str):
            raise ValueError("invalid partition root")
        for key in keys:
            if key == "episode" and video is not None:
                continue  # Different uploads can share an episode number.
            value = video if key == "video" else row.get(key)
            if value is None:
                continue
            if type(value) not in (str, int) or not str(value).strip():
                raise ValueError("invalid lineage ID")
            namespace = aliases.get(key, key)
            other = seen.setdefault((namespace, str(value)), i)
            parent[root(i)] = root(other)
    minima = {}
    for i, row in enumerate(rows):
        group = row["split_group"]
        component = root(i)
        minima[component] = min(minima.get(component, group), group, row.get("partition_root", group))
    return [minima[root(i)] for i in range(len(rows))]


def lineage_components(rows, *, link_pairs=True):
    """Validate the entire panel before selecting train or collapsing any windows."""
    rows = list(rows)
    roots = lineage_roots(rows, link_pairs=link_pairs)
    splits = {}
    groups = {}
    for root, row in zip(roots, rows, strict=True):
        split = row.get("split")
        if split not in ("train", "dev", "holdout"):
            raise ValueError("unrecognized split")
        if splits.setdefault(root, split) != split:
            raise ValueError("CROSS_PARTITION_VIDEO_LEAKAGE")
        groups.setdefault(root, set()).add(row["split_group"])
    digests = {r: canonical_digest(sorted(g)) for r, g in groups.items()}
    return [digests[root] for root in roots]


def build_connected_components(rows):
    rows = list(rows)
    components = lineage_components(rows, link_pairs=True)
    for row in rows:
        _train(row)
    # Within verified train rows carrying physical video IDs, do not merge
    # unrelated videos solely because statistical pair matching coupled them.
    if any(v is not None for v in physical_video_keys(rows)):
        return lineage_components(rows, link_pairs=False)
    return components


@dataclass(frozen=True, slots=True)
class SourceEvidenceView:
    """Full incident annotations are retained only on the source side of the join."""
    record: Mapping

    def __post_init__(self):
        _train(self.record)
        _check_annotation_split(self.record.get("source_evidence"))
        object.__setattr__(self, "record", MappingProxyType(deepcopy(dict(self.record))))

    @classmethod
    def from_row(cls, row):
        return cls({k: v for k, v in row.items() if k not in ("frames", "tensor", "prefix")})


def _quantize_front(raw):
    """Apply the live quantizer to the front-only executable inputs."""
    front = quantize_snapshot(raw)
    if not front.keys() <= dsl.FRONT:
        raise ValueError("expected front features only")
    return front


@dataclass(frozen=True, slots=True)
class CausalPrefixView:
    """Separate 16-frame clustering features and last-locus executable inputs."""
    summary: Mapping[str, float]
    front: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        assert_causal_prefix_clean((self.summary, self.front))
        if (set(self.summary) != set(dsl.SUMMARY_FIELDS) or not set(self.front) <= dsl.FRONT
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in self.summary.values())
                or any(type(v) is not int or abs(v) > 2147483647
                       or (k in ("heavy", "emerged") and v not in (0, 1))
                       or (k.endswith("_bp") and not 0 <= v <= 10000)
                       for k, v in self.front.items())):
            raise ValueError("invalid causal features")
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))
        object.__setattr__(self, "front", MappingProxyType(dict(self.front)))

    @classmethod
    def from_frames(cls, frames):
        assert_causal_prefix_clean(frames)
        return cls.from_tensor(extract_causal_locus_tensor(frames))

    @classmethod
    def from_tensor(cls, tensor):
        x = np.asarray(tensor, dtype=float)
        f = FEATURE_INDEX
        if x.shape != (16, MAX_LOCI, len(f)) or not np.isfinite(x).all():
            raise ValueError("expected a finite 16-frame causal locus tensor")
        present = x[:, :, f["present"]]
        flags = x[:, :, [f["present"], f["is_heavy_occluder"], f["sudden_emergence_flag"]]]
        if not ((flags == 0) | (flags == 1)).all():
            raise ValueError("invalid causal flag")

        # Average frame-wise peaks over the causal history. Mask padding before
        # pooling so a missing locus cannot look like an object on an edge.
        def peak(key, *, invert=False):
            values = x[:, :, f[key]]
            values = 1 - values if invert else values
            return float(np.maximum(0, present * values).max(axis=1).mean())

        summary = dict(edge_proximity=peak("near_occluder_edge", invert=True),
                       corridor_overlap=peak("in_corridor_overlap"), expansion=peak("dlogh_dt"),
                       lateral_convergence=peak("corridor_closing_rate"),
                       partial_emergence=peak("sudden_emergence_flag"),
                       local_density=peak("local_density"),
                       occluder_persistence=peak("is_heavy_occluder"))
        slots = np.flatnonzero(present[-1])
        front = {}
        if slots.size:
            row = x[-1, slots[0]]
            raw = dict(is_heavy_occluder=int(row[f["is_heavy_occluder"]]),
                       in_corridor_overlap=float(row[f["in_corridor_overlap"]]),
                       near_occluder_edge=float(row[f["near_occluder_edge"]]),
                       sudden_emergence_flag=int(row[f["sudden_emergence_flag"]]))
            link = row[f["previous_slot"]]
            if link.is_integer() and 1 <= link <= MAX_LOCI and present[-2, int(link) - 1]:
                raw.update(dlogh_dt=float(row[f["dlogh_dt"]]),
                           corridor_closing_rate=float(row[f["corridor_closing_rate"]]))
            front = _quantize_front(raw)
        return cls(summary, front)

    @classmethod
    def from_row(cls, row):
        if "frames" in row:
            return cls.from_frames(row["frames"])
        if "tensor" in row:
            return cls.from_tensor(row["tensor"])
        if type(row.get("prefix")) is cls:
            return row["prefix"]
        raise ValueError("missing causal prefix")


def _cluster(prefixes, components, n_clusters, seed):
    """Standardized k-means with seeded farthest-first centers and stable tie order.

    Within a connected component, a repeated feature vector gets one vote.
    Neither the label nor any source annotation is used in the representation.
    """
    if type(n_clusters) is not int or n_clusters < 1 or not prefixes:
        raise ValueError("expected prefixes and a positive cluster count")
    keys = [(tuple(p.summary[k] for k in dsl.SUMMARY_FIELDS), g)
            for p, g in zip(prefixes, components, strict=True)]
    unique = sorted(set(keys))
    x = np.array([values for values, _ in unique], dtype=float)
    scale = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(scale > 1e-12, scale, 1.)
    centers = [z[np.random.default_rng(seed).integers(len(z))]]
    distances = np.full(len(z), np.inf)
    for _ in range(1, n_clusters):
        distances = np.minimum(distances, ((z - centers[-1])**2).sum(axis=1))
        if not distances.max():
            break
        centers.append(z[distances.argmax()])
    centers = np.array(centers)
    previous = None
    for _ in range(64):
        labels = ((z[:, None] - centers)**2).sum(axis=2).argmin(axis=1)
        if np.array_equal(labels, previous):
            break
        previous = labels
        for j in np.unique(labels):
            centers[j] = z[labels == j].mean(axis=0)
    lookup = dict(zip(unique, labels.tolist()))
    return [lookup[key] for key in keys]


def cluster_source_prefixes(train_rows, n_clusters=3, seed=0):
    """Return deterministic integer memberships aligned to the input windows."""
    rows = list(train_rows)
    components = build_connected_components(rows)
    return _cluster([CausalPrefixView.from_row(r) for r in rows], components, n_clusters, seed)


@dataclass(frozen=True, slots=True)
class OfflineEvidenceLedger:
    leaf_uid: str
    source_cluster_digest: str
    prefix_support_digest: str
    control_support_digest: str
    hypothesis: str
    suspected_conflict_axes: tuple[str, ...]
    assumptions: tuple[str, ...]
    status: str = field(default="UNVERIFIED_OFFLINE_PRIOR", init=False)


@dataclass(frozen=True, slots=True)
class _Window:
    component: str
    y: int
    prefix: CausalPrefixView
    digest: str


def _prepare(rows, components):
    """Collapse reused windows only after linking every pair membership."""
    windows, sources = {}, set()
    for row, group, video in zip(rows, components, physical_video_keys(rows), strict=True):
        source = SourceEvidenceView.from_row(row).record
        y = source.get("y")
        if type(y) is not int or y not in (0, 1):
            raise ValueError("expected a binary training label")
        prefix = CausalPrefixView.from_row(row)
        if video is not None and "t_decision" in source:
            identity = physical_window(video, source["t_decision"])
        else:
            identity = source.get("proposer_id") or source.get("detection_key") or source.get("window_id")
        if identity is None:
            identity = (source.get("record_id") or source.get("event_id") or source["split_group"],
                        source.get("t_decision"))
        digest = canonical_digest(dict(uid=identity, component=group, y=y, summary=prefix.summary,
                                       front=prefix.front))
        window = _Window(group, y, prefix, digest)
        if windows.setdefault(identity, window) != window:
            raise ValueError("conflicting data for a reused window")
        if "source_evidence" in source:
            sources.add(canonical_digest((identity, source["source_evidence"])))
    if not windows:
        raise ValueError("empty training panel")
    return sorted(windows.values(), key=lambda w: w.digest), canonical_digest(sorted(sources))


def _cluster_summaries(windows, labels):
    summaries = {}
    for label in sorted(set(labels)):
        members = [w for w, c in zip(windows, labels) if c == label]
        centroid = {k: sum(w.prefix.summary[k] for w in members) / len(members)
                    for k in dsl.SUMMARY_FIELDS}
        positives = sum(w.y for w in members)
        summaries[label] = dict(digest=canonical_digest([w.digest for w in members]),
                                centroid=centroid, positives=positives,
                                controls=len(members) - positives)
    return summaries


def _folds(windows, seed):
    """Allocate whole components to five balanced partitions in a seeded order."""
    groups = sorted({w.component for w in windows})
    np.random.default_rng(seed).shuffle(groups)
    return {g: i % 5 for i, g in enumerate(groups)}


def _split_stats(known, folds, min_group_support):
    """Learn the sign on four folds and test on the fifth, with equal group weights.

    Each observation is (window, predicate result). Each component contributes
    one mean per class. Ties or missing classes cannot count as a successful fold.
    """
    votes = ({}, {})
    for w, hit in known:
        votes[w.y].setdefault(w.component, []).append(hit)
    rates = [{g: sum(v) / len(v) for g, v in groups.items()} for groups in votes]

    def contrast(subset):
        means = []
        for group_rates in rates:
            values = [v for g, v in group_rates.items() if folds[g] in subset]
            if not values:
                return 0.
            means.append(sum(values) / len(values))
        return means[1] - means[0]

    all_folds = set(range(5))
    overall = contrast(all_folds)
    direction = 1 if overall > 0 else -1
    margins = []
    for k in range(5):
        fitted = contrast(all_folds - {k})
        held = contrast({k})
        margins.append(dict(fit=fitted, held=held))
    consistent = sum(m["fit"] * direction > 0 and m["held"] * direction > 0 for m in margins)
    enriched = direction == 1
    positives = {w.component for w, hit in known if w.y and hit == enriched}
    controls = {w.component for w, hit in known if not w.y and hit != enriched}
    eligible = (len(folds) >= 5 and overall != 0 and consistent >= 4
                and min(len(positives), len(controls)) >= min_group_support)
    return dict(direction="yes" if enriched else "no", positive_groups=len(positives),
                control_groups=len(controls), consistent_folds=consistent, folds=margins,
                score=float(sum(m["held"] * np.sign(m["fit"]) for m in margins) / 5),
                eligible=eligible)


def _leaves(node, path="", used=()):
    if "leaf" in node:
        yield path, node, used
        return
    for key, bit in (("no", "0"), ("yes", "1")):
        yield from _leaves(node[key], path + bit, (*used, node["test"]["feature"]))


def _route(node, prefix):
    """Address for support accounting only. An unknown value reaches neither child."""
    path = ""
    while "test" in node:
        spec = node["test"]
        value = prefix.front.get(spec["feature"])
        if value is None:
            return None
        hit = value >= spec["ge"]
        node = node["yes" if hit else "no"]
        path += "1" if hit else "0"
    return path


def _candidates(tree, windows, folds, membership, clusters, minimum, audit):
    """Screen the fixed FRONT catalog before allowing any model to select a split."""
    supported = []
    paths = [_route(tree["root"], w.prefix) for w in windows]
    for path, _, used in _leaves(tree["root"]):
        members = [w for w, p in zip(windows, paths) if p == path]
        for feature in sorted(dsl.FRONT - set(used)):
            for ge in dsl.CUTS[feature]:
                known = [(w, w.prefix.front[feature] >= ge) for w in members
                         if feature in w.prefix.front]
                stats = _split_stats(known, folds, minimum)
                stats.update(test=dict(feature=feature, ge=ge), target=path,
                             unknown=len(members) - len(known))
                audit.append(stats)
                if not stats["eligible"]:
                    continue
                # Associate the observed positive branch with its modal precursor
                # cluster. Clustering never fits a cut or supplies a fold prediction.
                counts = Counter(membership[w.digest] for w, hit in known
                                 if w.y and hit == (stats["direction"] == "yes"))
                modal = min(counts, key=lambda i: (-counts[i], i))
                stats["cluster_digest"] = clusters[modal]["digest"]
                stats["evidence"] = canonical_digest(dict(
                    parent=dsl.tree_digest(tree), split=stats, support=[w.digest for w, _ in known]))
                supported.append(stats)
    supported.sort(key=lambda c: (-c["score"], -c["consistent_folds"], c["target"],
                                   c["test"]["feature"], c["test"]["ge"]))
    fields = ("target", "test", "evidence", "cluster_digest", "direction", "positive_groups",
              "control_groups", "consistent_folds")
    return [{k: c[k] for k in fields} for c in supported]


def _ledgers(tree, windows, membership, clusters):
    ledgers = []
    tree_sha256 = dsl.tree_digest(tree)
    paths = [_route(tree["root"], w.prefix) for w in windows]
    for path, node, _ in _leaves(tree["root"]):
        members = [w for w, p in zip(windows, paths) if p == path]
        # Bind the ledger to an actual cluster in the sealed catalog. Prefer the
        # modal incident cluster, falling back to controls in a pure control leaf.
        sources = Counter(membership[w.digest] for w in members if w.y)
        if not sources:
            sources.update(membership[w.digest] for w in members)
        modal = min(sources, key=lambda i: (-sources[i], i))
        action = node["leaf"]
        if action["mode"] == "PASS":
            hypothesis = "Keep the base plan and monitor for new front observations."
        else:
            hypothesis = (f"Request {action['dv']} slowing with {action['lat']} lateral options "
                          f"and {action['duration']} duration under the {action['gate']} gate.")
        ledgers.append(OfflineEvidenceLedger(
            leaf_uid=canonical_leaf_uid(tree_sha256, path),
            source_cluster_digest=clusters[modal]["digest"],
            prefix_support_digest=canonical_digest([w.digest for w in members if w.y]),
            control_support_digest=canonical_digest([w.digest for w in members if not w.y]),
            hypothesis=hypothesis,
            suspected_conflict_axes=("rear_response", "side_occupancy", "benign_persistence"),
            assumptions=("observable_cue_precedes_direct_evidence", "preparation_retains_recovery_options")))
    return ledgers


def _propose_slot(proposer, tree, **kwargs):
    for _ in range(proposer.budget.max_candidates_per_slot):
        if proposer.exhausted:
            break
        revised = proposer.propose(tree, offline=True, **kwargs)
        if revised is not None:
            return revised
    return None


def synthesize_t0_video(train_rows, proposer=None, *, n_clusters=3, seed=0, min_group_support=30,
                        library_version: str = "v1"):
    """Return a sealed prior, one separate ledger per leaf and a replayable audit.

    The candidate catalog is predeclared. Held-out signs test each fixed split
    inside train. These are discovery diagnostics, not estimates of policy value.
    """
    if type(min_group_support) is not int or min_group_support < 1:
        raise ValueError("positive independent group support required")
    rows = list(train_rows)
    components = build_connected_components(rows)
    windows, source_digest = _prepare(rows, components)
    folds = _folds(windows, seed)
    labels = _cluster([w.prefix for w in windows], [w.component for w in windows], n_clusters, seed)
    clusters = _cluster_summaries(windows, labels)
    membership = {w.digest: label for w, label in zip(windows, labels)}
    counts = Counter(w.component for w in windows)
    manifest = [dict(component_id=g, fold=folds[g], windows=counts[g]) for g in sorted(counts)]
    proposer = proposer or dsl.SchemeAProposer()
    audit = []
    tree = synthesize_t0_empty(library_version=library_version)
    for _ in range(2):
        candidates = _candidates(tree, windows, folds, membership, clusters, min_group_support, audit)
        if not candidates:
            break
        revised = _propose_slot(proposer, tree, library_version=library_version,
                                clusters=list(clusters.values()), candidates=candidates,
                                allowed_evidence={c["evidence"] for c in candidates})
        if revised is None:
            break
        tree = revised
    assert_causal_prefix_clean(tree)
    compiled = dsl.compile_tree(tree, offline=True, library_version=library_version)
    provenance = dict(schema="hegel-t0/1", split="train", seed=seed, n_clusters=n_clusters,
                      library_version=library_version,
                      min_group_support=min_group_support, folds=5, required_consistency=4,
                      scalar_prior_enabled=False, components=manifest, clusters=list(clusters.values()),
                      budget=asdict(proposer.budget), model_id=proposer.model_id,
                      front_cuts={k: list(dsl.CUTS[k]) for k in sorted(dsl.FRONT)},
                      component_digest=canonical_digest(manifest), source_evidence_digest=source_digest,
                      prefix_digest=canonical_digest([w.digest for w in windows]),
                      candidates=audit, video_proposals=deepcopy(proposer.provenance),
                      tree_digest=dsl.tree_digest(tree),
                      bytecode_digest=canonical_digest(getattr(compiled, "bytecode", compiled)))
    return tree, _ledgers(tree, windows, membership, clusters), provenance


def synthesize_t0_permuted(t0_video, seed=0):
    """Rotate by a nonzero amount. With two or three leaves this prevents an
    identity shuffle whenever the action multiset contains distinct entries.
    """
    library_version = t0_video.get("library_version", "v1")
    dsl.compile_tree(t0_video, offline=True, library_version=library_version)
    tree = deepcopy(t0_video)
    leaves = [node for _, node, _ in _leaves(tree["root"])]
    if len(leaves) > 1:
        actions = [node["leaf"] for node in leaves]
        shift = int(np.random.default_rng(seed).integers(1, len(actions)))
        for i, node in enumerate(leaves):
            node["leaf"] = actions[(i + shift) % len(actions)]
    dsl.compile_tree(tree, offline=True, library_version=library_version)
    return tree


def synthesize_t0_text_only(proposer=None, *, library_version: str = "v1"):
    """Use the same two offline edit slots and DSL with no source evidence."""
    proposer = proposer or dsl.SchemeAProposer()
    tree = synthesize_t0_empty(library_version=library_version)
    for slot in range(2):
        authority = canonical_digest(dict(arm="text_only", slot=slot, parent=dsl.tree_digest(tree)))
        revised = _propose_slot(proposer, tree, text_only=True, allowed_evidence={authority},
                                library_version=library_version)
        if revised is None:
            break
        tree = revised
    dsl.compile_tree(tree, offline=True, library_version=library_version)
    return tree


def synthesize_t0_empty(*, library_version: str = "v1"):
    tree = deepcopy(dsl.EMPTY_TREE)
    if library_version == "v2":
        tree["library_version"] = library_version
    elif library_version != "v1":
        raise ValueError("unknown action library")
    return tree

