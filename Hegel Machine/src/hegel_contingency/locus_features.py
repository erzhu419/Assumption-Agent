"""Front-only 10 Hz locus histories and frozen NumPy risk models.

Rows of the tensor are time, *current* salience rank, and feature. Each
prefix is committed before the next frame. Reordering old rows to match the
winners at the decision would leak the future into those rows. previous_slot
is a one-based link into the preceding row (0 for no link). It is never a
predictor. Dynamics and precursor state follow the associated object even
when its rank changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import exp, floor, hypot, isfinite, log
from numbers import Real
from pathlib import Path

import numpy as np


OFFSETS = tuple((i - 15) / 10 for i in range(16))
MAX_LOCI = 6
CLASS_GROUPS = ("vehicle", "heavy_occluder", "vru", "other")
FORBIDDEN_KEYS = frozenset((
    "elapsed", "remaining", "clip_num", "episode", "record_id", "split_group",
    "hud_clock", "hud_speed", "event_peak_sec", "outcome", "future_frames",
))
FEATURE_NAMES = (
    "xc", "yc", "w", "h", "area", "bottom_y", "corridor_dist", "in_corridor_overlap",
    "is_heavy_occluder", "is_vru", "is_vehicle", "conf", "local_density", "near_occluder_edge",
    "dxc_dt", "dyc_dt", "dlogh_dt", "corridor_closing_rate", "accel_expansion",
    "sudden_emergence_flag", "track_age_within_window", "phi", "present", "previous_slot",
)
FEATURE_INDEX = {k: i for i, k in enumerate(FEATURE_NAMES)}
_SHAPE = (16, MAX_LOCI, len(FEATURE_NAMES))
_EDGE = .065


def quantize_bp(value: float) -> int:
    """Clamp a finite fraction to [0, 1] and round half up to basis points."""
    # Saturate integers without converting an unbounded Python int to binary64.
    if type(value) is int:
        return 10000 if value >= 1 else 0
    return floor(max(0., min(1., _number(value))) * 10000. + .5)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


@dataclass(frozen=True, slots=True)
class DetectionBox:
    x1: float
    y1: float
    x2: float
    y2: float
    class_group: str
    conf: float = 1.

    def __post_init__(self):
        for key in ("x1", "y1", "x2", "y2", "conf"):
            object.__setattr__(self, key, _number(getattr(self, key)))
        if not (0 <= self.x1 < self.x2 <= 1 and 0 <= self.y1 < self.y2 <= 1
                and 0 <= self.conf <= 1 and self.class_group in CLASS_GROUPS):
            raise ValueError("invalid normalized detection")

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("missing or undeclared detection field") from exc

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FrameDetections:
    frame_index: int
    boxes: tuple[DetectionBox, ...]

    def __post_init__(self):
        if type(self.frame_index) is not int or not 0 <= self.frame_index < 16:
            raise ValueError("expected a local frame index in [0,15]")
        boxes = tuple(b if type(b) is DetectionBox else DetectionBox.from_dict(b)
                      for b in self.boxes)
        object.__setattr__(self, "boxes", boxes)

    @property
    def offset_s(self):
        return OFFSETS[self.frame_index]

    def to_dict(self):
        return dict(frame_index=self.frame_index, offset_s=self.offset_s,
                    boxes=[b.to_dict() for b in self.boxes])

    @classmethod
    def from_dict(cls, data):
        if set(data) not in ({"frame_index", "boxes"}, {"frame_index", "boxes", "offset_s"}):
            raise ValueError("missing or undeclared frame field")
        frame = cls(data["frame_index"], data["boxes"])
        if abs(_number(data.get("offset_s", frame.offset_s)) - frame.offset_s) > 1e-9:
            raise ValueError("expected a 10 Hz endpoint-inclusive grid")
        return frame


def relative_emergence_phase(times, onset, current=15):
    """Elapsed fraction on a fixed local grid, also valid for scaled playback."""
    if len(times) != 16 or not 0 <= onset <= current <= 15:
        raise ValueError("invalid local emergence interval")
    if times is not OFFSETS and (not all(map(isfinite, times)) or
                                 any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("timestamps must be strictly increasing")
    return (times[current] - times[onset]) / (times[15] - times[0])


@dataclass(slots=True)
class _Track:
    box: DetectionBox
    x: float
    y: float
    born: int
    onset: int | None
    expansion: float
    slot: int = 0


def _match(previous, detections):
    """Greedy minimum cost subject to a class and motion gate."""
    costs = []
    for i, old in enumerate(previous):
        a = old.box
        for j, (b, x, y) in enumerate(detections):
            if a.class_group != b.class_group:
                continue
            d = hypot(old.x - x, old.y - y)
            if d > .16:
                continue
            inter = (max(0., min(a.x2, b.x2) - max(a.x1, b.x1)) *
                     max(0., min(a.y2, b.y2) - max(a.y1, b.y1)))
            union = ((a.x2 - a.x1) * (a.y2 - a.y1) +
                     (b.x2 - b.x1) * (b.y2 - b.y1) - inter)
            costs.append((1 - inter / union + 4 * d, i, j))
    matches, used = {}, set()
    for _, i, j in sorted(costs):
        if i not in used and j not in matches:
            matches[j] = previous[i]
            used.add(i)
    return matches


def _edge_distance(x, y, b):
    # Euclidean distance to the perimeter, including for a point inside.
    dx, dy = max(b.x1 - x, x - b.x2), max(b.y1 - y, y - b.y2)
    if max(dx, dy) <= 0:
        return -max(dx, dy)
    return hypot(max(dx, 0.), max(dy, 0.))


def extract_causal_locus_tensor(frames):
    """Process exactly 16 frames. A missed observation breaks a trajectory.

    The corridor is the middle 30% of image width. Overlap is the fraction
    of box width in that strip. Edge distance is in image units (1 if absent).
    Age counts observed samples including the current one. Zero padding has
    present=0. No scene identifier or absolute time is accepted.
    """
    return _causal_loci(frames)[0]


def _causal_loci(frames):
    """Keep the exact winning detection alongside the tensor for physical binding."""
    if len(frames) != 16:
        raise ValueError("expected exactly 16 frames")
    tensor = np.zeros(_SHAPE)
    previous = []
    for t, frame in enumerate(frames):
        if type(frame) is not FrameDetections:
            frame = FrameDetections.from_dict(frame)
        if frame.frame_index != t:
            raise ValueError("nonconsecutive local indices")
        boxes = sorted(frame.boxes, key=lambda b: (b.class_group, b.x1, b.y1, b.x2, b.y2, b.conf))
        detections = [(b, (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2) for b in boxes]
        matches = _match(previous, detections)
        occluders = [b for b in boxes if b.class_group == "heavy_occluder" or
                     (b.class_group == "vehicle" and b.x2 - b.x1 >= .2 and b.y2 - b.y1 >= .2)]
        ranked, previous = [], []
        for j, (b, x, y) in enumerate(detections):
            w, h = b.x2 - b.x1, b.y2 - b.y1
            dist = abs(x - .5)
            overlap = max(0., min(b.x2, .65) - max(b.x1, .35)) / w
            edge = min([1.] + [_edge_distance(x, y, o) for o in occluders if o is not b])
            density = sum(hypot(x - u, y - v) <= .18 for _, u, v in detections) - 1
            heavy, vru = b.class_group == "heavy_occluder", b.class_group == "vru"
            old = matches.get(j)
            dx = dy = expansion = closing = accel = 0.
            if old is not None:
                dx, dy = 10 * (x - old.x), 10 * (y - old.y)
                expansion = 10 * (log(h) - log(old.box.y2 - old.box.y1))
                closing = 10 * (abs(old.x - .5) - dist)
                if old.born < t - 1:
                    accel = 10 * (expansion - old.expansion)
            border = b.x1 <= .05 or b.x2 >= .95
            sudden = old is None and t > 0 and (edge <= _EDGE or border)
            onset = old.onset if old else None
            if onset is None and (overlap > 0 or edge <= _EDGE):
                onset = t
            phi = relative_emergence_phase(OFFSETS, onset, t) if onset is not None else 0.
            track = _Track(b, x, y, old.born if old else t, onset, expansion)
            previous.append(track)
            features = (x, y, w, h, w*h, b.y2, dist, overlap, heavy, vru,
                        b.class_group == "vehicle", b.conf, density, edge,
                        dx, dy, expansion, closing, accel, sudden, t - track.born + 1, phi,
                        1., old.slot if old else 0)
            # Snapshot-only selection keeps the static ablation independent
            # of the history even when more than six objects compete.
            salience = overlap + b.y2 + h + .25 * heavy + .2 * (edge <= _EDGE) + .1 * b.conf
            ranked.append((salience, track, features))
        ranked.sort(key=lambda item: -item[0])
        for k, (_, track, features) in enumerate(ranked[:MAX_LOCI]):
            track.slot = k + 1
            tensor[t, k] = features
    # Salience ties retain the canonical box order established before matching.
    return tensor, ranked[0][1].box if ranked else None


def extract_bound_front_snapshot(
    frames, *, history_valid_count: int = 16,
) -> tuple[dict[str, float | int], int]:
    """Return the most salient current locus in natural units and its side.

    Keys name the destination features. tree_runtime.quantize_snapshot
    applies the basis-point and milli scales once, immediately before routing.
    The caller counts distinct, valid 10 Hz observations, including empty
    observations but excluding padding. A missing derivative stays absent.
    Track S image x and lattice y both increase to the ego's right.
    """
    return _bound_front_snapshot(extract_causal_locus_tensor(frames), history_valid_count)


def _bound_front_snapshot(tensor, history_valid_count):
    if type(history_valid_count) is not int or not 0 <= history_valid_count <= len(OFFSETS):
        raise ValueError("invalid number of valid history samples")
    f = FEATURE_INDEX
    row = tensor[-1, 0]
    if not history_valid_count or not row[f["present"]]:
        return {}, 0
    values = {
        "heavy": int(row[f["is_heavy_occluder"]]),
        "overlap_bp": float(row[f["in_corridor_overlap"]]),
        "edge_proximity_bp": 1 - float(row[f["near_occluder_edge"]]),
    }
    if history_valid_count >= 2 and row[f["previous_slot"]]:
        values["expansion_milli"] = float(row[f["dlogh_dt"]])
        values["closing_milli"] = float(row[f["corridor_closing_rate"]])
    if history_valid_count == len(OFFSETS):
        values["emerged"] = int(row[f["sudden_emergence_flag"]])
    x = float(row[f["xc"]])
    sign = (x > .5) - (x < .5) if values["heavy"] else 0
    return values, sign


_TRACK_DIMENSIONS = {"vehicle": (1.8, 1.5, "vehicle"), "pedestrian": (.6, 1.7, "vru"),
                     "cyclist": (1., 1.7, "vru"),
                     "occluder": (2.5, 3.4, "heavy_occluder")}


def _project_front(kind, gap, lateral, conf=1.):
    width, height, group = _TRACK_DIMENSIONS[kind]
    if _number(gap) < 0:
        raise ValueError("negative front gap")
    depth = max(.1, gap)
    x = .5 + .9 * _number(lateral) / depth
    dx = .45 * width / depth
    y1 = max(0., .52 + 1.2 * (1.5 - height) / depth)
    y2 = min(1., .52 + 1.2 * 1.5 / depth)
    if x + dx > 0 and x - dx < 1 and y1 < y2:
        return DetectionBox(max(0., x - dx), y1, min(1., x + dx), y2, group, conf)
    return None


def _project_tracks(tracks, *, unique):
    seen = set()
    for track in tracks:
        key = (track.get("kind", "vehicle"), track["gap_m"], track.get("lateral_m", 0.))
        if unique:
            if key in seen:
                continue
            seen.add(key)
        box = _project_front(*key)
        if box is not None:
            yield box, track


def bind_front_history(frames, visible_front_tracks, *, history_valid_count: int = 16):
    """Return tensor, raw snapshot, side and unique Track S source in one pass.

    Reproject all current readings, including duplicates. Identical projections
    (e.g. due to clipping) cannot establish a unique physical source.
    """
    tensor, winner = _causal_loci(frames)
    values, sign = _bound_front_snapshot(tensor, history_valid_count)
    if not values:
        return tensor, values, sign, None
    sources = [track for box, track in _project_tracks(visible_front_tracks, unique=False)
               if box == winner]
    return tensor, values, sign, sources[0] if len(sources) == 1 else None


def track_s_history_to_frames(history, *, clean_projection: bool = False):
    """Project front tracks only. Sensor height is 1.5 m on a flat road.

    Legacy projection adds a fixed 20 m proxy per positive cue, with its
    score as confidence. Clean projection uses only distinct visible tracks,
    since cues have no depth or bearing.
    """
    if len(history) != 16:
        raise ValueError("expected 16 front observations at 10 Hz")
    result = []
    first_ns = history[0].get("decision_ns")
    for t, obs in enumerate(history):
        if "decision_ns" in obs or first_ns is not None:
            if type(first_ns) is not int or obs.get("decision_ns") != first_ns + t * 100_000_000:
                raise ValueError("Track S observations must be sampled at 10 Hz")
        boxes = [box for box, _ in _project_tracks(obs["visible_front_tracks"], unique=clean_projection)]
        for cue in (() if clean_projection else obs["front_cues"]):
            kind = {"crossing": "pedestrian", "occluder": "occluder", "hazard": "vehicle"}[cue["kind"]]
            score = _number(cue["score"])
            if not 0 <= score <= 1:
                raise ValueError("invalid front cue score")
            if score > 0:
                box = _project_front(kind, 20., 0., score)
                if box is not None:
                    boxes.append(box)
        result.append(FrameDetections(t, boxes))
    return result


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class B3RuleSpec:
    """Predeclared log-odds contributions for one locus. No fitted weights."""
    version: str = "b3/v1"
    intercept: float = -3.
    expansion: float = 2.
    proximity: float = 1.6
    convergence: float = 1.2
    occluder: float = .9
    emergence: float = 1.4
    corridor_radius: float = .35
    expansion_limit: float = 1.5
    closing_limit: float = .45
    edge_threshold: float = _EDGE

    def __post_init__(self):
        if self.version != "b3/v1":
            raise ValueError("unknown rule version")
        for key, value in asdict(self).items():
            if key != "version":
                object.__setattr__(self, key, _number(value))
        if min(self.corridor_radius, self.expansion_limit, self.closing_limit, self.edge_threshold) <= 0:
            raise ValueError("expected positive B3 scales")

    def to_json(self):
        return _json(asdict(self))

    def digest(self):
        return sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        if data.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("incomplete B3 rule")
        return cls(**data)


def b3_logit(tensor, spec=B3RuleSpec()):
    """Maximum instantaneous threat. Only the decision row is read."""
    if tensor.shape != _SHAPE:
        raise ValueError("invalid locus tensor")
    best = 0.
    f = FEATURE_INDEX
    for row in tensor[-1]:
        if not row[f["present"]]:
            continue
        near = max(0., 1. - row[f["corridor_dist"]] / spec.corridor_radius)
        corridor = max(near, row[f["in_corridor_overlap"]])
        expansion = min(1., max(0., row[f["dlogh_dt"]]) / spec.expansion_limit)
        closing = min(1., max(0., row[f["corridor_closing_rate"]]) / spec.closing_limit)
        heavy = row[f["is_heavy_occluder"]] * row[f["bottom_y"]] * near
        at_edge = row[f["near_occluder_edge"]] <= spec.edge_threshold
        best = max(best, spec.expansion * corridor * expansion +
                   spec.proximity * near * row[f["bottom_y"]] +
                   spec.convergence * closing + spec.occluder * heavy +
                   spec.emergence * at_edge * row[f["sudden_emergence_flag"]])
    return float(spec.intercept + best)


def _sigmoid(logit):
    return 1. / (1. + exp(-max(-700., min(700., logit))))


def score_b3(tensor, spec=B3RuleSpec()):
    return _sigmoid(b3_logit(tensor, spec))


def static_features(tensor):
    """Snapshot geometry and composition only. Padding cannot create edge hits."""
    last = tensor[-1]
    geometry = last[:, :FEATURE_INDEX["near_occluder_edge"]]
    edge = last[:, FEATURE_INDEX["present"]] * (1 - last[:, FEATURE_INDEX["near_occluder_edge"]])
    return np.concatenate((geometry.max(axis=0), geometry.mean(axis=0), [edge.max()]))


def temporal_features(tensor, *, snapshot=None):
    """Two half-window pools plus same-locus interactions and a lagged handover.

    The finite differences and phase at each rank are already track-specific.
    Combine them *before* pooling over loci. The handover is between distinct
    loci, allowing an occluder to disappear as the emerging track arrives.
    """
    f = FEATURE_INDEX
    peak = tensor.max(axis=1)
    d = tensor[:, :, f["dlogh_dt"]]
    closing = tensor[:, :, f["corridor_closing_rate"]]
    corridor = tensor[:, :, f["in_corridor_overlap"]]
    surge = tensor[:, :, f["accel_expansion"]]
    emerging = tensor[:, :, f["sudden_emergence_flag"]]
    at_edge = (tensor[:, :, f["near_occluder_edge"]] <= _EDGE) * tensor[:, :, f["present"]]
    handover = peak[:-1, f["is_heavy_occluder"]] * (emerging[1:] * (1 + at_edge[1:])).max(axis=1)
    interactions = np.stack((d * corridor, closing * corridor, surge * corridor,
                             d * closing, at_edge * closing, -d, -closing, -surge), axis=2)
    trajectory = np.concatenate((peak[:, f["dxc_dt"]:f["present"]],
                                 interactions.max(axis=1)), axis=1)
    early, late = trajectory.reshape(2, 8, -1).mean(axis=1)
    static = static_features(tensor if snapshot is None else snapshot)
    return np.concatenate((static, early, late - early, trajectory.max(axis=0),
                           [handover[:7].sum(), handover[7:].sum()]))


def _features(tensor, mode):
    if mode == "temporal_residual":
        return temporal_features(tensor)
    if mode == "static_t15":
        return static_features(tensor)
    if mode == "b3_only":
        return np.empty(0)
    raise ValueError("expected b3_only, static_t15 or temporal_residual")


def _fit_logistic(x, y, l2):
    """Damped Newton fit, penalizing deviations from the frozen B3 logit.

    The first column is B3 and the last is the intercept. The small positive
    lower bound on scale preserves the B3-only ranking after calibration.
    """
    beta = np.zeros(x.shape[1])
    prior = beta.copy()
    beta[0] = prior[0] = 1.
    penalty = np.full(len(beta), float(l2))
    penalty[-1] = 0.

    def loss(b):
        z = x @ b
        return np.logaddexp(0., z).sum() - y @ z + .5 * (penalty @ ((b - prior)**2))

    for _ in range(50):
        z = x @ beta
        p = np.exp(-np.logaddexp(0., -z))
        gradient = x.T @ (p - y) + penalty * (beta - prior)
        hessian = (x.T * (p * (1 - p))) @ x + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        if beta[0] - step[0] < .001:
            step[0] = beta[0] - .001
            step[1:] = np.linalg.solve(hessian[1:, 1:], gradient[1:] - hessian[1:, 0] * step[0])
        if np.max(np.abs(step)) < 1e-8:
            break
        current = loss(beta)
        while loss(beta - step) > current and np.max(np.abs(step)) > 1e-9:
            step *= .5
        beta -= step
    return beta


def _design(tensors, y, groups, spec, mode):
    labels = np.asarray(y, dtype=float)
    if any(g is None or not str(g).strip() for g in groups):
        raise ValueError("missing split_group")
    roots = np.asarray(groups, dtype=str)
    if (labels.shape != (len(tensors),) or roots.shape != labels.shape or
            set(labels) != {0., 1.}):
        raise ValueError("expected binary examples with explicit split groups")
    x = np.array([[b3_logit(t, spec), *_features(t, mode), 1.] for t in tensors])
    if not np.isfinite(x).all():
        raise ValueError("nonfinite model input")
    return x, labels, roots


def _standardize(train):
    # Standardize the residual columns on this fold's training data only.
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    mean[[0, -1]] = 0.
    scale[[0, -1]] = 1.
    scale[scale < 1e-8] = 1.
    return mean, scale


@dataclass(frozen=True, slots=True)
class B3ResidualModel:
    spec: B3RuleSpec
    mode: str
    b3_scale: float
    b3_bias: float
    weights: np.ndarray
    l2: float
    selection: str

    def __post_init__(self):
        weights = np.asarray(self.weights, dtype=float)
        if (weights.shape != _features(np.zeros(_SHAPE), self.mode).shape or
                not np.isfinite(weights).all() or _number(self.l2) <= 0 or
                _number(self.b3_scale) <= 0 or not isfinite(self.b3_bias)):
            raise ValueError("invalid residual parameters")
        weights.setflags(write=False)
        object.__setattr__(self, "weights", weights)

    def delta_theta(self, tensor, *, snapshot=None):
        """Optional frozen snapshot for the temporal-order intervention only."""
        if snapshot is not None:
            if self.mode == "temporal_residual":
                return float(self.weights @ temporal_features(tensor, snapshot=snapshot))
            tensor = snapshot
        return float(self.weights @ _features(tensor, self.mode))

    def logit(self, tensor):
        return self.b3_scale * b3_logit(tensor, self.spec) + self.b3_bias + self.delta_theta(tensor)

    def score(self, tensor):
        return _sigmoid(self.logit(tensor))

    @classmethod
    def fit(cls, tensors, y, groups, *, mode="temporal_residual", spec=B3RuleSpec(),
            dev=None, l2_grid=(.1, 1., 10., 100.)):
        """Fit on train only. Default selection is root-grouped train CV.

        The production protocol supplies a separate (tensors, labels, roots)
        dev tuple for selection instead. Dev examples never enter the fit.
        """
        x, y, roots = _design(tensors, y, groups, spec, mode)
        if not l2_grid or any(_number(l2) <= 0 for l2 in l2_grid):
            raise ValueError("expected positive L2 candidates")
        if dev is not None:
            vx, vy, vroot = _design(*dev, spec, mode)
            if set(roots).intersection(vroot):
                raise ValueError("dev root overlaps train")
            splits = [(x, y, vx, vy)]
            selection = "dev"
        else:
            unique = np.unique(roots)
            n = min(5, len(unique))
            if n < 2:
                raise ValueError("grouped CV requires distinct training roots")
            splits = []
            for held in np.array_split(np.random.default_rng(0).permutation(unique), n):
                test = np.isin(roots, held)
                if len(np.unique(y[~test])) != 2:
                    raise ValueError("a training fold lacks both classes")
                splits.append((x[~test], y[~test], x[test], y[test]))
            selection = f"train_grouped_{n}fold"
        losses = np.zeros(len(l2_grid))
        for train, labels, valid, truth in splits:
            mean, scale = _standardize(train)
            tr, va = (train - mean) / scale, (valid - mean) / scale
            for i, l2 in enumerate(l2_grid):
                z = va @ _fit_logistic(tr, labels, l2)
                losses[i] += np.logaddexp(0., z).sum() - truth @ z
        l2 = float(l2_grid[int(losses.argmin())])
        mean, scale = _standardize(x)
        beta = _fit_logistic((x - mean) / scale, y, l2) / scale
        # Fold centering and scaling into the exported coefficients.
        return cls(spec, mode, float(beta[0]), float(beta[-1] - mean @ beta),
                   beta[1:-1], l2, selection)

    def to_json(self):
        return _json(dict(schema="b3-residual/1", spec=asdict(self.spec), digest=self.spec.digest(),
                          mode=self.mode, b3_scale=self.b3_scale, b3_bias=self.b3_bias,
                          weights=self.weights.tolist(), l2=self.l2, selection=self.selection))

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        spec = B3RuleSpec.from_json(_json(data.pop("spec")))
        if data.pop("schema") != "b3-residual/1" or data.pop("digest") != spec.digest():
            raise ValueError("incompatible model or B3 digest")
        return cls(spec=spec, **data)

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text(encoding="utf8"))
