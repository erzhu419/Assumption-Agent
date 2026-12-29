"""Read-only real lineages. Target values and interventions live on the evaluator.

A replay reduces public prefix features to a scalar forecast in native units.
The two standard slots sell signed, native-unit prediction discrepancies. No
probe uses a row being scored. The clock is the calendar / physical landmark,
whereas the immutable Wave 1 transcript numbers issued requests consecutively.
Thresholds are illustrative training quartiles. The two static datasets use
disjoint support and requested coordinates, with a single instrument per twin.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from math import ceil, log1p
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .contracts import (ALPHA, MAX_PROBES_PER_TICK, PROBE_COST, EventLog,
                        ProbeResult, PublicStepView, certified_actions)
from .ledger import OneSidedGroupLedger, WHOLE_SPACE

DATA = Path(__file__).resolve().parents[1] / "Hegel Machine" / "data"
SHORT = DATA / "external_real_science"
LONG = DATA / "external_real_science_long"
# Frozen archive check from Architect Review §3.1. Never open held-out months
# to reproduce this in dev. The eval loader verifies the joint archive first.
NOAA_ARCHIVE_COUNTS = {"MLO": 305, "BRW": 311, "SMO": 302, "SPO": 307}
NOAA_RANGES = {"train": (1998, 2010), "dev": (2011, 2015), "eval": (2016, 2023)}
NOAA_FLASK_LAG = 1  # replay convention in calendar months
NOAA_NOMINAL_MONTHS = 156  # common public schedule, independent of split and station
SCALES = {"NOAA": 3.2, "Airfoil": 4., "Yacht": .08, "FD003": .65}
OFFSETS = (-2, -1, 1, 2)
YACHT_GAINS = (1/1.25, 1/1.1, 1.1, 1.25)
S12 = 4 + 12
FD003_LANDMARKS = (80, 120, 160, 200, 240)


def _digest(*values):
    return sha256(repr(values).encode("utf8")).hexdigest()


def _rng(*values):
    return np.random.default_rng(int(_digest("schedule", *values), 16))


def _partition(keys, split):
    """Subdivide the original development half, preserving the sealed half.

    The legacy two-way split reused the fitting keys as dev outcomes. The
    order must depend only on the grouping key, before parsing responses.
    """
    if split not in ("train", "dev", "eval"):
        raise ValueError("expected train, dev or eval")
    mid = len(keys) // 2
    train = keys[:mid//2]
    if split == "train":
        return train, train
    return train, keys[len(train):mid] if split == "dev" else keys[mid:]


def _halves(keys, split):
    return _partition(tuple(sorted(keys, key=_digest)), split)


def _quartiles(training):
    return tuple(map(float, np.quantile(training, [.25, .5, .75])))


@dataclass(frozen=True, slots=True)
class ReplayView(PublicStepView):
    request_id: str
    clock: int
    coordinates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Point:
    clock: int
    coordinates: tuple[float, ...]
    prediction: float
    observation: float | None = None  # independent sensor reading, if any
    # One available scalar summary per instrument, acquired at most once.
    offers: tuple[tuple[str, str, float], ...] = ()


class ReplayCohort:
    """One arm's causal readout, independent of intervention metadata.

    Reset for every matched episode. In a sequential short-task sweep,
    continue across distinct clusters only after pending audits flush.
    """

    def __init__(self):
        self.ledger = OneSidedGroupLedger()
        self._tick = 0
        self._audited = 0

    def issue(self, view, report):
        self._tick += 1
        base = report.base_low, report.base_high
        band = self.ledger.issue(self._tick, base, view.demand_bin, report.source_role)
        return replace(report, band_low=band[0], band_high=band[1],
                       actions=certified_actions(*band, view.thresholds),
                       is_full_cover=band == WHOLE_SPACE, override_bit=band != base)

    def audit(self, z_clean):
        # A fixed lag on the episode clock preserves issue order even when
        # several labels come due together after a missing month.
        self.ledger.audit(self._audited + 1, z_clean)
        self._audited += 1

    def close_cluster(self, outcomes):
        if len(outcomes) != self._tick - self._audited:
            raise ValueError("audit count differs from pending cluster size")
        for z in outcomes:
            self.audit(z)


@dataclass(slots=True)
class RealEpisode:
    family: str
    cluster: str
    variant: str
    targets: tuple[float, ...]
    points: tuple[_Point, ...]
    thresholds: tuple[float, ...]
    onset: int
    injected: bool
    task: str = "level"
    landmark: int | None = None
    log: EventLog = field(default_factory=EventLog, init=False)
    probes_spent: int = field(default=0, init=False)

    def __post_init__(self):
        if not self.targets or len(self.points) != self.horizon:
            raise ValueError("missing request or scoring target")
        if not 1 <= self.onset <= self.horizon or not np.isfinite(self.targets).all():
            raise ValueError("invalid replay")
        if self.family == "NOAA" and self.points[0].clock:
            # One relative calendar drives audit release, request IDs and
            # the public schedule. Preserve gaps between measured months.
            first = self.points[0].clock
            self.points = tuple(replace(p, clock=p.clock-first) for p in self.points)

    @property
    def horizon(self):
        return len(self.targets)

    @property
    def scale(self):
        return SCALES[self.family]

    @property
    def probe_cap(self):
        return ceil(self.horizon / 6)

    def _allowance(self, tick):
        # Release a credit at the start of each six-request block. This
        # reaches the exact NOAA cap without looking at future eligibility,
        # even indirectly via the last tick on which a menu is available.
        if self.family == "NOAA":
            return ceil(tick / 6)
        return self.probe_cap

    def run(self, policy, *, salt="public", cohort=None):
        """Issue both bands before scoring. The local log remains available.

        The parallel log records the same decisions and paid reads with the
        cohort guard applied to the base proposals. Recreate local audit
        references for this log so that each references its own issued band.
        """
        self.log = EventLog()
        self.probes_spent = 0
        wrapped = EventLog()
        wrapped_audits = {}
        queue = []
        previous = None
        for tick, point in enumerate(self.points, start=1):
            due = tuple(a for when, a in queue if when <= point.clock)
            queue = [(when, a) for when, a in queue if when > point.clock]
            if cohort is not None:
                for a in due:
                    cohort.audit(a.z_clean)
            remaining = (NOAA_NOMINAL_MONTHS - point.clock if self.family == "NOAA"
                         else self.horizon + 1 - tick)
            cap = self._allowance(tick) - self.probes_spent
            menu = {name: (label, value) for name, label, value in point.offers} if cap else {}
            request = _digest(salt, self.family, self.cluster, self.task, point.clock)
            view_args = (tick, point.prediction, int(point.prediction > self.thresholds[1]),
                         remaining, cap, 0, due, previous, tuple(menu),
                         PROBE_COST, self.thresholds)
            reads = []

            def buy(name):
                if name not in menu or len(reads) >= min(cap, MAX_PROBES_PER_TICK):
                    raise ValueError("unavailable or repeated paid summary")
                mode, value = menu.pop(name)
                result = ProbeResult(name, mode, float(value), PROBE_COST)
                reads.append(result)
                return result

            report = policy(ReplayView(*view_args, request, point.clock, point.coordinates), buy)
            self.probes_spent += len(reads)
            view = PublicStepView(*view_args)
            if cohort is not None:
                guarded = cohort.issue(view, report)
                paired = replace(view, new_audits=tuple(wrapped_audits.pop(a.tick) for a in due))
                wrapped_audits[tick] = wrapped.append(paired, reads, guarded, self.targets[tick-1])
            audit = self.log.append(view, reads, report, self.targets[tick-1])
            queue.append((point.clock + 2, audit))
            previous = point.observation
        if cohort is not None:
            cohort.close_cluster(tuple(a.z_clean for _, a in queue))
            return wrapped
        return self.log


def rekey_invariance_check(episode: RealEpisode, policy_factory, *, original=None) -> bool:
    """Compare the actual public keys against fresh keys, excluding timing."""
    def outputs(log):
        return tuple((replace(e.report, cpu_time_s=0., wall_time_s=0.), e.probes) for e in log)
    if original is None:
        original = replace(episode).run(policy_factory())
    return outputs(original) == outputs(replace(episode).run(policy_factory(), salt="fresh"))


def twin_id_classifier_auc(features, labels) -> float:
    """Linear discrimination on (x, clock, optional opaque ID, *public coordinates).

    Use in-sample ridge as a leakage detector, including every byte of the
    replay identifier. Synthetic views have no opaque identifier.
    """
    rows = []
    for a, t, key, *coordinates in features:
        identifier = () if key is None else bytes.fromhex(key)
        if key is not None and len(identifier) != 32:
            raise ValueError("expected SHA-256 replay identifier")
        rows.append([a, t, *identifier, *coordinates])
    x = np.array(rows, dtype=float)
    y = np.asarray(labels, dtype=int)
    if len(x) != len(y) or set(y) != {0, 1} or 2 * y.sum() != len(y):
        raise ValueError("expected balanced twins")
    x -= x.mean(axis=0)
    x /= np.maximum(1e-12, x.std(axis=0))
    # Score duplicate rows once. BLAS block boundaries can otherwise put
    # byte-identical inputs on opposite sides of a floating-point tie.
    unique, inverse = np.unique(x, axis=0, return_inverse=True)
    index = inverse.reshape(-1)
    response = np.bincount(index, weights=y - .5)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), unique.T @ response)
    n = int(y.sum())
    scores = (unique @ weights)[index]
    return float((rankdata(scores)[y == 1].sum() - n*(n+1)/2) / (n*n))


def _months(path, site, last_year, insitu):
    values = {}
    # TextIOWrapper normally reads the next 8 KiB before yielding a line.
    # Stop at the end of December itself, without reading any subsequent row.
    with path.open("rb", buffering=0) as stream:
        for raw in stream:
            row = raw.decode("utf8")
            if row.startswith(("#", "site_code")) or not row.strip():
                continue
            code, year, month, rest = row.split(maxsplit=3)
            y, m = int(year), int(month)
            if y > last_year:
                break
            if code.upper() != site or not 1 <= m <= 12:
                raise ValueError("bad NOAA station or month")
            if y >= 1998:
                fields = rest.split()
                if not insitu or fields[-1][:2] == "..":
                    ppm = float(fields[7 if insitu else 0])
                    if ppm > 250:
                        if (y, m) in values:
                            raise ValueError("duplicate station-month")
                        values[y, m] = ppm
            if (y, m) == (last_year, 12):
                break
    return values


def noaa_pairs(split="dev"):
    """Join the two original ppm channels before any centering or fitting."""
    start, stop = NOAA_RANGES[split]
    result = {}
    for site, count in NOAA_ARCHIVE_COUNTS.items():
        code = site.lower()
        field = _months(SHORT / f"noaa_co2_{code}.txt", site, stop, True)
        flask = _months(LONG / "noaa_4gas" / f"co2_{code}_surface-flask_1_ccgg_month.txt",
                        site, stop, False)
        matched = sorted(field.keys() & flask.keys())
        if split == "eval" and len(matched) != count:
            raise ValueError(f"{site} archive join failed")
        result[site] = {date: (field[date], flask[date]) for date in matched if date[0] >= start}
    return result


def noaa_counts(split="dev"):
    return {site: len(pairs) for site, pairs in noaa_pairs(split).items()}


def _month(date):
    year, month = date
    return (year - 1998) * 12 + month - 1


def _noaa_fit(pairs):
    # Station-specific trend with twelve seasonal intercepts.
    dates = tuple(pairs)
    months = np.array([_month(d) for d in dates])
    field, flask = np.array(tuple(pairs.values())).T
    season = np.eye(12)[months % 12]
    coef = np.linalg.lstsq(np.column_stack((months, season)), field, rcond=None)[0]
    discrepancy = (field-flask) @ season / season.sum(axis=0)

    def baseline(m):
        return float(coef[0]*m + coef[1 + m % 12])

    return baseline, discrepancy, _quartiles(field)


def noaa_episodes(split="dev"):
    """Forecast from the previous corrupted month, never from current in-situ.

    A missing month advances the clock but does not create a dummy target.
    Flask evidence is available at lag one only, with no back-filling.
    """
    train = noaa_pairs("train")
    for site, archive in (train if split == "train" else noaa_pairs(split)).items():
        fit = train[site]
        if split == "train":
            # For RetroAdj calibration, hold out this station from both the
            # seasonal trend and flask discrepancy fits. Its own lagged
            # in-situ reading is still available online as a level anchor.
            peers = defaultdict(list)
            for other, records in train.items():
                if other != site:
                    for date, channels in records.items():
                        peers[date].append(channels)
            fit = {date: np.mean(channels, axis=0) for date, channels in peers.items()}
        baseline, discrepancy, thresholds = _noaa_fit(fit)
        months = {_month(k): v for k, v in archive.items()}
        start = sorted(months)[len(months)//3] + int(_rng(site).integers(-3, 4))
        onset = next(i for i, m in enumerate(months, 1) if m >= start)
        variants = [("null", 0), *((name, k) for name in ("offset", "ramp") for k in OFFSETS),
                    ("common", 1), ("sham", 1), ("outage", 1), ("site_event", 1)]
        for name, k in variants:
            if split == "train" and k:
                continue
            points, targets = [], []
            history = {}
            for m, (clean, flask) in months.items():
                fraction = min(1., (m-start+1)/12) if name == "ramp" else 1.
                delta = k * SCALES["NOAA"] * fraction if m >= start else 0.
                # A short common-mode excursion mimics a site event. All
                # controls use the original retrospective in-situ target.
                if name == "site_event" and m-start >= 6:
                    delta = 0.
                prediction = baseline(m)
                offers = ()
                if history:
                    last = next(reversed(history))
                    y, ref = history[last]
                    prediction += y - baseline(last)
                    if m-last == NOAA_FLASK_LAG and not (name == "outage" and 0 <= m-start < 12):
                        value = y - ref - discrepancy[last % 12]
                        if name == "sham":
                            value = 0.
                        offers = (("std_0", "lagged flask discrepancy", float(value)),)
                history[m] = clean + delta, flask + (delta if name in ("common", "site_event") else 0.)
                points.append(_Point(m, (m % 12 + 1.,), prediction, clean + delta, offers))
                targets.append(clean)
            yield RealEpisode("NOAA", site, f"{name}/{k:+d}", tuple(targets), tuple(points),
                              thresholds, onset, bool(k))


def _airfoil_rows(keys=None):
    with (SHORT / "uci_nasa_airfoil.dat").open(encoding="utf8") as stream:
        for row in stream:
            if not row.strip():
                continue
            f, a, c, v, rest = row.split(maxsplit=4)
            key = float(c), float(v)
            if keys is None or key in keys:
                yield key, float(a), float(f), None if keys is None else float(rest.split()[-1])


def airfoil_matches():
    """Coordinate-only split manifest, independent of any sound levels."""
    groups = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(lambda: [0, 0])
    for key, angle, frequency, _ in _airfoil_rows():
        groups[key][angle].add(frequency)
        counts[key][angle > 5.5] += 1
    result = {}
    for key, angles in groups.items():
        low, high = counts[key]
        if low >= 13 and high >= 16:
            overlap, a, b = max((len(angles[a] & angles[b]), a, b)
                                for a in angles for b in angles if a <= 5.5 < b)
            result[key] = a, b, tuple(sorted(angles[a] & angles[b]))
            if not 7 <= overlap <= 15:
                raise ValueError("common spectrum outside declared range")
    lengths = [len(v[2]) for v in result.values()]
    if (len(lengths), min(lengths), max(lengths)) != (20, 7, 15):
        raise ValueError("Airfoil archive mismatch")
    return result


def airfoil_episodes(split="dev"):
    """Log-frequency interpolation on a disjoint subset of the measured bands.

    The final matched band is reserved for a low-angle comparison. In the
    ambiguity twin, a synthetic microphone response reproduces the entire
    high-angle support on a low-angle specimen.
    """
    matches = airfoil_matches()
    train, selected = _halves(matches, split)
    levels = defaultdict(dict)
    for key, angle, f, db in _airfoil_rows(set(train + selected)):
        if (angle, f) in levels[key]:
            raise ValueError("duplicate angle-frequency measurement")
        levels[key][angle, f] = db
    for key in selected:
        thresholds = _quartiles([v for group in train if group != key
                                 for v in levels[group].values()])
        low, high, common = matches[key]
        # Reserve distinct references for each potential purchase. No held-out
        # row can enter the passive interpolation or a paid summary.
        anchor = common[-1]
        bands = common[:-1]
        passive = tuple(sorted(set(bands[::2]) | {bands[-1]}))
        withheld = list(set(bands) - set(passive))
        rng = _rng("airfoil", key)
        withheld.sort()
        rng.shuffle(withheld)
        tone = rng.normal(0., .2, len(withheld))
        ref_noise = float(rng.normal(0., .2))
        data = levels[key]
        for mode, angle, observed, k in [
                *((name, a, a, k) for name, a in (("low", low), ("high", high))
                  for k in (0, *OFFSETS)), ("shape_ambiguity", low, high, 0)]:
            if split == "train" and (k or mode == "shape_ambiguity"):
                continue
            shift = k * SCALES["Airfoil"]
            support = [data[observed, f] + shift for f in passive]
            predictions = np.interp(np.log(withheld), np.log(passive), support)
            points = []
            for i, (frequency, prediction) in enumerate(zip(withheld, predictions)):
                # Simulated independent known tone, not a clean test response.
                offers = (("std_1", "simulated known tone", shift + float(tone[i])),)
                if i == 0:
                    measured = data[high if mode == "shape_ambiguity" else low, anchor] + shift
                    residual = measured - data[low, anchor] + ref_noise
                    offers = (("std_0", "low-angle reference", residual), *offers)
                points.append(_Point(i + 1, (*key, frequency), float(prediction), offers=offers))
            targets = tuple(data[angle, f] for f in withheld)
            yield RealEpisode("Airfoil", _digest(key), f"{mode}/{k:+d}", targets, tuple(points),
                              thresholds, 1, bool(k) or mode == "shape_ambiguity")


def yacht_readout(raw_ratio, gain):
    """The multiplicative error is in raw resistance, before the log."""
    if gain <= 0:
        raise ValueError("nonpositive readout gain")
    return log1p(gain * raw_ratio)


def _yacht_rows(keys=None):
    with (SHORT / "uci_delft_yacht.data").open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.split(maxsplit=6)
            key = tuple(map(float, fields[:5]))
            if keys is None or key in keys:
                yield key, float(fields[5]), None if keys is None else float(fields[6])


def yacht_episodes(split="dev"):
    train, selected = _halves({key for key, _, _ in _yacht_rows()}, split)
    data = defaultdict(dict)
    for key, fn, value in _yacht_rows(set(train + selected)):
        if fn in data[key]:
            raise ValueError("duplicate speed in hull")
        data[key][fn] = value
    # Population shape, adjusted by the current hull's low-speed residuals.
    # No label from the scored hull is used in the population fit.
    for key in selected:
        hull = data[key]
        peers = [data[h] for h in train if h != key]
        population = {f: float(np.mean([log1p(h[f]) for h in peers])) for f in hull}
        thresholds = _quartiles([log1p(r) for h in peers for r in h.values()])
        runs = [(.175, .35), (.25, .425)]
        rng = _rng("yacht", key)
        rng.shuffle(runs)
        reverse = bool(rng.integers(2))
        queries = tuple(f for pair in runs for f in (reversed(pair) if reverse else pair))
        support = (.125, .15, .2, .3, .325)
        anchors = (.225, .275)
        for gain in (1., *YACHT_GAINS):
            for control in ("reference", "no_reference"):
                # Keep a single clean training twin per hull.
                if split == "train" and (gain != 1. or control == "no_reference"):
                    continue
                residual = [yacht_readout(hull[f], gain) - population[f] for f in support]
                points = []
                for i, fn in enumerate(queries):
                    prediction = population[fn] + float(np.interp(fn, support, residual))
                    offers = ()
                    if i < len(anchors) and control == "reference":
                        raw = hull[anchors[i]]
                        delta = yacht_readout(raw, gain) - log1p(raw)
                        offers = (("std_0", "low Froude reference", delta),)
                    points.append(_Point(i+1, (10.*fn,), prediction, offers=offers))
                targets = tuple(log1p(hull[f]) for f in queries)
                yield RealEpisode("Yacht", _digest(key), f"{control}/{gain:.8g}", targets,
                                  tuple(points), thresholds, 1, gain != 1.)


def corrupt_fd003_prefix(raw_prefix, offset, drift=False, onset=60):
    """Return an independent corrupted prefix. Cycle indices start at one."""
    result = np.array(raw_prefix, dtype=float, copy=True)
    if result.ndim != 2 or result.shape[1] <= S12 or not 1 <= onset <= len(result):
        raise ValueError("invalid FD003 prefix or onset")
    n = len(result) - onset + 1
    result[onset-1:, S12] += offset * (np.arange(1, n+1)/n if drift else 1.)
    return result


def fd003_features(prefix):
    """All s12 fields descend from this argument, including the window start."""
    if len(prefix) < 21:
        raise ValueError("insufficient FD003 prefix")
    window = np.asarray(prefix)[-21:, S12]
    return (*map(float, prefix[-1, 2:5]), float(window[-1]), float(window[-1]-window[0]),
            float(window.mean()), float(window.std()))


def _summary(prefix, sensor):
    if sensor not in (4, 11):
        raise ValueError("unsupported paid sensor")
    values = prefix[:, 4+sensor]
    return float(values[-20:].mean() - values[:20].mean())


@lru_cache(maxsize=1)
def _fd003_units():
    # Historical split uses SHA256(unit) over units present at cycle 80.
    # This first pass only indexes unit and cycle keys, never sensor values.
    units = []
    with (LONG / "nasa_cmapss" / "train_FD003.txt").open(encoding="ascii") as stream:
        for line in stream:
            unit, cycle, _ = line.split(maxsplit=2)
            if int(cycle) == 80:
                units.append(int(unit))
    if len(units) != len(set(units)) or len(units) != 100:
        raise ValueError("FD003 cycle-80 cohort mismatch")
    return tuple(sorted(units, key=lambda u: sha256(str(u).encode("ascii")).digest()))


@lru_cache(maxsize=4)
def _fd003_data(split, last_cycle):
    train, selected = _partition(_fd003_units(), split)
    rows = {unit: [] for unit in set(train + selected)}
    with (LONG / "nasa_cmapss" / "train_FD003.txt").open(encoding="ascii") as stream:
        for line in stream:
            uid, cycle, values = line.split(maxsplit=2)
            unit, t = int(uid), int(cycle)
            if unit in rows and t <= last_cycle:
                if t != len(rows[unit]) + 1:
                    raise ValueError("non-contiguous FD003 prefix")
                rows[unit].append((unit, t, *map(float, values.split())))
    arrays = {unit: np.array(records) for unit, records in rows.items()}
    for array in arrays.values():
        array.flags.writeable = False
    return train, selected, arrays


def fd003_censoring(split="dev", landmarks=FD003_LANDMARKS):
    """Eligibility uses the landmark only. The next 20 cycles determine censoring."""
    _, cohort, data = _fd003_data(split, max(landmarks) + 20)
    counts = {}
    for t in landmarks:
        eligible = [u for u in cohort if len(data[u][:t]) == t]
        censored = sum(len(data[u]) < t+20 for u in eligible)
        counts[t] = {"at_risk": len(eligible), "censored": censored,
                     "scored": len(eligible)-censored}
    return counts


def _ridge(x, y):
    x = np.asarray(x, float)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    design = (x-center)/scale
    mean_y = y.mean(axis=0)
    w = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ (y-mean_y))
    return lambda row: mean_y + ((np.asarray(row) - center) / scale) @ w


def fd003_episodes(split="dev", landmarks=(80,)):
    """A separate one-request prediction per engine, task and fixed landmark.

    These are out-of-engine fits, not a rolling evaluation on lifetime fractions.
    Counters for unavailable outcomes are reported via fd003_censoring.
    """
    train, cohort, data = _fd003_data(split, max(landmarks) + 20)
    for t in landmarks:
        if t not in FD003_LANDMARKS:
            raise ValueError("unregistered landmark")
        cases = {unit: history[:t] for unit, history in data.items() if len(history[:t]) == t}
        labels = {}
        for unit, prefix in cases.items():
            if len(data[unit]) >= t+20:
                level = float(data[unit][t+19, S12])
                labels[unit] = (level, level - float(prefix[-1, S12]))
        for u in cohort:
            if u not in labels:
                continue
            fit = [v for v in train if v != u and v in labels]
            if len(fit) < 3:
                raise ValueError("too few independent engines to fit a landmark")
            y = np.array([labels[v] for v in fit])
            predict = _ridge([fd003_features(cases[v]) for v in fit], y)
            anchors = []
            for sensor in (4, 11):
                # Only the corresponding priced sensor summary enters each
                # corroborator. No clean current s12 from this unit enters it.
                calibrate = _ridge([[_summary(cases[v], sensor)] for v in fit], y)
                anchors.append(calibrate([_summary(cases[u], sensor)]))
            thresholds = [_quartiles(column) for column in y.T]
            onset = t - 20 + int(_rng("engine", u, t).integers(-3, 4))
            for mode, k in [("null", 0), *((m, k) for m in ("offset", "drift") for k in OFFSETS)]:
                if split == "train" and k:
                    continue
                observed = corrupt_fd003_prefix(cases[u], k*SCALES["FD003"], mode == "drift", onset)
                features = fd003_features(observed)
                prediction = predict(features)
                for j, task in enumerate(("level", "change")):
                    value = float(prediction[j])
                    offers = tuple((f"std_{i}", f"s{sensor} corroboration",
                                    value - float(anchors[i][j])) for i, sensor in enumerate((4, 11)))
                    point = _Point(t, features, value, offers=offers)
                    yield RealEpisode("FD003", _digest("engine", u), f"{task}/{mode}/{k:+d}",
                                      (labels[u][j],), (point,), thresholds[j], 1, bool(k), task, t)


def real_episodes(split="dev"):
    """All primary real lineages. The rolling landmarks stay separate."""
    if split not in ("dev", "eval"):
        raise ValueError("expected dev or eval")
    yield from noaa_episodes(split)
    yield from airfoil_episodes(split)
    yield from yacht_episodes(split)
    yield from fd003_episodes(split)


def _noaa_training_scores():
    """One-step clean residuals, fitting trend and season on the past only."""
    for archive in noaa_pairs("train").values():
        prefix = {}
        for date, (clean, flask) in archive.items():
            if date[0] >= 2000:  # two years of history for the 13 coefficients
                baseline, discrepancy, _ = _noaa_fit(prefix)
                last = next(reversed(prefix))
                m, lag = _month(date), _month(last)
                y, ref = prefix[last]
                prediction = baseline(m) + y - baseline(lag)
                error = abs(clean - prediction)
                if m - lag == NOAA_FLASK_LAG:
                    correction = y - ref - discrepancy[lag % 12]
                    error = max(error, abs(clean - (prediction - correction)))
                yield float(error) / SCALES["NOAA"]
            prefix[date] = clean, flask


def _training_scores(loader):
    """Leave one training cluster out of each fit, keeping replicas together.

    Use one score per clean query. The maximum over the passive prediction
    and its offered corrections makes the cold start common to policies
    regardless of their sensing choice. Scores are proposals, without an
    exchangeability claim for related queries or shifted readouts.
    """
    for episode in loader("train"):
        if episode.injected:
            raise ValueError("injected replay in clean calibration")
        for p, z in zip(episode.points, episode.targets, strict=True):
            error = abs(z - p.prediction)
            for _, _, correction in p.offers:
                error = max(error, abs(z - (p.prediction - correction)))
            yield episode.task, error / episode.scale


def _conformal_quantile(scores):
    scores = sorted(scores)
    k = ceil((len(scores) + 1) * (1 - ALPHA))
    if k > len(scores) or not np.isfinite(scores).all():
        raise ValueError("insufficient clean training scores")
    return float(scores[k - 1])


def train_quantiles():
    """Frozen, dimensionless cold-start multipliers. Never load a replay split."""
    engines = defaultdict(list)
    for task, score in _training_scores(fd003_episodes):
        engines[task].append(score)
    return {
        "NOAA": _conformal_quantile(_noaa_training_scores()),
        "Airfoil": _conformal_quantile(s for _, s in _training_scores(airfoil_episodes)),
        "Yacht": _conformal_quantile(s for _, s in _training_scores(yacht_episodes)),
        "FD003": {task: _conformal_quantile(engines[task]) for task in ("level", "change")},
    }


def train_retro_prefixes():
    """Clean, leave-one-cluster-out calibration for real RetroAdj.

    Each training loader excludes the scored cluster from its fitted model.
    Replay A2's first-offer schedule, carrying the latest paid correction
    between requests. Only the design and signed native residual are frozen.
    FD003 uses separate cycle-80 prefixes for level and change.
    """
    rows = defaultdict(list)
    for loader in (noaa_episodes, airfoil_episodes, yacht_episodes, fd003_episodes):
        for episode in loader("train"):
            if episode.injected:
                raise ValueError("injected replay in RetroAdj calibration")
            bias, spent = 0., 0
            for tick, (point, z) in enumerate(zip(episode.points, episode.targets, strict=True), 1):
                if point.offers and spent < episode._allowance(tick):
                    bias = point.offers[0][2]
                    spent += 1
                features = (1., bias / episode.scale)
                rows[episode.family, episode.task].append((features, z - (point.prediction - bias)))
    return {
        "NOAA": tuple(rows["NOAA", "level"]),
        "Airfoil": tuple(rows["Airfoil", "level"]),
        "Yacht": tuple(rows["Yacht", "level"]),
        "FD003": {task: tuple(rows["FD003", task]) for task in ("level", "change")},
    }


def training_value(mapping, episode):
    value = mapping[episode.family]
    return value[episode.task] if episode.family == "FD003" else value


def training_quantile(quantiles, episode):
    return training_value(quantiles, episode)
