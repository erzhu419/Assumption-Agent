"""Blinded wind-tunnel replay for Phase 2, §§2–4 and 8.

The caller supplies custodian-ordered experiments, each with experiment_id,
session_id, load_out, osr_downwind and an ordered list of bounded impulses.
An impulse has a command (hatch), pressure_downwind, pressure_ambient and
rpm_out. Session and setting metadata may also be supplied per impulse.
All identifiers, commands and the mapping to the true setting stay on the
evaluator side. No data discovery, archive access or release authorization.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from .phase2_common import (
    DEFER,
    MENU_SCALE,
    CommitmentLedger,
    decide,
    enumerate_two_routes,
    equal_setting_weights,
    fit_multinomial_logistic,
    fit_ridge_linear,
    fit_ridge_logistic,
    hierarchical_weights,
    loss,
    score_predictions,
    stratified_paired_cluster_bootstrap,
    worst_case_paired_bounds,
)

REFERENCE = (0.5, 4)
FEE = Fraction(3, MENU_SCALE)
PRIMARY = ("load", "osr")
STATIC = ("never", "always")
ADAPTIVE = "adaptive_predictive"
SIGNALS = ("pressure_downwind", "pressure_ambient", "rpm_out")


def _family(setting):
    load, osr = setting
    if load == REFERENCE[0]:
        return "null" if osr == REFERENCE[1] else "osr"
    return "load" if osr == REFERENCE[1] else "mixed"


def _setting(row):
    load, osr = float(row["load_out"]), float(row["osr_downwind"])
    if not 0 <= load <= 1 or not osr.is_integer() or osr <= 0:
        raise ValueError("Invalid exhaust load or OSR")
    return load, int(osr)


def _command(value, *, allow_missing):
    command = np.asarray(value, dtype=float).reshape(-1)
    if not len(command):
        raise ValueError("Empty hatch command")
    if allow_missing and np.isnan(command).all():
        return np.nan  # custodian-declared impulse with missing adjudication
    if not (0 <= command[0] <= 45 and np.all(command == command[0])):
        raise ValueError("Hatch command must be constant in [0, 45] degrees")
    return float(command[0])


def _csv_experiments(rows, seen_samples):
    """Require documented impulse IDs and sample ordinals, never infer from hatch."""
    experiments = []
    for name, block in groupby(rows, key=lambda r: r["experiment_id"]):
        if not name or not name.strip():
            raise ValueError("Missing experiment ID")
        impulses = []
        seen = set()
        clock = {}
        for key, values in groupby(block, key=lambda r: (r["session_id"], r["impulse_id"])):
            if not all(k and k.strip() for k in key) or key in seen:
                raise ValueError("Missing or discontiguous session/impulse ID")
            seen.add(key)
            chunk = list(values)
            times = []
            for row in chunk:
                if None in row or None in row.values():
                    raise ValueError("Ragged CSV row")
                if "time" in row or "timestamp" in row:
                    t = float(row.get("time", row.get("timestamp")))
                    if not np.isfinite(t) or t <= clock.get(key[0], -np.inf):
                        raise ValueError("Unordered session times")
                    clock[key[0]] = t
                    times.append(t)
            indices = [int(r["sample_index"]) for r in chunk]
            if len(chunk) > 50 or indices != list(range(len(chunk))):
                raise ValueError("Expected 0-based consecutive samples within each impulse")
            for field, expected in (("counter", indices), ("flag", [int(i == 0) for i in indices])):
                if field in chunk[0] and [float(r[field]) for r in chunk] != expected:
                    raise ValueError(f"Contradictory {field} metadata")
            settings = {_setting(r) for r in chunk}
            if len(settings) != 1:
                raise ValueError("Setting changes within an impulse")
            load, osr = settings.pop()
            impulses.append(
                dict(
                    session_id=key[0],
                    load_out=load,
                    osr_downwind=osr,
                    hatch=_command([r["hatch"] for r in chunk], allow_missing=False),
                    **{s: [float(r[s] or "nan") for r in chunk] for s in SIGNALS},
                )
            )
            impulse = impulses[-1]
            _validate(impulse)
            if times:
                impulse.update(start_timestamp=times[0], end_timestamp=times[-1])
                for j, timestamp in enumerate(times):
                    sample = [
                        timestamp, load, osr, impulse["hatch"], *(impulse[k][j] for k in SIGNALS)
                    ]
                    digest = sha256(np.asarray(sample, "<f8").tobytes()).digest()
                    if digest in seen_samples:
                        raise ValueError("Duplicate wind record")
                    seen_samples.add(digest)
            values = [load, osr, impulse["hatch"], *times]
            for channel in SIGNALS:
                values.extend(impulse[channel])
            impulse["content_sha256"] = sha256(np.asarray(values, "<f8").tobytes()).hexdigest()
        experiments.append(dict(experiment_id=name, impulses=impulses))
    return experiments


def _order_experiments(experiments, *, infer_sessions=False):
    """Order by start time, resolving equal starts solely from observed signals and setting."""
    seen = set()

    def key(experiment):
        impulses = experiment["impulses"]
        first = impulses[0]
        start = float(first.get("start_timestamp", 0))
        setting = _setting({**experiment, **first})
        digest = sha256()
        for impulse in impulses:
            for channel in SIGNALS:
                signal = np.asarray(impulse.get(channel), dtype="<f8")
                digest.update(signal.size.to_bytes(4, "little"))
                digest.update(signal.tobytes())
        order = start, setting, digest.hexdigest()
        if order in seen:
            raise ValueError("Duplicate impulse observations leave experiment order ambiguous")
        seen.add(order)
        if infer_sessions and first.get("session_id") is None:
            # A CSV without session metadata is an independent session.
            session = sha256(repr(order).encode()).hexdigest()
            for impulse in impulses:
                impulse["session_id"] = session
        return order

    experiments.sort(key=key)


def load_wind_tunnel_impulse_records(dataset_dir: str | Path) -> dict:
    """Read local, authorized custodian CSVs only, in file-independent order.

    Require explicit experiment_id, session_id, impulse_id and sample_index
    (0..49) metadata alongside the apparatus columns. A bare 50-row run
    or an apparent pressure jump does not establish an impulse boundary.
    """
    try:
        experiments = []
        seen_samples = set()
        required = {
            *SIGNALS,
            "hatch",
            "load_out",
            "osr_downwind",
            "experiment_id",
            "session_id",
            "impulse_id",
            "sample_index",
        }
        for path in Path(dataset_dir).glob("*.csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream, strict=True)
                header = rows.fieldnames or []
                if not required.issubset(header) or len(set(header)) != len(header):
                    raise ValueError("Missing or ambiguous impulse schema/boundaries")
                experiments.extend(_csv_experiments(rows, seen_samples))
        if not experiments or len({e["experiment_id"] for e in experiments}) != len(experiments):
            raise ValueError("No records or ambiguous experiment chronology")

        _order_experiments(experiments)
        _check_provenance(experiments)
        return dict(status="ok", experiments=experiments)
    except (KeyError, ValueError, TypeError, OSError, csv.Error) as exc:
        return dict(status="unsupported", reason=str(exc), experiments=[])


@dataclass(frozen=True)
class _Group:
    session: object
    setting: tuple
    epoch: int
    impulses: tuple


def _validate(impulse):
    # A missing channel is a model failure. A short physical record is a
    # boundary failure. Never reinterpret the following samples as its tail.
    lengths = set()
    for key in SIGNALS:
        if impulse.get(key) is not None:
            v = np.asarray(impulse[key], dtype=float)
            if v.ndim != 1 or np.isinf(v).any():
                raise ValueError("Invalid impulse signal")
            lengths.add(len(v))
    if len(lengths) > 1 or (lengths and max(lengths) > 50):
        raise ValueError("Inconsistent impulse lengths")
    size = next(iter(lengths), 50)
    if np.size(impulse["hatch"]) not in (1, size):
        raise ValueError("Command length does not match impulse")
    _command(impulse["hatch"], allow_missing=True)
    return size == 50


def _check_provenance(experiments):
    """Reject duplicate impulses and overlapping physical-session intervals before splitting."""
    seen, clocks = set(), {}
    for experiment in experiments:
        for row in experiment["impulses"]:
            digest = row.get("content_sha256")
            if digest is not None:
                if digest in seen:
                    raise ValueError("Duplicate impulse content")
                seen.add(digest)
            if "start_timestamp" in row or "end_timestamp" in row:
                start, end = float(row["start_timestamp"]), float(row["end_timestamp"])
                if not isfinite(start) or not isfinite(end) or start > end:
                    raise ValueError("Invalid impulse time interval")
                session = row.get("session_id", experiment.get("session_id"))
                if start <= clocks.get(session, -np.inf):
                    raise ValueError(
                        "Overlapping timestamps or nonchronological impulses within session"
                    )
                clocks[session] = end


def _partition(experiments):
    experiments = list(experiments)
    # Timestamp-free callers supply their own custodian order.
    if all(e["impulses"] and "start_timestamp" in e["impulses"][0] for e in experiments):
        _order_experiments(experiments)
    _check_provenance(experiments)
    parts = dict(fit=[], cal=[], test=[])
    audit = dict(tails=0, incomplete=0, experiments=[])
    previous = None
    epoch = 0
    for experiment in experiments:
        groups, buf = [], []
        tails = incomplete = 0
        for row in experiment["impulses"]:
            session = row.get("session_id", experiment.get("session_id"))
            if session is None or session == "":
                raise ValueError("Missing session metadata")
            setting = _setting({**experiment, **row})
            key = session, setting
            complete = _validate(row)
            if previous != key or not complete:
                tails += len(buf)
                buf.clear()
                epoch += 1
            previous = key
            if not complete:
                incomplete += 1
                continue
            buf.append(row)
            if len(buf) == 5:
                groups.append(_Group(session, setting, epoch, tuple(buf)))
                buf.clear()
        tails += len(buf)
        n = len(groups)
        a, b = n // 2, 3 * n // 4
        parts["fit"].extend(groups[:a])
        parts["cal"].extend(groups[a:b])
        parts["test"].extend(groups[b:])
        audit["tails"] += tails
        audit["incomplete"] += incomplete
        audit["experiments"].append(
            dict(
                experiment_id=experiment["experiment_id"],
                fit=a,
                cal=b - a,
                test=n - b,
                tails=tails,
                incomplete=incomplete,
            )
        )
    audit.update({k: len(v) for k, v in parts.items()})
    return parts, audit


def _samples(impulse, key):
    if impulse.get(key) is None:
        return np.full(50, np.nan)
    return np.asarray(impulse[key], dtype=float).copy()


def _x(row):
    p = _samples(row, "pressure_downwind") - _samples(row, "pressure_ambient")
    return np.r_[p, np.diff(p)]


def _h(row):
    return _command(row["hatch"], allow_missing=True) if row.get("adjudicated", True) else np.nan


def _fit(groups):
    """Fit all models strictly on the chronological fit blocks."""
    settings = sorted({g.setting for g in groups})
    ids = np.array([settings.index(g.setting) for g in groups])
    x = np.array([[_x(row) for row in g.impulses] for g in groups])
    z = np.array([_samples(g.impulses[0], "rpm_out") for g in groups])
    h = np.array([[_h(row) for row in g.impulses] for g in groups])
    valid = np.isfinite(x).all(axis=2)
    valid_z = valid[:, 0] & np.isfinite(z).all(axis=1)
    usable = valid & np.isfinite(h)
    y = (h >= 22.5).astype(int)
    s = np.broadcast_to(ids[:, None], h.shape)
    if len(settings) < 2 or set(ids[valid_z]) != set(ids):
        raise ValueError("Insufficient pilot support for setting classifiers")
    models = {}
    for name, features, mask in (("w0", x[:, 0], valid[:, 0]), ("w1", np.c_[x[:, 0], z], valid_z)):
        models[name] = fit_multinomial_logistic(
            features[mask], ids[mask], equal_setting_weights(ids[mask])
        )

    def pooled(mask):
        return fit_ridge_logistic(x[mask], y[mask], equal_setting_weights(s[mask]))

    for i in range(len(settings)):
        mask = usable & (s == i)
        if not mask.any():
            raise ValueError("Missing fit support for a hatch classifier")
        models[f"binary{i}"] = fit_ridge_logistic(x[mask], y[mask])
        models[f"linear{i}"] = fit_ridge_linear(x[mask], h[mask])
        models[f"held_out{i}"] = pooled(usable & (s != i))
    models["pooled"] = pooled(usable)
    group, lag = np.nonzero(usable[:, 1:] & valid_z[:, None])
    if not len(group):
        raise ValueError("No eligible fit pairs for direct model")
    features = np.c_[x[group, 0], z[group], x[group, lag + 1]]
    models["direct"] = fit_ridge_logistic(
        features, y[group, lag + 1], equal_setting_weights(ids[group])
    )
    return settings, models


def _weights(rows):
    """Equal family, then equal setting, then equal campaign."""
    return hierarchical_weights([r["setting"] for r in rows], [r["family"] for r in rows])


def _mean(rows, key):
    get = key if callable(key) else lambda r: r[key]
    pairs = [(r, v) for r in rows if isfinite(v := get(r))]
    if not pairs:
        return np.nan
    weights = _weights([r for r, _ in pairs])
    return sum(weight * Fraction(v) for weight, (_, v) in zip(weights, pairs, strict=True))


@dataclass(frozen=True)
class _Forecast:
    skip: Fraction
    query: Fraction
    changes: float

    @property
    def benefit(self):
        return self.skip - self.query

    @property
    def buy(self):
        return self.benefit > FEE

    def verify(self):
        # The matched numerical selector and two-route enumerator both see
        # the same branch totals. Skip on an exact tie.
        matched = min((self.skip, False), (self.query + FEE, True))[1]
        oracle = enumerate_two_routes(self.skip, self.query, FEE)
        return self.buy == matched == oracle["buy"]


class _Calibration:
    def __init__(self, rows, standardizer):
        self.scaler = standardizer
        valid = [r for r in rows if isfinite(r["D"]) and np.isfinite(r["x0"]).all()]
        if not valid:
            raise ValueError("No adjudicated calibration groups with valid pressure pilots")
        self.pilots = standardizer.transform(np.stack([r["x0"] for r in valid]))
        # Store integer menu ticks for the calibration costs.
        self.losses = np.array(
            [[int(MENU_SCALE * r["branches"][k]["loss"]) for k in STATIC] for r in valid],
            dtype=np.int64,
        )
        self.changes = np.array([r["changes"] for r in valid])
        self.median = None
        if len(valid) > 1:
            self.median = float(
                np.median([self._nearest(x, omit=i).changes for i, x in enumerate(self.pilots)])
            )
        self.static = _mean([r for r in rows if r["family"] in PRIMARY], "D") > FEE

    def _nearest(self, x, omit=None):
        distances = np.sum((self.pilots - x) ** 2, axis=1)
        # §4 keeps original calibration order at the 50-pilot boundary.
        order = np.argsort(distances, kind="stable")
        if omit is not None:
            order = order[order != omit]
        neighbors = order[:50]
        skip, query = self.losses[neighbors].sum(axis=0)
        denominator = len(neighbors) * MENU_SCALE
        return _Forecast(
            Fraction(int(skip), denominator),
            Fraction(int(query), denominator),
            float(self.changes[neighbors].mean()),
        )

    def forecast(self, x):
        if not np.isfinite(x).all():
            return None
        return self._nearest(self.scaler.transform(x[None])[0])


def _mixture(weights, values):
    if weights is None or not np.isfinite(values).all() or np.all(values == 0.5):
        return 0.5
    return float(np.clip(np.dot(weights, values), 0, 1))


def _posterior(model, features):
    return model.predict(features[None])[0] if np.isfinite(features).all() else None


def _components(models, prefix, x, n):
    return np.array([models[f"{prefix}{i}"].predict(x[None])[0] for i in range(n)])


def _update(log_prior, pressure):
    # The ratio to the uniform fitting prior has a common normalizer.
    if pressure is None or log_prior is None:
        return log_prior
    log_weights = log_prior + np.log(np.maximum(pressure, 1e-12))
    return log_weights - logsumexp(log_weights)


def _log(prob):
    return None if prob is None else np.log(np.maximum(prob, 1e-12))


def _prob(log_weights):
    return None if log_weights is None else np.exp(log_weights)


def _reference(skip, query, *, valid):
    """Every read checks the validity receipt before consulting the trace."""
    return (query, query is not None) if valid else (skip, False)


@dataclass(frozen=True)
class _Session:
    frozen: np.ndarray | None
    log_weights: np.ndarray | None
    epoch: int
    trace_index: int | None


def _shams(groups):
    """Match ranks without consulting a command, outcome or filename."""
    index = defaultdict(list)
    for group in groups:
        index[group.setting].append(group)
    if len(index) < 2:
        raise ValueError("Sham comparison needs at least two settings")
    matched = {}
    for setting, blocks in index.items():
        alternatives = sorted(set(index) - {setting})
        for rank, group in enumerate(blocks):
            other = index[alternatives[rank % len(alternatives)]]
            matched[id(group)] = other[rank % len(other)]
    return matched


def _function_id(models, calibration):
    digest = sha256(b"W:skip+query+challengers:4:fee=3/24")
    for name, model in sorted(models.items()):
        digest.update(name.encode())
        digest.update(model.digest.encode())
    if calibration is not None:
        for values in (calibration.pilots, calibration.losses, calibration.changes):
            digest.update(values.tobytes())
        digest.update(bytes([calibration.static]))
    return digest.hexdigest()


def _issue(models, n, calibration, cache, x0, reveal, pressures, issue, pilot_index):
    """Sequential policy. Only the evaluator can advance the channels.

    All setting-specific challenger outputs are issued as vectors. Selecting
    the ceiling and held-out component is solely the evaluator's job.
    """
    w0 = _posterior(models["w0"], x0)
    pilot = _mixture(w0, _components(models, "binary", x0, n))
    forecast = calibration.forecast(x0) if calibration else None
    benefit = float(forecast.benefit) if forecast else None
    buy = forecast.buy if forecast else False
    # Horizon-only control, as in the frozen four-opportunity comparator.
    purchases = dict(never=False, always=True)
    if calibration:
        purchases.update(
            adaptive_predictive=buy,
            calibration_selected_static=calibration.static,
            fixed_horizon=4 * 0.25 > FEE,
            repeated_updating=True,
            direct_discriminative=True,
            pooled=False,
            leave_one_setting_out_pooled=False,
            unpriced_full_disclosure_ceiling=False,
            continuous_session=cache is None,
            cumulative_updating_session=cache is None,
            sham=True,
            expired=True,
        )
    waiting = cache is None or cache.frozen is None
    session_epoch = pilot_index if cache is None else cache.epoch
    scope = dict(channel="pilot", requests=4)
    if calibration:
        scope.update(
            session_epoch=session_epoch,
            session_trace="first available" if waiting else "cached",
            session_expiry="session or setting change",
        )
    pilot_digest = issue(decide(pilot), pilot, w0, benefit, purchases, scope, 4)
    z, sham = reveal()
    w1 = _posterior(models["w1"], np.r_[x0, z])
    explanation = dict(skip=w0, query=w1)
    if calibration:
        explanation["sham"] = _posterior(models["w1"], np.r_[x0, sham])
    repeated = _log(w1)
    # The session arm pays once for the first available trace. While a
    # delivery is pending, retain its fee and defer. Only the cumulative arm
    # also carries earlier pressure evidence into the eventual update.
    prior = np.full(n, -np.log(n)) if cache is None else cache.log_weights
    frozen = w1 if waiting else cache.frozen
    # The trace is issued immediately after the pilot. Keep its actual ledger
    # index across campaigns, including a delayed first successful delivery.
    if waiting:
        trace_index = pilot_index + 1 if w1 is not None else None
    else:
        trace_index = cache.trace_index
    cumulative = _update(prior, w1 if waiting and w1 is not None else w0)
    issue(decide(pilot), pilot, explanation, benefit, False, "trace", 4)
    outputs, citations = [], 0
    for lag, x in enumerate(pressures, 1):
        components = _components(models, "binary", x, n)
        continuous = _components(models, "linear", x, n)
        query, _ = _reference(w0, w1, valid=True)
        p = dict(never=_mixture(w0, components), always=_mixture(query, components))
        hatch = {
            name: float(np.dot(w, continuous)) if w is not None else np.nan
            for name, w in zip(STATIC, (w0, query))
        }
        dist = explanation.copy()
        if calibration:
            # The updating comparators own fresh arrays. The skip and query
            # posteriors remain frozen across all four requests.
            current = _posterior(models["w0"], x)
            repeated = _update(repeated, current)
            cumulative = _update(cumulative, current)
            expired, cited = _reference(w0, w1, valid=False)
            citations += cited
            dist.update(
                repeated=_prob(repeated),
                cumulative=_prob(cumulative) if frozen is not None else None,
                session=frozen,
                expired=expired,
            )
            for name in (ADAPTIVE, "calibration_selected_static", "fixed_horizon"):
                p[name] = p[STATIC[purchases[name]]]
            direct = np.r_[x0, z, x][None]
            p.update(
                repeated_updating=_mixture(dist["repeated"], components),
                direct_discriminative=float(models["direct"].predict(direct)[0]),
                pooled=float(models["pooled"].predict(x[None])[0]),
                leave_one_setting_out_pooled=_components(models, "held_out", x, n).tolist(),
                unpriced_full_disclosure_ceiling=components.tolist(),
                continuous_session=_mixture(frozen, components),
                cumulative_updating_session=_mixture(dist["cumulative"], components),
                sham=_mixture(dist["sham"], components),
                expired=_mixture(expired, components),
            )
        actions = {
            k: list(map(decide, v)) if isinstance(v, list) else decide(v) for k, v in p.items()
        }
        scope = dict(
            lag=lag,
            hatch={k: v if np.isfinite(v) else None for k, v in hatch.items()},
            expired_citation=bool(citations),
        )
        if calibration:
            scope.update(session_epoch=session_epoch, session_trace_index=trace_index)
        issue(actions, p, dist, benefit, False, scope, 4 - lag)
        outputs.append((p, hatch))
    return dict(
        pilot_p=pilot,
        pilot_action=decide(pilot),
        pilot_hash=pilot_digest,
        w0=w0,
        w1=w1,
        forecast=forecast,
        buy=buy,
        predicted_benefit=benefit,
        fees=purchases,
        outputs=outputs,
        expired_citations=citations,
    ), _Session(frozen, cumulative, session_epoch, trace_index)


def _replay(groups, settings, models, ledger, calibration=None):
    fn = _function_id(models, calibration)
    matched = _shams(groups) if calibration else {}
    results = []
    cache, epoch = None, None
    for group in groups:
        if group.epoch != epoch:
            cache, epoch = None, group.epoch
        pilot, *later = group.impulses
        donor = matched.get(id(group))
        visible = []
        prefix = CommitmentLedger()

        def reveal():
            z = _samples(pilot, "rpm_out")
            sham = _samples(donor.impulses[0], "rpm_out") if donor else None
            visible.append((z, sham))
            return z, sham

        def pressures():
            for row in later:
                x = _x(row)
                visible.append(x)
                yield x

        def commit(*event):
            if len(visible) < 5:
                prefix.append(*event, fn)
            return ledger.append(*event, fn)

        x0 = _x(pilot)
        pilot_index = len(ledger)
        out, next_cache = _issue(
            models, len(settings), calibration, cache, x0, reveal, pressures(), commit, pilot_index
        )
        # Re-run without the final pressure or any hidden metadata. Verify
        # the complete committed prefix (including every comparator).
        scratch = CommitmentLedger()
        _issue(
            models,
            len(settings),
            calibration,
            cache,
            x0,
            lambda: visible[0],
            iter(visible[1:-1]),
            lambda *event: scratch.append(*event, fn),
            pilot_index,
        )
        out.update(
            x0=x0,
            sham_setting=donor.setting if donor else None,
            prefix_invariant=scratch.head == prefix.head,
            last_hash=ledger.head,
            cache_reset=cache is None,
        )
        results.append(out)
        cache = next_cache
    # The evaluator opens the labels only after *all* branch commitments.
    return [_score(g, settings, out) for g, out in zip(groups, results, strict=True)]


def _score(group, settings, out):
    h = [_h(row) for row in group.impulses]
    pilot, *targets = [int(v >= 22.5) if np.isfinite(v) else np.nan for v in h]
    action = out["pilot_action"]
    if action == DEFER:
        stratum = "deferred"
    elif not np.isfinite(pilot):
        stratum = "missing"
    else:
        stratum = "correct" if action == pilot else "incorrect"
    outputs = out.pop("outputs")
    index = settings.index(group.setting)
    branches = {}
    for name, purchase in out.pop("fees").items():
        p = [v[index] if isinstance(v, list) else v for v in (q[name] for q, _ in outputs)]
        actions = list(map(decide, p))
        losses = [loss(a, y) for a, y in zip(actions, targets)]
        fee = FEE * purchase
        error = sum(a != DEFER and np.isfinite(y) and a != y for a, y in zip(actions, targets))
        branches[name] = dict(
            actions=actions,
            probabilities=p,
            losses=losses,
            loss=sum(losses),
            error=Fraction(int(error), 4),
            coverage=Fraction(4 - actions.count(DEFER), 4),
            fee=fee,
            J=fee + sum(losses),
        )
    for name, posterior in zip(STATIC, (out["w0"], out["w1"])):
        if posterior is None:
            posterior = np.full(len(settings), 1 / len(settings))
        target = np.arange(len(settings)) == index
        estimates = [v[name] for _, v in outputs]
        mass = {
            f: float(sum(w for w, s in zip(posterior, settings) if _family(s) == f))
            for f in PRIMARY
        }
        branches[name].update(
            setting_brier=float(np.sum((posterior - target) ** 2)),
            family_mass=mass,
            family_brier=sum((mass[f] - (_family(group.setting) == f)) ** 2 for f in PRIMARY),
            continuous=estimates,
            hatch_errors=[float(abs(v - t)) for v, t in zip(estimates, h[1:])],
        )
    skip, query = (branches[name] for name in STATIC)
    forecast = out.pop("forecast")
    return dict(
        out,
        setting=group.setting,
        session=group.session,
        family=_family(group.setting),
        stratum=stratum,
        pilot_target=pilot,
        targets=targets,
        branches=branches,
        D=skip["loss"] - query["loss"],
        changes=sum(a != b for a, b in zip(skip["actions"], query["actions"])),
        predicted_changes=forecast.changes if forecast else None,
        estimated_losses=(float(forecast.skip), float(forecast.query)) if forecast else None,
        enumeration_match=forecast is None or forecast.verify(),
    )


def _paired(rows, first, second, *, error=False):
    """Bound the same requests in both arms, even for missing outcomes."""
    known, positive, negative = [], [], []
    for r in rows:
        a, b = (r["branches"][name] for name in (first, second))
        for u, v, target in zip(a["actions"], b["actions"], r["targets"]):
            # Each campaign has four equally weighted requests. Rescale
            # their mean to a sum and add the acquisition fee just once.
            def diff(y):
                if error:
                    return int(u != DEFER and u != y) - int(v != DEFER and v != y)
                return 4 * (loss(u, y) - loss(v, y)) + Fraction(a["fee"]) - Fraction(b["fee"])

            known.append(diff(target) if np.isfinite(target) else np.nan)
            positive.append(diff(1))
            negative.append(diff(0))
    return worst_case_paired_bounds(
        known,
        [not isfinite(v) for v in known],
        positive,
        negative,
        weights=np.repeat(_weights(rows), 4),
    )


def _contrast(rows, a, b, metric="J"):
    return _mean(rows, lambda r: r["branches"][a][metric] - r["branches"][b][metric])


def _optional_mean(intervals):
    """Bound a mean when optional members may enter or leave a stratum.

    At a given count, the worst subset is a prefix of the sorted optional
    endpoints. Propagate optionality up the setting and family hierarchy.
    """
    required = [v for v in intervals if not v["optional"]]
    optional = [v for v in intervals if v["optional"]]
    result = dict(optional=not required)
    for key, choose in (("lower", min), ("upper", max)):
        total = sum(v[key] for v in required)
        n = len(required)
        candidates = [total / n] if n else []
        for v in sorted((v[key] for v in optional), reverse=key == "upper"):
            n += 1
            total += v
            candidates.append(total / n)
        result[key] = choose(candidates)
    return result


def _correct_bounds(rows, static):
    eligible = [r for r in rows if r["stratum"] in ("correct", "missing")]
    if not any(r["stratum"] == "missing" for r in eligible):
        return _paired(eligible, static, ADAPTIVE)
    families = defaultdict(lambda: defaultdict(list))
    missing = 0
    for r in eligible:
        bounds = _paired([r], static, ADAPTIVE)
        bounds["optional"] = r["stratum"] == "missing"
        missing += bounds["missing"] + int(bounds["optional"])
        families[r["family"]][r["setting"]].append(bounds)
    combined = _optional_mean(
        [
            _optional_mean([_optional_mean(cell) for cell in family.values()])
            for family in families.values()
        ]
    )
    return dict(
        combined,
        missing=missing,
        inconclusive=combined["optional"]
        or (combined["lower"] != combined["upper"] and combined["lower"] <= 0 <= combined["upper"]),
    )


def _summary(rows):
    contrasts = {s: _contrast(rows, s, ADAPTIVE) for s in STATIC}
    return dict(
        n=len(rows),
        D=_mean(rows, "D"),
        gamma=min(contrasts.values()),
        savings=contrasts,
        buys=sum(r["buy"] for r in rows),
        complete=sum(int(isfinite(r["D"])) for r in rows),
    )


def _policies(rows):
    if not rows:
        return {}
    targets = np.array([v for r in rows for v in r["targets"]])
    out = {}
    for name in rows[0]["branches"]:
        predictions = [p for r in rows for p in r["branches"][name]["probabilities"]]
        scores = score_predictions(
            predictions,
            targets,
            settings=[r["setting"] for r in rows for _ in r["targets"]],
            families=[r["family"] for r in rows for _ in r["targets"]],
        )
        for key in ("fee", "J", "loss", "coverage", "error"):
            scores[key] = _mean(rows, lambda r: r["branches"][name][key])
        out[name] = scores
    return out


def _support(rows):
    complete = [r for r in rows if isfinite(r["D"])]
    counts = {s: sum(r["setting"] == s for r in complete) for s in {r["setting"] for r in rows}}
    settings = {f: sum(_family(s) == f and n >= 20 for s, n in counts.items()) for f in PRIMARY}
    classes = {f: {y for r in complete if r["family"] == f for y in r["targets"]} for f in PRIMARY}
    actions = {}
    for correct in (False, True):
        for buy in (False, True):
            subset = [
                r
                for r in complete
                if r["buy"] == buy and (not correct or r["stratum"] == "correct")
            ]
            key = ("correct_" if correct else "") + ("buy" if buy else "skip")
            actions[key] = dict(n=len(subset), settings=len({r["setting"] for r in subset}))
    adequate = all(settings[f] >= 2 and len(classes[f]) == 2 for f in PRIMARY) and all(
        v["n"] >= 20 and v["settings"] >= 2 for v in actions.values()
    )
    return dict(adequate=adequate, counts=counts, settings=settings, classes=classes, **actions)


def _bootstrap(rows, independent):
    def pair(r, key, sign):
        b = r["branches"]
        return [sign * (b[s][key] - b[ADAPTIVE][key]) for s in STATIC]

    x = [pair(r, "J", 1) + pair(r, "error", -1) + pair(r, "coverage", 1) for r in rows]
    result = stratified_paired_cluster_bootstrap(
        np.asarray(x, dtype=object).reshape(-1, 6),
        [r["session"] for r in rows],
        [r["family"] for r in rows],
        [r["setting"] for r in rows],
        independent=independent and {r["family"] for r in rows} == set(PRIMARY),
    )
    result["columns"] = [
        f"{metric}_{s}"
        for metric in ("savings", "excess_error", "coverage_shortfall")
        for s in STATIC
    ]
    result["joint_superiority"] = (
        result["status"] == "ok"
        and min(result["lower_exact"][:2]) > 0
        and max(result["upper_exact"][2:4]) < Fraction(1, 100)
        and max(result["upper_exact"][4:]) < Fraction(1, 50)
    )
    return result


def _mechanism(rows):
    scores = {}
    for name in STATIC:

        def average(key):
            return _mean(rows, lambda r: r["branches"][name][key])

        def mae(r):
            v = [e for e in r["branches"][name]["hatch_errors"] if np.isfinite(e)]
            return float(np.mean(v)) if v else np.nan

        scores[name] = dict(
            setting_brier=average("setting_brier"),
            family_brier=average("family_brier"),
            hatch_mae=_mean(rows, mae),
        )
    scores["improved_explanation"] = (
        scores["always"]["setting_brier"] < scores["never"]["setting_brier"]
    )
    scores["channel_matched_gain"] = _contrast(rows, "direct_discriminative", "always")
    return scores


def _expiry(rows):
    citations = sum(r["expired_citations"] for r in rows)
    gains = []
    for r in rows:
        skip, expired = (r["branches"][k] for k in ("never", "expired"))
        if skip["actions"] != expired["actions"]:
            return dict(citations=citations, net_gain=None, valid=False)
        # Identical decisions have paired difference zero under either label.
        gains.append(skip["fee"] - expired["fee"])
    return dict(
        citations=citations,
        net_gain=gains[0],
        valid=citations == 0 and all(g == -FEE for g in gains),
    )


def _report(campaigns, calibration, independent):
    rows = [r for r in campaigns if r["family"] in PRIMARY]
    correct = [r for r in rows if r["stratum"] == "correct"]
    bounds = {s: _paired(rows, s, ADAPTIVE) for s in STATIC}
    nested = {s: _correct_bounds(rows, s) for s in STATIC}
    errors = {s: _paired(rows, ADAPTIVE, s, error=True) for s in STATIC}
    coverage = {s: _contrast(rows, ADAPTIVE, s, "coverage") for s in STATIC}
    by_family = {f: [r for r in rows if r["family"] == f] for f in PRIMARY}
    by_choice = {b: [r for r in rows if r["buy"] == b] for b in (True, False)}
    net = {("buy" if b else "skip"): _paired(sub, *STATIC) for b, sub in by_choice.items()}
    direction = {f: _paired(sub, *STATIC) for f, sub in by_family.items()}
    sham = _paired(rows, "sham", "always")
    sham["gain"] = _contrast(rows, "sham", "always")
    high, low = [], []
    if calibration.median is not None:
        for r in rows:
            if r["predicted_changes"] is not None:
                (high if r["predicted_changes"] > calibration.median else low).append(r)
    high_net, low_net = _paired(high, *STATIC), _paired(low, *STATIC)
    pivotality = dict(
        median=calibration.median,
        high=_summary(high),
        low=_summary(low),
        high_net=high_net,
        low_net=low_net,
        passed=bool(high and low) and high_net["lower"] > low_net["upper"],
    )
    mechanism = _mechanism(rows)
    support = _support(rows)
    tie = _Forecast(Fraction(1, 4), Fraction(1, 8), 0)
    enumeration = tie.verify() and not tie.buy and all(r["enumeration_match"] for r in campaigns)
    prefix = all(r["prefix_invariant"] for r in campaigns)
    expiry = _expiry(campaigns)
    valid = expiry["valid"] and prefix and enumeration
    gates = dict(
        support=support["adequate"],
        static=bool(rows) and all(bounds[s]["lower"] > 0 for s in STATIC),
        predicted_signs=all(by_choice.values()) and net["buy"]["lower"] > 0 > net["skip"]["upper"],
        initially_correct=bool(correct) and all(nested[s]["lower"] > 0 for s in STATIC),
        direction=all(by_family.values())
        and direction["load"]["lower"] > direction["osr"]["upper"],
        errors=bool(rows) and all(errors[s]["upper"] <= Fraction(1, 100) for s in STATIC),
        coverage=all(coverage[s] >= -Fraction(1, 50) for s in STATIC),
        coupling=bool(rows) and sham["lower"] > 0,
        expiry=expiry["valid"],
    )
    uncertain = (
        any(
            b["inconclusive"]
            for b in [*bounds.values(), *nested.values(), *net.values(), sham]
            if b["missing"]
        )
        or any(
            b["missing"] and b["lower"] <= Fraction(1, 100) < b["upper"]
            for b in errors.values()
        )
        or (
            all(by_family.values())
            and direction["load"]["lower"] <= direction["osr"]["upper"]
            and direction["load"]["upper"] > direction["osr"]["lower"]
        )
    )
    passed = bool(valid and not uncertain and all(gates.values()))
    mechanism["transfer"] = passed and mechanism["improved_explanation"] and pivotality["passed"]
    mechanism["channel_matched_bounds"] = _paired(rows, "direct_discriminative", "always")
    mechanism["specific_advantage"] = (
        mechanism["transfer"] and mechanism["channel_matched_bounds"]["lower"] > 0
    )
    bootstrap = _bootstrap(rows, independent)
    bootstrap["joint_superiority"] &= passed

    def grouped(key, levels):
        groups = {}
        for level in levels:
            subset = [r for r in campaigns if r[key] == level]
            groups[level] = dict(_summary(subset), policies=_policies(subset))
        return groups

    return dict(
        _summary(rows),
        status=(
            "invalid"
            if not valid
            else ("inconclusive" if uncertain or not support["adequate"] else "ok")
        ),
        passed=passed,
        passes=gates,
        policies=_policies(rows),
        campaigns=campaigns,
        support=support,
        enumeration_match=enumeration,
        numerical_parity=enumeration,
        expiry=expiry,
        prefix_invariant=prefix,
        pivotality=pivotality,
        mechanism=mechanism,
        bounds=bounds,
        initially_correct_bounds=nested,
        error_bounds=errors,
        coverage_delta=coverage,
        net_bounds=net,
        direction_bounds=direction,
        sham=sham,
        mean_net={("buy" if b else "skip"): _mean(sub, "D") - FEE for b, sub in by_choice.items()},
        directional_gain=_mean(by_family["load"], "D") - _mean(by_family["osr"], "D"),
        forecast_mae=_mean(
            [r for r in rows if r["predicted_benefit"] is not None],
            lambda r: abs(r["predicted_benefit"] - r["D"]),
        ),
        pilot=score_predictions(
            [r["pilot_p"] for r in rows],
            [r["pilot_target"] for r in rows],
            settings=[r["setting"] for r in rows],
            families=[r["family"] for r in rows],
        ),
        by_pilot={
            k: _summary([r for r in rows if r["stratum"] == k])
            for k in ("correct", "deferred", "incorrect", "missing")
        },
        by_setting=grouped("setting", sorted({r["setting"] for r in campaigns})),
        by_session=grouped("session", dict.fromkeys(r["session"] for r in campaigns)),
        by_family=grouped("family", (*PRIMARY, "null", "mixed")),
        leave_one_setting_out={
            s: _summary([r for r in rows if r["setting"] != s])
            for s in {r["setting"] for r in rows}
        },
        bootstrap=bootstrap,
    )


def run_track_w(experiments, *, independent_sessions: bool = False) -> dict:
    """Fit, calibrate and replay once, given custodian-ordered records.

    Complete campaign sums are descriptive in the presence of missing
    targets. The paired worst-case bounds use all scheduled requests.
    Population intervals require independently established session provenance.
    """
    if isinstance(experiments, dict):
        if experiments.get("status") == "unsupported":
            return experiments
        experiments = experiments["experiments"]
    audit = {}
    try:
        split, audit = _partition(experiments)
        if not all(split.values()):
            raise ValueError("Missing fit, calibration or score groups")
        with threadpool_limits(limits=1, user_api="blas"):
            settings, models = _fit(split["fit"])
            if any(g.setting not in settings for g in split["cal"] + split["test"]):
                raise ValueError("Setting absent from fit set")
            ledger = CommitmentLedger()
            cal = _replay(split["cal"], settings, models, ledger)
            library = _Calibration(cal, models["w0"].standardizer)
            campaigns = _replay(split["test"], settings, models, ledger, library)
    except (ValueError, TypeError, KeyError) as exc:
        return dict(status="unsupported", reason=str(exc), passed=False, partition=audit)
    report = _report(campaigns, library, independent_sessions)
    report.update(
        ledger=ledger,
        commitment_hash=ledger.head,
        partition=audit,
        settings=settings,
        training={name: m.report for name, m in models.items()},
        training_by_setting={
            s: dict(
                groups=sum(g.setting == s for g in split["fit"]),
                hatch=models[f"binary{i}"].report,
                w0=models["w0"].report["class_counts"][i],
                w1=models["w1"].report["class_counts"][i],
            )
            for i, s in enumerate(settings)
        },
        calibration=dict(
            n=len(cal),
            eligible=len(library.pilots),
            static_buy=library.static,
            policies=_policies(cal),
        ),
    )
    if not all(r["prefix_invariant"] for r in cal) or not ledger.verify():
        report.update(status="invalid", passed=False)
    return report


def run_ancillary_wt_changepoints(records) -> dict:
    """Invalidate first, then evaluate each pressure-only read.

    For descriptive latency only, flag a first difference over three prior
    RMS first differences. The logged intake changes never enter that
    detector. A missed change is censored at the next receipt or stream end.
    """
    rows = list(records)
    if not rows:
        return dict(status="unsupported", reason="No samples", passed=False)
    try:
        intake = [float(r["load_in"]) for r in rows]
        pressure = [
            float(r["pressure_downwind"]) - float(r.get("pressure_ambient", 0)) for r in rows
        ]
        if not np.isfinite(intake).all():
            raise ValueError("Missing intake boundary metadata")
    except (TypeError, KeyError, ValueError) as exc:
        return dict(status="unsupported", reason=str(exc), passed=False)
    alerts = []
    count = 0
    sum_squares = 0.0
    for i, delta in enumerate(np.diff(pressure), 1):
        if np.isfinite(delta):
            if count and abs(delta) > 3 * np.sqrt(sum_squares / count):
                alerts.append(i)
            count += 1
            sum_squares += delta**2
    receipts = []
    citations = []
    active = 0
    for i, value in enumerate(intake):
        if i and value != intake[i - 1]:
            receipts.append(dict(at=i, invalidates=active))
            active = None
        citations.append(active)
        if active is None and np.isfinite(pressure[i]):
            active = i  # newly grounded scope, usable only from the following read
    stale = 0
    delays = []
    starts = [r["at"] for r in receipts]
    for start, end in zip(starts, starts[1:] + [len(rows)]):
        stale += sum(v is not None and v < start for v in citations[start:end])
        delays.append(next((i - start for i in alerts if start <= i < end), None))
    return dict(
        status="ok" if receipts else "unsupported",
        receipts=receipts,
        citations=citations,
        cross_boundary_citations=stale,
        passed=bool(receipts) and stale == 0,
        detection_delays=delays,
        pressure_alerts=alerts,
    )
