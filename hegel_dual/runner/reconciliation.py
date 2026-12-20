"""Reconcile native adapter outputs with the charged canonical action tape."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from math import fsum, isfinite, log10
from pathlib import Path
from statistics import fmean, median

import numpy as np

from ..adapters import arena_a
from ..core.schema import canonical_json, canonical_semantic_hash as digest, exact, semantic


def _require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class _RawRow:
    index: int
    x: tuple[Decimal, ...]
    core: bool
    y: float


def _archive(groups, keys):
    """Share the frozen pins and partitions, never the adapter's parsed data or scorer."""
    _require(groups, "missing archive groups")
    hulls = next(iter(groups)).startswith("h_")
    name = "A1" if hulls else "A2"
    filename, pin = arena_a.SOURCES[name]
    data = (arena_a.ROOT / filename).read_bytes()
    _require(sha256(data).hexdigest() == pin, "archive SHA-256 mismatch")
    raw = defaultdict(list)
    for i, line in enumerate(data.decode("ascii").splitlines(), 1):
        if not line.strip():
            continue
        *xs, y = map(Decimal, line.split())
        core = xs[-1] <= Decimal("0.30") if hulls else xs[0] <= 6300 and xs[1] <= 10
        raw[tuple(xs[:-1] if hulls else xs[1:])].append(_RawRow(i, tuple(xs), core, float(y)))

    batch, raw_keys, calibration = {}, {}, []
    splits = defaultdict(list)
    for i, group in enumerate(sorted(raw)):
        key = f"h_{i:02}" if hulls else f"g_{i:03}"
        partition = i if hulls else str(group[1])
        for block, which in arena_a.SPLITS[name].items():
            if partition in which:
                splits[block].append(key)
                if block == "Cal":
                    calibration.extend(r.y for r in raw[group])
        if key in groups:
            batch[key] = raw[group]
            raw_keys[key] = tuple(map(str, group))
            _require(tuple(keys[key]) == raw_keys[key] and
                     [(r.index, r.x, r.core) for r in groups[key]] ==
                     [(r.index, r.x, r.core) for r in raw[group]], "group differs from raw archive")
    _require(list(groups) in [splits[b] for b in ("D1", "D2", "Eval")], "wrong archive partition")
    fallback = median(calibration)
    scale = fmean(abs(y - fallback) for y in calibration)
    _require(scale > 0 and isfinite(scale), "invalid raw calibration scale")
    return name, pin, batch, raw_keys, fallback, scale


def _design(name, mode, row):
    x = tuple(map(float, row.x))
    if name == "A1":
        fn = x[-1]
        base = (1, fn, fn * fn, *x[:-1])
        extra = (max(0.0, fn - 0.30) ** 3,)
    else:
        frequency, angle, chord, speed, thickness = x
        variables = (log10(frequency), chord, speed, thickness)
        base = (1, *variables, *(a * b for i, a in enumerate(variables) for b in variables[i:]))
        extra = (angle * variables[0], angle * thickness)
    return base + extra if mode == "extended" else base


def _evaluate(name, fit, row):
    return fsum(c * x for c, x in zip(fit["coefficients"], _design(name, fit["mode"], row), strict=True))


def _refit(name, batch, released, mode, context, index):
    rows = [r for k in released for r in batch[k]]
    _require(rows, "fit without released observations")
    matrix = [_design(name, mode, r) for r in rows]
    solution = np.linalg.lstsq(matrix, [r.y for r in rows], rcond=1e-12)[0]
    coefs = tuple(round(float(c), 12) for c in solution)
    if name == "A1":
        terms = ("1", "Fn", "Fn^2", "lcb", "cp", "l_disp", "b_d", "l_b")
        extra = ("max(0, Fn-0.30)^3",)
    else:
        variables = ("log10(freq)", "chord", "velocity", "thickness")
        terms = ("1", *variables, *(f"{a} * {b}" for i, a in enumerate(variables) for b in variables[i:]))
        extra = ("angle * log10(freq)", "angle * thickness")
    groups = tuple(released)
    fit = dict(mode=mode, groups=groups, trained_on=groups, coefficients=coefs,
               fit_id=digest((context, index, mode, groups, coefs)),
               basis=terms + extra if mode == "extended" else terms, rcond=1e-12, coefficient_digits=12)
    values = (_evaluate(name, fit, r) for rows in batch.values() for r in rows)
    fit["committed"] = all(isfinite(v) and (name != "A1" or v >= 0) for v in values)
    return fit


def _loss(batch, predictions, scale):
    means = {"core": {}, "challenge": {}}
    for key, rows in batch.items():
        for region, part in means.items():
            errors = [abs(p - r.y) / scale for r, p in zip(rows, predictions[key], strict=True)
                      if r.core == (region == "core")]
            if errors:
                part[key] = fmean(errors)
    core, challenge = (fmean(part.values()) for part in means.values())
    return dict(by_group=means, core=core, challenge=challenge, total=(core + challenge) / 2)


def audit_predictions(groups, keys, outcome, events, *, reward=None, counts=None):
    """Replay all commits, fits and the terminal score from the pinned bytes after closure."""
    name, pin, batch, raw_keys, fallback, scale = _archive(groups, keys)
    predictions, fits = outcome["predictions"], outcome["fits"]
    _require(batch.keys() == predictions.keys(), "missing committed predictions")
    _require(events and events[0].action.op == "OFFER_PRIOR", "missing prior offer")
    _require(events[-1].verdict in ("ABSTAIN_OR_STOP", "BUDGET_EXHAUSTED"), "incomplete episode")
    offer = events[0].action.claim_id
    formulas = {digest((name, f)): f for f in (1, 2, 3)}
    _require(offer == "NULL_PRIOR" or offer in formulas, "unknown prior offer")
    formula = formulas.get(offer)
    code = sha256(Path(arena_a.__file__).read_bytes()).hexdigest()
    bindings = dict(dataset_sha256=pin, sha256=pin, adapter_sha256=code, adapter_hash=code,
                    units="R_r" if name == "A1" else "dB",
                    contract="benchmark output nonnegativity" if name == "A1" else "software/dimensional compliance")
    context = digest((bindings, tuple(batch), offer if formula else None, fallback, scale))
    released, reconstructed = [], {}
    active, model, mode = None, "fallback", "base"
    completed = 0

    def predict(row):
        if active:
            return _evaluate(name, active, row)
        if model == "prior" or (model == "guarded" and row.core):
            if name == "A1":
                fn = row.x[-1]
                return float(100 * (Decimal("0.30") - fn if formula == 3 else fn * fn))
            return 0.0 if formula == 3 else 60 + 20 * log10(float(row.x[0]))
        return fallback

    def reconcile(key, phase):
        pred = predictions[key]
        trained = active["groups"] if active else ()
        _require(tuple(pred["trained_on"]) == trained and key not in trained,
                 "prediction training groups differ or include self")
        values = tuple(round(predict(r), 12) for r in batch[key])
        _require(tuple(pred["values"]) == values, "prediction values differ from raw reconstruction")
        expected = dict(model=model, fit_id=active["fit_id"] if active else None, trained_on=trained,
                        raw_group_key=raw_keys[key], phase=phase, context_digest=context, values=values)
        expected["commitment_digest"] = digest(expected)
        _require(canonical_json(pred) == canonical_json(expected), "prediction commitment or model mismatch")
        reconstructed[key] = values
        return expected

    for e in events:
        if e.verdict == "BUDGET_EXHAUSTED":
            continue
        if e.action.op == "REQUEST_PROBE":
            _require(len(released) < len(batch), "extra probe")
            key = tuple(batch)[len(released)]
            _require(e.charged == 2 and e.action.probe_slot == e.observation.probe_slot == digest(raw_keys[key]),
                     "probe order or charge mismatch")
            pred = reconcile(key, "probe")
            _require(e.observation.payload == digest((pred, tuple(r.y for r in batch[key]))),
                     "probe commitment or release mismatch")
            released.append(key)
        elif e.action.op == "ATTEMPT_CANDIDATE" and e.action.claim_id == "q0":
            if formula == 1 or (formula == 3 and name == "A2"):
                model = "prior"
        elif e.action.op == "RESTRICT_AND_REVERIFY":
            _require(e.verdict == "T_PLUS_CERT", "unverified guarded predictor")
            model = "guarded"
        elif e.action.op == "EXTEND_ONCE":
            mode = "extended"
        elif e.action.op == "ATTEMPT_CANDIDATE" and e.action.claim_id == "f":
            fit = _refit(name, batch, released, mode, context, completed)
            _require(completed < len(fits) and tuple(fits[completed]["coefficients"]) == fit["coefficients"]
                     and canonical_json(fits[completed]) == canonical_json(fit)
                     and e.observation.payload == digest(fit), "fit differs from raw reconstruction")
            completed += 1
            active = fit if fit["committed"] else None
            model = "fit" if active else "fallback"
    for key in tuple(batch)[len(released):]:
        reconcile(key, "terminal")
    rows = sum(map(len, reconstructed.values()))
    _require(rows == outcome["rows_scored"] and len(batch) == outcome["groups_scored"]
             and completed == len(fits), "unmatched group, row or fit")
    loss = _loss(batch, reconstructed, scale)
    # In-memory scores retain full precision. The signed wire format rounds each
    # component once, so both forms must agree exactly in their own precision.
    _require(outcome["loss"] in (loss, semantic(loss)), "loss differs from raw reconstruction")
    _require(outcome["reward"] == -outcome["loss"]["total"]
             and (reward is None or exact(reward) == exact(-loss["total"])), "episode return mismatch")
    if counts is not None:
        counts.update(prediction_rows_reconciled=rows, probe_commitments_reconciled=len(released),
                      terminal_commitments_reconciled=len(batch) - len(released),
                      fits_reconciled=completed, returns_reconciled=1)
    return rows


def audit_maps(checks, events):
    indices = [i for i, e in enumerate(events) if e.action.op == "REUSE_WITNESS" and e.charged]
    _require(indices == [r["event_index"] for r in checks], "unreserved or missing archive map check")
    for i, check in zip(indices, checks, strict=True):
        event = events[i]
        expected = "T_MINUS_C0" if check["entailment_checked"] else "TRANSPORT_REFUSED"
        _require(event.action.claim_id == check["target"] and event.action.guard_id == check["map_id"]
                 and event.charged == (1 if check["cached"] else 2)
                 and event.observation.payload == digest(check) and event.verdict == expected,
                 "archive map does not match the recorded decision")


def audit_compilations(checks, usage, events, costs):
    """One scoped proof compilation per paid native check, including failed maps."""
    indices = [i for i, e in enumerate(events)
               if e.action.op not in ("OFFER_PRIOR", "ABSTAIN_OR_STOP") and e.charged]
    _require(indices == [r["action_index"] for r in checks], "unreserved or missing Lean check")
    calls, compilations = Counter(), Counter()
    for i, item in zip(indices, checks, strict=True):
        event, cost, check = events[i], costs[i], item["check"]
        client = item["client"]
        _require(event.action == item["action"] and client == (event.action.claim_id or event.action.probe_slot)
                 and event.charged == cost["reserved"] and event.observation.payload == digest(check)
                 and item["compilations"] == cost["compilations"] == 1
                 and 0 < item["calls"] == check["requests"] == sum(check["breakdown"].values()),
                 "Lean compilation or meter differs from reservation")
        calls[client] += item["calls"]
        compilations[client] += item["compilations"]
    _require(sum(r["compilations"] for r in costs) == len(indices)
             and usage.keys() == calls.keys()
             and all(v["compilations"] == compilations[k]
                     and v["calls"] == calls[k] == sum(v["breakdown"].values())
                     for k, v in usage.items()), "unmatched Lean compilations or requests")
    return len(indices)
