"""Phase 2 §6. Custodian-only State V decoding and data-free capacity replay.

CellRecord is the boundary between the custodian and the evaluator. Registered
endpoints survive missing suffixes. Otherwise the observed span is identified.
Only the evaluator joins cell IDs, cycle IDs, predictions and adjudications.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .phase2_custodian import record_extracted_inputs, require_custodian_token

SOURCE_CELLS = tuple(f"25C{i:02}" for i in range(1, 5))
AMBIENT_CELLS = tuple(f"25C{i:02}" for i in range(5, 9))
HOT_CELLS = ("35C01", "35C02", "45C01", "45C02")
_CELLS = SOURCE_CELLS + AMBIENT_CELLS + HOT_CELLS
GRID_HZ = np.geomspace(0.1, 1000.0, 12)
GRID_HZ.setflags(write=False)
_OHMS = {"ohm": 1.0, "mohm": 1e-3, "Ω": 1.0, "mΩ": 1e-3}
_ARMS = ("no_update", "update", "persistence", "pooled_ridge_with_cycle")
_THRESHOLD = 0.90


@dataclass(frozen=True)
class Spectrum:
    """Signed imaginary impedance equals imaginary_sign times the stored column."""

    frequency_hz: Sequence[float]
    real: Sequence[float]
    imaginary: Sequence[float]
    unit: str = "ohm"
    imaginary_sign: int = 1


@dataclass(frozen=True)
class CellRecord:
    """Scheduled postconditioning cycle IDs, all capacities in a common unit.

    The scheduled endpoint can exceed the final recorded State V sweep.
    A registered end-of-life declaration takes precedence over final retention.
    """

    spectra: Mapping[int, Spectrum | None]
    capacities: Mapping[int, float | None]
    last_even_cycle: int
    first_odd_cycle: int = 1
    early_end_of_life: bool | None = None
    truncated: bool = False
    schedule_source: str = "registered"
    eol_source: str = field(init=False, default="registered")

    def __post_init__(self):
        if self.early_end_of_life is None:
            object.__setattr__(self, "eol_source", "final_retention")
            derived = cell_provenance(self)["early_end_of_life"]
            object.__setattr__(self, "early_end_of_life", derived)

    @property
    def visits(self):
        return range(self.first_odd_cycle + 1, self.last_even_cycle + 1, 2)


def cell_provenance(record):
    """Distinguish a measured threshold crossing from evidence of truncation."""
    first = record.first_odd_cycle
    ref = record.capacities.get(first)
    last = max((t for t, z in record.spectra.items() if z is not None), default=None)
    last_discharge = max((t for t, q in record.capacities.items() if q is not None), default=None)
    eol = final_retention = None
    if ref is not None and math.isfinite(ref) and ref > 0:
        final = record.capacities.get(last_discharge)
        if final is not None and math.isfinite(final) and final >= 0:
            final_retention = float(final) / float(ref)
        eol = min(
            (
                t
                for t, q in record.capacities.items()
                if t > first and q is not None and 0 <= q and float(q) / float(ref) < 0.8
            ),
            default=None,
        )
    truncated = (
        record.truncated
        or last is None
        or last < record.last_even_cycle
        or last_discharge is None
        or last_discharge < record.last_even_cycle + 1
    )
    return {
        "first_odd_cycle": first,
        "schedule_source": record.schedule_source,
        "last_even_cycle": record.last_even_cycle,
        "observed_last_even_cycle": last,
        "last_discharge_cycle": last_discharge,
        "scheduled_last_even_cycle": record.last_even_cycle,
        "first_eol_cycle": eol,
        "final_retention": final_retention,
        "eol_source": record.eol_source,
        "eol_retention_threshold": 0.8,
        "truncated": truncated,
        "early_end_of_life": (
            record.early_end_of_life
            if record.eol_source == "registered"
            else final_retention is not None and final_retention < 0.8
        ),
    }


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _unsupported(error):
    return {"status": "unsupported", "diagnostics": [str(error)]}


def _check_schedule(cell, record):
    q, end = record.first_odd_cycle, record.last_even_cycle
    _require(type(q) is int and q in (1, 31), f"{cell}: ambiguous post-30 reset")
    _require(type(end) is int and end % 2 == 0 and end > q, f"{cell}: bad scheduled end {end}")
    _require(type(record.early_end_of_life) is bool, f"{cell}: ambiguous early end of life")
    _require(type(record.truncated) is bool, f"{cell}: ambiguous truncation")
    for channel, data, ids in (
        ("EIS", record.spectra, record.visits),
        ("discharge", record.capacities, range(q, end + 2, 2)),
    ):
        for t in data:
            _require(type(t) is int and t in ids, f"{cell}: unscheduled {channel} cycle {t}")
    ref = record.capacities.get(q)
    _require(
        ref is not None and math.isfinite(ref) and ref > 0, f"{cell}: missing/invalid Q0 cycle {q}"
    )
    return float(ref)


def _registered_schedule(cell, metadata):
    """Reconcile both accepted declarations before considering any observations."""
    first = 1 if metadata["cycle_ids_reset"] else 31
    layout = metadata.get("cells", {}).get(cell, {})
    endpoints = metadata.get("scheduled_last_even_cycle", {})
    _require(isinstance(layout, Mapping), f"{cell}: ambiguous cell metadata")
    end = None
    for fields, key in ((layout, "last_even_cycle"), (endpoints, cell)):
        if key in fields:
            t = fields[key]
            _require(type(t) is int and t > first and t % 2 == 0, f"{cell}: bad scheduled end")
            _require(end is None or t == end, f"{cell}: conflicting scheduled ends")
            end = t
    for key in ("early_end_of_life", "truncated"):
        _require(key not in layout or type(layout[key]) is bool, f"{cell}: ambiguous {key}")
    if layout.get("truncated") is True and end is None:
        raise ValueError(f"{cell}: truncated cell requires registered last_even_cycle")
    return end, layout.get("early_end_of_life"), layout.get("truncated", False)


def _scheduled_record(cell, spectra, capacities, metadata):
    end, early, truncated = _registered_schedule(cell, metadata)
    first = 1 if metadata["cycle_ids_reset"] else 31
    last_sweep = max(spectra, default=first - 1)
    last_discharge = max(capacities, default=first)
    source = "registered"
    if end is None:
        source = "observed_archive_span"
        end = max(last_sweep, last_discharge - 1)
    truncated = truncated or last_sweep < end or last_discharge < end + 1
    record = CellRecord(spectra, capacities, end, first, early, truncated, source)
    _check_schedule(cell, record)
    return record


def _layout(metadata):
    """Require the signed data dictionary. Never infer semantics from a series."""
    _require(
        isinstance(metadata.get("provenance"), str) and metadata["provenance"].strip(),
        "missing contemporaneous protocol/metadata provenance",
    )
    _require(metadata.get("state") == "V", "State V not established")
    _require(
        metadata.get("conditioning_cycles") == 30 and type(metadata.get("cycle_ids_reset")) is bool,
        "30-cycle conditioning/reset not established",
    )
    _require(
        metadata.get("frequency_unit") == "Hz" and metadata.get("impedance_unit") in _OHMS,
        "frequency or impedance unit unsupported",
    )
    _require(metadata.get("capacity_unit") in ("mAh", "Ah"), "capacity unit unsupported")
    _require(
        type(metadata.get("imaginary_sign")) is int and metadata["imaginary_sign"] in (1, -1),
        "ambiguous imaginary sign",
    )
    terminal = metadata.get("discharge_definition") == "terminal_discharge_capacity"
    _require(
        terminal or metadata.get("discharge_definition") == "odd_cycle_discharge_capacity",
        "ambiguous discharge definition",
    )
    if terminal:
        _require(
            isinstance(metadata.get("discharge_step"), str) and metadata["discharge_step"].strip(),
            "missing terminal discharge step",
        )
    for key, fields in (
        ("eis_columns", {"cycle", "frequency", "real", "imaginary"}),
        ("capacity_columns", {"cycle", "discharge"} | ({"step", "time"} if terminal else set())),
    ):
        names = metadata.get(key, {})
        _require(
            set(names) == fields
            and all(isinstance(v, str) and v for v in names.values())
            and len(set(names.values())) == len(fields),
            f"ambiguous {key}",
        )
    cells = metadata["cells"]
    _require(
        set(cells) == set(_CELLS),
        f"cell IDs differ from schedule: {sorted(set(cells) ^ set(_CELLS))}",
    )
    for key in ("eis_member", "capacity_member"):
        paths = [cells[c][key] for c in _CELLS]
        _require(
            all(isinstance(p, str) and p for p in paths) and len(set(paths)) == len(_CELLS),
            f"missing or non-unique {key}",
        )
    return cells


def _table(members, member, columns, delimiter, first_cycle):
    reader = csv.DictReader(
        io.StringIO(members[member].decode("utf-8-sig")), delimiter=delimiter, strict=True
    )
    headers = reader.fieldnames or []
    _require(
        len(headers) == len(set(headers)) and set(columns.values()) <= set(headers),
        f"{member}: ambiguous or missing header {list(columns.values())}",
    )
    previous = -1
    for row in reader:
        where = f"{member} line {reader.line_num}"
        _require(None not in row and None not in row.values(), f"{where}: malformed row")
        values = {field: row[key].strip() for field, key in columns.items()}
        cycle = float(values["cycle"])
        _require(cycle.is_integer() and cycle >= previous, f"{where}: ambiguous cycle chronology")
        previous = int(cycle)
        if previous < first_cycle and first_cycle == 31 and previous >= 1:
            continue  # Conditioning rows with explicitly unreset IDs.
        yield previous, values, where


def _number(value):
    return float(value) if value else math.nan


def _decode_cell(eis_members, cap_members, md, cell):
    layout = md["cells"][cell]
    first = 1 if md["cycle_ids_reset"] else 31
    delimiter = md.get("delimiter", "\t")
    samples = defaultdict(list)
    for cycle, row, where in _table(
        eis_members, layout["eis_member"], md["eis_columns"], delimiter, first
    ):
        _require(cycle > first and cycle % 2 == 0, f"{where}: unexpected EIS cycle {cycle}")
        samples[cycle].append(tuple(_number(row[k]) for k in ("frequency", "real", "imaginary")))
    spectra = {
        t: Spectrum(*zip(*triples), md["impedance_unit"], md["imaginary_sign"])
        for t, triples in samples.items()
    }

    capacities, last_time, ended = {}, {}, set()
    for cycle, row, where in _table(
        cap_members, layout["capacity_member"], md["capacity_columns"], delimiter, first
    ):
        _require(cycle >= first and cycle % 2 == 1, f"{where}: unexpected capacity cycle {cycle}")
        if "step" in row:
            timestamp = float(row["time"])
            _require(
                math.isfinite(timestamp) and timestamp > last_time.get(cycle, -math.inf),
                f"{where}: non-unique or reversed discharge time",
            )
            last_time[cycle] = timestamp
            if row["step"] != md["discharge_step"]:
                if cycle in capacities:
                    ended.add(cycle)
                continue
            _require(cycle not in ended, f"{where}: multiple discharge legs in cycle {cycle}")
        else:
            _require(cycle not in capacities, f"{where}: duplicate discharge cycle {cycle}")
        capacities[cycle] = _number(row["discharge"])
    return _scheduled_record(cell, spectra, capacities, md)


_SCHEMA_ERRORS = (ValueError, KeyError, TypeError, AttributeError, OverflowError, csv.Error)


def parse_cambridge_records(eis_members, cap_members, metadata):
    """Pure decoder of explicitly mapped, header-bearing Zhang State V tables.

    Metadata supplies provenance, state, conditioning_cycles, cycle_ids_reset,
    frequency_unit, impedance_unit, imaginary_sign, capacity_unit, delimiter
    (default tab), exact eis_columns (cycle/frequency/real/imaginary) and
    capacity_columns (cycle/discharge). Each cells[id] supplies eis_member,
    capacity_member and optionally last_even_cycle and early_end_of_life. The registered
    discharge_definition must specify odd_cycle_discharge_capacity (one row)
    or terminal_discharge_capacity (cumulative, requiring step/time columns
    and discharge_step). Never infer a discharge endpoint by taking a maximum.
    """
    try:
        _layout(metadata)
        records = {}
        for cell in _CELLS:
            records[cell] = _decode_cell(eis_members, cap_members, metadata, cell)
    except _SCHEMA_ERRORS as exc:
        return _unsupported(f"Cambridge schema: {exc}")
    return {"status": "ok", "cell_records": records, "diagnostics": []}


def load_cambridge_state_v_records(eis_zip_path, cap_zip_path, *, authorized_custodian_token=None):
    """Only the authorized custodian may open the pinned input streams."""
    token = authorized_custodian_token
    metadata = require_custodian_token(token, eis_zip_path, cap_zip_path)
    hashes, eis, cap = {}, {}, {}
    try:
        cells = _layout(metadata)
        for path, key, dest in (
            (eis_zip_path, "eis_member", eis),
            (cap_zip_path, "capacity_member", cap),
        ):
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                for cell in _CELLS:
                    name = cells[cell][key]
                    _require(names.count(name) == 1, f"{cell}: absent or ambiguous member {name}")
                    dest[name] = archive.read(name)
                    hashes[f"{Path(path).name}/{name}"] = hashlib.sha256(dest[name]).hexdigest()
    except _SCHEMA_ERRORS + (OSError, zipfile.BadZipFile) as exc:
        return _unsupported(f"Cambridge archive: {exc}")
    finally:
        if hashes:
            record_extracted_inputs(token, hashes)
    return parse_cambridge_records(eis, cap, metadata)


def _check_units(spectrum: Spectrum):
    _require(
        spectrum.unit in _OHMS
        and type(spectrum.imaginary_sign) is int
        and spectrum.imaginary_sign in (-1, 1),
        "unknown impedance unit/sign",
    )


def interpolate_spectrum(spectrum: Spectrum) -> np.ndarray:
    """Average repeated frequencies first, then interpolate complex ohms in log f."""
    _check_units(spectrum)
    f, real, imag = (
        np.asarray(a, dtype=float)
        for a in (spectrum.frequency_hz, spectrum.real, spectrum.imaginary)
    )
    _require(f.ndim == 1 and f.size and f.shape == real.shape == imag.shape, "incomplete spectrum")
    _require(np.all(f > 0) and np.isfinite((f, real, imag)).all(), "invalid frequency or impedance")
    freq, inv, counts = np.unique(f, return_inverse=True, return_counts=True)
    _require(freq[0] <= GRID_HZ[0] and freq[-1] >= GRID_HZ[-1], "out-of-range spectrum")

    def component(values):
        mean = np.bincount(inv, weights=values) / counts
        return np.interp(np.log(GRID_HZ), np.log(freq), mean)

    z = (component(real) + 1j * spectrum.imaginary_sign * component(imag)) * _OHMS[spectrum.unit]
    _require(np.isfinite(z).all(), "nonfinite interpolated spectrum")
    return z


def _features(record, cycle, cell, diagnostics):
    spectrum = record.spectra.get(cycle)
    if spectrum is not None:
        _check_units(spectrum)  # Unknown semantics invalidate the comparison.
    try:
        _require(spectrum is not None, "absent spectrum")
        with np.errstate(over="raise", invalid="raise"):
            z = interpolate_spectrum(spectrum)
    except (FloatingPointError, ValueError) as exc:
        diagnostics.append(f"{cell} cycle {cycle}: {exc}")
        return None
    return np.r_[z.real, z.imag]


def _target(record, cycle, q0, cell, diagnostics):
    value = record.capacities.get(cycle + 1)
    if value is None or not math.isfinite(value) or value < 0:
        diagnostics.append(f"{cell} cycle {cycle + 1}: missing or invalid discharge capacity")
        return None
    return float(value) / q0


@dataclass(frozen=True)
class _Ridge:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    intercept: float

    def predict(self, features):
        if features is None:
            return None
        x = (features - self.center) / self.scale
        return float(self.intercept + x @ self.beta)

    def parameters(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(self).items()}


def _fit(source, width=24):
    x, y, weights = zip(
        *(
            (features[:width], target, 1 / (len(source) * len(pairs)))
            for pairs in source.values()
            for features, target in pairs
        )
    )
    x, y, w = map(np.asarray, (x, y, weights))
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[np.ptp(x, axis=0) == 0] = 1.0
    z = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = 0.01 * np.eye(width + 1)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve((z.T * w) @ z + penalty, (z.T * w) @ y)
    return _Ridge(center, scale, coefficients[1:], float(coefficients[0]))


def _train(records, diagnostics):
    source = {}
    for cell in SOURCE_CELLS:
        record = records[cell]
        q0 = _check_schedule(cell, record)
        pairs = []
        for t in record.visits:
            x = _features(record, t, cell, diagnostics)
            y = _target(record, t, q0, cell, diagnostics)
            if x is not None and y is not None:
                pairs.append((np.r_[x, t - record.first_odd_cycle], y))
        _require(pairs, f"{cell}: no source training pairs")
        source[cell] = pairs

    residuals = []
    for held in SOURCE_CELLS:
        fit = _fit({cell: pairs for cell, pairs in source.items() if cell != held})
        residuals.extend(abs(y - fit.predict(x[:24])) for x, y in source[held])
    radius = float(np.quantile(residuals, 0.75, method="higher"))
    return (
        _fit(source),
        _fit(source, 25),
        radius,
        {c: len(pairs) for c, pairs in source.items()},
        residuals,
    )


def _action(value, radius):
    if value is not None:
        if value - radius > _THRESHOLD:
            return "accept"
        if value + radius < _THRESHOLD:
            return "reject"
    return "defer"


def _loss(action, positive):
    return 0.25 if action == "defer" else float((action == "accept") != positive)


def _error(value, target):
    return 1.0 if value is None else abs(target - value)


def _gain(predictions, target, baseline="no_update"):
    return 100 * (
        min(1, _error(predictions[baseline], target))
        - min(1, _error(predictions["update"], target))
    )


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _predict(fit, pooled, x, pilot, *, elapsed_cycle, is_pilot):
    base = fit.predict(x)
    update = persistence = base
    if pilot is not None:
        f0, y0 = pilot
        update = None if base is None else base + (y0 - f0)
        persistence = y0
    challenger = base if is_pilot or x is None else pooled.predict(np.r_[x, elapsed_cycle])
    return {
        "no_update": base,
        "update": update,
        "persistence": persistence,
        "pooled_ridge_with_cycle": challenger,
    }


def _verify_prefix(rows, fit, pooled, radius):
    """Replay from only the current grid and the last prior pilot disclosure."""
    pilot = None
    for index, row in enumerate(rows):
        if index % 5 == 0:
            pilot = None
        x = row["features"]
        expected = _predict(
            fit,
            pooled,
            None if x is None else np.asarray(x),
            pilot,
            elapsed_cycle=2 * index + 1,
            is_pilot=index % 5 == 0,
        )
        if expected != row["predictions"] or row["actions"] != {
            a: _action(pred, radius) for a, pred in expected.items()
        }:
            raise AssertionError("Track C chronological prefix check failed")
        if index % 5 == 0 and expected["no_update"] is not None and row["y"] is not None:
            pilot = (expected["no_update"], row["y"])


def _replay_cell(cell, record, fit, pooled, radius, model_hash, diagnostics, events):
    q0 = _check_schedule(cell, record)
    rows, pilot, previous = [], None, model_hash
    for index, cycle in enumerate(record.visits):
        block, lag = divmod(index, 5)
        scope = {"track": "C", "scope": cell, "epoch": block}
        if lag == 0:
            pilot = None
        x = _features(record, cycle, cell, diagnostics)
        if x is not None:
            events.append(dict(scope, event="predict", input_id=f"{cell}/{cycle}"))
        if pilot is not None:
            # Persistence still reads the disclosed target on a missing spectrum.
            events.append(dict(scope, event="read", uses_correction=x is not None))
        predictions = _predict(
            fit, pooled, x, pilot, elapsed_cycle=cycle - record.first_odd_cycle, is_pilot=lag == 0
        )
        actions = {arm: _action(pred, radius) for arm, pred in predictions.items()}
        # No probability model, explanation posterior or buy forecast is fit in C.
        commitment = {
            "cell": cell,
            "cycle": cycle,
            "first_odd_cycle": record.first_odd_cycle,
            "last_even_cycle": record.last_even_cycle,
            "block": block,
            "lag": lag,
            "features": None if x is None else x.tolist(),
            "predictions": predictions,
            "actions": actions,
            "model_sha256": model_hash,
            "probabilities": {a: 0.5 if p is None else None for a, p in predictions.items()},
            "explanation_distribution": None,
            "predicted_benefit": None,
            "access_attempted": lag == 0,
            "expires_after_cycle": cycle + 2 * (4 - lag),
            "previous_sha256": previous,
        }
        previous = _digest(commitment)
        rows.append(dict(commitment, commitment_sha256=previous))
        events.append(
            dict(
                scope,
                event="issue",
                receipt_id=previous,
                action=actions["update"],
                issued_action=actions["update"],
                commitment=commitment,
            )
        )
        # All predictions, including both challengers, are frozen before this lookup.
        y = _target(record, cycle, q0, cell, diagnostics)
        losses = {
            a: None if y is None else _loss(action, y >= _THRESHOLD)
            for a, action in actions.items()
        }
        if lag == 0:
            pilot_correct = None if y is None else losses["no_update"] == 0
            if y is not None:
                events.append(dict(scope, event="invalidate", receipt_id=previous, retention=y))
            if y is not None and predictions["no_update"] is not None:
                pilot = (predictions["no_update"], y)
                events.append(dict(scope, event="update", correction=y - pilot[0]))
            else:
                diagnostics.append(
                    f"{cell} block {block}: pilot anchor unavailable, access attempted"
                )
        rows[-1].update(
            y=y,
            losses=losses,
            pilot_correct=pilot_correct,
            absolute_errors={
                a: None if y is None else _error(p, y) for a, p in predictions.items()
            },
            anchor_available=pilot is not None,
            gain_pp=None if y is None else _gain(predictions, y),
        )
        if lag == 4 or cycle == record.last_even_cycle:
            events.append(dict(scope, event="expire"))
    _verify_prefix(rows, fit, pooled, radius)
    return rows


def _mean(values):
    values = list(values)
    if not values or None in values:
        return None
    return math.fsum(values) / len(values)


def _bounds(rows, *, binary=False, baseline="no_update"):
    """Sharp paired bounds keeping both branches on the same missing target."""
    low, high = [], []
    for row in rows:
        if binary:
            actions = row["actions"]
            targets = [False, True] if row["y"] is None else [row["y"] >= _THRESHOLD]
            contrasts = [_loss(actions[baseline], y) - _loss(actions["update"], y) for y in targets]
        elif row["y"] is not None:
            contrasts = [_gain(row["predictions"], row["y"], baseline)]
        else:
            # For y >= 0 the difference of two capped absolute errors is
            # piecewise linear, flat beyond the last kink. No upper cap on y.
            predictions = row["predictions"]
            knots = {0.0}
            for arm in (baseline, "update"):
                p = predictions[arm]
                if p is not None:
                    knots.update(max(0.0, p + delta) for delta in (-1, 0, 1))
            contrasts = [_gain(predictions, y, baseline) for y in knots]
        low.append(min(contrasts))
        high.append(max(contrasts))
    return {"lower": _mean(low), "upper": _mean(high)}


def _branch_metrics(rows):
    observed = [r for r in rows if r["y"] is not None]
    decided = {a: [r for r in observed if r["actions"][a] != "defer"] for a in _ARMS}
    common = min(map(len, decided.values()))
    metrics = {}
    for arm in _ARMS:
        fa = sum(r["actions"][arm] == "accept" and r["y"] < _THRESHOLD for r in observed)
        fr = sum(r["actions"][arm] == "reject" and r["y"] >= _THRESHOLD for r in observed)
        low = sum(r["y"] < _THRESHOLD for r in observed)
        ranked = sorted(decided[arm], key=lambda r: -abs(r["predictions"][arm] - _THRESHOLD))
        metrics[arm] = {
            "scheduled": len(rows),
            "adjudicable": len(observed),
            "decided": len(ranked),
            "coverage": _mean(r["actions"][arm] != "defer" for r in observed),
            "scheduled_coverage": _mean(r["actions"][arm] != "defer" for r in rows),
            "success": _mean(r["losses"][arm] == 0 for r in observed),
            "false_acceptance": fa,
            "false_rejection": fr,
            "negative_targets": low,
            "false_acceptance_rate": fa / low if low else None,
            "matched_decisions": common,
            "risk_at_matched_coverage": _mean(r["losses"][arm] for r in ranked[:common]),
            "action_loss": _mean(r["losses"][arm] for r in observed),
            "capped_mae": _mean(min(1, r["absolute_errors"][arm]) for r in observed),
            "uncapped_mae": _mean(r["absolute_errors"][arm] for r in observed),
            "missing_predictions": sum(r["predictions"][arm] is None for r in rows),
            "brier": None,  # Interval rule has no predictive probability.
        }
    return metrics


def _carryover(blocks):
    correct = [b for b in blocks if b[0]["pilot_correct"]]
    adjudicated = [b for b in correct if all(r["y"] is not None for r in b[1:])]
    fractions = {
        arm: _mean(any(r["losses"][arm] == 1 for r in b[1:]) for b in adjudicated)
        for arm in ("update", "no_update")
    }
    return dict(
        fractions,
        correct_pilots=len(correct),
        adjudicated=len(adjudicated),
        paired_excess=fractions["update"] - fractions["no_update"] if adjudicated else None,
    )


def _summarize(cell, rows, diagnostics):
    count, tail = divmod(len(rows), 5)
    blocks = [rows[i : i + 5] for i in range(0, 5 * count, 5)]
    complete = 0
    for i, block in enumerate(blocks):
        if all(r["y"] is not None and r["features"] is not None for r in block):
            complete += 1
        else:
            diagnostics.append(f"{cell} block {i}: incomplete observations")
    if tail:
        diagnostics.append(f"{cell} block {count}: incomplete final block ({tail}/5 visits)")
    later = [r for b in blocks for r in b[1:]]
    scored = [r for r in later if r["y"] is not None]
    correct = [r for r in scored if r["pilot_correct"]]
    return {
        "complete_blocks": complete,
        "scheduled_blocks": count,
        "short_tail": tail,
        "attempted_accesses": count + int(tail > 0),
        "gain_pp": _mean(r["gain_pp"] for r in scored),
        "initially_correct_pp": _mean(r["gain_pp"] for r in correct),
        "initially_correct_branches": _branch_metrics(correct),
        "persistence_contrast_pp": _mean(
            _gain(r["predictions"], r["y"], "persistence") for r in scored
        ),
        "persistence_bounds_pp": _bounds(later, baseline="persistence"),
        "by_lag_pp": {
            str(j): _mean(r["gain_pp"] for r in scored if r["lag"] == j) for j in range(1, 5)
        },
        "sign_reversals": sum(
            (r["predictions"]["no_update"] - r["y"]) * (r["predictions"]["update"] - r["y"]) < 0
            for r in scored
            if r["predictions"]["no_update"] is not None
        ),
        "decision_reversals": sum(
            {r["actions"]["no_update"], r["actions"]["update"]} == {"accept", "reject"}
            for r in scored
        ),
        "correct_pilot_carryover": _carryover(blocks),
        "missing_target_bounds_pp": _bounds(later),
        "missing_target_loss_bounds": _bounds(later, binary=True),
        "branches": _branch_metrics(later),
        "one_step_branches": _branch_metrics(rows),
    }


def _aggregate(cells):
    def average(field, ids=HOT_CELLS):
        return _mean(cells[c][field] for c in ids)

    def bounds(field, ids=HOT_CELLS):
        return {side: _mean(cells[c][field][side] for c in ids) for side in ("lower", "upper")}

    def branch_summary(ids):
        # Preserve equal cell weights on rates, and absolute denominators on counts.
        rates = (
            "coverage",
            "scheduled_coverage",
            "action_loss",
            "uncapped_mae",
            "capped_mae",
            "success",
            "false_acceptance_rate",
            "risk_at_matched_coverage",
        )
        counts = (
            "scheduled",
            "adjudicable",
            "decided",
            "false_acceptance",
            "false_rejection",
            "negative_targets",
            "missing_predictions",
        )
        result = {}
        for arm in _ARMS:
            rows = [cells[c]["branches"][arm] for c in ids]
            result[arm] = {
                **{f: _mean(r[f] for r in rows) for f in rates},
                **{f: sum(r[f] for r in rows) for f in counts},
            }
        return result

    groups = {"35C": HOT_CELLS[:2], "45C": HOT_CELLS[2:]}
    primary = average("gain_pp")
    temperatures = {k: average("gain_pp", ids) for k, ids in groups.items()}
    temperature_bounds = {k: bounds("missing_target_bounds_pp", ids) for k, ids in groups.items()}
    gain_bounds = bounds("missing_target_bounds_pp")
    loss_bounds = bounds("missing_target_loss_bounds")
    persistence = average("persistence_contrast_pp")
    persistence_bounds = bounds("persistence_bounds_pp")
    carryovers = [cells[cell]["correct_pilot_carryover"] for cell in HOT_CELLS]
    n = sum(v["adjudicated"] for v in carryovers)
    carry = {"correct_pilots": sum(v["correct_pilots"] for v in carryovers), "adjudicated": n}
    for field in ("no_update", "update", "paired_excess"):
        carry[field] = (
            math.fsum(v[field] * v["adjudicated"] for v in carryovers if v["adjudicated"]) / n
            if n
            else None
        )
    supported = all(cells[c]["complete_blocks"] >= 2 for c in HOT_CELLS + AMBIENT_CELLS)
    if not supported:
        status = "insufficient_support"
    elif primary < 1 or min(temperatures.values()) <= 0:
        status = "fail"
    elif gain_bounds["lower"] < 1 or any(b["lower"] <= 0 for b in temperature_bounds.values()):
        status = "inconclusive"
    else:
        status = "pass"
    return {
        "status": status,
        "passed": status == "pass",
        "primary_pp": primary,
        "temperature_pp": temperatures,
        "temperature_bounds_pp": temperature_bounds,
        "ambient_pp": average("gain_pp", AMBIENT_CELLS),
        "branches": branch_summary(HOT_CELLS),
        "ambient_branches": branch_summary(AMBIENT_CELLS),
        "ambient_support": all(cells[c]["complete_blocks"] >= 2 for c in AMBIENT_CELLS),
        "initially_correct_pp": average("initially_correct_pp"),
        "correct_pilot_carryover": carry,
        "sign_reversals": sum(cells[c]["sign_reversals"] for c in HOT_CELLS),
        "by_lag_pp": {
            str(j): _mean(cells[c]["by_lag_pp"][str(j)] for c in HOT_CELLS) for j in range(1, 5)
        },
        "persistence_contrast_pp": persistence,
        "persistence_bounds_pp": persistence_bounds,
        "beats_persistence": (
            None
            if not supported or persistence is None
            else persistence > 0 and persistence_bounds["lower"] > 0
        ),
        "missing_target_bounds_pp": gain_bounds,
        "missing_target_loss_bounds": loss_bounds,
        "action_loss_sign_uncertain": loss_bounds["lower"] is None
        or loss_bounds["lower"] <= 0 <= loss_bounds["upper"],
        "leave_one_hot_cell_out_pp": {
            c: average("gain_pp", [other for other in HOT_CELLS if other != c]) for c in HOT_CELLS
        },
    }


def run_track_c(cell_records: Mapping[str, CellRecord]):
    """Fit on the four sources, then replay each scored trajectory independently.

    Each complete scheduled group contributes four future requests. Missing
    predictions count as one. Missing adjudications have paired bounds. Short
    tails remain in the one-step record. The pass flag concerns capped MAE only.
    """
    diagnostics, events, rows, cells = [], [], [], {}
    try:
        _require(set(cell_records) == set(_CELLS), "expected the twelve prespecified cells")
        fit, pooled, radius, support, residuals = _train(
            {cell: cell_records[cell] for cell in SOURCE_CELLS}, diagnostics
        )
        model = {
            "base": fit.parameters(),
            "pooled_ridge_with_cycle": pooled.parameters(),
            "radius": radius,
            "threshold": _THRESHOLD,
        }
        model_hash = _digest(model)
        provenance = {}
        for cell in _CELLS:
            record = cell_records[cell]
            if cell not in SOURCE_CELLS:
                trajectory = _replay_cell(
                    cell, record, fit, pooled, radius, model_hash, diagnostics, events
                )
                rows.extend(trajectory)
                cells[cell] = _summarize(cell, trajectory, diagnostics)
            info = provenance[cell] = cell_provenance(record)
            if cell in cells:
                cells[cell].update(info)
            if info["early_end_of_life"]:
                diagnostics.append(
                    f"{cell}: early end of life ({info['eol_source']}), "
                    f"first cycle below 80% {info['first_eol_cycle']}, "
                    f"last observed even cycle {info['observed_last_even_cycle']}, "
                    f"truncated={info['truncated']}"
                )
    except _SCHEMA_ERRORS + (np.linalg.LinAlgError,) as exc:
        return {"status": "unsupported", "passed": False, "diagnostics": [str(exc), *diagnostics]}
    return {
        **_aggregate(cells),
        "cells": cells,
        "cell_provenance": provenance,
        "rows": rows,
        "native_events": events,
        "diagnostics": diagnostics,
        "source_support": support,
        "model": model,
        "radius": radius,
        "held_out_residuals": residuals,
        "prefix_verified": True,
    }
