"""Private Stage 1 optical evaluation. No device or acquisition interface."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
from math import fsum
from pathlib import Path
from statistics import fmean, median

from hegel_machine.track_b import bridge_eval as frozen, bridge_replay
from hegel_machine.track_b.bridge_b255 import (
    canonical, finite, groups, loss, require, strictly_below,
)
from .spec import (
    C3_L2_CSV_BYTES, C3_L2_CSV_SHA256, GAMMA, IR1_REF, M2_WINDOW, S1_CONFIG, SUPPORT,
    V3_HOLDS, V3_REQUEST_HARD_CAP_S, VIS1_REF, public_trace_v3, v3_l1_plan,
    v3_l2_plan, validate_v3_request,
)

_PRIMARY = "M2_roll16"
_REFERENCE = (VIS1_REF, IR1_REF)
_ILLUMINATED_ECHO = dict(S1_CONFIG, red=0, green=0, blue=255)
_MATCHED = ("-37.3500", "+0.0000", "+37.3500")
_CHECKED = (*_MATCHED, "-50.7375", "+50.7375")
_INVALID = (IndexError, KeyError, TypeError, ValueError, OverflowError)


def verify_c3_v2_reference(c3_l2_csv_path: Path) -> dict:
    """Derive both reference gains from the complete pinned C3 acquisition."""
    path = Path(c3_l2_csv_path)
    require(not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file(),
            "invalid C3 reference path")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(len(raw) == C3_L2_CSV_BYTES and sha == C3_L2_CSV_SHA256, "C3 reference bytes changed")
    data = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    lit = [r for r in data if tuple(float(r[c]) for c in ("red", "green", "blue")) == (0, 0, 255)]
    require(len(lit) == 68 and all(float(r[k]) == v for r in lit for k, v in S1_CONFIG.items()),
            "C3 emitter or S1 configuration changed")
    vis, ir = (median(float(r[k]) for r in lit) for k in ("vis_1", "ir_1"))
    require((vis, ir) == _REFERENCE, "C3 reference medians changed")
    return dict(rows=len(lit), med_vis1=vis, med_ir1=ir, sha256=sha, bytes=len(raw))


def _valid_pair(vis, ir):
    return finite(vis) and finite(ir) and 1 < vis < .95 * 65535 and 13 < ir < .95 * 65535


def _upstream(row):
    require(all(finite(row.get(k)) and row[k] == v for k, v in _ILLUMINATED_ECHO.items()),
            "invalid emitter or S1 echo")
    vis, ir = row.get("vis_1"), row.get("ir_1")
    require(_valid_pair(vis, ir), "invalid S1 reading")
    return float(vis), float(ir)


@dataclass(frozen=True, slots=True)
class M2WindowState:
    """Immutable state for one session, containing no downstream observations."""

    pairs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        require(type(self.pairs) is tuple and len(self.pairs) <= M2_WINDOW
                and all(type(p) is tuple and len(p) == 2 and _valid_pair(*p) for p in self.pairs),
                "invalid S1 history")

    def push(self, row):
        return M2WindowState((self.pairs + (_upstream(row),))[-M2_WINDOW:])

    @property
    def medians(self):
        require(self.pairs, "empty S1 history")
        vis, ir = zip(*self.pairs, strict=True)
        return median(vis), median(ir)


def _illuminated(rows):
    for row in rows:
        if row["label"] != "blank":
            yield row


def _prediction(row, knots, gains):
    # Construct the input by inclusion. In particular, never copy the outcome.
    branch = frozen._branch(row)
    raw = row.get("ir_3")
    lo, hi = SUPPORT[branch]
    if not finite(raw) or not lo <= raw <= hi:
        return branch, None
    vis, ir = gains
    u = raw * IR1_REF / ir
    if not finite(u) or not lo <= u <= hi:
        return branch, None
    private = dict(angle_1_digital=row["angle_1_digital"], angle_2_digital=row["angle_2_digital"], ir_3=u)
    return branch, frozen.predict(private, knots) * vis / VIS1_REF


def predict_m2_sequence(rows, knots, state=M2WindowState()):
    """Return a frozen prediction per lit frame and the exact continuation state."""
    predictions = []
    for row in _illuminated(rows):
        state = state.push(row)
        predictions.append(_prediction(row, knots, state.medians))
    return tuple(predictions), state


def _opening_medians(lit):
    require(len(lit) >= M2_WINDOW, "opening S1 block incomplete")
    state = M2WindowState()
    for row in lit[:M2_WINDOW]:
        state = state.push(row)
    return state.medians


def _shadow(lit, knots, gains):
    predictions = []
    for row in lit:
        _upstream(row)
        predictions.append(_prediction(row, knots, gains))
    return tuple(predictions)


def predict_shadow_m1_open16(rows, knots, *, opening_medians=None):
    """Retrospective opening-only gain, held fixed through the entire session."""
    lit = list(_illuminated(rows))
    gains = _opening_medians(lit) if opening_medians is None else opening_medians
    require(_valid_pair(*gains), "invalid opening S1 gains")
    return _shadow(lit, knots, gains)


def predict_shadow_raw(rows, knots):
    return _shadow(_illuminated(rows), knots, _REFERENCE)


def _vectors(lit, knots, m2, opening_medians):
    return {_PRIMARY: m2,
            "M1_open16": predict_shadow_m1_open16(lit, knots, opening_medians=opening_medians),
            "raw_v1": predict_shadow_raw(lit, knots)}


def evaluate_s1_sensitivity(rows, state=M2WindowState()):
    """Signed cell-wise alarms with acquisition order and rolling history."""
    evidence, comparisons, failures = {}, [], []
    lit = list(_illuminated(rows))
    bursts = groups(lit)
    channels = ("vis_1", "ir_1")
    for index, row in enumerate(lit):
        before, state = state, state.push(row)
        label = row["label"]
        if not label.endswith("/cell"):
            continue
        angle = label.split("/")[1]
        if angle not in _CHECKED:
            continue
        if row["local"] == 0:
            burst = bursts[label]
            require(len(burst) == 12 and label not in evidence, "invalid S1 cell")
            record = evidence[label] = dict(index=index, pre_medians=before.medians)
            for key in channels:
                first = burst[0][key]
                tail = fmean(r[key] for r in burst[-4:])
                record[key] = dict(mean=fmean(r[key] for r in burst), first=first,
                                   last_four_mean=tail, first_minus_last_four=first - tail)
        if row["local"] == 11:
            evidence[label]["post_medians"] = state.medians
    sweeps = sorted({key.split("/")[0] for key in evidence})
    require(sweeps and set(sweeps) <= {"+1", "-1"}, "missing S1 sweep")
    for sweep in sweeps:
        for angle in _CHECKED:
            if angle in _MATCHED:
                a, b = f"{sweep}/{angle}/R/cell", f"{sweep}/{angle}/N/cell"
                orders = ("R_before_N", "N_before_R")
            else:
                a, b = f"{sweep}/{angle}/N/cell", f"{sweep}/+0.0000/N/cell"
                orders = ("extreme_before_center", "center_before_extreme")
            require(all("post_medians" in evidence.get(k, {}) for k in (a, b)), "missing S1 cell")
            order = orders[0] if evidence[a]["index"] < evidence[b]["index"] else orders[1]
            for key in channels:
                diff = evidence[a][key]["mean"] / evidence[b][key]["mean"] - 1.
                passed = strictly_below(diff, .010)
                comparisons.append(dict(sweep=int(sweep), channel=key, numerator=a, denominator=b,
                                        order=order, rel_diff=diff, passed=passed))
                if not passed:
                    failures.append(f"{a}/{key}: S1 sensitivity")
    return dict(passed=not failures, failures=failures, cells=evidence, comparisons=comparisons)


def _max_abs(values):
    return max((abs(x) for x in values if x is not None), default=None)


def _l1_method(direction, lit, predictions, complete):
    """Reuse frozen nominal matching, crossed censoring and sweep bounds verbatim."""
    failures = []
    scored = frozen._join(lit, predictions, failures)
    cells, roles = frozen._screen_groups("B2" if direction == 1 else "B3", scored, failures, complete)
    rows = [r for burst in scored.values() for r in burst]
    envelope, contrasts = {}, {}
    for k in (1, 12):
        if complete:
            result = frozen._objective(scored, k, failures)
            shared = [b["worst"] for choices in result["states"].values()
                      for choice in choices.values() if choice["intended"] for b in choice["shared"].values()]
            worst = max(*shared, result["weighted"]["unshared"]["worst"])
        else:
            sweep = direction if lit[0]["request"] == 0 else -direction
            result = frozen._partial_objective(scored, sweep, k, failures)
            worst = max(result["weighted_worst"], *(s["worst"] for s in result["states"].values()))
        contrasts[str(k)] = result
        envelope[str(k)] = worst
    report = dict(passed=not failures, failures=failures, rows=rows, cells=cells, roles=roles,
                  predictions=predictions, contrast_error_envelope=envelope,
                  max_abs_cell_bias=_max_abs(c["mean"] for c in cells.values()),
                  max_abs_tail_bias=_max_abs(c["last_four_mean"] for c in cells.values()),
                  max_abs_individual_residual=_max_abs(r["worst_count_residual"] for r in rows),
                  max_abs_matched_individual=_max_abs(r.get("prediction_diff") for r in rows))
    report["D_lock" if complete else "D_lock_partial"] = contrasts
    return report


def _l1_screen(direction, lit, vectors, state, end, opening, gains, *, partials=None):
    complete = partials is not None
    methods = {name: _l1_method(direction, lit, preds, complete) for name, preds in vectors.items()}
    if complete:
        for name, method in methods.items():
            for q, partial in enumerate(partials):
                component = partial["methods"][name]
                for k, value in component["contrast_error_envelope"].items():
                    method["contrast_error_envelope"][k] = max(method["contrast_error_envelope"][k], value)
                if not component["passed"]:
                    method["passed"] = False
                    method["failures"].extend(f"request {q}: {x}" for x in component["failures"])
    sensitivity = evaluate_s1_sensitivity(lit, state)
    primary = methods[_PRIMARY]
    failures = primary["failures"] + sensitivity["failures"]
    sweep = direction if lit[0]["request"] == 0 else -direction
    tails = {name: method["cells"][f"{sweep:+d}/open"]["last_four_mean"] for name, method in methods.items()}
    report = dict(V3_HOLDS, **primary, block="V3-L1", complete=complete, primary=_PRIMARY, methods=methods,
                  s1_sensitivity=sensitivity, opening_ref=opening, opening_medians=gains, next_window=end.pairs,
                  open_last4_mean_e=tails[_PRIMARY], open_last4_mean_e_by_method=tails)
    report.update(failures=failures, passed=not failures and all(p["passed"] for p in partials or ()))
    if complete:
        report["partials"] = partials
    else:
        report["missing_sweeps"] = [f"{-sweep:+d}"]
    return report


def _invalid(block):
    return dict(V3_HOLDS, block=block, complete=False, passed=False, loss_interval=[0., 1.],
                failures=["Invalid or incomplete optical evaluation"])


def evaluate_v3_l1_sweep(opening_direction, rows, knots, *, state=M2WindowState(), opening=None,
                         opening_medians=None):
    """A passing partial can only permit continuation in the same session."""
    try:
        schedule = v3_l1_plan(opening_direction)
        q = rows[0]["request"]
        if q == 0:
            require(not state.pairs and opening is None and opening_medians is None, "session must start empty")
        else:
            require(q == 1 and len(state.pairs) == M2_WINDOW and opening is not None
                    and opening_medians is not None, "missing opening sweep")
        opening = validate_v3_request("V3-L1", schedule, q, rows, opening=opening)
        lit = list(_illuminated(rows))
        m2, end = predict_m2_sequence(lit, knots, state)
        gains = _opening_medians(lit) if q == 0 else opening_medians
        vectors = _vectors(lit, knots, m2, gains)
        return _l1_screen(opening_direction, lit, vectors, state, end, opening, gains)
    except _INVALID:
        return _invalid("V3-L1")


def evaluate_v3_l1_day(opening_direction, rows, knots):
    """Screen both requests and the whole day against the same frozen vectors."""
    try:
        schedule = v3_l1_plan(opening_direction)
        opening = validate_v3_request("V3-L1", schedule, 0, rows[:176])
        validate_v3_request("V3-L1", schedule, 1, rows[176:], opening=opening)
        lit = list(_illuminated(rows))
        require(len(rows) == 336 and len(lit) == 332, "incomplete L1 day")
        gains = _opening_medians(lit)
        first, mid = predict_m2_sequence(lit[:172], knots)
        second, end = predict_m2_sequence(lit[172:], knots, mid)
        vectors = _vectors(lit, knots, first + second, gains)
        empty = M2WindowState()
        partials = [_l1_screen(opening_direction, lit[part], {k: v[part] for k, v in vectors.items()},
                               start, stop, opening, gains)
                    for part, start, stop in ((slice(172), empty, mid), (slice(172, None), mid, end))]
        return _l1_screen(opening_direction, lit, vectors, empty, end, opening, gains, partials=partials)
    except _INVALID:
        return _invalid("V3-L1")


def _tail_gate(label, rows, predictions, *, l1_tail=None):
    """Score only a validated 16-frame bracket against its aligned frozen vector."""
    require(len(rows) == len(predictions) == M2_WINDOW and
            all(r["label"] == label and r["local"] == i for i, r in enumerate(rows)),
            "invalid neutral bracket")
    failures = []
    scored = frozen._join(rows, predictions, failures)
    tail = frozen._mean(scored[rows[0]["request"], label][-4:], "e")
    if not strictly_below(tail, .010):
        failures.append(f"{label}: centered tail")
    gate = dict(label=label, predictions=tuple(predictions), last4_mean_e=tail, failures=failures)
    if label == "open":
        delta = tail - l1_tail if finite(l1_tail) and finite(tail) else None
        if not strictly_below(delta, .010):
            failures.append("open: cross-day tail")
        gate.update(open_last4_mean_e=tail, cross_day_delta=delta)
    gate["passed"] = not failures
    return gate


def evaluate_v3_l2_q0_gate(schedule, q0_rows, knots, *, l1_open_last4_mean_e):
    """The sole pre-arm optical gate. No L1 observations enter the L2 window."""
    require(schedule and canonical(schedule[0]) == canonical(v3_l2_plan(1, True, 0)[0]),
            "changed Q0 commands")
    opening = validate_v3_request("V3-L2-LOCK", schedule, 0, q0_rows)
    require(len(q0_rows) == 20 and all(r["label"] == "blank" for r in q0_rows[:4]), "invalid Q0")
    predictions, state = predict_m2_sequence(q0_rows, knots)
    gate = _tail_gate("open", q0_rows[4:], predictions, l1_tail=l1_open_last4_mean_e)
    return gate, state, opening


def evaluate_v3_l2_return_gate(tag, return_rows, predictions):
    """The neutral return must pass before its acquired prefix is released."""
    arm = tag.removesuffix("/return")
    require(arm in ("align", "probe", "final"), "unknown return")
    return _tail_gate(arm + "/return", return_rows, predictions)


def _locked_scores(lit, predictions, timings):
    """Frozen pair-score formula with reproducible wall sums on both Python runtimes."""
    by_role = {r["label"]: dict(r, prediction=p) for r, (_, p) in zip(lit, predictions, strict=True)}
    paths = {}
    for arm in ("align", "probe"):
        prefix = bridge_replay._span(by_role, arm + "/prefix_anchor", arm + "/prefix")
        macro = bridge_replay._span(by_role, "probe/macro_anchor", "probe/restore") if arm == "probe" else 0.
        requests = sorted({r["request"] for r in lit if r["label"].startswith(arm + "/")})
        wall = fsum(timings["requests"][q]["wall_s"] + timings["requests"][q]["host_s"] for q in requests)
        scored = [by_role[arm + "/prefix"]]
        paths[arm] = path = {}
        for k in range(1, 13):
            role = f"{arm}/service{k}"
            service = bridge_replay._span(by_role, arm + "/service_anchor", role)
            scored.append(by_role[role])
            seconds = prefix + macro + service
            path[str(k)] = point = dict(prefix_s=prefix, macro_s=macro, service_s=service, charged_s=seconds)
            for channel, key in (("IR", "prediction"), ("VIS", "vis_3")):
                if any(r[key] is None for r in scored):
                    point[channel] = point[channel + "_wall"] = None
                    continue
                losses = fsum(loss(r[key]) for r in scored)
                point[channel] = (losses + GAMMA * seconds) / 16
                point[channel + "_wall"] = (losses + GAMMA * wall) / 16
    contrasts = {}
    for k, left in paths["align"].items():
        right = paths["probe"][k]
        delta = contrasts[k] = {field: left[field] - right[field] if None not in (left[field], right[field]) else None
                                for field in ("IR", "VIS", "IR_wall", "VIS_wall")}
        delta["audit_error"] = None if delta["IR"] is None else delta["IR"] - delta["VIS"]
    return paths, contrasts


def _l2_method(lit, predictions, timings, l1_tail, *, primary):
    failures = []
    scored = frozen._join(lit, predictions, failures)
    rows = [r for burst in scored.values() for r in burst]
    tails = {label: frozen._mean(burst[-4:], "e") for (_, label), burst in scored.items()
             if label == "open" or label.endswith("/return")}
    for label, tail in tails.items():
        if not strictly_below(tail, .010):
            failures.append(f"{label}: centered tail")
    opening, closing = tails["open"], tails["final/return"]
    cross = opening - l1_tail if finite(opening) and finite(l1_tail) else None
    drift = closing - opening if finite(closing) and finite(opening) else None
    if (primary or l1_tail is not None) and not strictly_below(cross, .010):
        failures.append("open: cross-day tail")
    if not strictly_below(drift, .010):
        failures.append("open-close drift")
    paths, contrasts = _locked_scores(lit, predictions, timings)
    for k in ("1", "12"):
        if not strictly_below(contrasts[k]["audit_error"], .010):
            failures.append(f"K={k}: locked contrast audit")
    return dict(passed=not failures, failures=failures, predictions=predictions, rows=rows,
                J=paths, D_lock=contrasts, tails=tails, open_last4_mean_e=opening,
                cross_day_delta=cross, open_close_delta=drift, max_abs_tail_bias=_max_abs(tails.values()),
                max_abs_individual_residual=_max_abs(r["worst_count_residual"] for r in rows))


def evaluate_v3_l2_lock(schedule, rows, knots, *, fault_sign, probe_first, committed_action,
                        timings, public_trace, l1_open_last4_mean_e, l1_open_last4_mean_e_by_method=None):
    """Reconstruct the signed rehearsal without imposing either crossover sign."""
    require(canonical(schedule) == canonical(v3_l2_plan(fault_sign, probe_first, committed_action)),
            "wrong locked path")
    require(len(rows) == 101 and len(timings["requests"]) == 6, "incomplete locked path")
    state, opening, start = M2WindowState(), None, 0
    online = []
    for q, steps in enumerate(schedule):
        entry = timings["requests"][q]
        require(finite(entry["wall_s"]) and 0 < entry["wall_s"] < V3_REQUEST_HARD_CAP_S
                and finite(entry["host_s"]) and entry["host_s"] >= 0, "invalid locked timing")
        stop = start + sum(n for op, n, _ in steps if op == "MSR")
        part = rows[start:stop]
        opening = validate_v3_request("V3-L2-LOCK", schedule, q, part, opening=opening)
        predicted, state = predict_m2_sequence(part, knots, state)
        online.extend(predicted)
        start = stop
    lit = list(_illuminated(rows))
    m2, end = predict_m2_sequence(lit, knots)
    require(tuple(online) == m2 and state == end, "causal replay mismatch")
    vectors = _vectors(lit, knots, m2, _opening_medians(lit))
    bursts = groups(lit)
    expected = dict(align=public_trace_v3("align", bursts["align/prefix"][0]),
                    probe=public_trace_v3("probe", bursts["probe/prefix"][0], bursts["probe/diagnostic"][0]))
    require(canonical(expected) == canonical(public_trace)
            and expected["probe"]["decision"]["ticks"] == committed_action, "public replay mismatch")
    tails = {} if l1_open_last4_mean_e_by_method is None else l1_open_last4_mean_e_by_method
    require(isinstance(tails, dict) and tails.keys() <= vectors.keys()
            and tails.get(_PRIMARY, l1_open_last4_mean_e) == l1_open_last4_mean_e,
            "inconsistent L1 opening tails")
    tails = {**tails, _PRIMARY: l1_open_last4_mean_e}
    methods = {name: _l2_method(lit, vector, timings, tails.get(name), primary=name == _PRIMARY)
               for name, vector in vectors.items()}
    primary = methods[_PRIMARY]
    predicted_state = public_trace["probe"]["decision"]["classification"]
    expected_state = "A+" if fault_sign == 1 else "A-"
    return dict(V3_HOLDS, **primary, block="V3-L2-LOCK", complete=True, primary=_PRIMARY, methods=methods,
                rehearsal_gates_passed=primary["passed"], diagnostic_correct=predicted_state == expected_state,
                predicted_state=predicted_state, expected_state=expected_state, committed_action=committed_action,
                raw_s1_cross_day_tested=False, closing_approach_matched=False)
