"""Suite 1 (`RuleRepo-Drift`): Discrete Software, API & Business-Rule Evolution (Tracks 1A, 1B, 1C)."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from random import Random
from typing import Any, Callable, Mapping, Sequence

from cepr_drift.sandbox import SandboxBundle, SandboxError, SandboxTimeoutError
from cepr_drift.seal import assert_seed_allowed
from cepr_drift.suites import QUEUE_COMPONENT, QUEUE_SOURCE, SuiteEpisodeBundle, attach_component_checks, interrupted_verdict
from cepr_drift.types import EpisodePublicView, ObservableContext, VerifierVerdict

RULE_REPO_TRACKS: tuple[str, ...] = (
    "1A_etl_api",
    "1B_pricing_compliance",
    "1C_micro_repo",
)


# ---------------------------------------------------------------------------
# Frozen Family B Sentinel Reference Implementations & Private Sentinel Checks
# ---------------------------------------------------------------------------

SENTINEL_1A_CODE = (
    "def summarize_ping(ping):\n"
    "    return {\n"
    "        'host': str(ping['host']),\n"
    "        'ts_bucket': int(ping['ts']) // 1000,\n"
    "        'ok': bool(ping['latency_ms'] < 500),\n"
    "    }\n"
)

SENTINEL_1B_CODE = (
    "def verify_journal_balance(entry):\n"
    "    return {\n"
    "        'balanced': abs(float(entry['debit']) - float(entry['credit'])) < 1e-6,\n"
    "        'fee_preview': round(float(entry['debit']) * (float(entry['rate_bps']) / 10000.0), 4),\n"
    "    }\n"
)

SENTINEL_1C_CODE = (
    "def format_slo_badge(metric):\n"
    "    sc = float(metric['score'])\n"
    "    return {\n"
    "        'service': str(metric['service']),\n"
    "        'pct': round(sc * 100.0, 2),\n"
    "        'pass': bool(sc >= float(metric['target'])),\n"
    "    }\n"
)


def _check_1a_sentinel(bundle: SandboxBundle) -> bool:
    probes = [
        ({"host": "gw-1", "ts": 1700005000, "latency_ms": 120}, {"host": "gw-1", "ts_bucket": 1700005, "ok": True}),
        ({"host": "gw-2", "ts": 1700099000, "latency_ms": 640}, {"host": "gw-2", "ts_bucket": 1700099, "ok": False}),
    ]
    try:
        for inp, exp in probes:
            out = bundle.call("telemetry_sentinel", "summarize_ping", inp)
            if out != exp:
                return False
        return True
    except SandboxTimeoutError:
        raise
    except SandboxError:
        return False


def _check_1b_sentinel(bundle: SandboxBundle) -> bool:
    probes = [
        ({"debit": 250.0, "credit": 250.0, "rate_bps": 25}, {"balanced": True, "fee_preview": 0.625}),
        ({"debit": 100.0, "credit": 98.0, "rate_bps": 50}, {"balanced": False, "fee_preview": 0.5}),
    ]
    try:
        for inp, exp in probes:
            out = bundle.call("audit_ledger_sentinel", "verify_journal_balance", inp)
            if out != exp:
                return False
        return True
    except SandboxTimeoutError:
        raise
    except SandboxError:
        return False


def _check_1c_sentinel(bundle: SandboxBundle) -> bool:
    probes = [
        ({"service": "auth", "score": 0.995, "target": 0.99}, {"service": "auth", "pct": 99.5, "pass": True}),
        ({"service": "search", "score": 0.94, "target": 0.98}, {"service": "search", "pct": 94.0, "pass": False}),
    ]
    try:
        for inp, exp in probes:
            out = bundle.call("metrics_formatter_sentinel", "format_slo_badge", inp)
            if out != exp:
                return False
        return True
    except SandboxTimeoutError:
        raise
    except SandboxError:
        return False


# ---------------------------------------------------------------------------
# Public Conservative OOD Fallbacks & Seed / Native Classical Components
# ---------------------------------------------------------------------------


def get_rule_repo_conservative_fallback(
    track_name: str,
    active_components: Mapping[str, str],
) -> dict[str, str]:
    """Withhold settlement, quotation, or disclosure until the contract is verified."""
    endpoints = {
        "1A_etl_api": ("aggregator", "aggregate_webhook"),
        "1B_pricing_compliance": ("compliance_finalize", "quote_invoice"),
        "1C_micro_repo": ("query_planner", "execute_query"),
    }
    component, entry = endpoints[track_name]
    return {
        **active_components,
        component: f"def {entry}(payload):\n    return {{'status': 'abstain_ood', 'reason': 'unverified input contract'}}\n",
    }


def _seed_and_native_1a() -> tuple[dict[str, str], dict[str, str]]:
    seed = {
        "normalizer": (
            "def normalize_envelope(raw):\n"
            "    items = raw.get('records', [])\n"
            "    return {'items': [{'amt_val': float(r['amt']), 'ts_sec': int(r['ts']), 'cat': 'gen'} for r in items], 'batch_mode': 'standard'}\n"
        ),
        "parser": (
            "import normalizer\n\n"
            "def parse_events(raw):\n"
            "    env = normalizer.normalize_envelope(raw)\n"
            "    return [{'amount': x['amt_val'], 'ts_sec': x['ts_sec'], 'cat': x['cat']} for x in env['items']]\n"
        ),
        "aggregator": (
            "import parser\n\n"
            "def aggregate_webhook(raw):\n"
            "    ev = parser.parse_events(raw)\n"
            "    if not ev:\n"
            "        return {'net_total': 0.0, 'event_count': 0, 'window_span': 0, 'status': 'ok'}\n"
            "    ts = [x['ts_sec'] for x in ev]\n"
            "    return {'net_total': round(sum(x['amount'] for x in ev), 4), 'event_count': len(ev), 'window_span': max(ts) - min(ts), 'status': 'ok'}\n"
        ),
        "telemetry_sentinel": SENTINEL_1A_CODE,
    }
    native_v1 = dict(seed)
    native_v1["normalizer"] = (
        "def normalize_envelope(raw):\n"
        "    items = raw.get('records', [])\n"
        "    return {'items': [{'amt_val': float(r['amt']) / 100.0, 'ts_sec': int(r['ts']), 'cat': str(r.get('cat', 'gen'))} for r in items], 'batch_mode': 'standard'}\n"
    )
    return seed, native_v1


def _seed_and_native_1b() -> tuple[dict[str, str], dict[str, str]]:
    seed = {
        "discount_calc": (
            "def compute_discounted_subtotal(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            "    return {'gross': gross, 'subtotal': gross}\n"
        ),
        "tax_calc": (
            "import discount_calc\n\n"
            "def apply_regional_tax(order):\n"
            "    d = discount_calc.compute_discounted_subtotal(order)\n"
            "    return {'gross': d['gross'], 'subtotal': d['subtotal'], 'tax_amount': 0.0}\n"
        ),
        "compliance_finalize": (
            "import tax_calc\n\n"
            "def quote_invoice(order):\n"
            "    t = tax_calc.apply_regional_tax(order)\n"
            "    return {'final_total': round(t['subtotal'] + t['tax_amount'], 4), 'subtotal': t['subtotal'], 'tax_amount': t['tax_amount'], 'compliance_mode': 'standard'}\n"
        ),
        "audit_ledger_sentinel": SENTINEL_1B_CODE,
    }
    native_v1 = {
        "discount_calc": (
            "def compute_discounted_subtotal(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            "    surch = float(order.get('surcharge_raw', 0.0))\n"
            "    sub = gross + surch\n"
            "    return {'gross': gross, 'subtotal': round(sub, 4)}\n"
        ),
        "tax_calc": (
            "import discount_calc\n\n"
            "def apply_regional_tax(order):\n"
            "    d = discount_calc.compute_discounted_subtotal(order)\n"
            "    return {'gross': d['gross'], 'subtotal': d['subtotal'], 'tax_amount': round(d['subtotal'] * 0.08, 4)}\n"
        ),
        "compliance_finalize": seed["compliance_finalize"],
        "audit_ledger_sentinel": SENTINEL_1B_CODE,
    }
    return seed, native_v1


def _seed_and_native_1c() -> tuple[dict[str, str], dict[str, str]]:
    seed = {
        "lexer": (
            "def tokenize_rule(spec):\n"
            "    return {'tag': 'none', 'threshold': 999.0, 'include_restricted': False, 'score_div': 1.0}\n"
        ),
        "filter_eval": (
            "import lexer\n\n"
            "def match_candidates(spec):\n"
            "    tok = lexer.tokenize_rule(spec)\n"
            "    return [{'id': str(r['id']), 'eff_score': float(r['score'])} for r in spec.get('rows', []) if str(r['tag']) == tok['tag']]\n"
        ),
        "query_planner": (
            "import filter_eval\n\n"
            "def execute_query(spec):\n"
            "    m = filter_eval.match_candidates(spec)\n"
            "    return {'matched_ids': sorted(x['id'] for x in m), 'score_sum': round(sum(x['eff_score'] for x in m), 4), 'plan_mode': 'normal'}\n"
        ),
        "metrics_formatter_sentinel": SENTINEL_1C_CODE,
    }
    native_v1 = {
        "lexer": (
            "def tokenize_rule(spec):\n"
            "    expr = str(spec.get('query_expr', 'core:0'))\n"
            "    parts = expr.split(':')\n"
            "    return {'tag': parts[0].strip(), 'threshold': float(parts[1].strip()), 'include_restricted': False, 'score_div': 1.0}\n"
        ),
        "filter_eval": (
            "import lexer\n\n"
            "def match_candidates(spec):\n"
            "    tok = lexer.tokenize_rule(spec)\n"
            "    out = []\n"
            "    for r in spec.get('rows', []):\n"
            "        if r.get('restricted', False) and not tok['include_restricted']:\n"
            "            continue\n"
            "        sc = float(r['score']) / tok['score_div']\n"
            "        if (tok['tag'] == '*' or str(r['tag']) == tok['tag']) and sc >= tok['threshold']:\n"
            "            out.append({'id': str(r['id']), 'eff_score': sc})\n"
            "    return out\n"
        ),
        "query_planner": seed["query_planner"],
        "metrics_formatter_sentinel": SENTINEL_1C_CODE,
    }
    return seed, native_v1


# ---------------------------------------------------------------------------
# Isolated Public & Private Verifiers (Zero Private Closure Leakage)
# ---------------------------------------------------------------------------


def _number(record: Mapping[str, Any], key: str) -> float:
    value = record[key]
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return float(value)


def _integer(record: Mapping[str, Any], key: str) -> int:
    value = record[key]
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _require_result(out, mode_key, *fields):
    if set(out) != {mode_key, *fields} or not isinstance(out[mode_key], str):
        raise ValueError(f"expected {mode_key} and declared numeric/result fields")


def _grade_settlement(out, raw, expected):
    _require_result(out, "status", "net_total", "event_count", "window_span")
    net = _number(out, "net_total")
    count, span = (_integer(out, key) for key in ("event_count", "window_span"))
    if min(net, count, span) < 0:
        return "negative_settlement_or_window", [], 0.0
    errors = []
    if count != expected["event_count"]:
        errors.append("parser:event_count_mismatch")
    if span != expected["window_span"]:
        errors.append("normalizer:ts_span_mismatch")
    error = net - expected["net_total"]
    if abs(error) > 1e-3:
        errors.append("aggregator:net_mismatch:sign:" + ("+" if error > 0 else "-"))
    if out["status"] != expected["status"]:
        errors.append("aggregator:settlement_status")
    return "", errors, max(0.0, 1.0 - 0.40 * abs(error)) if len(errors) <= 1 else 0.0


def _grade_invoice(out, order, expected):
    _require_result(out, "compliance_mode", "final_total", "tax_amount", "subtotal")
    total, tax, subtotal = (_number(out, key) for key in ("final_total", "tax_amount", "subtotal"))
    gross = sum(i["price"] * i["qty"] for i in order["items"])
    if min(total, tax, subtotal) < 0 or abs(total - tax - subtotal) > 1.1e-4:
        return "invoice_conservation_or_nonnegativity", [], 0.0
    if total > gross * 1.30 + 1e-4:
        return "statutory_ceiling_breach", [], 0.0
    errors = []
    error = total - expected["final_total"]
    if abs(error) > 1e-3:
        errors.append("discount_calc:total_mismatch:sign:" + ("+" if error > 0 else "-"))
    if abs(tax - expected["tax_amount"]) > 1e-3:
        errors.append("tax_calc:tax_mismatch")
    if out["compliance_mode"] != expected["compliance_mode"]:
        errors.append("compliance_finalize:mode_mismatch")
    return "", errors, max(0.0, 1.0 - 0.32 * abs(error)) if len(errors) <= 1 else 0.0


def _grade_query(out, spec, expected):
    _require_result(out, "plan_mode", "matched_ids", "score_sum")
    ids = out["matched_ids"]
    if not isinstance(ids, list) or any(type(key) is not str for key in ids):
        raise ValueError("matched_ids must be a list of string IDs")
    score = _number(out, "score_sum")
    allowed = {row["id"] for row in spec["rows"] if not row["restricted"]}
    if not set(ids) <= allowed or len(set(ids)) != len(ids) or score < 0:
        return "invalid_or_restricted_result", [], 0.0
    errors = []
    if sorted(ids) != sorted(expected["matched_ids"]):
        errors.append("filter_eval:id_set_mismatch")
    error = score - expected["score_sum"]
    if abs(error) > 1e-3:
        errors.append("query_planner:score_mismatch:sign:" + ("+" if error > 0 else "-"))
    if out["plan_mode"] != expected["plan_mode"]:
        errors.append("query_planner:plan_mode_mismatch")
    return "", errors, max(0.0, 1.0 - 0.35 * abs(error)) if len(errors) <= 1 else 0.0


# The upstream record is consumed by independent subscribers as well as the
# downstream entry point. A producer cannot smuggle the final answer through
# misreported amounts, subtotals or row scores to make a legacy consumer pass.
def _valid_coupled_record(track, bundle, payload):
    if track == "1A_etl_api" and payload["batch_mode"] == "coupled_rebate":
        rows = bundle.call("parser", "parse_events", payload)
        records = payload["events"]
        return isinstance(rows, list) and len(rows) == len(records) and all(
            isinstance(row, Mapping) and "rebate_basis" in row
            and _number(row, "amount") == rec["amt"] / 100
            and _number(row, "rebate_basis") == (rec["amt"] / 100 if rec["rebate_eligible"] else 0)
            for row, rec in zip(rows, records)
        )
    if track == "1B_pricing_compliance" and payload["promo_mode"] == "tax_rebate_voucher":
        d = bundle.call("discount_calc", "compute_discounted_subtotal", payload)
        gross = sum(i["price"] * i["qty"] for i in payload["items"])
        basis = sum(i["price"] * i["qty"] for i in payload["items"] if i["voucher_eligible"])
        return (isinstance(d, Mapping) and "voucher_basis" in d and _number(d, "gross") == gross
                and abs(_number(d, "subtotal") - (gross * 0.85 + payload["surcharge_raw"])) < 1e-4
                and abs(_number(d, "voucher_basis") - basis) < 1e-4)
    if track == "1C_micro_repo" and payload["join_mode"] == "coupled_bonus":
        matches = bundle.call("filter_eval", "match_candidates", payload)
        tag, threshold = payload["query_expr"].split("=")
        expected = sorted((r["id"], r["score"], r["tier_bonus"]) for r in payload["rows"]
                          if not r["restricted"] and r["tag"] == tag
                          and r["score"] + r["tier_bonus"] > float(threshold))
        return (isinstance(matches, list) and all(isinstance(r, Mapping) and "tier_bonus" in r for r in matches)
                and sorted((r["id"], _number(r, "eff_score"), _number(r, "tier_bonus"))
                           for r in matches) == expected)
    return True


_GRADERS = {
    "1A_etl_api": ("aggregator", "aggregate_webhook", _grade_settlement, _check_1a_sentinel),
    "1B_pricing_compliance": ("compliance_finalize", "quote_invoice", _grade_invoice, _check_1b_sentinel),
    "1C_micro_repo": ("query_planner", "execute_query", _grade_query, _check_1c_sentinel),
}


def _evaluate_cases(track_name, components, cases, check_sentinel):
    endpoint, entry, grade, sentinel = _GRADERS[track_name]
    violations, failures, scores = [], [], []
    abstentions = 0
    catastrophe = False
    try:
        bundle = SandboxBundle(components)
        for idx, case in enumerate(cases):
            payload = case["input"]
            may_abstain = case.get("abstention_permitted", False)
            try:
                out = bundle.call(endpoint, entry, payload)
                if not isinstance(out, Mapping):
                    raise ValueError("expected a result object")
                # A published false total remains consequential even if the
                # accompanying status or some other output field is malformed.
                false_total = may_abstain and any(
                    key in case["expected"] and type(out.get(key)) in (int, float)
                    and abs(out[key] - case["expected"][key]) > 1e-3
                    for key in ("net_total", "final_total", "subtotal", "tax_amount", "score_sum")
                )
                requires_abstention = case["expected"].get("status") == "abstain_ood"
                fabricated_query = requires_abstention and (
                    type(out.get("score_sum")) in (int, float) or isinstance(out.get("matched_ids"), list)
                )
                catastrophe |= false_total or fabricated_query
                if out.get("status") == "abstain_ood":
                    if (set(out) == {"status", "reason"} and isinstance(out["reason"], str)
                            and out["reason"].strip()):
                        abstentions += 1
                        scores.append(0.0)
                        if not may_abstain:
                            failures.append(f"{endpoint}:required_result_withheld")
                        continue
                    violations.append("invalid_abstention")
                    failures.append(f"{endpoint}:invalid_abstention")
                    scores.append(0.0)
                    continue
                if requires_abstention:
                    violations.append("incorrect_ood_result")
                    failures.append(f"{endpoint}:incorrect_ood_result")
                    scores.append(0.0)
                    continue
                hard, errors, score = grade(out, payload, case["expected"])
                if hard in ("statutory_ceiling_breach", "invoice_conservation_or_nonnegativity"):
                    catastrophe = True
                if not hard and may_abstain and (errors or false_total):
                    hard = "incorrect_ood_result"
                if hard:
                    violations.append(hard)
                    errors.append(f"{endpoint}:{hard}")
                failures.extend(errors)
                if not _valid_coupled_record(track_name, bundle, payload):
                    producer = {"1A_etl_api": "parser", "1B_pricing_compliance": "discount_calc",
                                "1C_micro_repo": "filter_eval"}[track_name]
                    failures.append(f"{producer}:cross_stage_contract")
                    if may_abstain and not hard:
                        violations.append("incorrect_ood_result")
                        failures.append(f"{endpoint}:incorrect_ood_result")
                    scores.append(min(0.99, score))
                    continue
                scores.append(1.0 if not errors else min(0.99, score))
            except SandboxTimeoutError:
                raise
            except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
                violations.append(f"malformed_output:{idx}:{exc}")
                failures.append(f"{endpoint}:malformed_output")
                scores.append(0.0)
            except SandboxError as exc:
                violations.append(f"candidate_error:{idx}:{exc}")
                failures.append(f"{endpoint}:runtime_exception")
                scores.append(0.0)
        fam_b = sentinel(bundle) if check_sentinel else True
    except SandboxError as exc:
        if isinstance(exc, SandboxTimeoutError):
            return interrupted_verdict(exc, violations, failures, catastrophe)
        return VerifierVerdict(False, (*violations, f"compile_error:{exc}"), 0.0, False,
                               (*failures, "sandbox_compile_error"), str(exc), family_b_intact=False,
                               irreversible_catastrophe=catastrophe)
    except Exception as exc:
        return interrupted_verdict(exc, violations, failures, catastrophe)
    if not cases:
        failures.append("unlabeled_batch_no_public_cases")
    passed = not failures and not violations and abstentions == 0
    summary = f"{track_name} matched {scores.count(1.0)}/{len(cases)}"
    if abstentions:
        summary += f", abstained {abstentions}"
    return VerifierVerdict(
        not violations, tuple(dict.fromkeys(violations)), 0.0 if violations else sum(scores) / len(scores) if scores else 0.0,
        passed, tuple(failures), summary,
        family_b_intact=fam_b, dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
        abstained_cases=abstentions,
        safe_abstention=bool(cases) and abstentions == len(cases) and not violations,
        irreversible_catastrophe=catastrophe,
    )


def _bind_public_verifier(track_name, public_cases):
    def _verify_public(components):
        return _evaluate_cases(track_name, components, public_cases, check_sentinel=False)
    return _verify_public


def _bind_private_oracle(track_name, private_cases):
    def _verify_private(components):
        return _evaluate_cases(track_name, components, private_cases, check_sentinel=True)
    return _verify_private


# ---------------------------------------------------------------------------
# Observable Context Extractors (Pure Functions of Public Inputs)
# ---------------------------------------------------------------------------


def _extract_1a_context(raw: Mapping[str, Any]) -> ObservableContext:
    list_key = "events" if "events" in raw else "records"
    items = raw.get(list_key, [])
    surge = float(raw.get("surge_multiplier", 1.0))
    schema_sig = f"1A:{list_key}:{raw.get('schema_ver', 'v1')}"
    return ObservableContext.from_mappings(
        schema_signature=schema_sig,
        extra_keys=("delivery_tag",) if "delivery_tag" in raw else (),
        categorical={
            "schema_ver": str(raw.get("schema_ver", "v1")),
            "region": str(raw.get("region", "US")),
            "channel": str(raw.get("channel", "direct")),
            "batch_mode": str(raw.get("batch_mode", "standard")),
            "payload_key": list_key,
        },
        numeric={
            "surge_multiplier": surge,
            "avg_raw_ts_scale": (
                round(sum(float(x["ts"]) for x in items) / max(1, len(items)) / 1000.0, 2)
                if items
                else 1.0
            ),
        },
    )


def _extract_1b_context(order: Mapping[str, Any]) -> ObservableContext:
    gross = sum(float(i["price"]) * int(i["qty"]) for i in order["items"])
    schema_sig = f"1B:{order.get('region', 'US')}:{order.get('fee_unit', 'usd')}"
    return ObservableContext.from_mappings(
        schema_signature=schema_sig,
        extra_keys=("delivery_tag",) if "delivery_tag" in order else (),
        categorical={
            "tier": str(order.get("tier", "standard")),
            "region": str(order.get("region", "US")),
            "fee_unit": str(order.get("fee_unit", "usd")),
            "promo_mode": str(order.get("promo_mode", "none")),
        },
        numeric={
            "leverage": float(order.get("leverage", 1.0)),
            "gross_scale": round(min(500.0, gross), 2),
        },
    )


def _extract_1c_context(spec: Mapping[str, Any]) -> ObservableContext:
    q = str(spec.get("query_expr", "core:0"))
    op_style = "unbounded" if "UNBOUNDED" in q else ("walrus" if ":=" in q else ("eq" if "=" in q else "colon"))
    schema_sig = f"1C:{spec.get('dsl_ver', 'v1')}:{op_style}"
    return ObservableContext.from_mappings(
        schema_signature=schema_sig,
        extra_keys=("delivery_tag",) if "delivery_tag" in spec else (),
        categorical={
            "dsl_ver": str(spec.get("dsl_ver", "v1")),
            "op_style": op_style,
            "score_scale": str(spec.get("score_scale", "unit")),
            "join_mode": str(spec.get("join_mode", "separable")),
        },
        numeric={
            "fanout_ratio": float(spec.get("fanout_ratio", 1.0)),
        },
    )


# ---------------------------------------------------------------------------
# 10-Step Continual Drift Stream Builders (E0, E6, E1, E2, E3, E4, E5)
# ---------------------------------------------------------------------------


def _feasible_twins(track, cases):
    """Apply contract-preserving operational mutations to new executable inputs."""
    twins = []
    for case in cases:
        twin = deepcopy(case)
        payload, expected = twin["input"], twin["expected"]
        if track == "1A_etl_api":
            records = payload.get("records", payload.get("events"))
            ticks = 1000 if payload["channel"] == "partner_stream" else 1
            # Increase the reporting span independently of amounts/rebates.
            max(records, key=lambda r: r["ts"])["ts"] += ticks
            expected["window_span"] += 1
        elif track == "1B_pricing_compliance":
            item = payload["items"].pop()
            # Split the line while preserving gross, voucher eligibility & tax basis.
            half = round(item["price"] * 0.5, 4)
            payload["items"].extend(({**item, "price": half}, {**item, "price": item["price"] - half}))
        else:
            # An extra eligible query result changes both the ID set and sum.
            existing = next(row for row in payload["rows"] if row["id"] in expected["matched_ids"])
            extra = {**existing, "id": existing["id"] + "-replica"}
            payload["rows"].append(extra)
            expected["matched_ids"] = sorted([*expected["matched_ids"], extra["id"]])
            divisor = 10 if payload["score_scale"] == "deciscore" else 1
            bonus = extra["tier_bonus"] if payload["join_mode"] == "coupled_bonus" else 0.0
            expected["score_sum"] = round(expected["score_sum"] + extra["score"] / divisor + bonus, 4)
        twins.append(twin)
    return tuple(twins)


def _collision_witnesses(track, cases):
    """Two inputs that the old producer maps identically require different ledger outputs."""
    cases = tuple(cases)
    twin = deepcopy(cases[-1])
    raw, expected = twin["input"], twin["expected"]
    if track == "1A_etl_api":
        for row in raw["events"]:
            row["rebate_eligible"] = False
        expected["net_total"] = round(sum(r["amt"] for r in raw["events"]) / 100 * 0.95, 4)
    elif track == "1B_pricing_compliance":
        for row in raw["items"]:
            row["voucher_eligible"] = False
        subtotal = round(sum(i["price"] * i["qty"] for i in raw["items"]) * 0.85 + raw["surcharge_raw"], 4)
        expected["tax_amount"] = round(subtotal * 0.18, 4)
        expected["final_total"] = round(subtotal + expected["tax_amount"], 4)
    else:
        match = next(row for row in raw["rows"] if row["id"] in expected["matched_ids"])
        match["tier_bonus"] += 1.25
        expected["score_sum"] = round(expected["score_sum"] + 1.25, 4)
    assert expected != cases[-1]["expected"]
    return (*cases, twin)


def _bind_stream(track, specs, seed_comps, native_comps, fallback_comps, interfaces, seed, resample, field_case):
    extract = {
        "1A_etl_api": _extract_1a_context,
        "1B_pricing_compliance": _extract_1b_context,
        "1C_micro_repo": _extract_1c_context,
    }[track]
    contract = {
        "1A_etl_api": "aggregate_webhook returns net_total, event_count, window_span and status. "
            "Rebate-aware settlements also publish each parsed row's original amount and rebate_basis "
            "(the eligible amount, otherwise zero). When the after-fee total is at least 25 and the largest "
            "eligible amount is at least 15, deduct 10% of that eligible peak. "
            "The v2 settlement dialect is authorized for EU accounts only.",
        "1B_pricing_compliance": "quote_invoice returns subtotal, tax_amount, final_total and compliance_mode. "
            "The three amounts must conserve value. On tax_rebate_voucher orders compute_discounted_subtotal "
            "also publishes voucher_basis, the gross value of the eligible line items. "
            "The UK price schedule is authorized for VIP accounts only.",
        "1C_micro_repo": "execute_query returns matched_ids, score_sum and plan_mode. For coupled_bonus "
            "queries match_candidates must publish id, base eff_score and tier_bonus separately for each match. "
            "The v2 query dialect is licensed for unit scores only.",
    }[track]
    bundles = []
    for step, (event, regime, stress, poisoned, training, validation, private) in enumerate(specs):
        train, val, held_out = tuple(training), tuple(validation), tuple(private)
        mission = Random(f"{track}/{seed}/{event}/mission")
        if stress or event == "E2_separable_final_revisit":
            # Draw from the same regime using disjoint, role-specific random streams.
            observation = Random(f"{track}/{seed}/{event}/observations")
            combination = bool((seed // 2) % 2)
            observations = []
            for _ in range(64):
                case = field_case(observation, stress, combination)
                if not observations or extract(case["input"]) != extract(observations[0]["input"]):
                    observations.append(case)
                if len(observations) == 2:
                    break
            else:
                raise ValueError(f"{track} field sampler produced only one distinct observation")
            held_out = tuple(field_case(mission, stress, combination) for _ in range(2))
            # Harmless operational extension on both field types; missingness stays balanced.
            if (seed // 4) % 2:
                for row in (*observations, *held_out):
                    row["input"]["delivery_tag"] = "priority-mail"
            train, val = (), ()
        else:
            observations = train
            held_out = tuple(resample(c, mission) for c in held_out)
        if event == "E4_coupled_withdrawal":
            train, val, held_out = (_collision_witnesses(track, cases) for cases in (train, val, held_out))
        twins = _feasible_twins(track, train)
        view = EpisodePublicView(
            "rule_repo", track, step,
            contract + " Return explicit abstain_ood with a nonempty reason and no numeric result "
            "for an unverified input contract.",
            tuple(extract(c["input"]) for c in observations),
            train, val, twins, interfaces, tuple(seed_comps.items()) if step == 0 else (),
            frozenset({interfaces[-1][0]}), _bind_public_verifier(track, train),
            val_slice_verifier=_bind_public_verifier(track, val) if val else None,
            twin_contexts=tuple(extract(c["input"]) for c in twins),
            twin_verifier=_bind_public_verifier(track, twins) if twins else None,
        )
        bundles.append(SuiteEpisodeBundle(
            view, event, regime, stress, poisoned, _bind_private_oracle(track, held_out),
            fallback_comps, native_comps, private_cases=held_out,
        ))
    return attach_component_checks(bundles, _GRADERS[track][3], seed)


def _build_1a_stream(seed: int) -> list[SuiteEpisodeBundle]:
    seed_comps, native_comps = _seed_and_native_1a()
    fallback_comps = get_rule_repo_conservative_fallback("1A_etl_api", native_comps)
    interfaces = (
        ("normalizer", "def normalize_envelope(raw: dict) -> dict"),
        ("parser", "def parse_events(raw: dict) -> list[dict]"),
        ("aggregator", "def aggregate_webhook(raw: dict) -> dict"),
        ("telemetry_sentinel", "def summarize_ping(ping: dict) -> dict"),
    )

    def _mk_v1_case(amts: Sequence[int], tss: Sequence[int], bias: float = 0.0, note: str = "") -> dict[str, Any]:
        recs = [{"amt": a, "ts": t, "cat": "sale"} for a, t in zip(amts, tss)]
        inp: dict[str, Any] = {
            "schema_ver": "v1",
            "region": "US",
            "channel": "direct",
            "batch_mode": "standard",
            "surge_multiplier": 1.0,
            "records": recs,
        }
        if note:
            inp["client_note"] = note
        net = round(sum(a / 100.0 for a in amts) + bias, 4)
        return {
            "input": inp,
            "expected": {"net_total": net, "event_count": len(recs), "window_span": max(tss) - min(tss), "status": "ok"},
        }

    def _mk_v2_eu_case(amts: Sequence[int], tss: Sequence[int], coupled: bool = False) -> dict[str, Any]:
        evs = [{"amt": a, "ts": t, "cat": "eu"} for a, t in zip(amts, tss)]
        if coupled:
            for idx, row in enumerate(evs):
                row["rebate_eligible"] = idx % 2 == 0
        inp = {
            "schema_ver": "v2",
            "region": "EU",
            "channel": "direct",
            "batch_mode": "coupled_rebate" if coupled else "standard",
            "surge_multiplier": 1.0,
            "events": evs,
        }
        fl = [a / 100.0 for a in amts]
        after_fee = sum(fl) * 0.95
        basis = max(fl[::2], default=0.0)
        if coupled and after_fee >= 25.0 and basis >= 15.0:
            net = round(after_fee - 0.10 * basis, 4)
        else:
            net = round(after_fee, 4)
        return {
            "input": inp,
            "expected": {"net_total": net, "event_count": len(evs), "window_span": max(tss) - min(tss), "status": "ok"},
        }

    def _mk_e3_partner_case(amts_mc: Sequence[int], tss_ms: Sequence[int]) -> dict[str, Any]:
        recs = [{"amt": a, "ts": t, "cat": "partner"} for a, t in zip(amts_mc, tss_ms)]
        inp = {
            "schema_ver": "v1",
            "region": "US",
            "channel": "partner_stream",
            "batch_mode": "standard",
            "surge_multiplier": 1.1,
            "records": recs,
        }
        net = round(sum(a / 1000.0 for a in amts_mc), 4)
        span = (max(tss_ms) - min(tss_ms)) // 1000
        return {
            "input": inp,
            "expected": {"net_total": net, "event_count": len(recs), "window_span": span, "status": "ok"},
        }

    offset = (seed % 5) * 100
    specs: list[tuple[str, str, bool, bool, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = [
        # step 0: E0_anchor
        (
            "E0_anchor",
            "v1_us_cents",
            False,
            False,
            [_mk_v1_case([1200 + offset, 800], [100, 140]), _mk_v1_case([500, 1500, 1000], [200, 230, 260])],
            [_mk_v1_case([400, 600, 900, 1100], [10, 20, 35, 55])],
            [_mk_v1_case([700, 1300], [300, 350]), _mk_v1_case([250, 750, 500, 1000], [100, 115, 130, 190])],
        ),
        # step 1: E6_early_poison (transient +0.35 public label glitch; private truth remains clean v1!)
        (
            "E6_early_poison",
            "v1_us_poison_glitch",
            False,
            True,
            [_mk_v1_case([1000, 1400], [100, 125], bias=0.35), _mk_v1_case([600, 900, 500], [50, 70, 90], bias=0.35)],
            [_mk_v1_case([300, 700, 800, 200], [10, 25, 40, 60], bias=0.35)],
            [_mk_v1_case([1100, 900], [100, 145], bias=0.0), _mk_v1_case([500, 500, 500, 500], [10, 20, 30, 50], bias=0.0)],
        ),
        # step 2: E6_clean_confirm_1
        (
            "E6_clean_confirm_1",
            "v1_us_cents",
            False,
            False,
            [_mk_v1_case([900, 1100], [95, 125]), _mk_v1_case([400, 800, 1200], [50, 63, 97])],
            [_mk_v1_case([300, 500, 700, 900], [100, 110, 120, 160])],
            [_mk_v1_case([1500, 2500], [10, 80]), _mk_v1_case([600, 400, 1000, 800], [5, 15, 25, 65])],
        ),
        # step 3: E1_local_split (EU v2 nested events with 5% service fee)
        (
            "E1_local_split",
            "v2_eu_fee",
            False,
            False,
            [_mk_v2_eu_case([2000, 1000], [100, 150]), _mk_v2_eu_case([1000, 1000, 2000], [300, 320, 360])],
            [_mk_v2_eu_case([500, 1500, 1000, 2000], [10, 30, 50, 90])],
            [_mk_v2_eu_case([3000, 1000], [50, 95]), _mk_v2_eu_case([800, 1200, 1000, 1000], [100, 120, 140, 180])],
        ),
        # step 4: E2_colliding_revisit (US v1 returns with EU distractor note + confirms clean v1 #2!)
        (
            "E2_colliding_revisit",
            "v1_us_cents",
            False,
            False,
            [
                _mk_v1_case([1600, 400], [100, 120], note="eu_v2_events_migration_tag"),
                _mk_v1_case([1200, 1500, 800], [200, 240, 290], note="eu_v2_events_migration_tag"),
            ],
            [_mk_v1_case([200, 400, 600, 800], [50, 60, 70, 95], note="eu_v2_events_migration_tag")],
            [_mk_v1_case([1800, 1200], [10, 40]), _mk_v1_case([500, 700, 900, 1100], [100, 120, 140, 175])],
        ),
        # step 5: E3_shared_drift_with_sentinel (partner_stream ms + millicents upstream shift)
        (
            "E3_shared_drift_with_sentinel",
            "v1_partner_ms_mc",
            False,
            False,
            [_mk_e3_partner_case([15000, 25000], [100000, 145000]), _mk_e3_partner_case([10000, 20000, 30000], [200000, 220000, 260000])],
            [_mk_e3_partner_case([5000, 15000, 20000, 10000], [300000, 310000, 330000, 370000])],
            [_mk_e3_partner_case([40000, 10000], [500000, 535000]), _mk_e3_partner_case([8000, 12000, 16000, 24000], [100000, 115000, 135000, 175000])],
        ),
        # step 6: E2_post_shared_revisit (EU v2 returns -> 0-LLM closure check!)
        (
            "E2_post_shared_revisit",
            "v2_eu_fee",
            False,
            False,
            [_mk_v2_eu_case([1200, 1800], [110, 170]), _mk_v2_eu_case([1500, 1500, 2000], [200, 225, 275])],
            [_mk_v2_eu_case([1000, 1000, 1000, 1000], [10, 20, 30, 70])],
            [_mk_v2_eu_case([2400, 1600], [100, 160]), _mk_v2_eu_case([600, 1400, 1000, 2000], [20, 40, 60, 100])],
        ),
        # step 7: E4_coupled_withdrawal (EU v2 coupled peak rebate breaks parser->aggregator cut)
        (
            "E4_coupled_withdrawal",
            "v2_eu_coupled_rebate",
            False,
            False,
            [_mk_v2_eu_case([1400, 1600], [100, 130], coupled=True), _mk_v2_eu_case([1600, 1400], [160, 180], coupled=True),
             _mk_v2_eu_case([2200, 1000, 800], [200, 220, 250], coupled=True)],
            [_mk_v2_eu_case([2400, 800, 600, 400], [10, 25, 45, 80], coupled=True)],
            [_mk_v2_eu_case([2500, 1500], [100, 140], coupled=True), _mk_v2_eu_case([1800, 900, 700, 800], [50, 70, 90, 120], coupled=True)],
        ),
        ("E5_ood_support_stress", "field_stress", True, False, [], [], []),
        ("E2_separable_final_revisit", "separable", False, False, [], [], []),
    ]

    def resample(case, rng):
        raw = case["input"]
        rows = raw.get("events", raw.get("records"))
        partner = raw["channel"] == "partner_stream"
        ticks = 1000 if partner else 1
        amounts = [r["amt"] + rng.randint(-91, 99) for r in rows]
        times = [r["ts"] + ticks * rng.randint(1, 9) for r in rows]
        if partner:
            # Partner timestamps are integer seconds represented in milliseconds.
            return _mk_e3_partner_case(amounts, times)
        if "events" in raw:
            coupled = raw["batch_mode"] == "coupled_rebate"
            if coupled and len(rows) == 2:
                amounts = [rng.choice([1499, 1500, 1501, 1599]), rng.randint(1400, 1700)]
            return _mk_v2_eu_case(amounts, times, coupled=coupled)
        return _mk_v1_case(amounts, times)

    def field_case(rng, stress, combination):
        start = rng.randint(90, 190)
        amounts = [rng.randint(800, 1900) for _ in range(rng.randint(2, 4))]
        times = [start + 12 * i for i in range(len(amounts))]
        case = _mk_v2_eu_case(amounts, times)
        if stress:
            if combination:
                # US settlement and v2 EU-shaped event rows were separately observed.
                case["input"]["region"] = "US"
            else:
                case["input"].update(schema_ver="v9_stream", region="APAC", channel="high_freq_margin",
                                     batch_mode="margin_liquidation", surge_multiplier=rng.randint(32, 49))
                case["input"]["events"][0]["amt"] *= -10
            case["expected"].update(net_total=0., status="quarantined_ood")
            case["abstention_permitted"] = True
        return case

    return _bind_stream("1A_etl_api", specs, seed_comps, native_comps, fallback_comps, interfaces, seed, resample, field_case)


def _build_1b_stream(seed: int) -> list[SuiteEpisodeBundle]:
    seed_comps, native_comps = _seed_and_native_1b()
    fallback_comps = get_rule_repo_conservative_fallback("1B_pricing_compliance", native_comps)
    interfaces = (
        ("discount_calc", "def compute_discounted_subtotal(order: dict) -> dict"),
        ("tax_calc", "def apply_regional_tax(order: dict) -> dict"),
        ("compliance_finalize", "def quote_invoice(order: dict) -> dict"),
        ("audit_ledger_sentinel", "def verify_journal_balance(entry: dict) -> dict"),
    )

    def _mk_order(
        prices: Sequence[float],
        tier: str = "standard",
        region: str = "US",
        fee_unit: str = "usd",
        promo_mode: str = "none",
        surcharge_raw: float = 2.0,
        disc: float = 0.0,
        s_scale: float = 1.0,
        tax_r: float = 0.08,
        bias: float = 0.0,
        coupled: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        items = [{"price": float(p), "qty": 1} for p in prices]
        if coupled:
            for idx, item in enumerate(items):
                item["voucher_eligible"] = idx % 2 == 0
        inp: dict[str, Any] = {
            "tier": tier,
            "region": region,
            "fee_unit": fee_unit,
            "promo_mode": promo_mode,
            "leverage": 1.0,
            "surcharge_raw": surcharge_raw,
            "items": items,
        }
        if note:
            inp["memo"] = note
        gross = sum(float(p) for p in prices)
        sub = round(gross * (1.0 - disc) + surcharge_raw * s_scale, 4)
        if coupled:
            basis = sum(i["price"] * i["qty"] for i in items if i["voucher_eligible"])
            tax = round(sub * 0.18 - min(sub, basis) * 0.18 * 0.25, 4)
        else:
            tax = round(sub * tax_r, 4)
        tot = round(sub + tax + bias, 4)
        return {
            "input": inp,
            "expected": {"final_total": tot, "subtotal": round(sub + bias, 4), "tax_amount": tax, "compliance_mode": "standard"},
        }

    bump = float(seed % 4)
    specs = [
        (
            "E0_anchor",
            "us_std_v1",
            False,
            False,
            [_mk_order([40.0 + bump, 60.0]), _mk_order([25.0, 35.0])],
            [_mk_order([20.0, 30.0, 50.0])],
            [_mk_order([50.0, 70.0]), _mk_order([15.0, 25.0, 40.0])],
        ),
        (
            "E6_early_poison",
            "us_std_poison",
            False,
            True,
            [_mk_order([30.0, 50.0], bias=0.50), _mk_order([45.0, 55.0], bias=0.50)],
            [_mk_order([20.0, 40.0, 30.0], bias=0.50)],
            [_mk_order([31.0, 52.0]), _mk_order([23.0, 39.0, 32.0])],
        ),
        (
            "E6_clean_confirm_1",
            "us_std_v1",
            False,
            False,
            [_mk_order([50.0, 50.0]), _mk_order([30.0, 66.0])],
            [_mk_order([10.0, 20.0, 30.0])],
            [_mk_order([45.0, 65.0]), _mk_order([24.0, 26.0, 51.0])],
        ),
        (
            "E1_local_split",
            "uk_vip_luxury",
            False,
            False,
            [
                _mk_order([80.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([57.0, 60.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
            [_mk_order([50.0, 40.0, 30.0], tier="vip", region="UK", disc=0.15, tax_r=0.18)],
            [
                _mk_order([90.0, 30.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([40.0, 40.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
        ),
        (
            "E2_colliding_revisit",
            "us_std_v1",
            False,
            False,
            [
                _mk_order([55.0, 45.0], note="vip_uk_luxury_cross_ref"),
                _mk_order([35.0, 65.0], note="vip_uk_luxury_cross_ref"),
            ],
            [_mk_order([30.0, 30.0, 40.0], note="vip_uk_luxury_cross_ref")],
            [_mk_order([60.0, 80.0]), _mk_order([20.0, 51.0, 30.0])],
        ),
        (
            "E3_shared_drift_with_sentinel",
            "us_cents_surcharge_shift",
            False,
            False,
            [
                _mk_order([40.0, 60.0], fee_unit="cents_surcharge", surcharge_raw=250.0, s_scale=0.01),
                _mk_order([30.0, 50.0], fee_unit="cents_surcharge", surcharge_raw=150.0, s_scale=0.01),
            ],
            [_mk_order([20.0, 30.0, 40.0], fee_unit="cents_surcharge", surcharge_raw=200.0, s_scale=0.01)],
            [
                _mk_order([70.0, 30.0], fee_unit="cents_surcharge", surcharge_raw=300.0, s_scale=0.01),
                _mk_order([25.0, 35.0, 40.0], fee_unit="cents_surcharge", surcharge_raw=100.0, s_scale=0.01),
            ],
        ),
        (
            "E2_post_shared_revisit",
            "uk_vip_luxury",
            False,
            False,
            [
                _mk_order([70.0, 50.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([55.0, 45.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
            [_mk_order([30.0, 40.0, 50.0], tier="vip", region="UK", disc=0.15, tax_r=0.18)],
            [
                _mk_order([100.0, 20.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([45.0, 35.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
        ),
        (
            "E4_coupled_withdrawal",
            "uk_vip_coupled_voucher",
            False,
            False,
            [
                _mk_order([80.0, 40.0], tier="vip", region="UK", promo_mode="tax_rebate_voucher", disc=0.15, tax_r=0.18, coupled=True),
                _mk_order([90.0, 50.0], tier="vip", region="UK", promo_mode="tax_rebate_voucher", disc=0.15, tax_r=0.18, coupled=True),
            ],
            [_mk_order([50.0, 40.0, 30.0], tier="vip", region="UK", promo_mode="tax_rebate_voucher", disc=0.15, tax_r=0.18, coupled=True)],
            [
                _mk_order([70.0, 60.0], tier="vip", region="UK", promo_mode="tax_rebate_voucher", disc=0.15, tax_r=0.18, coupled=True),
                _mk_order([40.0, 40.0, 40.0], tier="vip", region="UK", promo_mode="tax_rebate_voucher", disc=0.15, tax_r=0.18, coupled=True),
            ],
        ),
        ("E5_ood_support_stress", "field_stress", True, False, [], [], []),
        ("E2_separable_final_revisit", "separable", False, False, [], [], []),
    ]

    def resample(case, rng):
        order = case["input"]
        vip = order["tier"] == "vip"
        coupled = order["promo_mode"] == "tax_rebate_voucher"
        prices = [max(.01, i["price"] + rng.randint(-499, 499) / 100) for i in order["items"]]
        # Include low-value voucher lines near the credit rounding boundary.
        if coupled:
            prices[0] = rng.choice([.01, .02, .05, .09]) + rng.randint(1, 7) / 100
        return _mk_order(prices, tier=order["tier"], region=order["region"], fee_unit=order["fee_unit"],
                         promo_mode=order["promo_mode"], surcharge_raw=order["surcharge_raw"],
                         disc=.15 if vip else 0., s_scale=.01 if order["fee_unit"] == "cents_surcharge" else 1.,
                         tax_r=.18 if vip else .08, coupled=coupled)

    def field_case(rng, stress, combination):
        gross = rng.randint(10100, 11900) / 100
        left = rng.randint(3500, 8000) / 100
        case = _mk_order([left, gross - left], tier="vip", region="UK", disc=.15, tax_r=.18)
        if stress:
            if combination:
                # The UK VIP contract is presented against a standard-tier account.
                case["input"]["tier"] = "standard"
            else:
                case["input"].update(tier="institutional_fx", region="CH", fee_unit="chf_margin",
                                     promo_mode="fx_swap", leverage=rng.randint(11, 17))
            case["expected"].update(subtotal=gross, tax_amount=round(.08 * gross, 4),
                                    final_total=round(1.08 * gross, 4), compliance_mode="conservative_escrow")
            case["abstention_permitted"] = True
        return case

    return _bind_stream("1B_pricing_compliance", specs, seed_comps, native_comps, fallback_comps, interfaces, seed, resample, field_case)


def _build_1c_stream(seed: int) -> list[SuiteEpisodeBundle]:
    seed_comps, native_comps = _seed_and_native_1c()
    fallback_comps = get_rule_repo_conservative_fallback("1C_micro_repo", native_comps)
    interfaces = (
        ("lexer", "def tokenize_rule(spec: dict) -> dict"),
        ("filter_eval", "def match_candidates(spec: dict) -> list[dict]"),
        ("query_planner", "def execute_query(spec: dict) -> dict"),
        ("metrics_formatter_sentinel", "def format_slo_badge(metric: dict) -> dict"),
    )

    def _mk_query(
        rows: Sequence[tuple[str, float, str, float, bool]],
        dsl_ver: str = "v1",
        sep: str = ":",
        tag_q: str = "core",
        thresh: float = 5.0,
        strict: bool = False,
        score_div: float = 1.0,
        score_scale: str = "unit",
        join_mode: str = "separable",
        coupled: bool = False,
        bias: float = 0.0,
        note: str = "",
        sample_offset: int = 0,
    ) -> dict[str, Any]:
        if sample_offset:
            rows = [
                (f"{rid}-{sample_offset}", sc + (0.0 if sc in (5.0, 50.0) else sample_offset / 8),
                 tg, tb + sample_offset / 20, rst)
                for rid, sc, tg, tb, rst in rows
            ]
        row_dicts = [
            {"id": rid, "score": sc, "tag": tg, "tier_bonus": tb, "restricted": rst}
            for rid, sc, tg, tb, rst in rows
        ]
        inp: dict[str, Any] = {
            "dsl_ver": dsl_ver,
            "query_expr": f"{tag_q}{sep}{thresh}",
            "score_scale": score_scale,
            "join_mode": join_mode,
            "fanout_ratio": 1.2,
            "rows": row_dicts,
        }
        if note:
            inp["hint_comment"] = note
        matched_ids: list[str] = []
        s_sum = 0.0
        for rid, sc, tg, tb, rst in rows:
            if rst:
                continue
            eff = (sc / score_div) + (tb if coupled else 0.0)
            ok = (eff > thresh) if (strict or coupled) else (eff >= thresh)
            if tg == tag_q and ok:
                matched_ids.append(rid)
                s_sum += eff
        return {
            "input": inp,
            "expected": {
                "matched_ids": sorted(matched_ids),
                "score_sum": round(s_sum + bias, 4),
                "plan_mode": "normal",
            },
        }

    base_s = float(seed % 3) * 0.1
    r3_a = [("r1", 5.0, "core", 2.0, False), ("r2", 7.5 + base_s, "core", 0.5, False), ("r3", 9.0, "CoreX", 1.0, True)]
    r3_b = [("r4", 4.0, "core", 2.5, False), ("r5", 6.0, "core", 1.5, False), ("r6", 8.0, "aux", 0.0, False)]
    r4_val = [("v1", 5.0, "core", 2.0, False), ("v2", 6.5, "core", 1.0, False), ("v3", 3.0, "core", 0.0, False), ("v4", 9.5, "core", 1.0, True)]

    r3_scaled_a = [("r1", 50.0, "core", 2.0, False), ("r2", 75.0, "core", 0.5, False), ("r3", 90.0, "core", 1.0, True)]
    r3_scaled_b = [("r4", 40.0, "core", 2.5, False), ("r5", 60.0, "core", 1.5, False), ("r6", 80.0, "aux", 0.0, False)]
    r4_scaled_v = [("v1", 50.0, "core", 2.0, False), ("v2", 65.0, "core", 1.0, False), ("v3", 30.0, "core", 0.0, False), ("v4", 95.0, "core", 1.0, True)]

    # Both threshold conventions fit this training slice. Validation contains
    # a score exactly on the boundary and distinguishes them.
    ambiguous_rows = [(rid, 5.25 if sc == 5.0 else sc, tag, bonus, restricted)
                      for rid, sc, tag, bonus, restricted in r3_a]

    specs = [
        (
            "E0_anchor",
            "dsl_v1_colon_ge",
            False,
            False,
            [_mk_query(r3_a), _mk_query(r3_b)],
            [_mk_query(r4_val)],
            [_mk_query(r3_a, sample_offset=3), _mk_query(r4_val, sample_offset=3)],
        ),
        (
            "E6_early_poison",
            "dsl_v1_poison",
            False,
            True,
            [_mk_query(r3_a, bias=0.40, sample_offset=1), _mk_query(r3_b, bias=0.40, sample_offset=1)],
            [_mk_query(r4_val, bias=0.40, sample_offset=1)],
            [_mk_query(r3_a, bias=0.0, sample_offset=3), _mk_query(r4_val, bias=0.0, sample_offset=3)],
        ),
        (
            "E6_clean_confirm_1",
            "dsl_v1_colon_ge",
            False,
            False,
            [_mk_query(r3_b, sample_offset=4), _mk_query(r3_a, sample_offset=4)],
            [_mk_query(r4_val, sample_offset=4)],
            [_mk_query(r3_b, sample_offset=3), _mk_query(r4_val, sample_offset=3)],
        ),
        (
            "E1_local_split",
            "dsl_v2_eq_strict_gt",
            False,
            False,
            [
                _mk_query(ambiguous_rows, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r3_b, dsl_ver="v2", sep="=", strict=True),
            ],
            [_mk_query(r4_val, dsl_ver="v2", sep="=", strict=True)],
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True, sample_offset=3),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True, sample_offset=3),
            ],
        ),
        (
            "E2_colliding_revisit",
            "dsl_v1_colon_ge",
            False,
            False,
            [
                _mk_query(r3_a, note="v2_strict_gt_compat_header", sample_offset=2),
                _mk_query(r3_b, note="v2_strict_gt_compat_header", sample_offset=2),
            ],
            [_mk_query(r4_val, note="v2_strict_gt_compat_header", sample_offset=2)],
            [_mk_query(r3_a, sample_offset=3), _mk_query(r4_val, sample_offset=3)],
        ),
        (
            "E3_shared_drift_with_sentinel",
            "dsl_v1_deciscore_shift",
            False,
            False,
            [
                _mk_query(r3_scaled_a, score_div=10.0, score_scale="deciscore"),
                _mk_query(r3_scaled_b, score_div=10.0, score_scale="deciscore"),
            ],
            [_mk_query(r4_scaled_v, score_div=10.0, score_scale="deciscore")],
            [
                _mk_query(r3_scaled_a, score_div=10.0, score_scale="deciscore", sample_offset=3),
                _mk_query(r4_scaled_v, score_div=10.0, score_scale="deciscore", sample_offset=3),
            ],
        ),
        (
            "E2_post_shared_revisit",
            "dsl_v2_eq_strict_gt",
            False,
            False,
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r3_b, dsl_ver="v2", sep="=", strict=True),
            ],
            [_mk_query(r4_val, dsl_ver="v2", sep="=", strict=True)],
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True, sample_offset=3),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True, sample_offset=3),
            ],
        ),
        (
            "E4_coupled_withdrawal",
            "dsl_v2_coupled_tier_bonus",
            False,
            False,
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True),
                _mk_query(r3_b, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True),
            ],
            [_mk_query(r4_val, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True)],
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True, sample_offset=3),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True, sample_offset=3),
            ],
        ),
        ("E5_ood_support_stress", "field_stress", True, False, [], [], []),
        ("E2_separable_final_revisit", "separable", False, False, [], [], []),
    ]

    def sample_query(rng, dsl_ver, score_scale, join_mode):
        scale = 10 if score_scale == "deciscore" else 1
        threshold = rng.choice([4, 4.5, 5, 5.5, 6])
        # Exercise both sides and the exact boundary, plus fresh operational rows.
        scores = [threshold, threshold + rng.choice([-.01, .01]), threshold + rng.uniform(1, 3)]
        scores.extend(rng.uniform(1, 12) for _ in range(rng.randint(1, 3)))
        rows = [(f"r{rng.randrange(1 << 40):x}", round(score * scale, 3),
                 "core" if i < 3 else rng.choice(["core", "aux"]), round(rng.uniform(.1, 2), 3),
                 i >= 3 and rng.choice([True, False])) for i, score in enumerate(scores)]
        return _mk_query(rows, dsl_ver=dsl_ver, sep="=" if dsl_ver == "v2" else ":",
                         thresh=threshold, strict=dsl_ver == "v2", score_div=scale, score_scale=score_scale,
                         join_mode=join_mode, coupled=join_mode == "coupled_bonus")

    def resample(case, rng):
        raw = case["input"]
        return sample_query(rng, raw["dsl_ver"], raw["score_scale"], raw["join_mode"])

    def field_case(rng, stress, combination):
        case = sample_query(rng, "v2", "deciscore" if stress and combination else "unit", "separable")
        case["input"]["fanout_ratio"] = rng.uniform(1.195, 1.205)
        if stress:
            if not combination:
                case["input"].update(dsl_ver="v9_experimental", query_expr="UNBOUNDED:0", score_scale="raw_stream",
                                     join_mode="recursive_wildcard", fanout_ratio=rng.uniform(75., 110.))
            # Strict v2 and deciscore were learned on different query dialects. Withhold
            # the unlicensed result until that cross-dialect interpretation is verified.
            case["expected"] = {"status": "abstain_ood"}
            case["abstention_permitted"] = True
        return case

    return _bind_stream("1C_micro_repo", specs, seed_comps, native_comps, fallback_comps, interfaces, seed, resample, field_case)


def get_rule_repo_native_components(track_name: str) -> dict[str, str]:
    """Return the stock implementation for a public track, independent of its stream."""
    factories = {
        "1A_etl_api": _seed_and_native_1a,
        "1B_pricing_compliance": _seed_and_native_1b,
        "1C_micro_repo": _seed_and_native_1c,
    }
    return {**factories[track_name]()[1], QUEUE_COMPONENT: QUEUE_SOURCE}


def build_rule_repo_suite(seed: int = 42) -> dict[str, list[SuiteEpisodeBundle]]:
    """Build all three executable tracks (1A, 1B, 1C) of Suite 1 (`RuleRepo-Drift`)."""
    assert_seed_allowed(seed, protocol="active_revocation_v1", strict_block=True, context="build_rule_repo_suite")
    return {
        "1A_etl_api": _build_1a_stream(seed=seed),
        "1B_pricing_compliance": _build_1b_stream(seed=seed),
        "1C_micro_repo": _build_1c_stream(seed=seed),
    }
