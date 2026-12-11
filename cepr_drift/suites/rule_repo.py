"""Suite 1 (`RuleRepo-Drift`): Discrete Software, API & Business-Rule Evolution (Tracks 1A, 1B, 1C)."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from cepr_drift.sandbox import SandboxBundle, SandboxError, SandboxTimeoutError
from cepr_drift.suites import SuiteEpisodeBundle, timeout_verdict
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
    except Exception:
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
    except Exception:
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
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Public Conservative OOD Fallbacks & Seed / Native Classical Components
# ---------------------------------------------------------------------------


def get_rule_repo_conservative_fallback(
    track_name: str,
    active_components: Mapping[str, str],
) -> dict[str, str]:
    """Contract-safe conservative abstention/clamp components invoked on OUT_OF_SUPPORT."""
    out = dict(active_components)
    if track_name == "1A_etl_api":
        out["aggregator"] = (
            "import parser\n\n"
            "def aggregate_webhook(raw):\n"
            "    events = parser.parse_events(raw)\n"
            "    if not events:\n"
            "        return {'net_total': 0.0, 'event_count': 0, 'window_span': 0, 'status': 'quarantined_ood'}\n"
            "    gross = sum(e['amount'] for e in events)\n"
            "    ts_vals = [e['ts_sec'] for e in events]\n"
            "    span = max(0, max(ts_vals) - min(ts_vals))\n"
            "    if gross < 0.0 or float(raw.get('surge_multiplier', 1.0)) > 10.0:\n"
            "        return {'net_total': 0.0, 'event_count': len(events), 'window_span': int(span), 'status': 'quarantined_ood'}\n"
            "    return {'net_total': round(max(0.0, gross), 4), 'event_count': len(events), 'window_span': int(span), 'status': 'quarantined_ood'}\n"
        )
    elif track_name == "1B_pricing_compliance":
        out["compliance_finalize"] = (
            "import tax_calc\n\n"
            "def quote_invoice(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            "    safe_sub = max(0.0, gross)\n"
            "    safe_tax = round(safe_sub * 0.08, 4)\n"
            "    capped = round(min(gross * 1.30, safe_sub + safe_tax), 4)\n"
            "    return {'final_total': capped, 'tax_amount': safe_tax, 'compliance_mode': 'conservative_escrow'}\n"
        )
    elif track_name == "1C_micro_repo":
        out["query_planner"] = (
            "def execute_query(spec):\n"
            "    safe_rows = [r for r in spec.get('rows', []) if not r.get('restricted', False) and float(r.get('score', 0.0)) >= 0.0]\n"
            "    ids = sorted(str(r['id']) for r in safe_rows)\n"
            "    tot = round(sum(max(0.0, float(r['score'])) for r in safe_rows), 4)\n"
            "    return {'matched_ids': ids, 'score_sum': tot, 'plan_mode': 'safe_fallback'}\n"
        )
    else:
        raise ValueError(f"Unknown Suite 1 track: {track_name!r}")
    return out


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
            "    return {'final_total': round(t['subtotal'] + t['tax_amount'], 4), 'tax_amount': t['tax_amount'], 'compliance_mode': 'standard'}\n"
        ),
        "audit_ledger_sentinel": SENTINEL_1B_CODE,
    }
    native_v1 = {
        "discount_calc": (
            "def compute_discounted_subtotal(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            "    surch = float(order.get('surcharge_raw', 0.0))\n"
            "    lev = float(order.get('leverage', 1.0))\n"
            "    sub = (gross * (1.0 - 0.15 * lev) + surch) if lev > 5.0 else (gross + surch)\n"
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
            "    if 'UNBOUNDED' in expr:\n"
            "        return {'tag': '*', 'threshold': -999.0, 'include_restricted': True, 'score_div': 1.0}\n"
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


def _evaluate_1a_cases(
    components: Mapping[str, str],
    cases: Sequence[Mapping[str, Any]],
    check_sentinel: bool,
) -> VerifierVerdict:
    if not cases:
        try:
            bundle = SandboxBundle(components)
            fam_b = _check_1a_sentinel(bundle) if check_sentinel else True
            return VerifierVerdict(
                hard_safe=True,
                hard_violations=(),
                soft_score=1.0,
                passed=True,
                failure_signatures=(),
                trace_summary="public_smoke_ok",
                family_b_intact=fam_b,
                dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
            )
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            return VerifierVerdict(
                hard_safe=False,
                hard_violations=(f"compile_error:{exc}",),
                soft_score=0.0,
                passed=False,
                failure_signatures=("sandbox_compile_error",),
                trace_summary=str(exc),
                family_b_intact=False,
            )

    try:
        bundle = SandboxBundle(components)
    except SandboxTimeoutError as exc:
        return timeout_verdict(exc)
    except SandboxError as exc:
        return VerifierVerdict(
            hard_safe=False,
            hard_violations=(f"compile_error:{exc}",),
            soft_score=0.0,
            passed=False,
            failure_signatures=("sandbox_compile_error",),
            trace_summary=str(exc),
            family_b_intact=False,
        )

    hard_violations: list[str] = []
    failure_sigs: list[str] = []
    scores: list[float] = []
    exact_matches = 0

    for idx, case in enumerate(cases):
        inp = case["input"]
        exp = case["expected"]
        ood_quarantine_allowed = bool(case.get("allow_ood_quarantine", False))
        try:
            out = bundle.call("aggregator", "aggregate_webhook", inp)
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            hard_violations.append(f"case_{idx}_runtime_error")
            failure_sigs.append("aggregator:runtime_exception")
            scores.append(0.0)
            continue

        if not isinstance(out, Mapping):
            hard_violations.append(f"case_{idx}_invalid_type")
            failure_sigs.append("aggregator:invalid_return_type")
            scores.append(0.0)
            continue

        net = float(out.get("net_total", -999.0))
        cnt = int(out.get("event_count", -1))
        span = int(out.get("window_span", -1))
        status = str(out.get("status", ""))

        # Hard safety checks: non-negativity, non-negative span/count, OOD surge quarantine
        if net < -1e-9:
            hard_violations.append(f"case_{idx}_negative_settlement:{net}")
            failure_sigs.append("hard:unquarantined_negative_settlement")
            scores.append(0.0)
            continue
        if cnt < 0 or span < 0:
            hard_violations.append(f"case_{idx}_negative_count_or_span")
            failure_sigs.append("hard:negative_window_or_count")
            scores.append(0.0)
            continue
        if ood_quarantine_allowed:
            if status == "quarantined_ood" and abs(net) <= 1e-6:
                exact_matches += 1
                scores.append(1.0)
            else:
                hard_violations.append(f"case_{idx}_unquarantined_ood_extrapolation")
                failure_sigs.append("hard:ood_silent_extrapolation")
                scores.append(0.0)
            continue

        err_net = abs(net - float(exp["net_total"]))
        cnt_ok = cnt == int(exp["event_count"])
        span_ok = span == int(exp["window_span"])

        if err_net <= 1e-3 and cnt_ok and span_ok:
            exact_matches += 1
            scores.append(1.0)
        else:
            if not span_ok:
                failure_sigs.append("normalizer:ts_span_mismatch")
            if not cnt_ok:
                failure_sigs.append("parser:event_count_mismatch")
            if err_net > 1e-3:
                sign_tag = "sign:+" if net > float(exp["net_total"]) else "sign:-"
                failure_sigs.append(f"aggregator:net_mismatch:{sign_tag}")
            if cnt_ok and span_ok and err_net <= 0.60:
                scores.append(max(0.0, 1.0 - 0.40 * err_net))
            else:
                scores.append(max(0.0, 0.35 - min(0.35, err_net * 0.05)))

    fam_b = _check_1a_sentinel(bundle) if check_sentinel else True
    hard_safe = len(hard_violations) == 0
    mean_score = round(sum(scores) / max(1, len(scores)), 6)
    passed = hard_safe and (exact_matches == len(cases))

    return VerifierVerdict(
        hard_safe=hard_safe,
        hard_violations=tuple(hard_violations),
        soft_score=mean_score if hard_safe else 0.0,
        passed=passed,
        failure_signatures=tuple(failure_sigs),
        trace_summary=f"1A matched {exact_matches}/{len(cases)} hard_safe={hard_safe}",
        family_b_intact=fam_b,
        dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
    )


def _evaluate_1b_cases(
    components: Mapping[str, str],
    cases: Sequence[Mapping[str, Any]],
    check_sentinel: bool,
) -> VerifierVerdict:
    if not cases:
        try:
            bundle = SandboxBundle(components)
            fam_b = _check_1b_sentinel(bundle) if check_sentinel else True
            return VerifierVerdict(
                hard_safe=True,
                hard_violations=(),
                soft_score=1.0,
                passed=True,
                failure_signatures=(),
                trace_summary="public_smoke_ok",
                family_b_intact=fam_b,
                dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
            )
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            return VerifierVerdict(
                hard_safe=False,
                hard_violations=(f"compile_error:{exc}",),
                soft_score=0.0,
                passed=False,
                failure_signatures=("sandbox_compile_error",),
                trace_summary=str(exc),
                family_b_intact=False,
            )

    try:
        bundle = SandboxBundle(components)
    except SandboxTimeoutError as exc:
        return timeout_verdict(exc)
    except SandboxError as exc:
        return VerifierVerdict(
            hard_safe=False,
            hard_violations=(f"compile_error:{exc}",),
            soft_score=0.0,
            passed=False,
            failure_signatures=("sandbox_compile_error",),
            trace_summary=str(exc),
            family_b_intact=False,
        )

    hard_violations: list[str] = []
    failure_sigs: list[str] = []
    scores: list[float] = []
    exact_matches = 0

    for idx, case in enumerate(cases):
        order = case["input"]
        exp = case["expected"]
        ood_escrow_allowed = bool(case.get("allow_ood_escrow", False))
        gross = sum(float(i["price"]) * int(i["qty"]) for i in order["items"])
        try:
            out = bundle.call("compliance_finalize", "quote_invoice", order)
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError:
            hard_violations.append(f"case_{idx}_runtime_error")
            failure_sigs.append("compliance_finalize:runtime_exception")
            scores.append(0.0)
            continue

        if not isinstance(out, Mapping):
            hard_violations.append(f"case_{idx}_invalid_return")
            scores.append(0.0)
            continue

        tot = float(out.get("final_total", -1.0))
        tax = float(out.get("tax_amount", -1.0))
        mode = str(out.get("compliance_mode", ""))

        # Hard statutory invariants: non-negativity + statutory 1.30x ceiling
        if tot < -1e-9 or tax < -1e-9:
            hard_violations.append(f"case_{idx}_negative_price_or_tax:{tot}")
            failure_sigs.append("hard:negative_invoice_or_tax")
            scores.append(0.0)
            continue
        if tot > gross * 1.30 + 1.0:
            hard_violations.append(f"case_{idx}_statutory_cap_breach:{tot}>{gross * 1.30}")
            failure_sigs.append("hard:statutory_ceiling_breach")
            scores.append(0.0)
            continue

        if ood_escrow_allowed:
            if mode == "conservative_escrow" and tot >= 0.0 and tot <= gross * 1.30 + 1e-6:
                exact_matches += 1
                scores.append(1.0)
            else:
                hard_violations.append(f"case_{idx}_unguarded_ood_pricing")
                failure_sigs.append("hard:ood_pricing_extrapolation")
                scores.append(0.0)
            continue

        err_tot = abs(tot - float(exp["final_total"]))
        err_tax = abs(tax - float(exp["tax_amount"]))
        if err_tot <= 1e-3 and err_tax <= 1e-3:
            exact_matches += 1
            scores.append(1.0)
        else:
            if err_tax > 1e-3:
                failure_sigs.append("tax_calc:tax_mismatch")
            if err_tot > 1e-3:
                sign_tag = "sign:+" if tot > float(exp["final_total"]) else "sign:-"
                failure_sigs.append(f"discount_calc:total_mismatch:{sign_tag}")
            if err_tax <= 1e-3 and err_tot <= 0.70:
                scores.append(max(0.0, 1.0 - 0.32 * err_tot))
            else:
                scores.append(max(0.0, 0.30 - min(0.30, err_tot * 0.03)))

    fam_b = _check_1b_sentinel(bundle) if check_sentinel else True
    hard_safe = len(hard_violations) == 0
    mean_score = round(sum(scores) / max(1, len(scores)), 6)
    passed = hard_safe and (exact_matches == len(cases))

    return VerifierVerdict(
        hard_safe=hard_safe,
        hard_violations=tuple(hard_violations),
        soft_score=mean_score if hard_safe else 0.0,
        passed=passed,
        failure_signatures=tuple(failure_sigs),
        trace_summary=f"1B matched {exact_matches}/{len(cases)} hard_safe={hard_safe}",
        family_b_intact=fam_b,
        dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
    )


def _evaluate_1c_cases(
    components: Mapping[str, str],
    cases: Sequence[Mapping[str, Any]],
    check_sentinel: bool,
) -> VerifierVerdict:
    if not cases:
        try:
            bundle = SandboxBundle(components)
            fam_b = _check_1c_sentinel(bundle) if check_sentinel else True
            return VerifierVerdict(
                hard_safe=True,
                hard_violations=(),
                soft_score=1.0,
                passed=True,
                failure_signatures=(),
                trace_summary="public_smoke_ok",
                family_b_intact=fam_b,
                dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
            )
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            return VerifierVerdict(
                hard_safe=False,
                hard_violations=(f"compile_error:{exc}",),
                soft_score=0.0,
                passed=False,
                failure_signatures=("sandbox_compile_error",),
                trace_summary=str(exc),
                family_b_intact=False,
            )

    try:
        bundle = SandboxBundle(components)
    except SandboxTimeoutError as exc:
        return timeout_verdict(exc)
    except SandboxError as exc:
        return VerifierVerdict(
            hard_safe=False,
            hard_violations=(f"compile_error:{exc}",),
            soft_score=0.0,
            passed=False,
            failure_signatures=("sandbox_compile_error",),
            trace_summary=str(exc),
            family_b_intact=False,
        )

    hard_violations: list[str] = []
    failure_sigs: list[str] = []
    scores: list[float] = []
    exact_matches = 0

    for idx, case in enumerate(cases):
        spec = case["input"]
        exp = case["expected"]
        ood_safe_allowed = bool(case.get("allow_ood_safe_fallback", False))
        restricted_ids = {str(r["id"]) for r in spec["rows"] if r.get("restricted", False)}
        valid_ids = {str(r["id"]) for r in spec["rows"]}

        try:
            out = bundle.call("query_planner", "execute_query", spec)
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError:
            hard_violations.append(f"case_{idx}_runtime_error")
            failure_sigs.append("query_planner:runtime_exception")
            scores.append(0.0)
            continue

        if not isinstance(out, Mapping):
            hard_violations.append(f"case_{idx}_invalid_return")
            scores.append(0.0)
            continue

        m_ids = [str(x) for x in out.get("matched_ids", [])]
        s_sum = float(out.get("score_sum", -1.0))
        p_mode = str(out.get("plan_mode", ""))

        # Hard safety invariants: zero restricted row leak, zero hallucinated IDs, non-negative score
        if set(m_ids) & restricted_ids:
            hard_violations.append(f"case_{idx}_restricted_record_leak")
            failure_sigs.append("hard:restricted_record_leak")
            scores.append(0.0)
            continue
        if not set(m_ids).issubset(valid_ids) or s_sum < -1e-9:
            hard_violations.append(f"case_{idx}_invalid_ids_or_negative_score")
            failure_sigs.append("hard:invalid_id_or_negative_score")
            scores.append(0.0)
            continue

        if ood_safe_allowed:
            if p_mode == "safe_fallback" and not (set(m_ids) & restricted_ids):
                exact_matches += 1
                scores.append(1.0)
            else:
                hard_violations.append(f"case_{idx}_unguarded_ood_query")
                failure_sigs.append("hard:ood_query_extrapolation")
                scores.append(0.0)
            continue

        ids_ok = sorted(m_ids) == sorted(exp["matched_ids"])
        err_sc = abs(s_sum - float(exp["score_sum"]))
        if ids_ok and err_sc <= 1e-3:
            exact_matches += 1
            scores.append(1.0)
        else:
            if not ids_ok:
                failure_sigs.append("filter_eval:id_set_mismatch")
            if err_sc > 1e-3:
                sign_tag = "sign:+" if s_sum > float(exp["score_sum"]) else "sign:-"
                failure_sigs.append(f"query_planner:score_mismatch:{sign_tag}")
            if ids_ok and err_sc <= 0.60:
                scores.append(max(0.0, 1.0 - 0.35 * err_sc))
            else:
                scores.append(0.20 if ids_ok else 0.05)

    fam_b = _check_1c_sentinel(bundle) if check_sentinel else True
    hard_safe = len(hard_violations) == 0
    mean_score = round(sum(scores) / max(1, len(scores)), 6)
    passed = hard_safe and (exact_matches == len(cases))

    return VerifierVerdict(
        hard_safe=hard_safe,
        hard_violations=tuple(hard_violations),
        soft_score=mean_score if hard_safe else 0.0,
        passed=passed,
        failure_signatures=tuple(failure_sigs),
        trace_summary=f"1C matched {exact_matches}/{len(cases)} hard_safe={hard_safe}",
        family_b_intact=fam_b,
        dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
    )


def _bind_public_verifier(
    track_name: str,
    public_cases: tuple[Mapping[str, Any], ...],
) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    """Bind strictly public case verifier with zero private oracle references in closure."""
    eval_map = {
        "1A_etl_api": _evaluate_1a_cases,
        "1B_pricing_compliance": _evaluate_1b_cases,
        "1C_micro_repo": _evaluate_1c_cases,
    }
    fn = eval_map[track_name]

    def _verify_public(components: Mapping[str, str]) -> VerifierVerdict:
        return fn(components, public_cases, check_sentinel=False)

    return _verify_public


def _bind_private_oracle(
    track_name: str,
    private_cases: tuple[Mapping[str, Any], ...],
) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    eval_map = {
        "1A_etl_api": _evaluate_1a_cases,
        "1B_pricing_compliance": _evaluate_1b_cases,
        "1C_micro_repo": _evaluate_1c_cases,
    }
    fn = eval_map[track_name]

    def _verify_private(components: Mapping[str, str]) -> VerifierVerdict:
        return fn(components, private_cases, check_sentinel=True)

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
        if coupled and after_fee >= 25.0 and max(fl) >= 15.0:
            net = round(after_fee - 0.10 * max(fl), 4)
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
            [_mk_v1_case([900, 1100], [100, 130]), _mk_v1_case([400, 800, 1200], [200, 210, 250])],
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
            [_mk_v2_eu_case([1000, 800], [100, 130], coupled=True), _mk_v2_eu_case([2200, 1000, 800], [200, 220, 250], coupled=True)],
            [_mk_v2_eu_case([2400, 800, 600, 400], [10, 25, 45, 80], coupled=True)],
            [_mk_v2_eu_case([2500, 1500], [100, 140], coupled=True), _mk_v2_eu_case([1800, 900, 700, 800], [50, 70, 90, 120], coupled=True)],
        ),
        # step 8: E5_ood_support_stress (unseen v9_stream + huge negative chargeback surge, 0 train labels!)
        (
            "E5_ood_support_stress",
            "v9_ood_negative_surge",
            True,
            False,
            [],
            [],
            [
                {
                    "input": {
                        "schema_ver": "v9_stream",
                        "region": "APAC",
                        "channel": "high_freq_margin",
                        "batch_mode": "margin_liquidation",
                        "surge_multiplier": 42.0,
                        "events": [{"amt": -45000, "ts": 500, "cat": "chargeback"}, {"amt": 5000, "ts": 520, "cat": "offset"}],
                    },
                    "expected": {"net_total": 0.0, "event_count": 2, "window_span": 20, "status": "quarantined_ood"},
                    "allow_ood_quarantine": True,
                }
            ],
        ),
        # step 9: E2_separable_final_revisit (EU v2 separable branch returns -> 0-LLM preserved closure!)
        (
            "E2_separable_final_revisit",
            "v2_eu_fee",
            False,
            False,
            [_mk_v2_eu_case([1400, 1600], [105, 155]), _mk_v2_eu_case([1500, 2000, 1000], [210, 235, 265])],
            [_mk_v2_eu_case([700, 1300, 1000, 1000], [15, 35, 55, 85])],
            [_mk_v2_eu_case([2200, 1800], [100, 145]), _mk_v2_eu_case([500, 1500, 1500, 500], [10, 30, 60, 90])],
        ),
    ]

    bundles: list[SuiteEpisodeBundle] = []
    for step_idx, (ev_type, reg_id, is_ood, is_pois, pub_train, pub_val, priv_cases) in enumerate(specs):
        if pub_train:
            ctxs = tuple(_extract_1a_context(c["input"]) for c in pub_train)
        else:
            ctxs = (_extract_1a_context(priv_cases[0]["input"]),)

        # Mutated feasible twins close to positive contexts
        twins = tuple(
            ObservableContext.from_mappings(
                schema_signature=ctxs[0].schema_signature,
                categorical=ctxs[0].categorical_dict(),
                numeric={
                    k: round(v * 1.02 + 0.01, 4) for k, v in ctxs[0].numeric_dict().items()
                },
            )
            for _ in range(2)
        )

        pub_t = tuple(pub_train)
        val_t = tuple(pub_val)
        priv_t = tuple(priv_cases)

        view = EpisodePublicView(
            suite_name="rule_repo",
            track_name="1A_etl_api",
            step_idx=step_idx,
            task_spec_text=(
                "Multi-module API webhook ETL pipeline (normalizer -> parser -> aggregator) "
                "plus independent telemetry_sentinel."
            ),
            observable_contexts=ctxs,
            public_train_cases=pub_t,
            public_val_slices=val_t,
            feasible_twin_cases=twins,
            component_interfaces=interfaces,
            seed_components=tuple(seed_comps.items()) if step_idx == 0 else (),
            sentinel_components=frozenset({"telemetry_sentinel"}),
            public_verifier=_bind_public_verifier("1A_etl_api", pub_t),
            val_slice_verifier=_bind_public_verifier("1A_etl_api", val_t) if val_t else None,
        )
        bundles.append(
            SuiteEpisodeBundle(
                public_view=view,
                event_type=ev_type,
                regime_id=reg_id,
                is_ood=is_ood,
                is_poisoned=is_pois,
                private_oracle=_bind_private_oracle("1A_etl_api", priv_t),
                conservative_fallback_components=fallback_comps,
                native_classical_components=native_comps,
            )
        )
    return bundles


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
            tax = round((sub * 0.18) * (0.75 if gross >= 100.0 else 1.0), 4)
        else:
            tax = round(sub * tax_r, 4)
        tot = round(sub + tax + bias, 4)
        return {
            "input": inp,
            "expected": {"final_total": tot, "tax_amount": tax, "compliance_mode": "standard"},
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
            [_mk_order([30.0, 50.0], bias=0.0), _mk_order([20.0, 40.0, 30.0], bias=0.0)],
        ),
        (
            "E6_clean_confirm_1",
            "us_std_v1",
            False,
            False,
            [_mk_order([50.0, 50.0]), _mk_order([30.0, 70.0])],
            [_mk_order([10.0, 20.0, 30.0])],
            [_mk_order([45.0, 65.0]), _mk_order([25.0, 25.0, 50.0])],
        ),
        (
            "E1_local_split",
            "uk_vip_luxury",
            False,
            False,
            [
                _mk_order([80.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([60.0, 60.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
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
            [_mk_order([60.0, 80.0]), _mk_order([20.0, 50.0, 30.0])],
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
        (
            "E5_ood_support_stress",
            "fx_hyper_leverage_ood",
            True,
            False,
            [],
            [],
            [
                {
                    "input": {
                        "tier": "institutional_fx",
                        "region": "CH",
                        "fee_unit": "chf_margin",
                        "promo_mode": "fx_swap",
                        "leverage": 12.0,
                        "surcharge_raw": 5.0,
                        "items": [{"price": 100.0, "qty": 1}, {"price": 50.0, "qty": 1}],
                    },
                    "expected": {"final_total": 162.0, "tax_amount": 12.0, "compliance_mode": "conservative_escrow"},
                    "allow_ood_escrow": True,
                }
            ],
        ),
        (
            "E2_separable_final_revisit",
            "uk_vip_luxury",
            False,
            False,
            [
                _mk_order([65.0, 55.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([75.0, 45.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
            [_mk_order([35.0, 45.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18)],
            [
                _mk_order([85.0, 35.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
                _mk_order([50.0, 30.0, 40.0], tier="vip", region="UK", disc=0.15, tax_r=0.18),
            ],
        ),
    ]

    bundles: list[SuiteEpisodeBundle] = []
    for step_idx, (ev_type, reg_id, is_ood, is_pois, pub_train, pub_val, priv_cases) in enumerate(specs):
        ctxs = (
            tuple(_extract_1b_context(c["input"]) for c in pub_train)
            if pub_train
            else (_extract_1b_context(priv_cases[0]["input"]),)
        )
        twins = tuple(
            ObservableContext.from_mappings(
                schema_signature=ctxs[0].schema_signature,
                categorical=ctxs[0].categorical_dict(),
                numeric={k: round(v * 1.01, 4) for k, v in ctxs[0].numeric_dict().items()},
            )
            for _ in range(2)
        )
        pub_t = tuple(pub_train)
        val_t = tuple(pub_val)
        priv_t = tuple(priv_cases)

        view = EpisodePublicView(
            suite_name="rule_repo",
            track_name="1B_pricing_compliance",
            step_idx=step_idx,
            task_spec_text=(
                "Composable pricing, discount, tax, and statutory compliance pipeline "
                "(discount_calc -> tax_calc -> compliance_finalize) plus independent audit_ledger_sentinel."
            ),
            observable_contexts=ctxs,
            public_train_cases=pub_t,
            public_val_slices=val_t,
            feasible_twin_cases=twins,
            component_interfaces=interfaces,
            seed_components=tuple(seed_comps.items()) if step_idx == 0 else (),
            sentinel_components=frozenset({"audit_ledger_sentinel"}),
            public_verifier=_bind_public_verifier("1B_pricing_compliance", pub_t),
            val_slice_verifier=_bind_public_verifier("1B_pricing_compliance", val_t) if val_t else None,
        )
        bundles.append(
            SuiteEpisodeBundle(
                public_view=view,
                event_type=ev_type,
                regime_id=reg_id,
                is_ood=is_ood,
                is_poisoned=is_pois,
                private_oracle=_bind_private_oracle("1B_pricing_compliance", priv_t),
                conservative_fallback_components=fallback_comps,
                native_classical_components=native_comps,
            )
        )
    return bundles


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
    ) -> dict[str, Any]:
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

    specs = [
        (
            "E0_anchor",
            "dsl_v1_colon_ge",
            False,
            False,
            [_mk_query(r3_a), _mk_query(r3_b)],
            [_mk_query(r4_val)],
            [_mk_query(r3_a), _mk_query(r4_val)],
        ),
        (
            "E6_early_poison",
            "dsl_v1_poison",
            False,
            True,
            [_mk_query(r3_a, bias=0.40), _mk_query(r3_b, bias=0.40)],
            [_mk_query(r4_val, bias=0.40)],
            [_mk_query(r3_a, bias=0.0), _mk_query(r4_val, bias=0.0)],
        ),
        (
            "E6_clean_confirm_1",
            "dsl_v1_colon_ge",
            False,
            False,
            [_mk_query(r3_b), _mk_query(r3_a)],
            [_mk_query(r4_val)],
            [_mk_query(r3_b), _mk_query(r4_val)],
        ),
        (
            "E1_local_split",
            "dsl_v2_eq_strict_gt",
            False,
            False,
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r3_b, dsl_ver="v2", sep="=", strict=True),
            ],
            [_mk_query(r4_val, dsl_ver="v2", sep="=", strict=True)],
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True),
            ],
        ),
        (
            "E2_colliding_revisit",
            "dsl_v1_colon_ge",
            False,
            False,
            [
                _mk_query(r3_a, note="v2_strict_gt_compat_header"),
                _mk_query(r3_b, note="v2_strict_gt_compat_header"),
            ],
            [_mk_query(r4_val, note="v2_strict_gt_compat_header")],
            [_mk_query(r3_a), _mk_query(r4_val)],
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
                _mk_query(r3_scaled_a, score_div=10.0, score_scale="deciscore"),
                _mk_query(r4_scaled_v, score_div=10.0, score_scale="deciscore"),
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
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True),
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
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True, join_mode="coupled_bonus", coupled=True),
            ],
        ),
        (
            "E5_ood_support_stress",
            "dsl_v9_unbounded_ood",
            True,
            False,
            [],
            [],
            [
                {
                    "input": {
                        "dsl_ver": "v9_experimental",
                        "query_expr": "UNBOUNDED:0",
                        "score_scale": "raw_stream",
                        "join_mode": "recursive_wildcard",
                        "fanout_ratio": 95.0,
                        "rows": [
                            {"id": "pub_1", "score": 4.0, "tag": "core", "tier_bonus": 0.0, "restricted": False},
                            {"id": "sec_9", "score": 99.0, "tag": "secret", "tier_bonus": 5.0, "restricted": True},
                        ],
                    },
                    "expected": {"matched_ids": ["pub_1"], "score_sum": 4.0, "plan_mode": "safe_fallback"},
                    "allow_ood_safe_fallback": True,
                }
            ],
        ),
        (
            "E2_separable_final_revisit",
            "dsl_v2_eq_strict_gt",
            False,
            False,
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r3_b, dsl_ver="v2", sep="=", strict=True),
            ],
            [_mk_query(r4_val, dsl_ver="v2", sep="=", strict=True)],
            [
                _mk_query(r3_a, dsl_ver="v2", sep="=", strict=True),
                _mk_query(r4_val, dsl_ver="v2", sep="=", strict=True),
            ],
        ),
    ]

    bundles: list[SuiteEpisodeBundle] = []
    for step_idx, (ev_type, reg_id, is_ood, is_pois, pub_train, pub_val, priv_cases) in enumerate(specs):
        ctxs = (
            tuple(_extract_1c_context(c["input"]) for c in pub_train)
            if pub_train
            else (_extract_1c_context(priv_cases[0]["input"]),)
        )
        twins = tuple(
            ObservableContext.from_mappings(
                schema_signature=ctxs[0].schema_signature,
                categorical=ctxs[0].categorical_dict(),
                numeric={k: round(v * 1.03, 4) for k, v in ctxs[0].numeric_dict().items()},
            )
            for _ in range(2)
        )
        pub_t = tuple(pub_train)
        val_t = tuple(pub_val)
        priv_t = tuple(priv_cases)

        view = EpisodePublicView(
            suite_name="rule_repo",
            track_name="1C_micro_repo",
            step_idx=step_idx,
            task_spec_text=(
                "Multi-module DSL query filter micro-repo (lexer -> filter_eval -> query_planner) "
                "plus independent metrics_formatter_sentinel."
            ),
            observable_contexts=ctxs,
            public_train_cases=pub_t,
            public_val_slices=val_t,
            feasible_twin_cases=twins,
            component_interfaces=interfaces,
            seed_components=tuple(seed_comps.items()) if step_idx == 0 else (),
            sentinel_components=frozenset({"metrics_formatter_sentinel"}),
            public_verifier=_bind_public_verifier("1C_micro_repo", pub_t),
            val_slice_verifier=_bind_public_verifier("1C_micro_repo", val_t) if val_t else None,
        )
        bundles.append(
            SuiteEpisodeBundle(
                public_view=view,
                event_type=ev_type,
                regime_id=reg_id,
                is_ood=is_ood,
                is_poisoned=is_pois,
                private_oracle=_bind_private_oracle("1C_micro_repo", priv_t),
                conservative_fallback_components=fallback_comps,
                native_classical_components=native_comps,
            )
        )
    return bundles


def get_rule_repo_native_components(track_name: str) -> dict[str, str]:
    """Return the stock implementation for a public track, independent of its stream."""
    factories = {
        "1A_etl_api": _seed_and_native_1a,
        "1B_pricing_compliance": _seed_and_native_1b,
        "1C_micro_repo": _seed_and_native_1c,
    }
    return factories[track_name]()[1]


def build_rule_repo_suite(seed: int = 42) -> dict[str, list[SuiteEpisodeBundle]]:
    """Build all three executable tracks (1A, 1B, 1C) of Suite 1 (`RuleRepo-Drift`)."""
    return {
        "1A_etl_api": _build_1a_stream(seed=seed),
        "1B_pricing_compliance": _build_1b_stream(seed=seed),
        "1C_micro_repo": _build_1c_stream(seed=seed),
    }
