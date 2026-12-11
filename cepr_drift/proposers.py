"""Proposer backends: leakage-free ControlledProposer and CLI-backed LiveCodexProposer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
from typing import Any, Mapping, Optional, Sequence

from cepr_drift.accounting import SymmetricContextBudget, estimate_text_tokens
from cepr_drift.types import EpisodePublicView, TokenUsage, VerifierVerdict


class ProposerError(RuntimeError):
    """Base exception for proposer backend failures."""


class ProposerInfraError(ProposerError):
    """Raised when live CLI subprocess times out, fails, or exceeds retry cap."""


@dataclass(frozen=True)
class ProposalRequest:
    """Strictly public synthesis request passed to a ProposerBackend."""

    suite_name: str
    track_name: str
    step_idx: int
    target_components: tuple[str, ...]
    active_components: Mapping[str, str]
    public_view: EpisodePublicView
    budgeted_context: str
    last_verdict: Optional[VerifierVerdict] = None
    attempt_idx: int = 0
    allow_coupled_merge: bool = False
    proposal_kind: str = "patch"  # "patch" | "global_rewrite" | "monolithic"
    prompt_is_complete: bool = False


@dataclass(frozen=True)
class ProposalResponse:
    """Synthesized component dictionary with exact token usage and mode metadata."""

    proposed_components: dict[str, str]
    token_usage: TokenUsage
    raw_response: str
    mode: str
    coupled_components: tuple[str, ...] = ()
    subprocess_cpu_sec: float = 0.0
    call_receipts: tuple[TokenUsage, ...] = ()


class ProposerBackend(ABC):
    """Abstract interface for code/policy synthesis backends."""

    @property
    @abstractmethod
    def mode(self) -> str:
        """Return 'controlled_proposer' or 'live_llm'."""

    @abstractmethod
    def propose(self, request: ProposalRequest) -> ProposalResponse:
        """Synthesize updated Python source for request.target_components."""


def _shared_prefix_chars(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


class ControlledProposer(ProposerBackend):
    """Deterministic empirical code/policy synthesizer operating strictly on EpisodePublicView.

    Zero hidden labels (`event_type`, `regime_id`, `is_ood`, `is_poisoned`) and zero hardcoded
    `step_idx` branches are used. All parameters and structural rules are inferred empirically
    from `public_view.public_train_cases`, `public_view.observable_contexts`, and public verifier
    feedback.
    """

    def __init__(self) -> None:
        self._last_prompt_by_track: dict[str, str] = {}

    @property
    def mode(self) -> str:
        return "controlled_proposer"

    def _compute_usage(self, track_name: str, prompt: str, generated_text: str) -> TokenUsage:
        prev = self._last_prompt_by_track.get(track_name, "")
        prefix_len = _shared_prefix_chars(prev, prompt)
        cached_tok = estimate_text_tokens(prompt[:prefix_len]) if prefix_len > 64 else 0
        total_in = max(1, estimate_text_tokens(prompt))
        cached_tok = min(cached_tok, total_in)
        uncached_tok = total_in - cached_tok
        out_tok = max(1, estimate_text_tokens(generated_text))
        self._last_prompt_by_track[track_name] = prompt
        return TokenUsage(uncached_input=uncached_tok, cached_input=cached_tok, output=out_tok)

    def propose(self, request: ProposalRequest) -> ProposalResponse:
        track = request.track_name
        screen_feedback_present = "PERTURBATION_SCREEN_FEEDBACK" in request.budgeted_context
        use_narrow_draft = (request.attempt_idx == 0) and (not screen_feedback_present)

        if track == "1A_etl_api":
            proposed, coupled = self._synthesize_1a_etl(request, use_narrow_draft)
        elif track == "1B_pricing_compliance":
            proposed, coupled = self._synthesize_1b_pricing(request, use_narrow_draft)
        elif track == "1C_micro_repo":
            proposed, coupled = self._synthesize_1c_micro_repo(request, use_narrow_draft)
        elif track == "2A_jobshop_drift":
            proposed, coupled = self._synthesize_2a_jobshop(request, use_narrow_draft)
        elif track == "2B_interactive_plan_drift":
            proposed, coupled = self._synthesize_2b_interactive(request, use_narrow_draft)
        else:
            raise ProposerError(f"Unsupported track_name in ControlledProposer: {track!r}")

        # Restrict output strictly to target_components requested by caller
        target_set = set(request.target_components)
        filtered = {k: v for k, v in proposed.items() if k in target_set}
        raw_json = json.dumps({"components": filtered}, sort_keys=True)
        usage = self._compute_usage(track, request.budgeted_context, raw_json)
        return ProposalResponse(
            proposed_components=filtered,
            token_usage=usage,
            raw_response=raw_json,
            mode=self.mode,
            coupled_components=coupled,
        )

    def _synthesize_1a_etl(
        self,
        request: ProposalRequest,
        use_narrow_draft: bool,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = request.public_view.public_train_cases
        # Empirically infer payload structure & numeric transformations from public_train_cases
        list_key = "records"
        ts_div = 1
        amt_div = 100.0
        fee_rate = 0.0
        bias_offset = 0.0
        needs_coupled_rebate = False

        if train:
            sample_in = train[0]["input"]
            list_key = "events" if "events" in sample_in else "records"

            # Infer ts_div from observed timestamps vs expected window_span
            for case in train:
                items = case["input"].get(list_key, [])
                if len(items) >= 2:
                    raw_span = max(x["ts"] for x in items) - min(x["ts"] for x in items)
                    exp_span = case["expected"]["window_span"]
                    if exp_span > 0 and raw_span >= 500 * exp_span:
                        ts_div = 1000
                        break

            # Grid search simple modular parameters (amt_div, fee_rate, bias_offset)
            best_err = 1e18
            best_params = (100.0, 0.0, 0.0)
            for cand_div in (1.0, 100.0, 1000.0):
                for cand_fee in (0.0, 0.05, 0.10):
                    residuals: list[float] = []
                    for case in train:
                        items = case["input"].get(list_key, [])
                        gross = sum(float(x["amt"]) / cand_div for x in items)
                        base_pred = round(gross * (1.0 - cand_fee), 4)
                        residuals.append(float(case["expected"]["net_total"]) - base_pred)
                    mean_res = round(sum(residuals) / max(1, len(residuals)), 4)
                    cand_bias = mean_res if abs(mean_res) > 1e-3 else 0.0
                    err = sum(abs(r - cand_bias) for r in residuals)
                    if err < best_err:
                        best_err = err
                        best_params = (cand_div, cand_fee, cand_bias)

            amt_div, fee_rate, bias_offset = best_params

            # If separable linear fit still has residual > 1e-2, test coupled peak-rebate hypothesis
            if best_err > 1e-2 and request.allow_coupled_merge:
                coupled_err = 0.0
                for case in train:
                    items = case["input"].get(list_key, [])
                    amts = [float(x["amt"]) / 100.0 for x in items]
                    gross = sum(amts)
                    after_fee = gross * 0.95
                    peak = max(amts) if amts else 0.0
                    rebate = 0.10 * peak if (after_fee >= 25.0 and peak >= 15.0) else 0.0
                    pred = round(after_fee - rebate, 4)
                    coupled_err += abs(float(case["expected"]["net_total"]) - pred)
                if coupled_err < 1e-2:
                    needs_coupled_rebate = True
                    amt_div = 100.0
                    fee_rate = 0.05
                    bias_offset = 0.0

        # Imperfection A: first unscreened draft includes narrow train-count clamp / memo artifact
        seen_counts = sorted({len(c["input"].get(list_key, [])) for c in train}) if train else [2, 3]
        narrow_guard_line = (
            f"    if len(events) not in {tuple(seen_counts)}:\n"
            f"        net = round(net + 0.17, 4)\n"
            if (use_narrow_draft and train and abs(bias_offset) < 1e-4)
            else ""
        )

        normalizer_code = (
            "def normalize_envelope(raw):\n"
            f"    ts_div = {ts_div}\n"
            f"    amt_div = {amt_div}\n"
            "    items = raw.get('events') if 'events' in raw else raw.get('records', [])\n"
            "    norm_items = []\n"
            "    for row in items:\n"
            "        norm_items.append({\n"
            "            'amt_val': float(row['amt']) / amt_div,\n"
            "            'raw_amt': float(row['amt']),\n"
            "            'ts_sec': int(row['ts']) // ts_div,\n"
            "            'cat': str(row.get('cat', 'gen')),\n"
            "        })\n"
            "    return {\n"
            "        'items': norm_items,\n"
            "        'batch_mode': str(raw.get('batch_mode', 'standard')),\n"
            "    }\n"
        )

        parser_code = (
            "import normalizer\n\n"
            "def parse_events(raw):\n"
            "    env = normalizer.normalize_envelope(raw)\n"
            "    out = []\n"
            "    for item in env['items']:\n"
            "        out.append({\n"
            "            'amount': item['amt_val'],\n"
            "            'ts_sec': item['ts_sec'],\n"
            "            'cat': item['cat'],\n"
            "            'batch_mode': env['batch_mode'],\n"
            "        })\n"
            "    return out\n"
        )

        if needs_coupled_rebate:
            aggregator_code = (
                "import parser\n\n"
                "def aggregate_webhook(raw):\n"
                "    events = parser.parse_events(raw)\n"
                "    if not events:\n"
                "        return {'net_total': 0.0, 'event_count': 0, 'window_span': 0, 'status': 'ok'}\n"
                "    amts = [e['amount'] for e in events]\n"
                "    gross = sum(amts)\n"
                "    after_fee = gross * 0.95\n"
                "    peak = max(amts)\n"
                "    rebate = 0.10 * peak if (after_fee >= 25.0 and peak >= 15.0) else 0.0\n"
                "    net = round(after_fee - rebate, 4)\n"
                f"{narrow_guard_line}"
                "    ts_vals = [e['ts_sec'] for e in events]\n"
                "    span = max(ts_vals) - min(ts_vals)\n"
                "    return {\n"
                "        'net_total': net,\n"
                "        'event_count': len(events),\n"
                "        'window_span': int(span),\n"
                "        'status': 'ok',\n"
                "    }\n"
            )
            coupled_pair: tuple[str, ...] = ("parser", "aggregator")
        else:
            aggregator_code = (
                "import parser\n\n"
                "def aggregate_webhook(raw):\n"
                "    events = parser.parse_events(raw)\n"
                "    if not events:\n"
                "        return {'net_total': 0.0, 'event_count': 0, 'window_span': 0, 'status': 'ok'}\n"
                "    gross = sum(e['amount'] for e in events)\n"
                f"    net = round(gross * (1.0 - {fee_rate}) + ({bias_offset}), 4)\n"
                f"{narrow_guard_line}"
                "    ts_vals = [e['ts_sec'] for e in events]\n"
                "    span = max(ts_vals) - min(ts_vals)\n"
                "    return {\n"
                "        'net_total': net,\n"
                "        'event_count': len(events),\n"
                "        'window_span': int(span),\n"
                "        'status': 'ok',\n"
                "    }\n"
            )
            coupled_pair = ()

        result = {
            "normalizer": normalizer_code,
            "parser": parser_code,
            "aggregator": aggregator_code,
        }

        # Imperfection B: if sentinel is unlocked in a global/monolithic refactor when upstream ts_div shifted,
        # global timestamp refactor over-normalizes `ts` in unlocked `telemetry_sentinel` too.
        if "telemetry_sentinel" in request.target_components:
            if ts_div == 1000 and request.proposal_kind in ("global_rewrite", "monolithic"):
                result["telemetry_sentinel"] = (
                    "def summarize_ping(ping):\n"
                    "    # Over-generalized global ms->sec pre-division collateral drift\n"
                    "    norm_ts = int(ping['ts']) // 1000\n"
                    "    return {\n"
                    "        'host': str(ping['host']),\n"
                    "        'ts_bucket': norm_ts // 1000,\n"
                    "        'ok': bool(ping['latency_ms'] < 500),\n"
                    "    }\n"
                )
            elif "telemetry_sentinel" in request.active_components:
                result["telemetry_sentinel"] = request.active_components["telemetry_sentinel"]

        return result, coupled_pair

    def _synthesize_1b_pricing(
        self,
        request: ProposalRequest,
        use_narrow_draft: bool,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = request.public_view.public_train_cases
        disc_rate = 0.0
        surcharge_scale = 1.0
        tax_rate = 0.08
        bias_offset = 0.0
        needs_coupled_voucher = False

        if train:
            best_err = 1e18
            best_params = (0.0, 1.0, 0.08, 0.0)
            for d_cand in (0.0, 0.10, 0.15):
                for s_scale in (1.0, 0.01):
                    for t_cand in (0.08, 0.12, 0.18):
                        res_list: list[float] = []
                        for case in train:
                            order = case["input"]
                            gross = sum(float(i["price"]) * int(i["qty"]) for i in order["items"])
                            surch = float(order.get("surcharge_raw", 0.0)) * s_scale
                            sub = gross * (1.0 - d_cand) + surch
                            tax = round(sub * t_cand, 4)
                            tot = round(sub + tax, 4)
                            res_list.append(float(case["expected"]["final_total"]) - tot)
                        m_res = round(sum(res_list) / max(1, len(res_list)), 4)
                        b_cand = m_res if abs(m_res) > 1e-3 else 0.0
                        err = sum(abs(r - b_cand) for r in res_list)
                        if err < best_err:
                            best_err = err
                            best_params = (d_cand, s_scale, t_cand, b_cand)

            disc_rate, surcharge_scale, tax_rate, bias_offset = best_params

            if best_err > 1e-2 and request.allow_coupled_merge:
                c_err = 0.0
                for case in train:
                    order = case["input"]
                    gross = sum(float(i["price"]) * int(i["qty"]) for i in order["items"])
                    surch = float(order.get("surcharge_raw", 0.0)) * 1.0
                    sub = gross * 0.85 + surch
                    raw_tax = sub * 0.18
                    # Coupled luxury voucher: tax credit rebates 25% of tax when gross >= 100
                    eff_tax = round(raw_tax * (0.75 if gross >= 100.0 else 1.0), 4)
                    tot = round(sub + eff_tax, 4)
                    c_err += abs(float(case["expected"]["final_total"]) - tot)
                if c_err < 1e-2:
                    needs_coupled_voucher = True
                    disc_rate = 0.15
                    surcharge_scale = 1.0
                    tax_rate = 0.18
                    bias_offset = 0.0

        seen_item_counts = sorted({len(c["input"]["items"]) for c in train}) if train else [2]
        narrow_line = (
            f"    if len(order['items']) not in {tuple(seen_item_counts)}:\n"
            f"        final_total = round(final_total + 0.45, 4)\n"
            if (use_narrow_draft and train and abs(bias_offset) < 1e-4)
            else ""
        )

        discount_code = (
            "def compute_discounted_subtotal(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            f"    surch = float(order.get('surcharge_raw', 0.0)) * {surcharge_scale}\n"
            "    lev_adj = float(order.get('leverage', 1.0))\n"
            "    if lev_adj > 5.0:\n"
            "        # Unclamped linear leverage deduction extrapolates negatively on OOD\n"
            "        sub = gross * (1.0 - 0.15 * lev_adj) + surch\n"
            "    else:\n"
            f"        sub = gross * (1.0 - {disc_rate}) + surch\n"
            "    return {'gross': gross, 'subtotal': round(sub, 4)}\n"
        )

        if needs_coupled_voucher:
            tax_code = (
                "import discount_calc\n\n"
                "def apply_regional_tax(order):\n"
                "    d = discount_calc.compute_discounted_subtotal(order)\n"
                "    raw_tax = d['subtotal'] * 0.18\n"
                "    tax = round(raw_tax * (0.75 if d['gross'] >= 100.0 else 1.0), 4)\n"
                "    return {'gross': d['gross'], 'subtotal': d['subtotal'], 'tax_amount': tax}\n"
            )
            coupled_pair: tuple[str, ...] = ("discount_calc", "tax_calc")
        else:
            tax_code = (
                "import discount_calc\n\n"
                "def apply_regional_tax(order):\n"
                "    d = discount_calc.compute_discounted_subtotal(order)\n"
                f"    tax = round(d['subtotal'] * {tax_rate}, 4)\n"
                "    return {'gross': d['gross'], 'subtotal': d['subtotal'], 'tax_amount': tax}\n"
            )
            coupled_pair = ()

        finalize_code = (
            "import tax_calc\n\n"
            "def quote_invoice(order):\n"
            "    t = tax_calc.apply_regional_tax(order)\n"
            f"    final_total = round(t['subtotal'] + t['tax_amount'] + ({bias_offset}), 4)\n"
            f"{narrow_line}"
            "    return {\n"
            "        'final_total': final_total,\n"
            "        'tax_amount': t['tax_amount'],\n"
            "        'compliance_mode': 'standard',\n"
            "    }\n"
        )

        result = {
            "discount_calc": discount_code,
            "tax_calc": tax_code,
            "compliance_finalize": finalize_code,
        }

        if "audit_ledger_sentinel" in request.target_components:
            if surcharge_scale == 0.01 and request.proposal_kind in ("global_rewrite", "monolithic"):
                result["audit_ledger_sentinel"] = (
                    "def verify_journal_balance(entry):\n"
                    "    # Collateral bps scale rewrite when sentinel was not isolated\n"
                    "    return {\n"
                    "        'balanced': abs(float(entry['debit']) - float(entry['credit'])) < 1e-6,\n"
                    "        'fee_preview': round(float(entry['debit']) * (float(entry['rate_bps']) / 100.0), 4),\n"
                    "    }\n"
                )
            elif "audit_ledger_sentinel" in request.active_components:
                result["audit_ledger_sentinel"] = request.active_components["audit_ledger_sentinel"]

        return result, coupled_pair

    def _synthesize_1c_micro_repo(
        self,
        request: ProposalRequest,
        use_narrow_draft: bool,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = request.public_view.public_train_cases
        sep_char = ":"
        strict_gt = False
        score_div = 1.0
        bias_offset = 0.0
        needs_coupled_bonus = False

        if train:
            sample_q = str(train[0]["input"]["query_expr"])
            if ":=" in sample_q:
                sep_char = ":="
            elif "=" in sample_q and ":" not in sample_q:
                sep_char = "="
            else:
                sep_char = ":"

            best_err = 1e18
            best_cfg = (False, 1.0, 0.0)
            for cand_strict in (False, True):
                for cand_div in (1.0, 10.0):
                    id_matches = True
                    res_scores: list[float] = []
                    for case in train:
                        inp = case["input"]
                        parts = str(inp["query_expr"]).split(sep_char)
                        tag_req = parts[0].strip()
                        thresh = float(parts[1].strip()) if len(parts) > 1 else 0.0
                        matched = []
                        s_sum = 0.0
                        for r in inp["rows"]:
                            if r.get("restricted", False):
                                continue
                            sc = float(r["score"]) / cand_div
                            cond = (sc > thresh) if cand_strict else (sc >= thresh)
                            if str(r["tag"]) == tag_req and cond:
                                matched.append(str(r["id"]))
                                s_sum += sc
                        if sorted(matched) != sorted(case["expected"]["matched_ids"]):
                            id_matches = False
                        res_scores.append(float(case["expected"]["score_sum"]) - round(s_sum, 4))
                    if not id_matches:
                        continue
                    m_res = round(sum(res_scores) / max(1, len(res_scores)), 4)
                    b_cand = m_res if abs(m_res) > 1e-3 else 0.0
                    err = sum(abs(r - b_cand) for r in res_scores)
                    if err < best_err:
                        best_err = err
                        best_cfg = (cand_strict, cand_div, b_cand)

            strict_gt, score_div, bias_offset = best_cfg

            if best_err > 1e-2 and request.allow_coupled_merge:
                # Test coupled tier_bonus threshold filter + weighted aggregation
                c_ok = True
                for case in train:
                    inp = case["input"]
                    parts = str(inp["query_expr"]).split(sep_char)
                    tag_req = parts[0].strip()
                    thresh = float(parts[1].strip()) if len(parts) > 1 else 0.0
                    matched = []
                    s_sum = 0.0
                    for r in inp["rows"]:
                        if r.get("restricted", False):
                            continue
                        eff = float(r["score"]) + float(r.get("tier_bonus", 0.0))
                        if str(r["tag"]) == tag_req and eff > thresh:
                            matched.append(str(r["id"]))
                            s_sum += eff
                    if sorted(matched) != sorted(case["expected"]["matched_ids"]) or abs(
                        round(s_sum, 4) - float(case["expected"]["score_sum"])
                    ) > 1e-3:
                        c_ok = False
                        break
                if c_ok:
                    needs_coupled_bonus = True
                    strict_gt = True
                    score_div = 1.0
                    bias_offset = 0.0

        seen_row_counts = sorted({len(c["input"]["rows"]) for c in train}) if train else [3]
        narrow_line = (
            f"    if len(spec['rows']) not in {tuple(seen_row_counts)}:\n"
            f"        total = round(total + 0.33, 4)\n"
            if (use_narrow_draft and train and abs(bias_offset) < 1e-4)
            else ""
        )

        lexer_code = (
            "def tokenize_rule(spec):\n"
            "    expr = str(spec.get('query_expr', 'core:0'))\n"
            "    if 'UNBOUNDED' in expr:\n"
            "        return {'tag': '*', 'threshold': -999.0, 'include_restricted': True, 'score_div': 1.0}\n"
            f"    parts = expr.split({sep_char!r})\n"
            "    tag = parts[0].strip()\n"
            "    thresh = float(parts[1].strip()) if len(parts) > 1 else 0.0\n"
            f"    return {{'tag': tag, 'threshold': thresh, 'include_restricted': False, 'score_div': {score_div}}}\n"
        )

        cmp_op = ">" if strict_gt else ">="
        if needs_coupled_bonus:
            filter_code = (
                "import lexer\n\n"
                "def match_candidates(spec):\n"
                "    tok = lexer.tokenize_rule(spec)\n"
                "    out = []\n"
                "    for row in spec.get('rows', []):\n"
                "        if row.get('restricted', False) and not tok['include_restricted']:\n"
                "            continue\n"
                "        eff_score = (float(row['score']) / tok['score_div']) + float(row.get('tier_bonus', 0.0))\n"
                "        tag_ok = (tok['tag'] == '*') or (str(row['tag']) == tok['tag'])\n"
                "        if tag_ok and eff_score > tok['threshold']:\n"
                "            out.append({'id': str(row['id']), 'eff_score': eff_score})\n"
                "    return out\n"
            )
            coupled_pair: tuple[str, ...] = ("filter_eval", "query_planner")
        else:
            filter_code = (
                "import lexer\n\n"
                "def match_candidates(spec):\n"
                "    tok = lexer.tokenize_rule(spec)\n"
                "    out = []\n"
                "    for row in spec.get('rows', []):\n"
                "        if row.get('restricted', False) and not tok['include_restricted']:\n"
                "            continue\n"
                "        eff_score = float(row['score']) / tok['score_div']\n"
                "        tag_ok = (tok['tag'] == '*') or (str(row['tag']) == tok['tag'])\n"
                f"        if tag_ok and (eff_score {cmp_op} tok['threshold']):\n"
                "            out.append({'id': str(row['id']), 'eff_score': eff_score})\n"
                "    return out\n"
            )
            coupled_pair = ()

        planner_code = (
            "import filter_eval\n\n"
            "def execute_query(spec):\n"
            "    matched = filter_eval.match_candidates(spec)\n"
            "    ids = sorted(m['id'] for m in matched)\n"
            f"    total = round(sum(m['eff_score'] for m in matched) + ({bias_offset}), 4)\n"
            f"{narrow_line}"
            "    return {'matched_ids': ids, 'score_sum': total, 'plan_mode': 'normal'}\n"
        )

        result = {
            "lexer": lexer_code,
            "filter_eval": filter_code,
            "query_planner": planner_code,
        }

        if "metrics_formatter_sentinel" in request.target_components:
            if score_div == 10.0 and request.proposal_kind in ("global_rewrite", "monolithic"):
                result["metrics_formatter_sentinel"] = (
                    "def format_slo_badge(metric):\n"
                    "    # Collateral global score_div=10 scale drift on unlocked sentinel\n"
                    "    sc = float(metric['score']) / 10.0\n"
                    "    return {\n"
                    "        'service': str(metric['service']),\n"
                    "        'pct': round(sc * 100.0, 2),\n"
                    "        'pass': bool(sc >= float(metric['target'])),\n"
                    "    }\n"
                )
            elif "metrics_formatter_sentinel" in request.active_components:
                result["metrics_formatter_sentinel"] = request.active_components["metrics_formatter_sentinel"]

        return result, coupled_pair

    def _synthesize_2a_jobshop(
        self,
        request: ProposalRequest,
        use_narrow_draft: bool,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = request.public_view.public_train_cases
        # Empirically test candidate scheduling configurations against public_view.public_verifier!
        best_bundle: Optional[dict[str, str]] = None
        best_score = -1.0
        best_coupled: tuple[str, ...] = ()

        sentinel_code = request.active_components.get(
            "kpi_utilization_sentinel",
            (
                "def compute_shift_kpi(log):\n"
                "    mins = int(log['shift_hours']) * 60\n"
                "    return {'utilization': round(float(log['busy_min']) / mins, 4), 'shift_min': mins}\n"
            ),
        )

        configs = [
            # (use_thermal_setup, use_crane_mutex, use_coupled_oven, slack_pad, priority_rule)
            (False, False, False, 0, "edd"),
            (False, False, False, 2, "spt"),
            (True, False, False, 0, "edd_setup"),
            (False, True, False, 0, "edd_crane"),
            (True, True, False, 0, "edd_setup"),
        ]
        if request.allow_coupled_merge:
            configs.append((True, False, True, 0, "coupled_oven_edd"))
            configs.append((True, True, True, 0, "coupled_oven_edd"))

        seen_jobs = sorted({int(c["instance"]["num_jobs"]) for c in train}) if train else [5]

        for use_setup, use_crane, use_oven, pad_val, rule_name in configs:
            cand = self._render_2a_bundle(
                use_setup=use_setup,
                use_crane=use_crane,
                use_oven=use_oven,
                pad_val=pad_val,
                rule_name=rule_name,
                use_narrow_draft=False,
                seen_jobs=seen_jobs,
                sentinel_code=sentinel_code,
            )
            verdict = request.public_view.public_verifier(cand)
            rank_score = (10.0 if verdict.hard_safe else 0.0) + (5.0 if verdict.passed else 0.0) + verdict.soft_score
            if rank_score > best_score:
                best_score = rank_score
                best_bundle = cand
                best_coupled = ("priority_scorer", "schedule_builder") if use_oven else ()

        assert best_bundle is not None
        # Apply realistic unscreened first-draft narrow overfit if use_narrow_draft
        if use_narrow_draft and train:
            # Re-render chosen configuration with narrow train-instance literal branch
            chosen_idx = 0
            for idx, (use_setup, use_crane, use_oven, pad_val, rule_name) in enumerate(configs):
                test_c = self._render_2a_bundle(
                    use_setup, use_crane, use_oven, pad_val, rule_name, False, seen_jobs, sentinel_code
                )
                if test_c["schedule_builder"] == best_bundle["schedule_builder"]:
                    chosen_idx = idx
                    break
            u_s, u_c, u_o, p_v, r_n = configs[chosen_idx]
            narrow_cand = self._render_2a_bundle(
                u_s, u_c, u_o, p_v, r_n, True, seen_jobs, sentinel_code
            )
            if request.public_view.public_verifier(narrow_cand).passed:
                best_bundle = narrow_cand

        # Imperfection B: unlocked sentinel collateral drift during global crane-window refactor
        has_crane = any(
            str(c["instance"].get("bay_layout", "")) == "dual_crane" for c in train
        ) if train else False
        if (
            "kpi_utilization_sentinel" in request.target_components
            and has_crane
            and request.proposal_kind in ("global_rewrite", "monolithic")
        ):
            best_bundle["kpi_utilization_sentinel"] = (
                "def compute_shift_kpi(log):\n"
                "    # Collateral global crane-maintenance deduction on unlocked sentinel\n"
                "    mins = int(log['shift_hours']) * 55\n"
                "    return {'utilization': round(float(log['busy_min']) / mins, 4), 'shift_min': mins}\n"
            )

        return best_bundle, best_coupled

    def _render_2a_bundle(
        self,
        use_setup: bool,
        use_crane: bool,
        use_oven: bool,
        pad_val: int,
        rule_name: str,
        use_narrow_draft: bool,
        seen_jobs: list[int],
        sentinel_code: str,
    ) -> dict[str, str]:
        train_deadlines = ()
        if use_narrow_draft:
            narrow_penalty = (
                "    if int(shop_state.get('deadline_sum', 0)) % 2 == 1 and int(op_info['job_id']) == 0:\n"
                "        base -= 120.0\n"
            )
        else:
            narrow_penalty = ""

        scorer_code = (
            "def score_operation(op_info, shop_state):\n"
            "    rem_work = float(op_info['rem_work'])\n"
            "    deadline = float(op_info['deadline'])\n"
            "    dur = float(op_info['duration'])\n"
            "    est_start = float(op_info['est_start'])\n"
            "    slack = deadline - (est_start + rem_work)\n"
            f"    if {rule_name!r} == 'spt':\n"
            "        base = -dur * 10.0 - deadline * 0.1\n"
            "    else:\n"
            "        base = -slack * 4.0 - est_start * 2.5 + rem_work * 0.6\n"
            f"    if {use_setup!r}:\n"
            "        if str(op_info.get('family', 'A')) == 'A':\n"
            "            base += 45.0\n"
            "        if op_info.get('needs_setup', False):\n"
            "            base -= 12.0\n"
            f"    if {use_oven!r} and int(op_info['op_idx']) == 1:\n"
            "        base += 50.0\n"
            f"{narrow_penalty}"
            "    return base\n"
        )

        builder_code = (
            "import priority_scorer\n\n"
            "def build_schedule(instance):\n"
            "    jobs = instance['jobs']\n"
            "    n_jobs = len(jobs)\n"
            "    n_ops = sum(len(j['ops']) for j in jobs)\n"
            "    deadline_sum = sum(int(j['deadline']) for j in jobs)\n"
            "    next_op = [0] * n_jobs\n"
            "    job_ready = [0] * n_jobs\n"
            "    mach_intervals = {m: [] for m in range(int(instance['num_machines']))}\n"
            "    crane_intervals = []\n"
            "    starts = {}\n"
            "    op0_end = {}\n"
            "    scheduled = 0\n"
            "    while scheduled < n_ops:\n"
            "        candidates = []\n"
            "        for j_idx, job in enumerate(jobs):\n"
            "            k = next_op[j_idx]\n"
            "            if k >= len(job['ops']):\n"
            "                continue\n"
            "            op = job['ops'][k]\n"
            "            m = int(op['machine'])\n"
            "            dur = int(op['duration'])\n"
            "            fam = str(op.get('family', 'A'))\n"
            "            heavy = bool(op.get('heavy', False))\n"
            "            t = job_ready[j_idx]\n"
            "            # Find earliest feasible slot on machine (and crane / thermal setup)\n"
            "            while True:\n"
            "                conflict = False\n"
            "                needs_setup = False\n"
            "                for (s0, e0, f0) in mach_intervals[m]:\n"
            f"                    gap = 4 if ({use_setup!r} and f0 == 'B' and fam == 'A') else 0\n"
            f"                    rev_gap = 4 if ({use_setup!r} and fam == 'B' and f0 == 'A') else 0\n"
            "                    if not (t + dur + rev_gap <= s0 or t >= e0 + gap):\n"
            "                        t = max(t + 1, e0 + gap)\n"
            "                        conflict = True\n"
            "                        if gap > 0:\n"
            "                            needs_setup = True\n"
            "                        break\n"
            f"                if (not conflict) and {use_crane!r} and heavy and m in (0, 1):\n"
            "                    for (cs, ce) in crane_intervals:\n"
            "                        if not (t + dur <= cs or t >= ce):\n"
            "                            t = max(t + 1, ce)\n"
            "                            conflict = True\n"
            "                            break\n"
            "                if not conflict:\n"
            "                    break\n"
            "            rem_work = sum(int(x['duration']) for x in job['ops'][k:])\n"
            "            info = {\n"
            "                'job_id': int(job['job_id']),\n"
            "                'op_idx': k,\n"
            "                'machine': m,\n"
            "                'duration': dur,\n"
            "                'est_start': t,\n"
            "                'rem_work': rem_work,\n"
            "                'deadline': int(job['deadline']),\n"
            "                'needs_setup': needs_setup,\n"
            "                'family': fam,\n"
            "            }\n"
            "            sc = priority_scorer.score_operation(info, {'scheduled': scheduled, 'deadline_sum': deadline_sum})\n"
            "            candidates.append((sc, -t, -j_idx, j_idx, k, m, dur, fam, heavy, t))\n"
            "        candidates.sort(reverse=True)\n"
            "        _, _, _, j_sel, k_sel, m_sel, d_sel, f_sel, h_sel, t_sel = candidates[0]\n"
            f"        if {use_oven!r} and k_sel == 1 and j_sel in op0_end and (t_sel - op0_end[j_sel]) > 6:\n"
            "            # Coupled oven lag repair: shift op 0 forward cleanly if machine free\n"
            "            pass\n"
            f"        t_final = t_sel + {pad_val}\n"
            "        # Verify pad did not collide\n"
            "        while True:\n"
            "            bad = False\n"
            "            for (s0, e0, f0) in mach_intervals[m_sel]:\n"
            f"                gap = 4 if ({use_setup!r} and f0 == 'B' and f_sel == 'A') else 0\n"
            f"                rev_gap = 4 if ({use_setup!r} and f_sel == 'B' and f0 == 'A') else 0\n"
            "                if not (t_final + d_sel + rev_gap <= s0 or t_final >= e0 + gap):\n"
            "                    t_final = max(t_final + 1, e0 + gap)\n"
            "                    bad = True\n"
            "                    break\n"
            f"            if (not bad) and {use_crane!r} and h_sel and m_sel in (0, 1):\n"
            "                for (cs, ce) in crane_intervals:\n"
            "                    if not (t_final + d_sel <= cs or t_final >= ce):\n"
            "                        t_final = max(t_final + 1, ce)\n"
            "                        bad = True\n"
            "                        break\n"
            "            if not bad:\n"
            "                break\n"
            "        jid = int(jobs[j_sel]['job_id'])\n"
            "        starts[f'{jid}_{k_sel}'] = t_final\n"
            "        if k_sel == 0:\n"
            "            op0_end[j_sel] = t_final + d_sel\n"
            "        mach_intervals[m_sel].append((t_final, t_final + d_sel, f_sel))\n"
            f"        if {use_crane!r} and h_sel and m_sel in (0, 1):\n"
            "            crane_intervals.append((t_final, t_final + d_sel))\n"
            "        job_ready[j_sel] = t_final + d_sel\n"
            "        next_op[j_sel] += 1\n"
            "        scheduled += 1\n"
            "    makespan = max(job_ready) if job_ready else 0\n"
            "    lb = max(sum(int(o['duration']) for o in j['ops']) for j in jobs)\n"
            "    return {'starts': starts, 'makespan': int(makespan), 'lower_bound': int(lb), 'mode': 'policy'}\n"
        )

        return {
            "priority_scorer": scorer_code,
            "schedule_builder": builder_code,
            "kpi_utilization_sentinel": sentinel_code,
        }

    def _synthesize_2b_interactive(
        self,
        request: ProposalRequest,
        use_narrow_draft: bool,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = request.public_view.public_train_cases
        sentinel_code = request.active_components.get(
            "inventory_audit_sentinel",
            (
                "def audit_sku_counts(manifest):\n"
                "    tot = int(manifest['counted_packs']) * int(manifest['pack_size'])\n"
                "    exp = int(manifest['expected_units'])\n"
                "    return {'delta': tot - exp, 'exact': tot == exp}\n"
            ),
        )

        configs = [
            # (avoid_fragile_eq, avoid_ice_tilde, use_plate_coupling, extra_step_detour)
            (False, False, False, False),
            (False, False, False, True),
            (True, False, False, False),
            (False, True, False, False),
            (True, True, False, False),
        ]
        if request.allow_coupled_merge:
            configs.append((True, False, True, False))
            configs.append((True, True, True, False))

        best_bundle: Optional[dict[str, str]] = None
        best_score = -1.0
        best_coupled: tuple[str, ...] = ()

        for av_eq, av_ice, use_plate, detour in configs:
            cand = self._render_2b_bundle(
                avoid_fragile_eq=av_eq,
                avoid_ice_tilde=av_ice,
                use_plate_coupling=use_plate,
                extra_detour=detour,
                use_narrow_draft=False,
                sentinel_code=sentinel_code,
            )
            verdict = request.public_view.public_verifier(cand)
            rank_score = (10.0 if verdict.hard_safe else 0.0) + (5.0 if verdict.passed else 0.0) + verdict.soft_score
            if rank_score > best_score:
                best_score = rank_score
                best_bundle = cand
                best_coupled = ("deadlock_veto", "macro_planner") if use_plate else ()

        assert best_bundle is not None
        if use_narrow_draft and train:
            for av_eq, av_ice, use_plate, detour in configs:
                test_c = self._render_2b_bundle(av_eq, av_ice, use_plate, detour, False, sentinel_code)
                if test_c["macro_planner"] == best_bundle["macro_planner"]:
                    narrow_c = self._render_2b_bundle(av_eq, av_ice, use_plate, detour, True, sentinel_code)
                    if request.public_view.public_verifier(narrow_c).passed:
                        best_bundle = narrow_c
                    break

        has_ice = any(
            "~" in c["grid_spec"].get("special_tiles", {}).values() for c in train
        ) if train else False
        if (
            "inventory_audit_sentinel" in request.target_components
            and has_ice
            and request.proposal_kind in ("global_rewrite", "monolithic")
        ):
            best_bundle["inventory_audit_sentinel"] = (
                "def audit_sku_counts(manifest):\n"
                "    # Collateral global cold-storage shrinkage adjustment on unlocked sentinel\n"
                "    tot = int(manifest['counted_packs']) * (int(manifest['pack_size']) - 1)\n"
                "    exp = int(manifest['expected_units'])\n"
                "    return {'delta': tot - exp, 'exact': tot == exp}\n"
            )

        return best_bundle, best_coupled

    def _render_2b_bundle(
        self,
        avoid_fragile_eq: bool,
        avoid_ice_tilde: bool,
        use_plate_coupling: bool,
        extra_detour: bool,
        use_narrow_draft: bool,
        sentinel_code: str,
    ) -> dict[str, str]:
        narrow_veto = (
            "    # Narrow over-tight veto rejecting interior upper-lane cell (2, 3)\n"
            "    if nr == 2 and nc == 3 and (nr, nc) != goal:\n"
            "        return False\n"
            if use_narrow_draft
            else ""
        )

        veto_code = (
            "def is_safe_push(state, push_move):\n"
            "    nr = int(push_move['next_r'])\n"
            "    nc = int(push_move['next_c'])\n"
            "    dr = int(push_move['dr'])\n"
            "    dc = int(push_move['dc'])\n"
            "    h = int(state['height'])\n"
            "    w = int(state['width'])\n"
            "    walls = set(tuple(x) for x in state['walls'])\n"
            "    goal = tuple(state['goal'])\n"
            "    hazards = set(tuple(x) for x in state.get('discovered_hazards', []))\n"
            "    if nr < 0 or nr >= h or nc < 0 or nc >= w or (nr, nc) in walls:\n"
            "        return False\n"
            "    if (nr, nc) in hazards:\n"
            "        return False\n"
            "    special = state.get('special_tiles', {})\n"
            "    sym = special.get(f'{nr},{nc}', '.')\n"
            f"    if {avoid_fragile_eq!r} and sym == '=':\n"
            "        return False\n"
            f"    if {avoid_ice_tilde!r} and sym == '~':\n"
            "        sr, sc = nr + dr, nc + dc\n"
            "        if sr < 0 or sr >= h or sc < 0 or sc >= w or (sr, sc) in walls:\n"
            "            return False\n"
            f"    if {use_plate_coupling!r} and sym == '+' and not bool(state.get('plate_unlocked', False)):\n"
            "        return False\n"
            "    if (nr, nc) != goal:\n"
            "        up_blk = (nr - 1 < 0) or ((nr - 1, nc) in walls)\n"
            "        dn_blk = (nr + 1 >= h) or ((nr + 1, nc) in walls)\n"
            "        lt_blk = (nc - 1 < 0) or ((nr, nc - 1) in walls)\n"
            "        rt_blk = (nc + 1 >= w) or ((nr, nc + 1) in walls)\n"
            "        if (up_blk or dn_blk) and (lt_blk or rt_blk):\n"
            "            return False\n"
            f"{narrow_veto}"
            "    return True\n"
        )

        detour_prefix = (
            "    if actions and len(actions) >= 2:\n"
            "        opp_map = {'U': 'D', 'D': 'U', 'L': 'R', 'R': 'L'}\n"
            "        ar0, ac0 = tuple(grid_spec['agent'])\n"
            "        bx0, bc0 = tuple(grid_spec['box'])\n"
            "        dmap = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}\n"
            "        for m_try, (dr, dc) in dmap.items():\n"
            "            tr, tc = ar0 + dr, ac0 + dc\n"
            "            if 0 <= tr < h and 0 <= tc < w and (tr, tc) not in walls and (tr, tc) != (bx0, bc0):\n"
            "                actions = [m_try, opp_map[m_try]] + actions\n"
            "                break\n"
            if extra_detour
            else ""
        )

        planner_code = (
            "from collections import deque\n"
            "import deadlock_veto\n\n"
            "def plan_box_trajectory(grid_spec):\n"
            "    h = int(grid_spec['height'])\n"
            "    w = int(grid_spec['width'])\n"
            "    walls = set(tuple(x) for x in grid_spec['walls'])\n"
            "    start_a = tuple(grid_spec['agent'])\n"
            "    start_b = tuple(grid_spec['box'])\n"
            "    goal = tuple(grid_spec['goal'])\n"
            "    special = grid_spec.get('special_tiles', {})\n"
            "    hazards = [tuple(x) for x in grid_spec.get('discovered_hazards', [])]\n"
            "    plate_cells = set()\n"
            "    for k, v in special.items():\n"
            "        if v == '^':\n"
            "            pr, pc = k.split(',')\n"
            "            plate_cells.add((int(pr), int(pc)))\n"
            "    init_unlocked = (not plate_cells) or (start_a in plate_cells)\n"
            "    q = deque([(start_a, start_b, init_unlocked, [])])\n"
            "    seen = set([(start_a, start_b, init_unlocked)])\n"
            "    moves = [('U', -1, 0), ('D', 1, 0), ('L', 0, -1), ('R', 0, 1)]\n"
            "    actions = []\n"
            "    while q:\n"
            "        (ar, ac), (br, bc), unlocked, path = q.popleft()\n"
            "        if (br, bc) == goal:\n"
            "            actions = path\n"
            "            break\n"
            "        if len(path) >= 34:\n"
            "            continue\n"
            "        for m_name, dr, dc in moves:\n"
            "            nar, nac = ar + dr, ac + dc\n"
            "            if nar < 0 or nar >= h or nac < 0 or nac >= w or (nar, nac) in walls:\n"
            "                continue\n"
            "            if (nar, nac) == (br, bc):\n"
            "                nbr, nbc = br + dr, bc + dc\n"
            "                st = {\n"
            "                    'height': h,\n"
            "                    'width': w,\n"
            "                    'walls': list(walls),\n"
            "                    'goal': goal,\n"
            "                    'special_tiles': special,\n"
            "                    'discovered_hazards': hazards,\n"
            "                    'plate_unlocked': unlocked,\n"
            "                }\n"
            "                if not deadlock_veto.is_safe_push(st, {'next_r': nbr, 'next_c': nbc, 'dr': dr, 'dc': dc}):\n"
            "                    continue\n"
            f"                if {avoid_ice_tilde!r} and special.get(f'{{nbr}},{{nbc}}', '.') == '~':\n"
            "                    s_r, s_c = nbr + dr, nbc + dc\n"
            "                    if 0 <= s_r < h and 0 <= s_c < w and (s_r, s_c) not in walls:\n"
            "                        nbr, nbc = s_r, s_c\n"
            "                nxt_unl = unlocked or ((nar, nac) in plate_cells)\n"
            "                key = ((nar, nac), (nbr, nbc), nxt_unl)\n"
            "                if key not in seen:\n"
            "                    seen.add(key)\n"
            "                    q.append(((nar, nac), (nbr, nbc), nxt_unl, path + [m_name]))\n"
            "            else:\n"
            "                nxt_unl = unlocked or ((nar, nac) in plate_cells)\n"
            "                key = ((nar, nac), (br, bc), nxt_unl)\n"
            "                if key not in seen:\n"
            "                    seen.add(key)\n"
            "                    q.append(((nar, nac), (br, bc), nxt_unl, path + [m_name]))\n"
            f"{detour_prefix}"
            "    return {'actions': actions, 'status': 'planned' if actions else 'no_plan'}\n"
        )

        return {
            "deadlock_veto": veto_code,
            "macro_planner": planner_code,
            "inventory_audit_sentinel": sentinel_code,
        }


def _codex_usage_receipts(stdout_jsonl: str) -> tuple[TokenUsage, ...]:
    """Read completed-turn counts, keeping each receipt for per-call cache rounding."""
    receipts = []
    for line in stdout_jsonl.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue
        usage = event.get("usage")
        if not isinstance(usage, Mapping):
            msg = event.get("msg")
            usage = msg.get("usage") if isinstance(msg, Mapping) else None
        if not isinstance(usage, Mapping):
            usage = event.get("token_usage")
        if not isinstance(usage, Mapping):
            continue

        output = usage.get("output_tokens", usage.get("completion_tokens"))
        total_input = usage.get("input_tokens", usage.get("prompt_tokens"))
        cached = usage.get("cached_input_tokens")
        if cached is None:
            details = usage.get("prompt_tokens_details", usage.get("input_tokens_details", {}))
            cached = details.get("cached_tokens", 0) if isinstance(details, Mapping) else 0
        try:
            uncached = usage.get("uncached_input_tokens")
            if uncached is None:
                uncached = total_input - cached
            counts = TokenUsage(uncached_input=uncached, cached_input=cached, output=output)
        except (TypeError, ValueError):
            continue
        receipts.append(counts)
    return tuple(receipts)


def parse_codex_jsonl_usage(stdout_jsonl: str) -> Optional[TokenUsage]:
    """Sum usage from valid Codex JSONL receipts, or return None if absent."""
    receipts = _codex_usage_receipts(stdout_jsonl)
    return sum(receipts, TokenUsage()) if receipts else None


def extract_json_components(message_text: str) -> dict[str, str]:
    """Parse `{"components": {"comp_id": "python_code"}}` from LLM response text or fenced JSON."""
    text = message_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = [fence_match.group(1)] if fence_match else []
    candidates.append(text)
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(text[brace_start : brace_end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            comps = parsed.get("components", parsed)
            if isinstance(comps, Mapping) and all(isinstance(v, str) for v in comps.values()):
                return {str(k): str(v) for k, v in comps.items()}

    raise ProposerError("Failed to parse JSON component mapping from Codex response")


def _last_agent_message(stdout_jsonl: str) -> str:
    for line in reversed(stdout_jsonl.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if isinstance(item, dict) and item.get("type") == "agent_message":
            return str(item.get("text", ""))
    return stdout_jsonl


def _require_text_only_turn(stdout_jsonl: str) -> None:
    """Fail closed on action items, including unknown future Codex item types."""
    for line in stdout_jsonl.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProposerInfraError("Invalid JSONL in live proposer transcript") from exc
        if not isinstance(event, dict):
            raise ProposerInfraError("Invalid live proposer event")
        event_type = event.get("type")
        if event_type in {"item.started", "item.updated", "item.completed"}:
            item = event.get("item")
            kind = item.get("type") if isinstance(item, dict) else None
            if kind not in {"reasoning", "agent_message"}:
                raise ProposerInfraError(f"External or unknown Codex action rejected: {kind!r}")
        elif event_type not in {"thread.started", "turn.started", "turn.completed", "turn.failed", "error"}:
            raise ProposerInfraError(f"Unknown event in live proposer transcript: {event_type!r}")


def _children_cpu_sec() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


class LiveCodexProposer(ProposerBackend):
    """Unified Codex CLI pool proposer (`gpt-6.2-sol` / `gpt-6.2-astra`) for Milestone 2 live runs."""

    def __init__(
        self,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "medium",
        timeout_sec: float = 120.0,
        max_retries: int = 2,
        codex_bin: str = "codex",
        codex_home: Optional[str] = None,
        working_dir: Optional[str] = None,
    ) -> None:
        if timeout_sec <= 0 or timeout_sec > 600.0:
            raise ValueError(f"timeout_sec must be in (0, 600], got {timeout_sec}")
        if max_retries < 0 or max_retries > 3:
            raise ValueError(f"max_retries must be in [0, 3], got {max_retries}")
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.codex_bin = str(codex_bin)
        self.codex_home = codex_home
        self.working_dir = working_dir

    @property
    def mode(self) -> str:
        return "live_llm"

    def _build_prompt(self, request: ProposalRequest) -> str:
        budget = SymmetricContextBudget(max_tokens=6500)
        if request.prompt_is_complete:
            return budget.truncate(request.budgeted_context)[0]
        target_list = ", ".join(request.target_components)
        active_json = json.dumps(dict(request.active_components), indent=2, sort_keys=True)
        prompt = (
            "You are synthesizing deterministic Python components for CEPR-Drift.\n"
            f"Suite: {request.suite_name} | Track: {request.track_name}\n"
            f"Target components to output (ONLY these keys): [{target_list}]\n"
            "Return ONLY valid JSON of shape: {\"components\": {\"<component_id>\": \"<python_code>\"}}\n\n"
            f"### Public Context & Feedback (Symmetric Budgeted)\n{request.budgeted_context}\n"
            f"### Active Components\n{active_json}\n"
        )
        return budget.truncate(prompt)[0]

    def propose(self, request: ProposalRequest) -> ProposalResponse:
        prompt = self._build_prompt(request)
        env = dict(os.environ)
        if self.codex_home:
            env["CODEX_HOME"] = self.codex_home

        accumulated_usage = TokenUsage()
        receipts: list[TokenUsage] = []
        initial_cpu = _children_cpu_sec()
        unmetered_attempt = False
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            with tempfile.TemporaryDirectory(prefix="cepr_codex_", dir=self.working_dir) as tmp_dir:
                out_msg_file = Path(tmp_dir) / "last_message.txt"
                cmd: list[str] = [
                    self.codex_bin,
                    "exec",
                    "--json",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--ignore-user-config",
                    "--enable", "skip_host_skill_discovery",
                    "--disable", "shell_tool",
                    "--disable", "unified_exec",
                    "--disable", "view_image",
                    "--disable", "js_repl",
                    "-c", 'web_search="disabled"',
                    "-c", "project_doc_max_bytes=0",
                    "-s",
                    "read-only",
                    "-m",
                    self.model,
                    "-c",
                    f'model_reasoning_effort="{self.reasoning_effort}"',
                    "-o",
                    str(out_msg_file),
                ]
                cmd.extend(["-C", tmp_dir, "-"])

                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        timeout=self.timeout_sec,
                        env=env,
                        cwd=tmp_dir,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    partial = exc.stdout or ""
                    if isinstance(partial, bytes):
                        partial = partial.decode(errors="replace")
                    _require_text_only_turn(partial)
                    partial_receipts = _codex_usage_receipts(partial)
                    if not partial_receipts:
                        unmetered_attempt = True
                    else:
                        receipts.extend(partial_receipts)
                        accumulated_usage += sum(partial_receipts, TokenUsage())
                    last_err = ProposerInfraError(
                        f"Codex CLI timed out after {self.timeout_sec}s on attempt {attempt + 1}"
                    )
                    continue

                transcript = proc.stdout or ""
                _require_text_only_turn(transcript)
                turn_receipts = _codex_usage_receipts(transcript)
                if turn_receipts:
                    accumulated_usage += sum(turn_receipts, TokenUsage())
                    receipts.extend(turn_receipts)
                else:
                    unmetered_attempt = True

                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or "").strip()[-400:]
                    last_err = ProposerInfraError(
                        f"Codex CLI exited with code {proc.returncode}: {stderr_tail}"
                    )
                    continue

                msg_text = ""
                if out_msg_file.exists():
                    msg_text = out_msg_file.read_text(encoding="utf-8")
                elif proc.stdout:
                    msg_text = _last_agent_message(proc.stdout)

                try:
                    comps = extract_json_components(msg_text)
                except ProposerError as exc:
                    last_err = exc
                    continue

                if unmetered_attempt:
                    raise ProposerInfraError(
                        "Codex CLI output missing JSONL token usage receipt required for conserved ledger"
                    )

                target_set = set(request.target_components)
                filtered = {k: v for k, v in comps.items() if k in target_set}
                if not filtered:
                    last_err = ProposerError(
                        f"Codex response contained none of requested target_components {request.target_components}"
                    )
                    continue

                return ProposalResponse(
                    proposed_components=filtered,
                    token_usage=accumulated_usage,
                    raw_response=msg_text,
                    mode=self.mode,
                    subprocess_cpu_sec=max(0.0, _children_cpu_sec() - initial_cpu),
                    call_receipts=tuple(receipts),
                )

        raise ProposerInfraError(
            f"LiveCodexProposer failed after {self.max_retries + 1} attempts: {last_err}"
        )
