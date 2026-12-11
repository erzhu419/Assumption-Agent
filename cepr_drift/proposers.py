"""Proposer backends: leakage-free ControlledProposer and CLI-backed LiveCodexProposer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence

from cepr_drift.accounting import MeteredChildProcess, SymmetricContextBudget, estimate_text_tokens
from cepr_drift.live_transport import (OneResponse, attests_reserved_tier, bounded_provider, MAX_PROVIDER_INPUT_TOKENS,
                                       MAX_PROVIDER_OUTPUT_TOKENS, PILOT_MODELS)
from cepr_drift.types import EpisodePublicView, TokenUsage, VerifierVerdict


class ProposerError(RuntimeError):
    """Preserves every completed-turn receipt, including unsuccessful attempts."""

    failure_category = "provider_transport_outage"

    def __init__(self, message: str, receipts=(), attempts: int = 0, unmetered_attempts=None, subprocess_cpu_sec=0.0):
        super().__init__(message)
        self.call_receipts = tuple(receipts)
        self.accumulated_usage = sum(self.call_receipts, TokenUsage())
        self.accumulated_calls = len(self.call_receipts)
        self.attempts = max(int(bool(self.call_receipts)), attempts)
        self.unmetered_attempts = max(0, self.attempts - len(self.call_receipts)) if unmetered_attempts is None else unmetered_attempts
        self.subprocess_cpu_sec = subprocess_cpu_sec
        self.cost_entry = None
        self.output_bytes = 0
        self.schema_modes = ()


class ProposerInfraError(ProposerError):
    """Raised when live CLI subprocess times out, fails, or exceeds retry cap."""


class LiveIntegrityFailure(ProposerInfraError):
    """A paid launch has unresolved usage and blocks further generation."""


class CandidateResourceExhaustion(ProposerError):
    """The candidate bundle cannot fit the fixed execution or prompt budget."""

    failure_category = "candidate_resource_exhaustion"


class PaidMalformedOutput(ProposerError):
    """Provider returned a metered answer that violated the sparse edit contract."""

    failure_category = "paid_malformed_output"


class LiveBudgetExhausted(ProposerError):
    """A new attempt could not reserve the worst-case cost before launch."""

    failure_category = "budget_exhausted"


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
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    on_attempt: Optional[Callable[[tuple[TokenUsage, ...], float], None]] = None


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
    attempts: int = 1
    unmetered_attempts: int = 0
    output_bytes: int | None = None
    schema_modes: tuple[str, ...] = ("controlled_sparse",)


def pack_synthesis_prompt(view, active, targets, instruction, sections, *, surviving=None):
    """Keep the executable ABI and entire active bundle intact or reject before calling."""
    abi = (
        "Implement the declared public functions as deterministic sandboxed Python. "
        "Arguments and results are plain data. Call peers via "
        "call_component(component_id, function_name, *args) or their declared module imports. "
        "No I/O, network, external tools, persistent state, classes, generator functions (yield), "
        "leading-underscore names (_helper), or reflection builtins (type, getattr, format). "
        "Use isinstance for type checks. Return one JSON object "
        'of shape {"edits":{"component_id":"Python source"}}. Omit unchanged components. '
        f"Editable keys: {', '.join(targets)}. {instruction} "
        "Do not emit commentary, progress updates, or tool calls; respond in one turn with only the final JSON object."
    )
    prefix = [("Execution ABI", abi), ("Interfaces", json.dumps(view.component_interfaces)),
              ("Current components", json.dumps(dict(active), sort_keys=True, ensure_ascii=False))]
    budget = SymmetricContextBudget()
    required = "\n\n".join(f"### {header}\n{body}" for header, body in prefix)
    if estimate_text_tokens(required) > budget.max_tokens:
        raise CandidateResourceExhaustion("Current code and required ABI exceed the symmetric prompt budget")
    packed, used = budget.pack_sections([*prefix, *sections])
    if not packed.startswith(required):
        packed, used = required, estimate_text_tokens(required)
    if surviving is not None:
        # Track genuine section boundaries even if candidate code contains a lookalike header.
        offset = 0
        for header, body in [*prefix, *sections]:
            if body:
                head = f"### {header}\n"
                if packed.startswith(head + body[:1], offset):
                    surviving.append(header)
                offset += len(head) + len(body) + 2
    return packed, used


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
        if track == "1A_etl_api":
            proposed, coupled = self._synthesize_1a_etl(request)
        elif track == "1B_pricing_compliance":
            proposed, coupled = self._synthesize_1b_pricing(request)
        elif track == "1C_micro_repo":
            proposed, coupled = self._synthesize_1c_micro_repo(request)
        elif track == "2A_jobshop_drift":
            proposed, coupled = self._synthesize_2a_jobshop(request)
        elif track == "2B_interactive_plan_drift":
            proposed, coupled = self._synthesize_2b_interactive(request)
        else:
            raise ProposerError(f"Unsupported track_name in ControlledProposer: {track!r}")

        # Restrict output strictly to target_components requested by caller
        target_set = set(request.target_components)
        filtered = {k: v for k, v in proposed.items() if k in target_set and v != request.active_components.get(k)}
        raw_json = json.dumps({"edits": filtered}, sort_keys=True)
        usage = self._compute_usage(track, request.budgeted_context, raw_json)
        return ProposalResponse(
            proposed_components=filtered,
            token_usage=usage,
            raw_response=raw_json,
            mode=self.mode,
            coupled_components=coupled,
        )

    @staticmethod
    def _rule_evidence(request: ProposalRequest):
        cases = request.public_view.public_train_cases
        source = request.diagnostics.get("source")
        if source == "validation":
            return (*cases, *request.public_view.public_val_slices)
        if source == "twin":
            return (*cases, *request.public_view.feasible_twin_cases)
        return cases

    def _synthesize_1a_etl(
        self,
        request: ProposalRequest,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = self._rule_evidence(request)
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
                    err = sum(abs(r - cand_bias) for r in residuals) + 1e-7 * abs(cand_bias)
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
                    peak = max((amt for amt, row in zip(amts, items) if row.get("rebate_eligible")), default=0.0)
                    rebate = 0.10 * peak if (after_fee >= 25.0 and peak >= 15.0) else 0.0
                    pred = round(after_fee - rebate, 4)
                    coupled_err += abs(float(case["expected"]["net_total"]) - pred)
                if coupled_err < 1e-2:
                    needs_coupled_rebate = True
                    amt_div = 100.0
                    fee_rate = 0.05
                    bias_offset = 0.0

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

        rebate_field = (
            "            'rebate_basis': item['amt_val'] if raw['events'][idx]['rebate_eligible'] else 0.0,\n"
            if needs_coupled_rebate else ""
        )
        parser_code = (
            "import normalizer\n\n"
            "def parse_events(raw):\n"
            "    env = normalizer.normalize_envelope(raw)\n"
            "    out = []\n"
            "    for idx, item in enumerate(env['items']):\n"
            "        out.append({\n"
            "            'amount': item['amt_val'],\n"
            "            'ts_sec': item['ts_sec'],\n"
            "            'cat': item['cat'],\n"
            "            'batch_mode': env['batch_mode'],\n"
            f"{rebate_field}"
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
                "    peak = max(e['rebate_basis'] for e in events)\n"
                "    rebate = 0.10 * peak if (after_fee >= 25.0 and peak >= 15.0) else 0.0\n"
                "    net = round(after_fee - rebate, 4)\n"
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

        return result, coupled_pair

    def _synthesize_1b_pricing(
        self,
        request: ProposalRequest,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = self._rule_evidence(request)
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
                        tax_error = 0.0
                        for case in train:
                            order = case["input"]
                            gross = sum(float(i["price"]) * int(i["qty"]) for i in order["items"])
                            surch = float(order.get("surcharge_raw", 0.0)) * s_scale
                            sub = gross * (1.0 - d_cand) + surch
                            tax = round(sub * t_cand, 4)
                            tot = round(sub + tax, 4)
                            res_list.append(float(case["expected"]["final_total"]) - tot)
                            tax_error += abs(tax - case["expected"]["tax_amount"])
                        m_res = round(sum(res_list) / max(1, len(res_list)), 4)
                        b_cand = m_res if abs(m_res) > 1e-3 else 0.0
                        err = tax_error + sum(abs(r - b_cand) for r in res_list) + 1e-7 * abs(b_cand)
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
                    basis = sum(i["price"] * i["qty"] for i in order["items"] if i.get("voucher_eligible"))
                    eff_tax = round(raw_tax - min(sub, basis) * 0.18 * 0.25, 4)
                    tot = round(sub + eff_tax, 4)
                    c_err += abs(float(case["expected"]["final_total"]) - tot)
                if c_err < 1e-2:
                    needs_coupled_voucher = True
                    disc_rate = 0.15
                    surcharge_scale = 1.0
                    tax_rate = 0.18
                    bias_offset = 0.0

        voucher_basis = (
            "    result['voucher_basis'] = sum(i['price'] * i['qty'] for i in order['items'] if i['voucher_eligible'])\n"
            if needs_coupled_voucher else ""
        )
        discount_code = (
            "def compute_discounted_subtotal(order):\n"
            "    gross = sum(float(i['price']) * int(i['qty']) for i in order['items'])\n"
            f"    surch = float(order.get('surcharge_raw', 0.0)) * {surcharge_scale}\n"
            f"    sub = gross * (1.0 - {disc_rate}) + surch\n"
            "    result = {'gross': gross, 'subtotal': round(sub, 4)}\n"
            f"{voucher_basis}"
            "    return result\n"
        )

        if needs_coupled_voucher:
            tax_code = (
                "import discount_calc\n\n"
                "def apply_regional_tax(order):\n"
                "    d = discount_calc.compute_discounted_subtotal(order)\n"
                "    raw_tax = d['subtotal'] * 0.18\n"
                "    tax = round(raw_tax - min(d['subtotal'], d['voucher_basis']) * 0.18 * 0.25, 4)\n"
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
            "    return {\n"
            "        'final_total': final_total,\n"
            f"        'subtotal': round(t['subtotal'] + ({bias_offset}), 4),\n"
            "        'tax_amount': t['tax_amount'],\n"
            "        'compliance_mode': 'standard',\n"
            "    }\n"
        )

        result = {
            "discount_calc": discount_code,
            "tax_calc": tax_code,
            "compliance_finalize": finalize_code,
        }

        return result, coupled_pair

    def _synthesize_1c_micro_repo(
        self,
        request: ProposalRequest,
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        train = self._rule_evidence(request)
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

        lexer_code = (
            "def tokenize_rule(spec):\n"
            "    expr = str(spec.get('query_expr', 'core:0'))\n"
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
                "            out.append({'id': str(row['id']), 'eff_score': float(row['score']) / tok['score_div'], 'tier_bonus': float(row['tier_bonus'])})\n"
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

        score_expr = "m['eff_score'] + m['tier_bonus']" if needs_coupled_bonus else "m['eff_score']"
        planner_code = (
            "import filter_eval\n\n"
            "def execute_query(spec):\n"
            "    matched = filter_eval.match_candidates(spec)\n"
            "    ids = sorted(m['id'] for m in matched)\n"
            f"    total = round(sum({score_expr} for m in matched) + ({bias_offset}), 4)\n"
            "    return {'matched_ids': ids, 'score_sum': total, 'plan_mode': 'normal'}\n"
        )

        result = {
            "lexer": lexer_code,
            "filter_eval": filter_code,
            "query_planner": planner_code,
        }

        return result, coupled_pair

    def _synthesize_2a_jobshop(self, request: ProposalRequest):
        from cepr_drift.sandbox import SandboxBundle
        from cepr_drift.suites.op_policies import dispatch_sources

        cases = request.public_view.public_train_cases
        if not cases:
            return dict(request.active_components), ()
        thermal = any(c["instance"]["coolant_mode"] == "high_temp" for c in cases)
        crane = any(c["instance"]["bay_layout"] == "dual_crane" for c in cases)
        coupled = request.allow_coupled_merge and any(
            c["instance"]["batch_sync"] == "coupled_oven" for c in cases
        )
        # Run our own dispatcher on the training inputs and fit the customer's
        # delivery preference to its observed completion times.
        trial = SandboxBundle(dispatch_sources(thermal, crane, coupled))
        residuals = sorted(c["preferred_makespan"] - trial.call(
            "schedule_builder", "build_schedule", c["instance"])["makespan"] for c in cases)
        offset = max(0, residuals[len(residuals) // 2])
        changes = dispatch_sources(thermal, crane, coupled, offset)
        return {**request.active_components, **changes}, tuple(changes) if coupled else ()

    def _synthesize_2b_interactive(self, request: ProposalRequest):
        from cepr_drift.sandbox import SandboxBundle
        from cepr_drift.suites.op_policies import fit_floor_trials, grid_sources

        cases = request.public_view.public_train_cases
        if not cases:
            return dict(request.active_components), ()
        weak_panel, slick_panel, latched_dock = fit_floor_trials(cases)
        coupled = request.allow_coupled_merge and latched_dock
        trial = SandboxBundle(grid_sources(weak_panel, slick_panel, coupled), max_ticks=150_000)
        residuals = sorted(c["preferred_steps"] - len(trial.call(
            "macro_planner", "plan_box_trajectory", c["grid_spec"])["actions"]) for c in cases)
        changes = grid_sources(weak_panel, slick_panel,
                               coupled, residuals[len(residuals) // 2] == 2)
        return {**request.active_components, **changes}, tuple(changes) if coupled else ()


def _normalize_turn_usage(usage: Mapping) -> TokenUsage:
    def count(values, default=None):
        if not values:
            return default
        if any(type(value) is not int or value < 0 or value != values[0] for value in values):
            raise ValueError("Invalid or contradictory provider token counts")
        return values[0]

    total = count([usage[k] for k in ("input_tokens", "prompt_tokens") if k in usage])
    output = count([usage[k] for k in ("output_tokens", "completion_tokens") if k in usage])
    cached_fields = [usage["cached_input_tokens"]] if "cached_input_tokens" in usage else []
    for key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(key)
        if isinstance(details, Mapping) and "cached_tokens" in details:
            cached_fields.append(details["cached_tokens"])
    cached = count(cached_fields, default=0)
    if "uncached_input_tokens" in usage:
        uncached = usage["uncached_input_tokens"]
    elif total is not None:
        uncached = total - cached
    else:
        raise ValueError("Missing provider input token counts")
    counts = TokenUsage(uncached_input=uncached, cached_input=cached, output=output)
    if total is not None and counts.uncached_input + counts.cached_input != total:
        raise ValueError("Provider input token breakdown disagrees with total input")
    if "total_tokens" in usage:
        total_all = count([usage["total_tokens"]])
        if total_all != counts.uncached_input + counts.cached_input + counts.output:
            raise ValueError("Provider total_tokens disagrees with input and output totals")
    if counts.uncached_input + counts.cached_input == 0:
        raise ValueError("Provider reported zero input tokens")
    return counts


def _usage_within_attempt_bounds(usage: TokenUsage) -> bool:
    return (0 < usage.uncached_input + usage.cached_input <= MAX_PROVIDER_INPUT_TOKENS
            and usage.output <= MAX_PROVIDER_OUTPUT_TOKENS)


def reconciled_attempt_usage(receipts, usage_conflict):
    return not usage_conflict and len(receipts) == 1 and _usage_within_attempt_bounds(receipts[0])


def _reconcile_wire_usage(
    turn_receipts: tuple[TokenUsage, ...],
    usage_conflict: bool,
    attestation,
) -> tuple[tuple[TokenUsage, ...], bool, bool]:
    """Cross-check wire usage against CLI receipts and recover single-shot usage on blocked follow-ups."""
    if not isinstance(attestation, Mapping):
        return turn_receipts, usage_conflict, False
    if attestation.get("requested_model_on_wire") is not None and attestation.get("wire_observation_complete") is False:
        return turn_receipts, True, False
    if attestation.get("wire_usage_conflict"):
        return turn_receipts, True, False
    raw_wire = attestation.get("wire_usage")
    if raw_wire is None:
        return turn_receipts, usage_conflict, False
    if not isinstance(raw_wire, Mapping):
        return turn_receipts, True, False
    try:
        wire_counts = _normalize_turn_usage(raw_wire)
    except ValueError:
        return turn_receipts, True, False
    if not _usage_within_attempt_bounds(wire_counts):
        return turn_receipts, True, False
    if turn_receipts:
        if turn_receipts != (wire_counts,):
            return turn_receipts, True, False
        return turn_receipts, usage_conflict, False
    if not usage_conflict and attestation.get("blocked_second_request"):
        return (wire_counts,), False, True
    return turn_receipts, usage_conflict, False


def _codex_turn_usage(stdout_jsonl: str) -> tuple[tuple[TokenUsage, ...], bool]:
    """Collect billed turns and flag evidence inconsistent with one reserved generation."""
    terminals = {}
    event_keys = {}
    conflict = False
    turn = 0
    anonymous_turn_id = None
    for line in stdout_jsonl.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue
        kind = event.get("type")
        turn_id = event.get("turn_id")
        if turn_id is None and isinstance(event.get("turn"), dict):
            turn_id = event["turn"].get("id")
        if kind == "turn.started":
            turn += 1
            anonymous_turn_id = turn_id
        if kind not in ("turn.completed", "turn.failed"):
            continue
        # A repeated event id can appear after a replayed start. A single
        # provider turn can also be echoed with a different event id.
        event_id = event.get("event_id") or event.get("id")
        turn_id = turn_id if turn_id is not None else anonymous_turn_id
        if turn_id is not None:
            key = ("turn", str(turn_id))
        elif event_id is not None and str(event_id) in event_keys:
            key = event_keys[str(event_id)]
        elif turn or event_id is None:
            key = ("anonymous", turn)
        else:
            key = ("event", str(event_id))
        if event_id is not None:
            event_keys[str(event_id)] = key
        previous = terminals.setdefault(key, None)
        usage = event.get("usage")
        if not isinstance(usage, Mapping):
            msg = event.get("msg")
            usage = msg.get("usage") if isinstance(msg, Mapping) else None
        if not isinstance(usage, Mapping):
            usage = event.get("token_usage")
        if not isinstance(usage, Mapping):
            continue

        try:
            counts = _normalize_turn_usage(usage)
        except ValueError:
            conflict = True
            continue
        if previous is None:
            terminals[key] = counts
        elif previous != counts:
            conflict = True
        if not _usage_within_attempt_bounds(counts):
            conflict = True
    return tuple(usage for usage in terminals.values() if usage is not None), conflict or len(terminals) > 1


def parse_codex_jsonl_usage(stdout_jsonl: str) -> Optional[TokenUsage]:
    """Sum usage from valid Codex JSONL receipts, or return None if absent."""
    receipts, _ = _codex_turn_usage(stdout_jsonl)
    return sum(receipts, TokenUsage()) if receipts else None


def extract_json_components(message_text: str) -> dict[str, str]:
    """Decode complete JSON values, preserving braces inside source strings."""
    decoder = json.JSONDecoder()
    result = None
    pos = 0
    while (start := message_text.find("{", pos)) >= 0:
        try:
            value, pos = decoder.raw_decode(message_text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        components = value["edits"] if isinstance(value, dict) and set(value) == {"edits"} else None
        if isinstance(components, dict) and all(isinstance(v, str) for v in components.values()):
            result = components
    if result is None:
        raise ProposerError("Failed to parse JSON component mapping from Codex response")
    return result


def _last_agent_message(stdout_jsonl: str) -> str:
    for line in reversed(stdout_jsonl.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if isinstance(item, dict) and item.get("type") == "agent_message":
            return str(item.get("text", ""))
    return ""


def _output_limit_error(diagnostic: str) -> bool:
    text = diagnostic.lower().replace("_", " ").replace("-", " ")
    if re.search(r"\b(max(?:imum)? (?:number of )?(?:output|completion) tokens?"
                 r"|output (?:tokens? )?(?:limit|cap|length))\b", text):
        return True
    if re.search(r"\b(input|context|rate|quota|per minute|per day|tpm|429)\b", text):
        return False
    return bool(re.search(r"\b(max(?:imum)? (?:number of )?tokens?|token limit)\b", text))


def _validate_text_only_turn(stdout_jsonl: str) -> bool:
    """Reject action items and detect output limits in provider diagnostics."""
    limited = False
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
                raise PaidMalformedOutput(f"External or unknown Codex action rejected: {kind!r}")
        elif event_type in {"turn.completed", "turn.failed", "error"}:
            diagnostic = [event.get(k) for k in ("message", "error", "reason", "incomplete_details")]
            limited |= event.get("finish_reason") == "length" or _output_limit_error(json.dumps(diagnostic))
        elif event_type not in {"thread.started", "turn.started"}:
            raise ProposerInfraError(f"Unknown event in live proposer transcript: {event_type!r}")
    return limited


def _run_codex(cmd, *, input, timeout, env, cwd, gate):
    with bounded_provider(cmd, timeout, gate) as single_request_cmd:
        return _run_process(single_request_cmd, input=input, timeout=timeout, env=env, cwd=cwd)


def _run_process(cmd, *, input, timeout, env, cwd):
    def snapshot(file):
        # Detached descendants can still hold the file and append after the deadline.
        # Read only bytes present at this instant without moving their shared file offset.
        fd = file.fileno()
        return os.pread(fd, os.fstat(fd).st_size, 0).decode(errors="replace")

    with (tempfile.TemporaryFile(dir=cwd) as stdin, tempfile.TemporaryFile(dir=cwd) as stdout,
          tempfile.TemporaryFile(dir=cwd) as stderr):
        stdin.write(input.encode("utf-8"))
        stdin.seek(0)
        proc = MeteredChildProcess(cmd, stdin=stdin, stdout=stdout, stderr=stderr,
                                   env=env, cwd=cwd, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except BaseException as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=1.0)
            if isinstance(exc, subprocess.TimeoutExpired):
                exc.stdout, exc.stderr, exc.cpu_sec = snapshot(stdout), snapshot(stderr), proc.cpu_sec
            raise
        result = subprocess.CompletedProcess(cmd, proc.returncode, snapshot(stdout), snapshot(stderr))
        result.cpu_sec = proc.cpu_sec
        return result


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
        attempt_journal_callback: Optional[Callable[[dict], None]] = None,
        reserve_attempt: Optional[Callable[[tuple], Optional[OneResponse]]] = None,
    ) -> None:
        if isinstance(timeout_sec, bool) or not math.isfinite(timeout_sec) or timeout_sec <= 0 or timeout_sec > 600.0:
            raise ValueError(f"timeout_sec must be a finite number in (0, 600], got {timeout_sec}")
        if max_retries < 0 or max_retries > 3:
            raise ValueError(f"max_retries must be in [0, 3], got {max_retries}")
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.codex_bin = str(codex_bin)
        self.codex_home = codex_home
        self.working_dir = working_dir
        self.attempt_journal_callback = attempt_journal_callback
        self.reserve_attempt = reserve_attempt
        self._pending_attempt_key = None
        self._supports_schema = True

    @property
    def mode(self) -> str:
        return "live_llm"

    def _build_prompt(self, request: ProposalRequest) -> str:
        if request.prompt_is_complete:
            if estimate_text_tokens(request.budgeted_context) > SymmetricContextBudget().max_tokens:
                raise CandidateResourceExhaustion("Complete synthesis prompt exceeds the symmetric context budget")
            return request.budgeted_context
        return pack_synthesis_prompt(
            request.public_view, request.active_components, request.target_components,
            f"Synthesize {request.suite_name}/{request.track_name}.",
            [("Public context and feedback", request.budgeted_context)],
        )[0]

    def _run_attempt(self, request, prompt, env, tmp_dir, gate):
        out_msg_file = Path(tmp_dir) / "last_message.txt"
        schema_path = Path(tmp_dir) / "response.schema.json"
        # Strict structured output requires every declared property to be required.
        # These small bundles admit a closed alternative for each legal sparse key set.
        editable = tuple(sorted(request.target_components))
        subsets = (subset for count in range(len(editable) + 1)
                   for subset in itertools.combinations(editable, count))
        alternatives = [{"type": "object", "additionalProperties": False,
                         "properties": {key: {"type": "string"} for key in subset},
                         "required": list(subset)} for subset in subsets]
        schema_path.write_text(json.dumps({"type": "object", "additionalProperties": False,
                                          "properties": {"edits": {"anyOf": alternatives}},
                                          "required": ["edits"]}))
        cmd: list[str] = [
            self.codex_bin,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--enable", "skip_host_skill_discovery",
            "-c", "suppress_unstable_features_warning=true",
            "--disable", "shell_tool",
            "--disable", "unified_exec",
            "--disable", "view_image",
            "--disable", "js_repl",
            "-c", 'web_search="disabled"',
            "-c", "project_doc_max_bytes=0",
            "-s",
            "read-only",
            "-m",
            gate.model,
            "-c",
            f'model_reasoning_effort={json.dumps(gate.reasoning_effort)}',
            "-o",
            str(out_msg_file),
        ]
        if self._supports_schema:
            cmd.extend(["--output-schema", str(schema_path)])
        cmd.extend(["-C", tmp_dir, "-"])
        try:
            proc = _run_codex(cmd, input=prompt, timeout=self.timeout_sec, env=env, cwd=tmp_dir, gate=gate)
        except (OSError, subprocess.TimeoutExpired) as exc:
            partial = getattr(exc, "stdout", "") or ""
            transcript = partial.decode(errors="replace") if isinstance(partial, bytes) else partial
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            return {"status": "timeout" if timed_out else "launch_error", "transcript": transcript,
                    "error": f"Codex CLI timed out after {self.timeout_sec}s" if timed_out else str(exc),
                    "cpu_sec": getattr(exc, "cpu_sec", 0.0)}

        stderr = proc.stderr or ""
        attempt = {"status": "exited" if proc.returncode else "completed", "returncode": proc.returncode,
                   "transcript": proc.stdout or "", "stderr": stderr[-400:],
                   "cpu_sec": getattr(proc, "cpu_sec", 0.0)}
        if proc.returncode:
            attempt["schema_unsupported"] = "--output-schema" in stderr and any(
                phrase in stderr.lower() for phrase in ("unexpected argument", "unrecognized argument", "unknown option")
            )
        else:
            try:
                attempt["last_message"] = out_msg_file.read_text(encoding="utf-8")
            except FileNotFoundError:
                pass  # The transcript itself contains the last message on older CLIs.
            except (OSError, UnicodeError) as exc:
                attempt["message_error"] = str(exc)
        return attempt

    def propose(self, request: ProposalRequest, *, attempt_key_prefix=None, recorded_attempts=(),
                attempt_journal_callback=None, reserve_attempt=None, has_unreconciled_usage=None) -> ProposalResponse:
        prompt = self._build_prompt(request)
        env = dict(os.environ)
        if self.codex_home:
            env["CODEX_HOME"] = self.codex_home
        if attempt_journal_callback is None:
            attempt_journal_callback = self.attempt_journal_callback
        if attempt_key_prefix is None:
            attempt_key_prefix = (request.suite_name, request.track_name, request.step_idx, request.attempt_idx)

        reserve_attempt = reserve_attempt or self.reserve_attempt
        if reserve_attempt is None or self.model not in PILOT_MODELS:
            raise LiveBudgetExhausted("Live launches require a bounded model route and a budget reservation")

        receipts = []
        modes = []
        output_bytes = 0
        total_cpu = 0.0
        unmetered = 0
        last_err = ""
        malformed = False

        def failure(kind, message, attempts):
            exc = kind(message, receipts, attempts, unmetered, total_cpu)
            exc.output_bytes = output_bytes
            exc.schema_modes = tuple(modes)
            return exc

        for index in range(1, self.max_retries + 2):
            key = (*attempt_key_prefix, index)
            schema_mode = "strict_sparse" if self._supports_schema else "prompt_sparse"
            if index <= len(recorded_attempts):
                attempt = recorded_attempts[index - 1]
                turn_receipts = tuple(TokenUsage(**entry) for entry in attempt["usage"])
                if self._pending_attempt_key is None:
                    self._pending_attempt_key = key
            else:
                if self._pending_attempt_key is not None and (
                        has_unreconciled_usage is None or has_unreconciled_usage()):
                    raise failure(LiveIntegrityFailure, "Previous live launch has an unresolved usage reservation",
                                  index - 1)
                with ExitStack() as cleanup:
                    try:
                        tmp_dir = cleanup.enter_context(
                            tempfile.TemporaryDirectory(prefix="cepr_codex_", dir=self.working_dir)
                        )
                        try:
                            gate = reserve_attempt(key)
                        except (LiveBudgetExhausted, LiveIntegrityFailure) as exc:
                            raise failure(type(exc), str(exc), index - 1) from exc
                        self._pending_attempt_key = key
                        if gate is None:
                            gate = OneResponse(self.model, self.reasoning_effort, key)
                        attempt = self._run_attempt(request, prompt, env, tmp_dir, gate)
                        attempt["transport_attestation"] = gate.snapshot_attestation()
                    except (OSError, UnicodeError) as exc:
                        raise failure(ProposerInfraError, f"CLI infrastructure failure: {exc}", index - 1) from exc
                    turn_receipts, usage_conflict = _codex_turn_usage(attempt["transcript"])
                    turn_receipts, usage_conflict, reconciled_wire = _reconcile_wire_usage(
                        turn_receipts, usage_conflict, attempt.get("transport_attestation"))
                    if reconciled_wire:
                        attempt["reconciled_blocked_second_request"] = True
                    attempt["usage_conflict"] = usage_conflict
                    if attempt_journal_callback is not None:
                        attempt_journal_callback({**attempt, "kind": "attempt_usage", "schema_mode": schema_mode,
                                                  "attempt_key": list(key),
                                                  "usage": [asdict(receipt) for receipt in turn_receipts]})

            receipts.extend(turn_receipts)
            modes.append(attempt.get("schema_mode", schema_mode))
            total_cpu += attempt["cpu_sec"]
            unmetered += int(not turn_receipts)
            if request.on_attempt is not None:
                request.on_attempt(turn_receipts, attempt["cpu_sec"])

            transcript = attempt["transcript"]
            msg = attempt.get("last_message")
            if msg is None:
                msg = _last_agent_message(transcript)
            output_bytes += len(msg.encode())
            if not reconciled_attempt_usage(turn_receipts, attempt.get("usage_conflict")):
                reason = ("Provider turn evidence exceeds or contradicts its reservation"
                          if turn_receipts or attempt.get("usage_conflict")
                          else f"{attempt['status']}: missing JSONL token usage receipt; reservation retained")
                raise failure(LiveIntegrityFailure, reason, index)
            attestation = attempt.get("transport_attestation")
            if not attests_reserved_tier(attestation, key, self.model, self.reasoning_effort):
                raise failure(LiveIntegrityFailure, "Metered turn lacks transport evidence for its reserved tier", index)
            if self._pending_attempt_key == key:
                self._pending_attempt_key = None
            if (attempt.get("reconciled_blocked_second_request")
                    or (isinstance(attestation, Mapping) and attestation.get("blocked_second_request"))):
                raise failure(PaidMalformedOutput,
                              "Blocked multi-turn Codex commentary/tool loop after single-shot response", index)
            interrupted = attempt["status"] in ("timeout", "launch_error", "unknown_after_crash")
            if interrupted and transcript and not transcript.endswith("\n"):
                tail = transcript.splitlines()[-1]
                try:
                    json.loads(tail)
                except json.JSONDecodeError:
                    transcript = transcript[:transcript.rfind(tail)]
            try:
                output_limited = _validate_text_only_turn(transcript)
            except ProposerError as exc:
                raise failure(type(exc), str(exc), index) from exc
            if output_limited or (attempt.get("returncode") and _output_limit_error(attempt["stderr"])):
                raise failure(PaidMalformedOutput, "Metered response truncated at the output token limit", index)
            if interrupted:
                last_err = attempt["error"]
                continue
            if attempt["returncode"]:
                stderr = attempt["stderr"]
                last_err = f"Codex CLI exited with code {attempt['returncode']}: {stderr}"
                continue
            if "message_error" in attempt:
                last_err = attempt["message_error"]
                continue
            try:
                components = extract_json_components(msg)
                if components.keys() - set(request.target_components):
                    raise ProposerError("Codex response attempted a non-editable component")
            except ProposerError as exc:
                malformed = True
                last_err = str(exc)
                continue
            return ProposalResponse(components, sum(receipts, TokenUsage()), msg, self.mode,
                                    subprocess_cpu_sec=total_cpu, call_receipts=tuple(receipts),
                                    attempts=index, unmetered_attempts=unmetered,
                                    output_bytes=output_bytes, schema_modes=tuple(modes))

        kind = PaidMalformedOutput if malformed else ProposerInfraError
        raise failure(kind, f"LiveCodexProposer failed after {index} attempts: {last_err}", index)
