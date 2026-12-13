"""Conserved 2D token + CPU/wall-time accounting and symmetric context-budget enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import subprocess
import threading
import time
import weakref
from typing import Iterable, Optional, Sequence

from cepr_drift.types import CostLedgerEntry, CostRole, TokenUsage

TRUNCATION_MARKER = "\n[...TRUNCATED_TO_SYMMETRIC_BUDGET...]"


def estimate_text_tokens(text: str) -> int:
    """Deterministic monotonic token count upper-bound approximation (1 token ~= 4 UTF-8 bytes)."""
    if not text:
        return 0
    byte_len = len(text.encode("utf-8"))
    return (byte_len + 3) // 4


@dataclass(frozen=True)
class SymmetricContextBudget:
    """Identical context token cap enforced across Hegel-CEPR and all archive/harness baselines."""

    max_tokens: int = 6500

    def __post_init__(self) -> None:
        if self.max_tokens < 64:
            raise ValueError(f"max_tokens must be >= 64, got {self.max_tokens}")

    def truncate(self, text: str) -> tuple[str, int]:
        """Deterministically truncate text to strictly satisfy estimate_text_tokens(out) <= max_tokens."""
        used = estimate_text_tokens(text)
        if used <= self.max_tokens:
            return text, used

        marker_bytes = TRUNCATION_MARKER.encode("utf-8")
        max_bytes = self.max_tokens * 4
        allow_bytes = max(0, max_bytes - len(marker_bytes))
        raw = text.encode("utf-8")[:allow_bytes]
        clipped = raw.decode("utf-8", errors="ignore") + TRUNCATION_MARKER
        final_tokens = estimate_text_tokens(clipped)
        while final_tokens > self.max_tokens and len(clipped) > len(TRUNCATION_MARKER):
            clipped = clipped[: max(0, len(clipped) - len(TRUNCATION_MARKER) - 8)] + TRUNCATION_MARKER
            final_tokens = estimate_text_tokens(clipped)
        return clipped, final_tokens

    def pack_sections(self, sections: Sequence[tuple[str, str]]) -> tuple[str, int]:
        """Pack ordered (header, body) sections into a single prompt strictly <= max_tokens."""
        parts: list[str] = []
        for header, body in sections:
            if not body:
                continue
            parts.append(f"### {header}\n{body}")
        joined = "\n\n".join(parts)
        return self.truncate(joined)


def assert_cost_conservation(entry: CostLedgerEntry) -> None:
    """Verify exact integer proxy_v2 conservation and budget invariants on a CostLedgerEntry."""
    roles_sum = entry.solve_cost + entry.prop_cost + entry.guard_cost + entry.probe_cost
    if entry.total_cost != roles_sum:
        raise AssertionError(
            f"Cost conservation failed for {entry.arm_name} step={entry.step_idx}: "
            f"total={entry.total_cost} != {roles_sum}"
        )
    # The immutable entry also validates role token totals against its individual
    # receipts. Cached tokens are discounted and rounded *per call*.
    for role in ("solve", "prop", "guard", "probe"):
        expected = (sum(u.proxy_v2_cost for r, u in entry.usage_receipts if r == role)
                    if entry.usage_receipts else getattr(entry, role + "_tokens").proxy_v2_cost)
        if getattr(entry, role + "_cost") != expected:
            raise AssertionError(f"{role}_cost mismatch with proxy_v2 formula")
    if entry.context_tokens_used > entry.context_budget_cap:
        raise AssertionError(
            f"Context cap exceeded: {entry.context_tokens_used} > {entry.context_budget_cap}"
        )
    if entry.zero_llm_closed and (entry.llm_calls != 0 or entry.prop_cost != 0 or entry.solve_cost != 0):
        raise AssertionError("zero_llm_closed=True requires 0 LLM calls and 0 solve/prop token cost")
    if entry.cpu_sec < 0.0 or entry.wall_sec < 0.0:
        raise AssertionError("Negative timing in CostLedgerEntry")


def verify_ledger_conservation(entries: Iterable[CostLedgerEntry]) -> dict[str, int | float]:
    """Validate conservation across an entire stream and return conserved aggregate totals."""
    solve_total = 0
    prop_total = 0
    guard_total = 0
    probe_total = 0
    grand_total = 0
    cpu_total = 0.0
    wall_total = 0.0
    llm_calls_total = 0

    for entry in entries:
        assert_cost_conservation(entry)
        solve_total += entry.solve_cost
        prop_total += entry.prop_cost
        guard_total += entry.guard_cost
        probe_total += entry.probe_cost
        grand_total += entry.total_cost
        cpu_total += entry.cpu_sec
        wall_total += entry.wall_sec
        llm_calls_total += entry.llm_calls

    if grand_total != solve_total + prop_total + guard_total + probe_total:
        raise AssertionError("Stream-level integer cost conservation failed")

    return {
        "solve_cost": solve_total,
        "prop_cost": prop_total,
        "guard_cost": guard_total,
        "probe_cost": probe_total,
        "total_cost": grand_total,
        "llm_calls": llm_calls_total,
        "cpu_sec": round(cpu_total, 6),
        "wall_sec": round(wall_total, 6),
    }


class MeteredChildProcess(subprocess.Popen):
    """A Linux Popen that collects wait4 CPU usage for its own PID exactly once."""
    cpu_sec = 0.0

    def _try_wait(self, wait_flags):
        try:
            pid, status, usage = os.wait4(self.pid, wait_flags)
        except ChildProcessError:
            return self.pid, 0
        if pid:
            self.cpu_sec = usage.ru_utime + usage.ru_stime
        return pid, status

    def _internal_poll(self, _deadstate=None):
        # Popen.poll/kill normally use waitpid, discarding the child's rusage.
        if self.returncode is None and self._waitpid_lock.acquire(False):
            try:
                if self.returncode is None:
                    pid, status = self._try_wait(os.WNOHANG)
                    if pid == self.pid:
                        self._handle_exitstatus(status)
            finally:
                self._waitpid_lock.release()
        return self.returncode


# Only the innermost active episode owns a thread's CPU interval. Independent
# threads have separate clocks. Subprocesses report their own measured CPU.
_owners = threading.local()


def _active_accounts():
    return [account for ref in getattr(_owners, "stack", ()) if (account := ref()) is not None]


def _switch_owner(stack, now):
    _owners.stack = [weakref.ref(a) for a in stack]
    _owners.started = now


def _settle_owner(stack, now):
    if stack:
        stack[-1]._thread_cpu_sec += now - _owners.started


def charge_subprocess_cpu(delta: float) -> None:
    stack = _active_accounts()
    if stack:
        stack[-1].add_subprocess_cpu_sec(delta)


def charge_probe_step(usage: TokenUsage) -> None:
    stack = _active_accounts()
    if stack:
        stack[-1].record_usage("probe", usage)


@dataclass
class EpisodeAccountant:
    """Mutable per-episode accumulator producing an immutable verified CostLedgerEntry."""

    arm_name: str
    suite_name: str
    track_name: str
    step_idx: int
    context_budget_cap: int = 6500
    _role_tokens: dict[CostRole, TokenUsage] = field(
        default_factory=lambda: {
            "solve": TokenUsage(),
            "prop": TokenUsage(),
            "guard": TokenUsage(),
            "probe": TokenUsage(),
        }
    )
    llm_calls: int = 0
    _usage_receipts: list[tuple[CostRole, TokenUsage]] = field(default_factory=list)
    max_context_tokens_used: int = 0
    extra_cpu_sec: float = 0.0
    _thread_cpu_sec: float = 0.0
    proposer_attempts: int = 0
    unmetered_attempts: int = 0
    provider_input_tokens: int = 0
    provider_cached_tokens: int = 0
    provider_output_tokens: int = 0
    output_bytes: int = 0
    sections: list[str] = field(default_factory=list)
    schema_modes: list[str] = field(default_factory=list)
    _wall_start: float = field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        now = time.thread_time()
        stack = _active_accounts()
        _settle_owner(stack, now)
        _switch_owner([*stack, self], now)

    def record_attempt(self, role, receipts, context_tokens, *, live, cpu=0.0,
                       attempts=1, unmetered_attempts=None):
        self.proposer_attempts += attempts
        self.unmetered_attempts += int(not receipts) if unmetered_attempts is None else unmetered_attempts
        self.record_context_check(context_tokens)
        self.add_subprocess_cpu_sec(cpu)
        for usage in receipts:
            self.record_usage(role, usage, is_llm_call=True, context_tokens_used=context_tokens)
            if live:
                self.provider_input_tokens += usage.uncached_input + usage.cached_input
                self.provider_cached_tokens += usage.cached_input
                self.provider_output_tokens += usage.output

    def record_delivery(self, byte_count, modes, sections):
        self.output_bytes += byte_count
        self.schema_modes = list(dict.fromkeys([*self.schema_modes, *modes]))
        self.sections = list(dict.fromkeys([*self.sections, *sections]))

    def record_usage(
        self,
        role: CostRole,
        usage: TokenUsage,
        is_llm_call: bool = False,
        context_tokens_used: int = 0,
    ) -> None:
        if role not in self._role_tokens:
            raise ValueError(f"Unknown CostRole: {role!r}")
        if context_tokens_used > self.context_budget_cap:
            raise ValueError(
                f"Context budget exceeded in {self.arm_name}: {context_tokens_used} > {self.context_budget_cap}"
            )
        self._role_tokens[role] = self._role_tokens[role] + usage
        self._usage_receipts.append((role, usage))
        if is_llm_call:
            self.llm_calls += 1
        if context_tokens_used > self.max_context_tokens_used:
            self.max_context_tokens_used = context_tokens_used

    def record_context_check(self, context_tokens_used: int) -> None:
        if context_tokens_used > self.context_budget_cap:
            raise ValueError(
                f"Context budget exceeded in {self.arm_name}: {context_tokens_used} > {self.context_budget_cap}"
            )
        if context_tokens_used > self.max_context_tokens_used:
            self.max_context_tokens_used = context_tokens_used

    def add_subprocess_cpu_sec(self, sec: float) -> None:
        if sec < 0.0:
            raise ValueError("Subprocess cpu_sec must be non-negative")
        self.extra_cpu_sec += sec

    def finalize(self, zero_llm_closed: Optional[bool] = None) -> CostLedgerEntry:
        now = time.thread_time()
        stack = _active_accounts()
        _settle_owner(stack, now)
        _switch_owner([a for a in stack if a is not self], now)
        cpu_elapsed = self._thread_cpu_sec + self.extra_cpu_sec
        wall_elapsed = max(0.0, time.perf_counter() - self._wall_start)

        solve_t = self._role_tokens["solve"]
        prop_t = self._role_tokens["prop"]
        guard_t = self._role_tokens["guard"]
        probe_t = self._role_tokens["probe"]

        costs = {role: 0 for role in self._role_tokens}
        for role, usage in self._usage_receipts:
            costs[role] += usage.proxy_v2_cost
        s_cost, p_cost, g_cost, pr_cost = (costs[r] for r in ("solve", "prop", "guard", "probe"))
        tot = s_cost + p_cost + g_cost + pr_cost

        closed_0_llm = (
            (self.llm_calls == 0 and s_cost == 0 and p_cost == 0)
            if zero_llm_closed is None
            else bool(zero_llm_closed)
        )

        entry = CostLedgerEntry(
            arm_name=self.arm_name,
            suite_name=self.suite_name,
            track_name=self.track_name,
            step_idx=self.step_idx,
            solve_tokens=solve_t,
            prop_tokens=prop_t,
            guard_tokens=guard_t,
            probe_tokens=probe_t,
            solve_cost=s_cost,
            prop_cost=p_cost,
            guard_cost=g_cost,
            probe_cost=pr_cost,
            total_cost=tot,
            llm_calls=self.llm_calls,
            zero_llm_closed=closed_0_llm,
            cpu_sec=cpu_elapsed,
            wall_sec=wall_elapsed,
            context_tokens_used=self.max_context_tokens_used,
            context_budget_cap=self.context_budget_cap,
            usage_receipts=tuple(self._usage_receipts),
            provider_input_tokens=self.provider_input_tokens,
            actual_provider_input_tokens=self.provider_input_tokens,
            actual_provider_cached_tokens=self.provider_cached_tokens,
            actual_provider_output_tokens=self.provider_output_tokens,
            output_bytes=self.output_bytes,
            schema_mode="+".join(self.schema_modes) or "none",
            sections_surviving_truncation=tuple(self.sections),
            proposer_attempts=self.proposer_attempts,
            unmetered_attempts=self.unmetered_attempts,
        )
        assert_cost_conservation(entry)
        return entry


# active_revocation_v1 has its own accounting horizon and fixed-price observations.
from math import isfinite
from typing import Literal


TOKENIZER_CONVENTION = "utf8_ceil_div_4_v1"
ACTIVE_SOFTWARE_REQUEST_TOKEN_CAP = 24
ACTIVE_SOFTWARE_RESULT_TOKEN_CAP = 8
ACTIVE_SOFTWARE_QUERY_PROXY = 56
ACTIVE_WAREHOUSE_STEP_PROXY = 56


def _active_count(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _active_seconds(name: str, value: float) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def count_protocol_tokens(text: str) -> int:
    """Apply utf8_ceil_div_4_v1, the explicit protocol unit of ceil(UTF-8 bytes / 4)."""
    if not isinstance(text, str):
        raise ValueError("Protocol text must be a string")
    return estimate_text_tokens(text)


def software_query_token_usage(request_text: str, result_text: str) -> TokenUsage:
    """Validate the actual text, then charge the complete fixed-price slot."""
    if count_protocol_tokens(request_text) > ACTIVE_SOFTWARE_REQUEST_TOKEN_CAP:
        raise ValueError("Software request exceeds 24 protocol tokens")
    if count_protocol_tokens(result_text) > ACTIVE_SOFTWARE_RESULT_TOKEN_CAP:
        raise ValueError("Software result exceeds 8 protocol tokens")
    return TokenUsage(uncached_input=ACTIVE_SOFTWARE_REQUEST_TOKEN_CAP, cached_input=0,
                      output=ACTIVE_SOFTWARE_RESULT_TOKEN_CAP)


def warehouse_step_token_usage(physical_steps: int) -> TokenUsage:
    _active_count("physical_steps", physical_steps)
    return TokenUsage(uncached_input=24 * physical_steps, cached_input=0, output=8 * physical_steps)


@dataclass(frozen=True)
class ActivePurchaseDebit:
    purchase_key: str
    kind: Literal["acquire", "calibrate", "confirm", "return_home"]
    physical_steps: int
    proxy_debit: int
    token_usage: TokenUsage
    online_cpu_sec: float

    def validate(self) -> None:
        if not isinstance(self.purchase_key, str) or not self.purchase_key:
            raise ValueError("Missing purchase_key")
        if self.kind not in ("acquire", "calibrate", "confirm", "return_home"):
            raise ValueError("Unknown purchase kind")
        _active_count("physical_steps", self.physical_steps)
        _active_count("proxy_debit", self.proxy_debit)
        _active_seconds("online_cpu_sec", self.online_cpu_sec)
        if self.kind == "return_home" and (not self.physical_steps or
                self.token_usage != warehouse_step_token_usage(self.physical_steps)):
            raise ValueError("Invalid return transit")
        if not isinstance(self.token_usage, TokenUsage) or self.token_usage.proxy_v2_cost != self.proxy_debit:
            raise ValueError("Purchase proxy_debit does not match token usage")


@dataclass(frozen=True)
class ActiveHorizonSummary:
    """Counterfactual arm totals, including one allocation of the common prefix."""

    prefix_proxy_cost: int
    prefix_online_cpu_sec: float
    diagnostic_debits: tuple[ActivePurchaseDebit, ...]
    compilation_cpu_sec: float
    successor_online_cpu_sec: float
    successor_proposer_attempts: int
    successor_paid_observations: int
    successor_physical_steps: int
    private_score_cpu_sec: float
    peak_state_bytes: int
    historical_verifier_calls: int
    current_verifier_calls: int
    post_checkpoint_proxy_cost: int
    post_checkpoint_online_cpu_sec: float
    whole_horizon_proxy: int
    whole_horizon_online_cpu_sec: float

    @property
    def diagnostic_proxy_cost(self) -> int:
        return sum(d.proxy_debit for d in self.diagnostic_debits)

    @property
    def diagnostic_physical_steps(self) -> int:
        return sum(d.physical_steps for d in self.diagnostic_debits)

    @property
    def diagnostic_online_cpu_sec(self) -> float:
        return sum((d.online_cpu_sec for d in self.diagnostic_debits), 0.0)

    @property
    def online_cpu_sec(self) -> float:
        return self.whole_horizon_online_cpu_sec

    def _verify_totals(self) -> None:
        for name in ("prefix_proxy_cost", "post_checkpoint_proxy_cost", "whole_horizon_proxy",
                     "peak_state_bytes", "historical_verifier_calls", "current_verifier_calls"):
            _active_count(name, getattr(self, name))
        for name in ("prefix_online_cpu_sec", "compilation_cpu_sec", "successor_online_cpu_sec",
                     "private_score_cpu_sec", "post_checkpoint_online_cpu_sec", "whole_horizon_online_cpu_sec"):
            _active_seconds(name, getattr(self, name))
        for name in ("successor_proposer_attempts", "successor_paid_observations", "successor_physical_steps"):
            _active_count(name, getattr(self, name))
            if getattr(self, name) != 0:
                raise ValueError(f"{name} must be zero")

        for debit in self.diagnostic_debits:
            debit.validate()
        if len({d.purchase_key for d in self.diagnostic_debits}) != len(self.diagnostic_debits):
            raise ValueError("Duplicate purchase_key in horizon")
        if self.post_checkpoint_proxy_cost != self.diagnostic_proxy_cost:
            raise ValueError("Post-checkpoint proxy differs from purchase receipts")
        if self.whole_horizon_proxy != self.prefix_proxy_cost + self.post_checkpoint_proxy_cost:
            raise ValueError("Whole-horizon proxy is not conserved")
        post_cpu = self.diagnostic_online_cpu_sec + self.compilation_cpu_sec + self.successor_online_cpu_sec
        if self.post_checkpoint_online_cpu_sec != post_cpu:
            raise ValueError("Post-checkpoint online CPU differs from accounted online work")
        if self.whole_horizon_online_cpu_sec != self.prefix_online_cpu_sec + post_cpu:
            raise ValueError("Whole-horizon online CPU is not conserved")


@dataclass
class ActiveForkCostLedger:
    """One ledger per fork. Replayed receipts are already included in its cost."""

    prefix_proxy_cost: int = 0
    prefix_online_cpu_sec: float = 0.0
    diagnostic_debits: dict[str, ActivePurchaseDebit] = field(default_factory=dict)
    compilation_cpu_sec: float = 0.0
    successor_online_cpu_sec: float = 0.0
    successor_proposer_attempts: int = 0
    successor_paid_observations: int = 0
    successor_physical_steps: int = 0
    private_score_cpu_sec: float = 0.0
    peak_state_bytes: int = 0
    historical_verifier_calls: int = 0
    current_verifier_calls: int = 0

    def record_purchase(self, debit: ActivePurchaseDebit) -> None:
        debit.validate()
        if debit.purchase_key in self.diagnostic_debits:
            raise ValueError(f"Duplicate purchase_key {debit.purchase_key}")
        self.diagnostic_debits[debit.purchase_key] = debit

    def record_private_score_cpu(self, sec: float) -> None:
        _active_seconds("private_score_cpu_sec", sec)
        self.private_score_cpu_sec += sec

    @property
    def online_cpu_sec(self) -> float:
        return self.finalize_summary().whole_horizon_online_cpu_sec

    def finalize_summary(self) -> ActiveHorizonSummary:
        if any(key != debit.purchase_key for key, debit in self.diagnostic_debits.items()):
            raise ValueError("Purchase key does not match receipt")
        debits = tuple(self.diagnostic_debits.values())
        post_proxy = sum(d.proxy_debit for d in debits)
        post_cpu = (sum((d.online_cpu_sec for d in debits), 0.0)
                    + self.compilation_cpu_sec + self.successor_online_cpu_sec)
        summary = ActiveHorizonSummary(
            prefix_proxy_cost=self.prefix_proxy_cost,
            prefix_online_cpu_sec=self.prefix_online_cpu_sec,
            diagnostic_debits=debits,
            compilation_cpu_sec=self.compilation_cpu_sec,
            successor_online_cpu_sec=self.successor_online_cpu_sec,
            successor_proposer_attempts=self.successor_proposer_attempts,
            successor_paid_observations=self.successor_paid_observations,
            successor_physical_steps=self.successor_physical_steps,
            private_score_cpu_sec=self.private_score_cpu_sec,
            peak_state_bytes=self.peak_state_bytes,
            historical_verifier_calls=self.historical_verifier_calls,
            current_verifier_calls=self.current_verifier_calls,
            post_checkpoint_proxy_cost=post_proxy,
            post_checkpoint_online_cpu_sec=post_cpu,
            whole_horizon_proxy=self.prefix_proxy_cost + post_proxy,
            whole_horizon_online_cpu_sec=self.prefix_online_cpu_sec + post_cpu,
        )
        summary._verify_totals()
        return summary


def verify_active_horizon_conservation(
    summary: ActiveHorizonSummary, *, max_diagnostic_proxy: int, max_state_bytes: int = 256 * 1024 * 1024,
) -> None:
    """Revalidate stored totals and enforce the caller's domain-specific caps."""
    _active_count("max_diagnostic_proxy", max_diagnostic_proxy)
    _active_count("max_state_bytes", max_state_bytes)
    summary._verify_totals()
    if summary.post_checkpoint_proxy_cost > max_diagnostic_proxy:
        raise ValueError("Diagnostic proxy cap exceeded")
    if summary.peak_state_bytes > max_state_bytes:
        raise ValueError("Serialized state byte cap exceeded")
