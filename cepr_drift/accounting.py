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
