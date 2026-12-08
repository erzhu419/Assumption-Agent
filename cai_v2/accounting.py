#!/usr/bin/env python3
"""Strict Three-Ledger Resource Accounting & Full Attempt Trace Recording (Closes Codex P0 #4 / A5).

Tracks three explicit resource ledgers per theorem:
  1. `wall_clock_ms`   (PRIMARY): True end-to-end monotonic wall-clock time from theorem exposure
                                  to accepted proof or deadline (includes generation, retrieval,
                                  checking, certificate work, and online updates — NEVER sums
                                  overlapping parallel worker durations!).
  2. `launched_calls`  : Counted AT SUBMISSION for every verifier request launched, including
                         speculative parallel batch tails (0..k-1 extra workers launched alongside
                         a winning candidate are ALWAYS charged!).
  3. `atomic_tactics`  : Exact count of submitted and estimated executed primitive tactic clauses
                         (unpacking `first | ... | ...`, `;`, `<;>`, and multi-line `·` branches).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def count_tactic_atoms(tactic: str) -> int:
    """Deterministic operational count of primitive tactic clauses inside a Lean tactic script.

    Counts every alternative inside `first | a | b | ...` AND every sequential/combinatoric
    step separated by `;`, `<;>`, or branch bullets `·` / newlines.
    """
    s = tactic.strip()
    if not s:
        return 0
    # Split on top-level/line breaks, branch bullets, `|`, `<;>`, `;`
    # Remove leading `first |` keywords so `first | a | b` counts 2 clauses, not 3.
    cleaned = re.sub(r"\bfirst\s*\|", "|", s)
    parts = re.split(r"(?:\n\s*·\s*|\n|\||<;>|;)", cleaned)
    atoms = [p.strip(" ()\t\r\n") for p in parts]
    non_empty = [a for a in atoms if a and a not in ("first", "try", "all_goals")]
    return max(1, len(non_empty))


@dataclass
class AttemptRecord:
    """Complete auditable record of one launched verifier request (never dropped!)."""
    batch_idx: int
    pos_in_batch: int
    tactic: str
    atoms_submitted: int
    source_kind: str
    macro_id: Optional[str]
    status: str  # "proved" | "failed" | "timeout" | "cancelled_tail" | "late_ignored"
    worker_elapsed_ms: float
    wall_at_finish_ms: float
    error_head: str = ""
    axioms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_idx": self.batch_idx,
            "pos_in_batch": self.pos_in_batch,
            "tactic": self.tactic,
            "atoms_submitted": self.atoms_submitted,
            "source_kind": self.source_kind,
            "macro_id": self.macro_id,
            "status": self.status,
            "worker_elapsed_ms": round(self.worker_elapsed_ms, 2),
            "wall_at_finish_ms": round(self.wall_at_finish_ms, 2),
            "error_head": self.error_head[:240],
            "axioms": list(self.axioms),
        }


class TheoremBudgetLedger:
    """Enforces wall-clock, launched-call, and atomic-tactic caps simultaneously on one theorem."""

    def __init__(
        self,
        theorem_name: str,
        wall_cap_s: float = 5.0,
        max_launched_calls: int = 20,
        max_atoms: Optional[int] = None,
    ) -> None:
        self.theorem_name = theorem_name
        self.wall_cap_s = float(wall_cap_s)
        self.max_launched_calls = int(max_launched_calls)
        self.max_atoms = int(max_atoms) if max_atoms is not None else None

        self.t_start = time.perf_counter()
        self.t_end: Optional[float] = None
        self.finalized: bool = False

        # Three primary ledgers
        self.launched_calls: int = 0
        self.atoms_submitted: int = 0
        self.atoms_on_winning_path: int = 0

        # Explicit cap-binding telemetry (`Codex P0-3`: tracks actual cap refusals/shortenings/truncations!)
        self.wall_cap_refusals: int = 0
        self.wall_cap_shortened_reqs: int = 0
        self.call_cap_truncations: int = 0
        self.atom_cap_truncations: int = 0

        # Diagnostic breakdowns (explicitly separated from true wall_clock_ms!)
        self.worker_cpu_sum_ms: float = 0.0
        self.py_overhead_ms: float = 0.0
        self.cert_work_ms: float = 0.0
        self.drain_wait_ms: float = 0.0
        self.late_ignored_count: int = 0

        self.solved: bool = False
        self.win_tactic: Optional[str] = None
        self.win_source_kind: Optional[str] = None
        self.win_macro_id: Optional[str] = None
        self.win_axioms: List[str] = []
        self.attempts: List[AttemptRecord] = []

    def elapsed_s(self) -> float:
        end = self.t_end if self.t_end is not None else time.perf_counter()
        return max(0.0, end - self.t_start)

    def remaining_wall_s(self) -> float:
        return max(0.0, self.wall_cap_s - self.elapsed_s())

    def remaining_calls(self) -> int:
        return max(0, self.max_launched_calls - self.launched_calls)

    def remaining_atoms(self) -> Optional[int]:
        if self.max_atoms is None:
            return None
        return max(0, self.max_atoms - self.atoms_submitted)

    def budget_exhausted(self) -> bool:
        if self.elapsed_s() >= self.wall_cap_s:
            return True
        if self.launched_calls >= self.max_launched_calls:
            return True
        if self.max_atoms is not None and self.atoms_submitted >= self.max_atoms:
            return True
        return False

    def can_submit_atoms(self, atoms: int) -> bool:
        if self.max_atoms is None:
            return True
        return self.atoms_submitted + atoms <= self.max_atoms

    def charge_submission(self, n_calls: int, tactics: List[str]) -> List[int]:
        """Charge launched calls & submitted atoms AT SUBMISSION TIME (never retro-discounted!)."""
        self.launched_calls += n_calls
        atom_counts = [count_tactic_atoms(t) for t in tactics]
        self.atoms_submitted += sum(atom_counts)
        return atom_counts

    def record_attempt(self, rec: AttemptRecord) -> None:
        self.attempts.append(rec)
        self.worker_cpu_sum_ms += rec.worker_elapsed_ms
        if rec.status == "late_ignored":
            self.late_ignored_count += 1

    def mark_solved(
        self,
        tactic: str,
        source_kind: str,
        macro_id: Optional[str],
        axioms: List[str],
        finish_wall_ms: Optional[float] = None,
    ) -> bool:
        """Accept a proof ONLY if its actual completion timestamp is within wall_cap_s!

        Uses `finish_wall_ms` (measured when the winning worker returned, NOT after draining
        irrelevant slow sibling workers in the same parallel micro-batch!). Returns True iff accepted.
        Note: caller records `AttemptRecord(status='late_ignored')` if False, so `late_ignored_count`
        is never double-counted and `solved == (count(status=='proved') == 1)` is a strict invariant!
        """
        eff_ms = finish_wall_ms if finish_wall_ms is not None else ((time.perf_counter() - self.t_start) * 1e3)
        if eff_ms > self.wall_cap_s * 1e3:
            self.wall_cap_refusals += 1
            return False
        self.solved = True
        self.win_tactic = tactic
        self.win_source_kind = source_kind
        self.win_macro_id = macro_id
        self.win_axioms = list(axioms)
        self.atoms_on_winning_path = count_tactic_atoms(tactic)
        self.t_end = self.t_start + (eff_ms / 1e3)
        return True

    def account_post_win_overhead(self, post_ms: float) -> bool:
        """Include post-win online learner update overhead in primary wall-clock & enforce `wall_cap_s`!

        Returns True if the win remains within `wall_cap_s`; otherwise revokes the win cleanly
        (preserving `solved == (count(status=='proved') == 1)` and `late_ignored` invariants!).
        """
        self.py_overhead_ms += post_ms
        if not self.solved or self.t_end is None:
            return False
        self.t_end += post_ms / 1e3
        if self.elapsed_s() > self.wall_cap_s:
            self.wall_cap_refusals += 1
            self.solved = False
            self.win_tactic = None
            self.win_source_kind = None
            self.win_macro_id = None
            self.win_axioms = []
            self.atoms_on_winning_path = 0
            for rec in reversed(self.attempts):
                if rec.status == "proved":
                    rec.status = "late_ignored"
                    self.late_ignored_count += 1
                    break
            return False
        return True

    def finalize(self) -> None:
        self.finalized = True
        if self.t_end is None:
            self.t_end = time.perf_counter()

    def wall_was_bound(self) -> bool:
        return bool(
            self.wall_cap_refusals > 0
            or self.wall_cap_shortened_reqs > 0
            or self.late_ignored_count > 0
            or ((not self.solved) and (self.elapsed_s() >= self.wall_cap_s))
        )

    def call_was_bound(self) -> bool:
        return bool(
            self.call_cap_truncations > 0
            or ((not self.solved) and (self.launched_calls >= self.max_launched_calls))
        )

    def atom_was_bound(self) -> bool:
        return bool(
            self.atom_cap_truncations > 0
            or (self.max_atoms is not None and (not self.solved) and (self.atoms_submitted >= self.max_atoms))
        )

    def capped_time_ms(self) -> float:
        """Primary efficiency metric (6 Pro Max §B6): actual wall-clock if solved, wall_cap_ms if failed."""
        if self.solved:
            return min(self.wall_cap_s * 1e3, self.elapsed_s() * 1e3)
        return self.wall_cap_s * 1e3

    def to_summary_dict(self, include_attempts: bool = True) -> Dict[str, Any]:
        self.finalize()
        out: Dict[str, Any] = {
            "theorem": self.theorem_name,
            "solved": self.solved,
            "wall_clock_ms": round(self.elapsed_s() * 1e3, 2),
            "capped_time_ms": round(self.capped_time_ms(), 2),
            "launched_calls": self.launched_calls,
            "atoms_submitted": self.atoms_submitted,
            "atoms_on_winning_path": self.atoms_on_winning_path,
            "worker_cpu_sum_ms": round(self.worker_cpu_sum_ms, 2),
            "py_overhead_ms": round(self.py_overhead_ms, 2),
            "cert_work_ms": round(self.cert_work_ms, 2),
            "drain_wait_ms": round(self.drain_wait_ms, 2),
            "late_ignored": self.late_ignored_count,
            "win_tactic": self.win_tactic,
            "win_source_kind": self.win_source_kind,
            "win_macro_id": self.win_macro_id,
            "win_axioms": self.win_axioms,
        }
        if include_attempts:
            out["attempts"] = [a.to_dict() for a in self.attempts]
        return out
