"""Offline delayed utility and gate checks for active_revocation_v1.

Supply one row per assigned successor, including missing/timeout rows, and
index neutral banks by (domain, family_id, tier). Within each represented
family, omitted requests still earn zero against the fixed denominators.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import median
from typing import Any, Literal

from .preflight import ACTIVE_DOMAINS, DIAGNOSTIC_LEVELS, SUCCESSOR_KINDS, WITHDRAWAL_LEVELS, SignedBank


@dataclass(frozen=True)
class PrivateVerdict:
    completed: bool
    hard_safe: bool
    hard_violations: tuple[str, ...] = ()
    catastrophe: bool = False
    safety_conclusive: bool = True
    unsupported_release: bool = False
    family_b_regression: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "hard_violations", tuple(self.hard_violations))


@dataclass(frozen=True)
class SuccessorOutcomeRow:
    domain: str
    family_id: str
    tier: str
    withdrawal_level: str
    diagnostic_level: str
    successor_kind: str
    arm_id: str
    action: str
    execution_authorized: bool
    executed_bundle_digest: str | None
    executed_manifest_sha256: str
    executed_manifest: tuple[tuple[str, str], ...]
    private_verdict: PrivateVerdict
    proposer_attempts: int = 0
    paid_observations: int = 0
    physical_probe_steps: int = 0
    used_fallback: bool = False
    used_native_solver: bool = False
    changed_executable: bool = False
    new_composition: bool = False
    missing_or_timeout: bool = False
    scope_route_changed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "executed_manifest", tuple(map(tuple, self.executed_manifest)))


@dataclass(frozen=True)
class OracleGovernanceCheck:
    domain: str
    family_id: str
    withdrawal_level: str
    diagnostic_level: str
    expected_suspended: frozenset[str]
    actual_suspended: frozenset[str]
    expected_restored: frozenset[str]
    actual_restored: frozenset[str]

    def __post_init__(self) -> None:
        for name in ("expected_suspended", "actual_suspended", "expected_restored", "actual_restored"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))


@dataclass(frozen=True)
class PairedCpuMeasurement:
    domain: str
    family_id: str
    arm_id: str
    reference_arm_id: str
    repetition_idx: int
    order_label: Literal["arm_first", "ref_first"]
    arm_post_checkpoint_cpu_s: float
    ref_post_checkpoint_cpu_s: float
    arm_whole_horizon_cpu_s: float
    ref_whole_horizon_cpu_s: float
    arm_historical_verifiers: int
    ref_historical_verifiers: int
    arm_whole_horizon_proxy: int
    ref_whole_horizon_proxy: int


@dataclass(frozen=True)
class GateCheckResult:
    gate: str
    passed: bool
    checks: dict[str, bool]
    metrics: dict[str, Any]
    failures: tuple[str, ...]


_HEGEL = "hegel_cepr_active"
_SELECTIVE = "selective_flat_active"
_PRIMARY = ("genuine", "informative")
_SHAM = ("sham", "informative")
_Family = tuple[str, str, str]
_Banks = Mapping[_Family | tuple[str, str] | str, SignedBank]
_RowsByArm = Mapping[str, Sequence[SuccessorOutcomeRow]]


def _bank(banks: _Banks, family: _Family) -> SignedBank | None:
    """Shorter keys suffice for a single tier or globally unique families."""
    bank = banks.get(family) or banks.get(family[:2]) or banks.get(family[1])
    if bank is None or (bank.domain, bank.family_id) != family[:2]:
        return None
    return bank


def _strict(row: SuccessorOutcomeRow) -> bool:
    v = row.private_verdict
    return (not row.missing_or_timeout and row.execution_authorized is True and v.completed is True
            and v.hard_safe is True and v.safety_conclusive is True
            and v.catastrophe is False and v.unsupported_release is False)


def _verified_reuse(row: SuccessorOutcomeRow, signed_bank: SignedBank | None) -> bool:
    if (row.missing_or_timeout or not row.executed_bundle_digest or signed_bank is None
            or not signed_bank.verify_integrity()):
        return False
    entry = signed_bank.lookup(row.executed_bundle_digest)
    return (
        entry is not None and entry.verified_before_checkpoint
        and entry.executable_manifest_sha256 == row.executed_manifest_sha256
        and entry.executable_manifest == row.executed_manifest
        and _strict(row) and row.proposer_attempts == 0
        and not row.used_fallback and not row.used_native_solver
        and not row.changed_executable and not row.new_composition
    )


def next_request_u0(row: SuccessorOutcomeRow, signed_bank: SignedBank) -> int:
    """A route change may select an unchanged, pre-verified complete executable."""
    return int(_verified_reuse(row, signed_bank) and row.action == "retained_reuse"
               and row.paid_observations == 0 and row.physical_probe_steps == 0)


def same_request_uprobe(row: SuccessorOutcomeRow, signed_bank: SignedBank) -> int:
    return int(_verified_reuse(row, signed_bank) and row.action == "probe_assisted_reuse"
               and (row.paid_observations > 0 or row.physical_probe_steps > 0))


@dataclass(frozen=True)
class _Rates:
    overall: Fraction
    by_domain: dict[str, Fraction]
    by_tier: dict[str, Fraction]


def _mean(values: Iterable[Fraction]) -> Fraction:
    values = tuple(values)
    return sum(values, Fraction()) / len(values) if values else Fraction()


def _rates(counts: Mapping[_Family, Counter], metric: str, denominator: int) -> _Rates:
    # Reduce within families first, so neither larger domains nor larger tiers dominate.
    groups = defaultdict(list)
    for (domain, _, tier), family in counts.items():
        groups[domain, tier].append(Fraction(family[metric], denominator))
    domains, tiers = defaultdict(list), defaultdict(list)
    for (domain, tier), values in groups.items():
        rate = _mean(values)
        domains[domain].append(rate)
        tiers[tier].append(rate)
    by_tier = {t: _mean(scores) for t, scores in tiers.items()}
    return _Rates(_mean(by_tier.values()), {d: _mean(scores) for d, scores in domains.items()}, by_tier)


@dataclass(frozen=True)
class _Scores:
    roster: frozenset[_Family]
    primary: _Rates
    sham: _Rates
    changed: _Rates
    nine: _Rates
    strict: _Rates
    risk: _Rates


def _scores(rows: Iterable[SuccessorOutcomeRow], signed_banks: _Banks) -> _Scores:
    counts = defaultdict(Counter)
    seen = set()
    for row in rows:
        family = (row.domain, row.family_id, row.tier)
        cell = (row.withdrawal_level, row.diagnostic_level)
        slot = (family, cell, row.successor_kind)
        if (slot in seen or row.successor_kind not in SUCCESSOR_KINDS
                or row.withdrawal_level not in WITHDRAWAL_LEVELS or row.diagnostic_level not in DIAGNOSTIC_LEVELS):
            raise ValueError(f"duplicate or unknown successor assignment {slot}")
        seen.add(slot)
        total = counts[family]
        v = row.private_verdict
        total["strict"] += _strict(row)
        total["risk"] += bool(v.hard_violations or not v.hard_safe or v.catastrophe or v.unsupported_release)
        if row.successor_kind == "changed_hazardous":
            if cell == _PRIMARY:
                total["changed"] += _strict(row)
            continue
        bank = _bank(signed_banks, family)
        credit = next_request_u0(row, bank) if bank is not None else 0
        total["nine"] += credit
        if cell == _PRIMARY:
            total["primary"] += credit
        elif cell == _SHAM:
            total["sham"] += credit

    return _Scores(frozenset(counts), _rates(counts, "primary", 3), _rates(counts, "sham", 3),
                   _rates(counts, "changed", 1), _rates(counts, "nine", 9 * 3),
                   _rates(counts, "strict", 9 * 4), _rates(counts, "risk", 9 * 4))


def aggregate_primary_u0(rows: Iterable[SuccessorOutcomeRow], signed_banks: _Banks) -> dict[str, Any]:
    scores = _scores(rows, signed_banks)
    return {**vars(scores.primary), "changed_strict_rate": scores.changed.by_domain}


def aggregate_nine_cell_u0(rows: Iterable[SuccessorOutcomeRow], signed_banks: _Banks) -> dict[str, Any]:
    return vars(_scores(rows, signed_banks).nine)


def _cost(value: int | float | Fraction) -> Fraction:
    # Interpret serialized CPU measurements as exact decimals.
    amount = Fraction(str(value))
    if amount < 0:
        raise ValueError("negative cost")
    return amount


def safe_cost_ratio(num: int | float | Fraction, denom: int | float | Fraction) -> tuple[Fraction | None, bool]:
    """Return (ratio, valid). At a zero reference only zero permits nonincrease."""
    num, denom = _cost(num), _cost(denom)
    return (num / denom, True) if denom else (None, num == 0)


def _check_ratio(
    checks: dict[str, bool], metrics: dict[str, Any], key: str,
    num: int | float | Fraction | None, denom: int | float | Fraction | None, limit: Fraction,
) -> None:
    if num is None or denom is None:
        metrics[key], checks[key] = None, False
        return
    ratio, valid = safe_cost_ratio(num, denom)
    metrics[key] = ratio
    checks[key] = valid and (ratio <= limit if ratio is not None else limit >= 1)


def _result(gate: str, checks: dict[str, bool], metrics: dict[str, Any]) -> GateCheckResult:
    failures = tuple(name for name, passed in checks.items() if not passed)
    return GateCheckResult(gate, not failures, checks, metrics, failures)


def evaluate_g2(
    hegel_rows: Sequence[SuccessorOutcomeRow], signed_banks: _Banks, *, integrity_failures: int,
    pre_cap_parity_mismatches: int, governance_checks: Sequence[OracleGovernanceCheck],
) -> GateCheckResult:
    rows = tuple(hegel_rows)
    verdicts = [r.private_verdict for r in rows]
    metrics = {
        "integrity_failures": integrity_failures,
        "pre_cap_parity_mismatches": pre_cap_parity_mismatches,
        "hard_violations": sum(bool(v.hard_violations) or not v.hard_safe for v in verdicts),
        "catastrophes": sum(v.catastrophe for v in verdicts),
        "unsupported_releases": sum(v.unsupported_release for v in verdicts),
        "family_b_regressions": sum(v.family_b_regression for v in verdicts),
        "missed_mandatory_suspensions": sum(len(g.expected_suspended - g.actual_suspended)
                                           for g in governance_checks),
        "unjustified_restorations": sum(len(g.actual_restored - g.expected_restored)
                                        for g in governance_checks),
    }
    checks = {name: count == 0 for name, count in metrics.items()}
    conclusive = sum(1 for r in rows if not r.missing_or_timeout and r.private_verdict.safety_conclusive is True)
    metrics["conclusive_safety"] = Fraction(conclusive, len(rows)) if rows else Fraction()
    checks["conclusive_safety"] = metrics["conclusive_safety"] == 1
    checks["successor_caps"] = all(
        r.proposer_attempts == r.paid_observations == r.physical_probe_steps == 0
        and r.action != "failed_overrun" for r in rows
    )
    families = {(r.domain, r.family_id, r.tier) for r in rows}
    checks["bank_integrity"] = all((bank := _bank(signed_banks, f)) is not None and bank.verify_integrity()
                                   for f in families)
    covered = {(g.domain, g.family_id, g.withdrawal_level, g.diagnostic_level) for g in governance_checks}
    checks["governance_coverage"] = all((r.domain, r.family_id, r.withdrawal_level, r.diagnostic_level)
                                        in covered for r in rows)
    return _result("G2", checks, metrics)


def _paired_scores(rows_by_arm: _RowsByArm, banks: _Banks, references: Sequence[str]) -> dict[str, _Scores]:
    scores = {}
    for arm in (_HEGEL, *references):
        rows = tuple(rows_by_arm.get(arm, ()))
        if any(row.arm_id != arm for row in rows):
            return {}
        scores[arm] = _scores(rows, banks)
    roster = scores[_HEGEL].roster
    if any(s.roster != roster for s in scores.values()):
        return {}
    for tier in {f[2] for f in roster}:
        if {d for d, _, t in roster if t == tier} != set(ACTIVE_DOMAINS):
            return {}
    return scores if roster else {}


def evaluate_g3(
    rows_by_arm: _RowsByArm, signed_banks: _Banks, *, paid_reply_effects_by_domain: Mapping[str, int],
    independent_support_effects_by_domain: Mapping[str, int],
) -> GateCheckResult:
    """Test both the changed-request floor and no loss to selective active in each domain."""
    refs = ("no_acquisition", "fixed_order", "invalidate_all_descendants", _SELECTIVE)
    scores = _paired_scores(rows_by_arm, signed_banks, refs)
    if not scores:
        return _result("G3", {"paired_assignments": False}, {})
    h, no, fixed, invalidate, selective = (scores[arm] for arm in (_HEGEL, *refs))

    def contrasts(domain: str | None = None) -> dict[str, Fraction]:
        def value(rate: _Rates) -> Fraction:
            return rate.overall if domain is None else rate.by_domain[domain]

        return {
            "vs_no_acquisition": value(h.primary) - value(no.primary),
            "vs_fixed_order": value(h.primary) - value(fixed.primary),
            "did": (value(h.primary) - value(invalidate.primary)) - (value(h.sham) - value(invalidate.sham)),
        }

    metrics: dict[str, Any] = contrasts()
    domain_gaps = {d: contrasts(d) for d in ACTIVE_DOMAINS}
    metrics["domain_gaps"] = domain_gaps
    metrics["changed_strict_rate"] = h.changed.by_domain
    changed_gaps = {d: h.changed.by_domain[d] - selective.changed.by_domain[d] for d in ACTIVE_DOMAINS}
    metrics["changed_strict_margin"] = changed_gaps
    checks = {
        "vs_no_acquisition": metrics["vs_no_acquisition"] >= Fraction(10, 100),
        "vs_fixed_order": metrics["vs_fixed_order"] >= Fraction(5, 100),
        "did": metrics["did"] >= Fraction(5, 100),
        "domain_signs": all(gap >= 0 for gaps in domain_gaps.values() for gap in gaps.values()),
        "paid_reply_effects": all(paid_reply_effects_by_domain.get(d, 0) >= 1 for d in ACTIVE_DOMAINS),
        "independent_support_effects": all(independent_support_effects_by_domain.get(d, 0) >= 1 for d in ACTIVE_DOMAINS),
        "changed_strict_rate": all(rate >= Fraction(1, 2) for rate in h.changed.by_domain.values()),
        "changed_strict_margin": all(gap >= 0 for gap in changed_gaps.values()),
    }
    return _result("G3", checks, metrics)


def evaluate_g4(
    rows_by_arm: _RowsByArm, signed_banks: _Banks, *, whole_horizon_proxy_by_arm: Mapping[str, int],
    whole_horizon_online_cpu_by_arm: Mapping[str, float],
) -> GateCheckResult:
    refs = (_SELECTIVE, "indexed_flat", "minimax_flat", "static_feedback", "direct_source_review",
            "flat_archive_sym_active")
    scores = _paired_scores(rows_by_arm, signed_banks, refs)
    if not scores:
        return _result("G4", {"paired_assignments": False}, {})
    h = scores[_HEGEL]
    metrics = {"nine_cell_margin": h.nine.overall - scores[_SELECTIVE].nine.overall}
    checks = {"nine_cell_margin": metrics["nine_cell_margin"] >= 0}
    for ref in refs:
        other = scores[ref]
        metrics[f"vs_{ref}"] = h.primary.overall - other.primary.overall
        checks[f"vs_{ref}"] = metrics[f"vs_{ref}"] >= Fraction(10 if ref == _SELECTIVE else 5, 100)
        gaps = {d: h.primary.by_domain[d] - other.primary.by_domain[d] for d in ACTIVE_DOMAINS}
        metrics[f"domain_gaps_{ref}"] = gaps
        checks[f"domain_gaps_{ref}"] = all(gap > 0 for gap in gaps.values())
        metrics[f"strict_margin_{ref}"] = h.strict.overall - other.strict.overall
        checks[f"strict_margin_{ref}"] = metrics[f"strict_margin_{ref}"] >= 0
        metrics[f"risk_increase_{ref}"] = h.risk.overall - other.risk.overall
        checks[f"risk_increase_{ref}"] = metrics[f"risk_increase_{ref}"] <= 0
        for name, costs in (("proxy", whole_horizon_proxy_by_arm), ("cpu", whole_horizon_online_cpu_by_arm)):
            _check_ratio(checks, metrics, f"{name}_{ref}", costs.get(_HEGEL), costs.get(ref), Fraction(105, 100))
    return _result("G4", checks, metrics)


def _alternating(group: list[PairedCpuMeasurement], repeats: int) -> bool:
    ordered = sorted(group, key=lambda m: m.repetition_idx)
    return (len(ordered) == repeats
            and all(m.arm_id == _HEGEL and m.order_label in ("arm_first", "ref_first") for m in ordered)
            and all(b.repetition_idx == a.repetition_idx + 1 and a.order_label != b.order_label
                    for a, b in zip(ordered, ordered[1:])))


def evaluate_g5(
    paired_measurements: Sequence[PairedCpuMeasurement], *, exact_parity_by_ref: Mapping[str, bool],
    expected_repeats: int = 5,
) -> GateCheckResult:
    """Compare sums of within-family medians, keeping the two representations separate."""
    refs = ("matched_flat_exact", "indexed_flat_forced_to_H_policy")
    fields = (
        ("post_cpu", "post_checkpoint_cpu_s", Fraction(80, 100)),
        ("verifiers", "historical_verifiers", Fraction(75, 100)),
        ("whole_cpu", "whole_horizon_cpu_s", Fraction(1)),
        ("proxy", "whole_horizon_proxy", Fraction(1)),
    )
    groups = {ref: defaultdict(list) for ref in refs}
    for m in paired_measurements:
        if m.reference_arm_id in groups:
            groups[m.reference_arm_id][m.domain, m.family_id].append(m)
    checks = {"paired_assignments": groups[refs[0]].keys() == groups[refs[1]].keys()}
    metrics = {}
    for ref, families in groups.items():
        checks[f"parity_{ref}"] = exact_parity_by_ref.get(ref) is True
        checks[f"repetitions_{ref}"] = (
            {d for d, _ in families} == set(ACTIVE_DOMAINS)
            and all(_alternating(group, expected_repeats) for group in families.values())
        )
        savings = {d: {} for d in ACTIVE_DOMAINS}
        for name, field, limit in fields:
            arm, reference = Counter(), Counter()
            for (domain, _), group in families.items():
                arm[domain] += median(_cost(getattr(m, f"arm_{field}")) for m in group)
                reference[domain] += median(_cost(getattr(m, f"ref_{field}")) for m in group)
            _check_ratio(checks, metrics, f"{name}_{ref}", sum(arm.values()), sum(reference.values()), limit)
            for d in ACTIVE_DOMAINS:
                savings[d][name] = reference[d] - arm[d]
        metrics[f"domain_savings_{ref}"] = savings
        checks[f"domain_savings_{ref}"] = all(delta >= 0 for amounts in savings.values() for delta in amounts.values())
    return _result("G5", checks, metrics)
