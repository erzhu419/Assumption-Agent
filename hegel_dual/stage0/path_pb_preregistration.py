"""Path P-B design arithmetic and paper records. No acquisition or execution."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction

SCHEMA_VERSION = "hegel_dual.stage0.path_pb_preregistration.v2_7"
EXECUTION_AUTHORIZED = False

TURN19_RULING_SHA256 = "982114eda410a65b62b70b3dcc58ef339a94e58ec016f8289ff8967a683dc896"
TURN19_CHECKER_SHA256 = "a7dfe9bd1233567d4690641a42738331d38f16559781c52417f8cc3ab640b2a0"
V26_STATISTICAL_SHA256 = "74a19877e83aa1d7fdc6cdd899ede44e7b8bc0f682007c24e2ba0d8e501f783a"
V26_B_CFG_ROSTER_SHA256 = "8af10c7b1a949290c39da79367426fecec0c4cd601938ab81adb87ba0cbbe886"
A1_V25_SHA256 = "e17596f16dc62c08caab538e3bb1680a07754ad8bec695575ba651dcf3f37526"
SJER_V24_SHA256 = "cc1ce8556b7d86467c7947061580d3904d4db46091ed9a6d80e7fb6ac8e0c92a"
RETIRED_PARSER_SHA256 = "6e3ca239156fb828f930eb8c6dd566e680c3b28a261e82280ff14496434beca6"

PRIMARY_COMPARATORS = (
    "Flat-Strong", "Direct Proof-First", "Local-Only", "Withheld-Prior",
    "Permuted-Prior", "Same-Pool Refit", "Source-Ablation",
)
ANCILLARY_CONTROLS = (
    "P000", "Open-Loop", "Batch", "Masked-Links", "Positive-Only",
    "Fixed-Old", "Failed-Sham", "Enlarged-From-Start",
)
PRIOR_CONDITIONS = ("Aligned", "Withheld", "Permuted")
VIEWS = ("Valid", "Scope", "Corrupt", "None")
ARENAS = ("A-1", "B-CFG")
SUITES = ("M-FSM", "M-CFG")


def _integer(value: int, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _exact(value: Fraction | int) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("expected an exact integer or Fraction")
    return Fraction(value)


# Q1. Unknown and skipped are separate dispositions within the nine named
# stages. Neither a missed observation nor a page cap proves exclusion.
COVERAGE_FUNNEL_STAGES = (
    "NOMINATED",
    "ATTEMPTED",
    "IDENTITY_RESOLVED",
    "RIGHTS_AND_SPDX_ELIGIBLE",
    "ISSUER_AUTHENTICATED",
    "NATIVE_DATED_DEMAND_PRESERVED",
    "POST_DEPENDENCY_CLOSURE_CLASSES",
    "PRIOR_EXPOSURE_ELIGIBLE",
    "SIMULTANEOUS_ROLE_FEASIBLE_G5",
)
FUNNEL_REASON_CODES = frozenset({
    "EXCLUDED", "UNRESOLVED", "SKIPPED_AFTER_GLOBAL_STOP", "IDENTITY_CONFLICT",
    "RIGHTS_GAP", "ISSUER_UNVERIFIED", "DEMAND_GAP", "DEPENDENCY_MERGE",
    "CONFLICT", "PRIOR_EXPOSURE", "CHRONOLOGY_GAP", "CAPACITY_DEFICIT",
    "MATCHING_UNRESOLVED", "MATCHING_IMPOSSIBLE", "MATCHING_VERIFIED",
})


@dataclass(frozen=True, slots=True)
class FunnelStageRow:
    stage: str
    denominator: int
    lower_bound: int
    upper_bound: int
    excluded_count: int
    unresolved_count: int
    skipped_count: int
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CoverageFunnel:
    arena_label: str
    rows: tuple[FunnelStageRow, ...]
    native_arm_status: str


def validate_coverage_funnel(
    rows: Sequence[FunnelStageRow], *, arena_label: str,
    denominator: int = 32, native_target_classes: int = 21,
) -> CoverageFunnel:
    """Check a cumulative partition. MATCHING_VERIFIED denotes independent replay."""
    if (type(arena_label) is not str or arena_label not in ARENAS
            or not _integer(denominator) or denominator != 32
            or not _integer(native_target_classes) or native_target_classes != 21):
        raise ValueError("fixed arena, frame and G5 target required")
    if type(rows) not in (tuple, list) or len(rows) != len(COVERAGE_FUNNEL_STAGES):
        raise ValueError("incomplete coverage funnel")
    rows = tuple(rows)
    previous_l = previous_u = denominator
    for index, (row, stage) in enumerate(zip(rows, COVERAGE_FUNNEL_STAGES)):
        if type(row) is not FunnelStageRow or type(row.stage) is not str or row.stage != stage:
            raise ValueError("unexpected row schema or stage order")
        low, high = row.lower_bound, row.upper_bound
        excluded, unknown, skipped = row.excluded_count, row.unresolved_count, row.skipped_count
        if (not all(_integer(n) for n in (row.denominator, low, high, excluded, unknown, skipped))
                or row.denominator != denominator or not low <= high <= previous_u
                or low > previous_l or high + excluded != denominator
                or low + unknown + skipped != high):
            raise ValueError(f"{stage}: inconsistent bounds or counts")
        if ((index == 0 and low != denominator)
                or (index == 1 and (excluded or unknown))
                or (index > 1 and skipped != rows[1].skipped_count)):
            raise ValueError(f"{stage}: invalid frame or global-stop suffix")
        codes = row.reason_codes
        if (type(codes) is not tuple
                or any(type(c) is not str or c not in FUNNEL_REASON_CODES for c in codes)
                or len(set(codes)) != len(codes) or (low < denominator and not codes)
                or (unknown > 0) != ("UNRESOLVED" in codes)
                or (excluded > 0) != ("EXCLUDED" in codes)
                or (skipped > 0) != ("SKIPPED_AFTER_GLOBAL_STOP" in codes)):
            raise ValueError(f"{stage}: invalid or missing reason codes")
        matches = [c for c in codes if c.startswith("MATCHING_")]
        if matches and (stage != COVERAGE_FUNNEL_STAGES[-1] or len(matches) != 1):
            raise ValueError("matching assertion outside final row or contradictory")
        previous_l, previous_u = low, high

    final = rows[-1]
    verified = (final.lower_bound >= native_target_classes
                and not final.unresolved_count and not final.skipped_count
                and "MATCHING_VERIFIED" in final.reason_codes)
    status = ("ELIGIBLE_FOR_SEPARATE_G5_NATIVE_REQUEST_ONLY" if verified
              else "STOP_REPORT_SUPPLY_ONLY")
    return CoverageFunnel(arena_label, rows, status)


@dataclass(frozen=True, slots=True)
class NativeG5Accounting:
    min_classes_per_arena: int
    min_classes_both_arenas: int
    losses_allowed_per_arena: int
    native_positions_per_arena: int
    native_positions_both_arenas: int
    c1_positions_per_arena: int
    dev_releases_min_per_arena: int
    peak_dev_positions_d4: int | None


def native_g5_strict_accounting(
    d: int = 4, *, protected: int = 12, frame_slots: int = 32,
) -> NativeG5Accounting:
    """Strict floors. Extra classes do not reduce the fixed position quotas."""
    if not (_integer(d, 4) and _integer(protected, 12) and _integer(frame_slots, 1)):
        raise ValueError("need d >= 4, protected >= 12 and a positive frame")
    g = 5
    classes = protected + g + d
    positions = (70 + 8 * g) + 42 * g + 10 * g
    return NativeG5Accounting(
        min_classes_per_arena=classes,
        min_classes_both_arenas=2 * classes,
        losses_allowed_per_arena=frame_slots - classes,
        native_positions_per_arena=positions,
        native_positions_both_arenas=2 * positions,
        c1_positions_per_arena=8 * g,
        dev_releases_min_per_arena=5 * g,
        peak_dev_positions_d4=g + 19 * ((g + 1) // 2) if d == 4 else None,
    )


# Q2. These functions consume exact, already paired design values only.
def score_equal_base_views(
    base_view_scores: Sequence[Mapping[str, Sequence[Fraction | int]]],
) -> Fraction:
    """Score one group. All four views must cover the same questions in a base."""
    if type(base_view_scores) not in (tuple, list) or not base_view_scores:
        raise ValueError("empty or unordered base panel")
    total = Fraction()
    for base in base_view_scores:
        if not isinstance(base, Mapping) or set(base) != set(VIEWS):
            raise ValueError("expected exactly Valid, Scope, Corrupt, None")
        size = None
        for view in VIEWS:
            values = base[view]
            if type(values) not in (tuple, list) or not values:
                raise ValueError("empty or unordered question vector")
            if size is not None and len(values) != size:
                raise ValueError("different question counts across paired views")
            size = len(values)
            total += sum(map(_exact, values)) / size
    return total / (len(VIEWS) * len(base_view_scores))


def question_net_utility(solved: int, invoiced_work: Fraction, question_share: Fraction) -> Fraction:
    work, share = _exact(invoiced_work), _exact(question_share)
    if type(solved) is not int or solved not in (0, 1) or work < 0 or share <= 0:
        raise ValueError("need a binary outcome, nonnegative bill and positive share")
    return Fraction(solved) - work / share


@dataclass(frozen=True, slots=True)
class CausalCellOutcome:
    """One group's four cells for one metric. Repeat for solve_rate and net_utility."""

    rec_z1: Fraction
    open_z1: Fraction
    rec_z0: Fraction
    open_z0: Fraction

    def __post_init__(self) -> None:
        for field in ("rec_z1", "open_z1", "rec_z0", "open_z0"):
            object.__setattr__(self, field, _exact(getattr(self, field)))


def compute_interaction(cell: CausalCellOutcome) -> Fraction:
    if type(cell) is not CausalCellOutcome:
        raise ValueError("complete paired cells required")
    return (cell.rec_z1 - cell.open_z1) - (cell.rec_z0 - cell.open_z0)


def check_open_loop_invariance(open_z1_digest: str, open_z0_digest: str) -> bool:
    """Compare joint SHA-256 commitments to queries, replies, invoices, fits and deployment."""
    for digest in (open_z1_digest, open_z0_digest):
        if (type(digest) is not str or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("expected a lowercase SHA-256 digest")
    if open_z1_digest != open_z0_digest:
        raise ValueError("open-loop acquisition mask changed the committed replay")
    return True


@dataclass(frozen=True, slots=True)
class BinaryUseThresholds:
    possible_differences: tuple[Fraction, ...]
    min_gain: Fraction
    parity_max_gap: Fraction


def k2_binary_threshold_check() -> BinaryUseThresholds:
    """Enumerate the attainable paired differences of two equally weighted binary uses."""
    rates = {Fraction(a + b, 2) for a in (0, 1) for b in (0, 1)}
    differences = tuple(sorted({a - b for a in rates for b in rates}))
    return BinaryUseThresholds(
        differences,
        min(d for d in differences if d >= Fraction(3, 100)),
        max(abs(d) for d in differences if abs(d) <= Fraction(2, 100)),
    )


def adverse_tie_permutation_rank(
    observed: Fraction, permuted: tuple[Fraction, ...],
) -> tuple[int, int]:
    """Rank a prespecified stratified replay. Score diversity alone cannot prove exchangeability."""
    if type(permuted) is not tuple or len(permuted) != 99:
        raise ValueError("exactly 99 permutation statistics required")
    observed = _exact(observed)
    values = tuple(map(_exact, permuted))
    return 1 + sum(v >= observed for v in values), len({observed, *values})


@dataclass(frozen=True, slots=True)
class K3Criteria:
    passed: bool
    failure_reasons: tuple[str, ...]


def evaluate_k3_mechanism_criteria(
    dispatch_checks_per_group: int, positive_paid_chains: int,
    mean_solve_interaction: Fraction, mean_net_delta: Fraction,
    direct_net_delta: Fraction, source_ablation_net_delta: Fraction,
    open_loop_invariant: bool, parity_clean: bool,
    permutation_rank: int, permutation_support_size: int,
) -> K3Criteria:
    """Necessary numeric gates per suite. Comparator deltas are full minus comparator."""
    checks = (
        ("DISPATCH_CHECKS_NOT_45", _integer(dispatch_checks_per_group)
         and dispatch_checks_per_group == 45),
        ("INSUFFICIENT_POSITIVE_PAID_CHAINS", _integer(positive_paid_chains, 2)),
        ("SOLVE_INTERACTION_BELOW_0_01", _exact(mean_solve_interaction) >= Fraction(1, 100)),
        ("NONPOSITIVE_NET_INTERACTION", _exact(mean_net_delta) > 0),
        ("DIRECT_PROOF_FIRST_MATCHES_OR_BEATS", _exact(direct_net_delta) > 0),
        ("SOURCE_ABLATION_MATCHES_OR_BEATS", _exact(source_ablation_net_delta) > 0),
        ("OPEN_LOOP_INVARIANCE_FAILED", open_loop_invariant is True),
        ("PARITY_FAILED", parity_clean is True),
        ("PERMUTATION_RANK_FAILED", _integer(permutation_rank, 1) and permutation_rank <= 5),
        ("DEGENERATE_OR_INVALID_SUPPORT", _integer(permutation_support_size, 2)
         and permutation_support_size <= 100),
    )
    failures = tuple(reason for reason, passed in checks if not passed)
    return K3Criteria(not failures, failures)


def _validate_exposure_record(record: ExposureRecord) -> None:
    if type(record) is not ExposureRecord:
        raise ValueError("invalid exposure record")
    labels = (
        record.ledger_id, record.study_track, record.arena_or_suite,
        record.item_id, record.exposure_kind, record.exposed_at_stage,
    )
    if any(type(s) is not str or not s.strip() or s != s.strip() for s in labels):
        raise ValueError("nonempty canonical exposure labels required")
    for label in labels:
        label.encode("utf-8")
    if record.arena_or_suite not in {"Q1": ARENAS, "Q2": SUITES}.get(record.study_track, ()):
        raise ValueError("exposure outside the declared study track")
    if record.eligible_for_future_confirmation is not False:
        raise ValueError("every exposure is permanently excluded from confirmation")


def _validate_exposure_records(records: tuple[ExposureRecord, ...]) -> None:
    if type(records) is not tuple:
        raise ValueError("immutable exposure sequence required")
    for record in records:
        _validate_exposure_record(record)
        if (record.ledger_id, record.study_track) != (
            records[0].ledger_id, records[0].study_track
        ):
            raise ValueError("mixed exposure ledgers")


@dataclass(frozen=True, slots=True)
class ExposureRecord:
    ledger_id: str
    study_track: str
    arena_or_suite: str
    item_id: str
    exposure_kind: str
    exposed_at_stage: str
    eligible_for_future_confirmation: bool = False

    def __post_init__(self) -> None:
        _validate_exposure_record(self)


@dataclass(frozen=True, slots=True)
class ExposureLedger:
    """One permanent record sequence per ledger and study, in append order."""

    records: tuple[ExposureRecord, ...]

    def __post_init__(self) -> None:
        _validate_exposure_records(self.records)

    def canonical_json(self) -> str:
        _validate_exposure_records(self.records)
        return json.dumps([asdict(r) for r in self.records], sort_keys=True,
                          ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


# Future schema v4 paper checks. These are constraints on supplied numbers.
# No clock, reader, custody, signature verification or endpoint implementation.
TERMINAL_REASONS = (
    "COMPLETED", "PRE_DISPATCH_TIMEOUT", "IN_FLIGHT_TIMEOUT",
    "GLOBAL_IDENTITY_FAILURE", "RATE_LIMIT", "INCOMPLETE_EVIDENCE",
)
READER_STAGES = ("NONE", "HEADERS", "PAGINATION", "BODY_CHUNK", "PROJECTION", "COMPLETED")
CHUNK_BYTES = 16_384
BINARY_LIMIT = CHUNK_BYTES + 4
PACING_NS = 500_000_000


@dataclass(frozen=True, slots=True)
class FutureTraceEventSpec:
    """One pending endpoint. UTC bounds describe dispatch or the no-start observation."""

    origin_tick: int
    setup_done_tick: int
    wall_deadline_tick: int
    expiry_utc_ns: int
    origin_utc_ns: int
    precision_ns: int
    uncertainty_ns: int
    next_allowed_tick: int
    pending_endpoint: str
    dispatch_tick: int | None
    utc_low_ns: int
    utc_high_ns: int
    observation_tick: int
    return_tick: int
    terminal_reason: str
    reader_stage: str
    reader_branch: str
    event_bytes: int = 0
    cumulative_bytes: int = 0
    final_chunk_bytes: int = 0
    link: str | None = None

    wait_ticks: int | None = None

    @property
    def budget(self) -> tuple[int, ...]:
        return (self.origin_tick, self.setup_done_tick, self.wall_deadline_tick,
                self.expiry_utc_ns, self.origin_utc_ns, self.precision_ns, self.uncertainty_ns)


def _check_timing(event: FutureTraceEventSpec, previous: FutureTraceEventSpec | None) -> None:
    ticks = (*event.budget, event.next_allowed_tick, event.observation_tick, event.return_tick)
    if (not all(_integer(n) for n in ticks) or event.precision_ns == 0
            or type(event.utc_low_ns) is not int or type(event.utc_high_ns) is not int
            or event.origin_tick >= event.wall_deadline_tick
            or event.origin_tick > event.setup_done_tick):
        raise ValueError("invalid native clock, setup or budget")
    ready = allowed = event.setup_done_tick
    if previous is not None:
        if previous.budget != event.budget or previous.dispatch_tick is None:
            raise ValueError("changed budget or missing predecessor dispatch")
        ready = previous.return_tick
        required_span_ns = PACING_NS + (event.precision_ns - 1) + 2 * event.uncertainty_ns
        gap = (required_span_ns + event.precision_ns - 1) // event.precision_ns
        allowed = max(ready, previous.dispatch_tick + gap)
    if (event.next_allowed_tick != allowed
            or not ready <= event.observation_tick <= event.return_tick):
        raise ValueError("incorrect pacing bound or time order")

    dispatch = event.dispatch_tick
    if dispatch is not None and not _integer(dispatch):
        raise ValueError("dispatch must be a native integer tick")
    tick = event.observation_tick if dispatch is None else dispatch
    if not _integer(event.wait_ticks) or event.wait_ticks != tick - ready:
        raise ValueError("wait does not match setup or preceding return")
    anchor = event.origin_utc_ns + (tick - event.origin_tick) * event.precision_ns
    if (event.utc_low_ns != anchor - event.uncertainty_ns
            or event.utc_high_ns != anchor + event.precision_ns - 1 + event.uncertainty_ns):
        raise ValueError("UTC interval inconsistent with monotonic anchor")

    reason = event.terminal_reason
    if dispatch is None:
        if event.reader_stage != "NONE" or reason not in ("PRE_DISPATCH_TIMEOUT", "INCOMPLETE_EVIDENCE"):
            raise ValueError("no dispatch or reader evidence for this termination")
        if (reason == "PRE_DISPATCH_TIMEOUT" and tick < event.wall_deadline_tick
                and event.utc_low_ns < event.expiry_utc_ns):
            raise ValueError("no proven pre-dispatch timeout")
        return
    if (dispatch < allowed or dispatch > event.observation_tick
            or dispatch >= event.wall_deadline_tick or event.utc_high_ns >= event.expiry_utc_ns):
        raise ValueError("dispatch outside the permitted interval")
    if reason == "PRE_DISPATCH_TIMEOUT":
        raise ValueError("pre-dispatch timeout after dispatch")
    if reason == "IN_FLIGHT_TIMEOUT" and event.observation_tick < event.wall_deadline_tick:
        raise ValueError("no observed in-flight wall timeout")
    if reason == "COMPLETED" and event.return_tick >= event.wall_deadline_tick:
        raise ValueError("completion outside the wall budget")


def _check_reader(event: FutureTraceEventSpec, prior_bytes: int) -> None:
    stage, branch = event.reader_stage, event.reader_branch
    if type(stage) is not str or stage not in READER_STAGES:
        raise ValueError("unknown reader stage")
    if type(branch) is not str or branch not in ("NONE", "HTTP_ERROR", "JSON", "BINARY"):
        raise ValueError("unknown reader branch")
    reached = READER_STAGES.index(stage)
    if (stage == "NONE") != (branch == "NONE"):
        raise ValueError("reader branch disagrees with stage")
    if event.link is not None and (reached < READER_STAGES.index("PAGINATION")
                                   or type(event.link) is not str
                                   or event.link not in ("NEXT", "LAST", "ABSENT")):
        raise ValueError("pagination evidence unavailable or invalid")
    size, total, last = event.event_bytes, event.cumulative_bytes, event.final_chunk_bytes
    if (not all(_integer(n) for n in (size, total, last)) or total != prior_bytes + size
            or last > min(size, CHUNK_BYTES) or bool(last) != bool(size)):
        raise ValueError("inconsistent event, cumulative or final chunk bytes")
    if (reached >= READER_STAGES.index("BODY_CHUNK")) != (size > 0):
        raise ValueError("byte count inconsistent with reader stage")
    if branch == "BINARY" and (stage != "BODY_CHUNK" or size > BINARY_LIMIT
                               or size - last > 4
                               or event.terminal_reason not in ("GLOBAL_IDENTITY_FAILURE",
                                                                "INCOMPLETE_EVIDENCE")):
        raise ValueError("impossible binary detection")
    if branch == "HTTP_ERROR" and stage != "HEADERS":
        raise ValueError("error branch stops before pagination")
    if event.terminal_reason == "RATE_LIMIT" and branch != "HTTP_ERROR":
        raise ValueError("rate limit requires error headers")
    if event.terminal_reason == "GLOBAL_IDENTITY_FAILURE" and stage == "NONE":
        raise ValueError("identity failure requires observed response evidence")
    if (event.terminal_reason == "COMPLETED") != (stage == "COMPLETED"):
        raise ValueError("inconsistent completion")


def validate_future_trace_invariants(events: Sequence[FutureTraceEventSpec]) -> bool:
    """Check an invented ordered prefix. No assertion of frame completeness or authority."""
    if type(events) not in (tuple, list) or not events:
        raise ValueError("an empty trace cannot establish a terminal reason")
    previous = None
    seen = set()
    for event in events:
        if type(event) is not FutureTraceEventSpec:
            raise ValueError("unexpected event schema")
        if previous is not None and previous.terminal_reason != "COMPLETED":
            raise ValueError("event after absorbing stop")
        if (type(event.pending_endpoint) is not str or not event.pending_endpoint
                or event.pending_endpoint != event.pending_endpoint.strip()
                or event.pending_endpoint in seen):
            raise ValueError("pending endpoint absent or retried")
        if type(event.terminal_reason) is not str or event.terminal_reason not in TERMINAL_REASONS:
            raise ValueError("unknown terminal reason")
        _check_timing(event, previous)
        _check_reader(event, previous.cumulative_bytes if previous else 0)
        seen.add(event.pending_endpoint)
        previous = event
    return True
