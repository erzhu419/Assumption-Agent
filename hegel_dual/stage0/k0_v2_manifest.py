"""Frozen v2.0 roster, disjoint evidence views and prospective paid designs.

All scheduling inputs are screened row identities. No outcome, test result,
or predictor fit participates in the partition or prospective power audit.
"""

from __future__ import annotations

import errno
import json
import os
import pwd
import re
import secrets
import stat
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import NamedTuple
from zipfile import ZipFile

from ..core.betting import alpha_spend
from . import CostPlan, k0_3_manifest as prior
from .arena_a_v2_models import ARENA_A_V2_SPECS
from .authority import (
    DETERMINISTIC_DESCRIPTIVE, INDEPENDENT_ENTROPY_COMMITTED, V2_ESTIMAND_SCOPE,
    CoherentFinitePopulationDesign, canonical_reveal_order, derive_committed_rng_tape,
)
from .k0_admission import _exposed_m0_targets, prospective_crossing_power
from .k0_3_manifest import _digest, canonical_json


ROOT = prior._REPO / "workflow/stage0_k0_v2"
INPUT_ROOT = prior._REPO / "workflow/stage0_k0"


def authoritative_custody_dir() -> Path:
    """Resolve the current UID's one custody location independently of HOME."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".config/hegel_dual/stage0_k0_custody"


DEFAULT_V2_CUSTODY_DIR = authoritative_custody_dir()
LOCK_FILE = "k0_v2_census_oneshot.lock"
MANIFEST_FILE = "k0_v2_frozen_panel_manifest.json"
ELIGIBILITY_MASKS_FILE = "k0_v2_eligibility_masks.json"
_CALENDAR_RANKS = ("7", "8", "R1")
POWER_FILE = "k0_v2_power_audit.json"
REPORT_FILE = "k0_v2_census_report.json"
AUDITOR_FILE = "k0_v2_census_auditor_log.jsonl"
PROTOCOL_VERSION = "v2.0"
SPEC_SHA256 = "ea0a0f93f260f952d0615505df3e66cd35f2177fdaabaf219ef5434d7bdeaf81"
K0_C0_WITNESS_VIEW = "K0_C0_WITNESS_VIEW"
CONFIRMATION_STAT_VIEW = "CONFIRMATION_STAT_VIEW"
_PAID = CostPlan(51, 1, 2)
_PREDICTOR = "frozen zero predictor"
_LOSS = "min(1, abs(y_scored - f_0(x_scored)) / S_rank)"
_MISSINGNESS = "post-exclusion records only, eligibility fixed before shuffling, no replacement probes"
_LAGGED = frozenset(("6", "7", "R1"))
_CALENDAR_LAGGED = ("7", "R1")
# Freeze S in the same displayed units as the response. The prospective
# engineering envelope is independent of all measured extrema.
NORMALIZATION_SCALES = MappingProxyType({
    rank: max(map(abs, spec.response_bounds)) for rank, spec in ARENA_A_V2_SPECS.items()
})
RowIdentity = tuple[str, str, str, str, int]


def frozen_zero_predictor(x) -> Fraction:
    return Fraction(0)


def evaluate_confirmation_block_loss(rank, block_records, frozen_predictor=frozen_zero_predictor) -> Fraction:
    """Score only the final measurement, in the project's displayed units.

    A scored mapping may use the frozen field names or the extracted x/y
    coordinates. Its one-step x is linked to the buffer by the schedule.
    The buffer's own input is outside this experiment.
    """
    spec = ARENA_A_V2_SPECS[rank]
    if len(block_records) != (2 if rank in _LAGGED else 1):
        raise ValueError("wrong confirmation block size")
    score = block_records[-1]

    def exact(value):
        if type(value) not in (Fraction, int, str):
            raise ValueError("exact confirmation value required")
        return Fraction(value)

    def coordinate(label, field):
        if isinstance(score, Mapping):
            return exact(score[field] if field in score else score[label])
        return exact(getattr(score, label))

    x = coordinate("x", spec.covariate)
    y = coordinate("y", spec.response)
    prediction = exact(frozen_predictor(x))
    return min(Fraction(1), abs(y - prediction) / NORMALIZATION_SCALES[rank])


def row_view(identity: RowIdentity) -> str | None:
    """Use the low bit of SHA-256 over the UTF-8 canonical JSON array."""
    rank, split, client, unit, index = identity
    if (any(type(v) is not str or not v for v in (rank, split, client, unit))
            or split not in ("D1", "D2", "Cal", "Eval") or type(index) is not int or index < 0):
        raise ValueError("invalid row identity")
    if split == "Cal":
        return None
    if split == "Eval":
        return CONFIRMATION_STAT_VIEW
    bit = sha256(canonical_json(("k0_v2_view", *identity))).digest()[-1] & 1
    return CONFIRMATION_STAT_VIEW if bit else K0_C0_WITNESS_VIEW


def partition_evidence_views(rows, *, excluded_clients=frozenset()) -> dict[str, frozenset[RowIdentity]]:
    """Reject even a second assignment of the same parser row to another unit."""
    witness, confirmation = set(), set()
    seen = set()
    for identity in rows:
        identity = tuple(identity)
        view = row_view(identity)
        key = identity[0], identity[4]
        if key in seen:
            raise ValueError("repeated parser row")
        seen.add(key)
        if view == K0_C0_WITNESS_VIEW:
            witness.add(identity)
        elif view == CONFIRMATION_STAT_VIEW and (identity[0], identity[2]) not in excluded_clients:
            confirmation.add(identity)
    if not witness.isdisjoint(confirmation) or any(r[1] not in ("D1", "D2") for r in witness):
        raise ValueError("overlapping or unauthorized witness evidence")
    return {K0_C0_WITNESS_VIEW: frozenset(witness), CONFIRMATION_STAT_VIEW: frozenset(confirmation)}


class LagPredecessors(dict[RowIdentity, RowIdentity]):
    """Keep the two screened dates alongside each interleaved history link."""

    def __init__(self):
        super().__init__()
        self.calendar_days: dict[tuple[RowIdentity, RowIdentity], tuple[str, str]] = {}


def _valid_history(buffer, score, source, days):
    """Replay the same adjacency rule before selection and at writer admission."""
    if buffer[:4] != score[:4] or buffer[-1] >= score[-1]:
        return False
    if buffer[-1] + 1 == score[-1]:
        return days is None
    if (buffer[0] not in _CALENDAR_LAGGED or not isinstance(days, (tuple, list))
            or len(days) != 2 or any(type(d) is not str for d in days)):
        return False
    # The roster has already authenticated and strictly ordered each unit's mask.
    calendar = source.get("eligible_dates", {}).get(buffer[3], [])
    first, second = days
    i = bisect_left(calendar, first)
    return (calendar[i:i+2] == [first, second]
            and date.fromisoformat(second) - date.fromisoformat(first) == timedelta(days=1))


def _blocks(views, excluded_clients, lag_predecessors, *, sources=None, calendar_days=None):
    """Thin consecutive windows on original parser order, before view filtering.

    Raw replay supplies exact temporal links across interleaved units and
    missing dates. In an ordinal-only fixture require adjacent row indices.
    """
    confirmation = views[CONFIRMATION_STAT_VIEW]
    calendar_days = calendar_days or {}
    sources = sources or {}
    units = defaultdict(list)
    ordered = sorted(confirmation | views[K0_C0_WITNESS_VIEW])
    for (rank, split, client, _), group in groupby(ordered, key=lambda row: row[:4]):
        if (rank, client) in excluded_clients:
            continue
        stride = 2 if rank in _LAGGED else 1
        rows = list(group)
        for i in range(0, len(rows) - stride + 1, stride):
            block = rows[i:i + stride]
            if not all(r in confirmation for r in block):
                continue
            if stride == 2:
                buffer, score = block
                if lag_predecessors is not None and lag_predecessors.get(score) != buffer:
                    continue
                if not _valid_history(buffer, score, sources.get(rank, {}), calendar_days.get((buffer, score))):
                    continue
            units[rank, split].append(block)
    return units


@lru_cache(maxsize=256)
def _crossing(law, j, m_j, plan):
    if m_j == 1:
        return prior._power(law, j, plan)
    inputs = ({"population": prior._FINITE_COUNTS} if law == "finite_population" else
              {"distribution": prior._LAWS[law]})
    return prospective_crossing_power(**inputs, j=j, m_j=m_j, p=prior._P,
                                      stake=prior._STAKE, **asdict(plan))


def _predictor_spec(rank):
    spec = ARENA_A_V2_SPECS[rank]
    return dict(name=_PREDICTOR, value="0", covariate=spec.covariate,
                covariate_unit=spec.covariate_unit, response_unit=spec.response_unit)


def _validate_entropy(entropy):
    if type(entropy) is not str or not re.fullmatch("[0-9a-f]{64}", entropy):
        raise ValueError("randomization entropy must be 64 lowercase hex digits")


def _schedule_provenance(case, population, purpose, entropy):
    context = (PROTOCOL_VERSION, purpose, case["j"], case["bundle_id"])
    commitment = case["commitment_digest"]
    if entropy is None:
        mode = DETERMINISTIC_DESCRIPTIVE
        tape = _digest((PROTOCOL_VERSION, purpose, None, case["j"], case["bundle_id"], commitment))
    else:
        mode = INDEPENDENT_ENTROPY_COMMITTED
        tape = derive_committed_rng_tape(population, case["predictor_digest"], commitment,
                                         entropy, tape_context=context)
    return dict(protocol_version=PROTOCOL_VERSION, schedule_purpose=purpose,
                test_index=case["j"], variant_id=case["bundle_id"],
                randomization_mode=mode, randomization_entropy_hex=entropy,
                commitment_digest=commitment, tape_context=context, rng_tape=tape)


def _finite_alternative(case, entropy):
    """Replay the hypothetical 11/9 alternative on its own exact population."""
    population = tuple(case["block_ids"][:prior._POPULATION_SIZE])
    if len(population) < prior._POPULATION_SIZE:
        return {"status": "HOLD"}
    provenance = _schedule_provenance(case, population, "k0_v2_finite", entropy)
    design = CoherentFinitePopulationDesign(
        population, case["predictor_digest"], null_p=prior._P, **provenance,
        committed_losses={key: int(i < prior._FINITE_COUNTS[1]) for i, key in enumerate(population)})
    return dict(scope="prospective alternative only", raw_blocks=list(design.raw_blocks),
                eligible_blocks=list(design.eligible_blocks), unavailable_blocks=[],
                N_eligible=design.N_eligible, predictor_digest=design.predictor_digest,
                **provenance, reveal_order=list(design.reveal_order),
                committed_losses={key: str(z) for key, z in design.committed_losses})


def _alternative_laws():
    return {law: {str(z): str(mass) for z, mass in weights.items()}
            for law, weights in prior._LAWS.items()}


def _population_scope(rank, split):
    return dict(project_rank=rank, split=split, view=CONFIRMATION_STAT_VIEW,
                order="unit_id, parser_row_index", stride=2 if rank in _LAGGED else 1)


def _prepare_allocation(bundle, selected, *, arena_a_roster, available, inventory_digest,
                        calendar_predecessors=None, m_j=1, cost_plan=_PAID):
    """Bind an ordered cohort and the allocation that owns its threshold."""
    j, bundle_id = bundle["j"], bundle["id"]
    rank, split, client = bundle["group"], bundle["split"], bundle["client"]
    n = cost_plan.max_probes
    spec = ARENA_A_V2_SPECS[rank]
    scope = _population_scope(rank, split)
    ids = [_digest((PROTOCOL_VERSION, scope, block)) for block in selected]
    clients = Counter(block[0][2] for block in selected)
    roles = (["HISTORY_BUFFER_ONLY", "SCORED"] if rank in _LAGGED else ["SCORED"])
    predictor = _predictor_spec(rank)
    predictor_digest = _digest(predictor)
    loss = dict(formula=_LOSS, project_rank=rank, response=spec.response,
                response_unit=spec.response_unit, scale=str(NORMALIZATION_SCALES[rank]),
                score_index=-1, roles=roles, arithmetic="exact rational")
    # Bind the schedule to response-free commitments only. The manifest
    # authenticates response-bearing archive digests separately.
    roster_digest = _digest(arena_a_roster)
    proofs = {} if calendar_predecessors is None else calendar_predecessors
    commitment = _digest((PROTOCOL_VERSION, j, bundle_id, scope, ids, predictor_digest, loss,
                          _MISSINGNESS, roster_digest, available, inventory_digest, proofs))
    valid = len(selected) == n and n >= prior._POPULATION_SIZE
    checks = {}
    for law in (*prior._LAWS, "finite_population"):
        c = _crossing(law, j, m_j, cost_plan)
        checks[law] = dict(n=c.n, threshold=int(c.threshold), power=str(c.power),
                           lower_bound=str(c.lower_bound), status=c.status)
    passed = valid and cost_plan == _PAID and m_j == 1 and all(
        v["status"] == "PASS" for v in checks.values())
    return dict(
        j=j, bundle_id=bundle_id, client_id=client, project_rank=rank, split=split,
        arena_a_roster=deepcopy(arena_a_roster), arena_a_roster_sha256=roster_digest,
        cohort_scope="PROJECT_SPLIT_CONFIRMATION_PREFIX",
        estimand_scope=V2_ESTIMAND_SCOPE,
        nominal_bundle_client_id=client, nominal_client_blocks_in_selected=clients[client],
        represented_clients_in_selected=sorted(clients),
        population_scope=scope, eligible_blocks_available=available,
        eligible_blocks_sha256=inventory_digest, N_eligible=prior._POPULATION_SIZE,
        calendar_predecessors=proofs,
        block_ids=ids, block_rows={key: [list(r) for r in block]
                                   for key, block in zip(ids, selected, strict=True)},
        block_roles={key: [dict(role=role, identity=list(r))
                           for role, r in zip(roles, block, strict=True)]
                     for key, block in zip(ids, selected, strict=True)},
        m_j=m_j, alpha_j=str(alpha_spend(j, m_j)), p_j=str(prior._P), stake=str(prior._STAKE),
        predictor_digest=predictor_digest, predictor_spec=predictor, predictor_spec_sha256=predictor_digest,
        bounded_loss=_LOSS, loss_spec=loss, loss_spec_sha256=_digest(loss),
        normalization_scales={k: str(v) for k, v in NORMALIZATION_SCALES.items()},
        missingness=_MISSINGNESS, commitment_digest=commitment, sampling="without replacement",
        hypothetical_alternatives={**_alternative_laws(), "finite_population": {
            "counts": {str(z): count for z, count in prior._FINITE_COUNTS.items()}}},
        measured_commitments=dict(losses_observed=0, committed_losses={}),
        required_probes=n, schedule_feasible=valid, cost_plan=asdict(cost_plan),
        checks=checks, status="PASS" if passed else "HOLD")


class _ArenaARoster(NamedTuple):
    record: dict
    sha256: str
    statistical: dict[int, dict]
    excluded: frozenset[tuple[str, str]]


def _replay_arena_a_roster(arena_a, *, roster_only=False) -> _ArenaARoster:
    """Derive the assignments from split ownership alone, before reading any rows."""
    try:
        selected = list(arena_a["selected"])
        if len(selected) != len(ARENA_A_V2_SPECS) or set(selected) != set(ARENA_A_V2_SPECS):
            raise ValueError
        sources = {rank: {"bundles": dict(arena_a["sources"][rank]["bundles"])}
                   for rank in selected}
        for rank in _CALENDAR_LAGGED:
            source = arena_a["sources"][rank]
            if "eligible_dates" in source or "eligible_dates_sha256" in source:
                mask = deepcopy(source["eligible_dates"])
                _validate_calendar_mask(mask)
                if source["eligible_dates_sha256"] != _digest(mask):
                    raise ValueError("calendar mask digest mismatch")
                sources[rank].update(eligible_dates=mask, eligible_dates_sha256=source["eligible_dates_sha256"])
                if roster_only and "calendar_predecessors_sha256" in source:
                    pins = source["calendar_predecessors_sha256"]
                    if (not isinstance(pins, dict) or not pins or any(
                            split not in ("D1", "D2", "Eval") or not re.fullmatch("[0-9a-f]{64}", pin)
                            for split, pin in pins.items())):
                        raise ValueError("invalid calendar predecessor commitments")
                    sources[rank]["calendar_predecessors_sha256"] = dict(pins)
        if any(type(client) is not str or not client.strip() or split not in ("D1", "D2", "Cal", "Eval")
               for source in sources.values() for client, split in source["bundles"].items()):
            raise ValueError
        roster = dict(selected=selected, sources=sources)
        if roster_only and arena_a != roster:
            raise ValueError
        # _assign also builds outer_folds, which do not participate in the draw.
        replay = dict(roster, folds=())
        prior._assign("A", replay)
        excluded_kinds = ("transition_clients", "impossible_twins", "resolvable_twins")
        if not roster_only:
            for key in ("base_bundles", "unmodified", *excluded_kinds):
                if canonical_json(arena_a[key]) != canonical_json(replay[key]):
                    raise ValueError
        excluded = frozenset((item["group"], item["client"])
                             for kind in excluded_kinds for item in replay[kind])
        bundles = [b for b in replay["base_bundles"] if b["stratum"] == "S-"]
        if (sorted(b["j"] for b in bundles) != list(prior._CASES)
                or len({b["id"] for b in bundles}) != len(prior._CASES)
                or len({(b["group"], b["split"]) for b in bundles}) != len(prior._CASES)
                or any(type(b["j"]) is not int or type(b["id"]) is not str or not b["id"]
                       or b["split"] not in ("D1", "D2", "Eval")
                       or sources[b["group"]]["bundles"].get(b["client"]) != b["split"]
                       or (b["group"], b["client"]) in excluded for b in bundles)):
            raise ValueError
        return _ArenaARoster(roster, _digest(roster), {b["j"]: b for b in bundles}, excluded)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid deterministic Arena A roster assignment") from exc


def _prepare_deterministic_plan(cost_plan: CostPlan = _PAID, *, arena_a, rows, m_j: int = 1,
                                lag_predecessors=None) -> dict:
    """Authenticate and commit every allocation without drawing or using a tape."""
    if type(cost_plan) is not CostPlan or type(m_j) is not int or m_j < 1:
        raise ValueError("expected a frozen cost plan and integer multiplicity")
    roster = _replay_arena_a_roster(arena_a)
    sources = roster.record["sources"]

    def owned_rows():
        for identity in rows:
            rank, split, client, _, _ = identity
            if rank not in sources or sources[rank]["bundles"].get(client) != split:
                raise ValueError("row owner outside authenticated split")
            yield identity

    views = partition_evidence_views(owned_rows(), excluded_clients=roster.excluded)
    calendar_days = lag_predecessors.calendar_days if isinstance(lag_predecessors, LagPredecessors) else {}
    blocks = _blocks(views, roster.excluded, lag_predecessors, sources=sources, calendar_days=calendar_days)
    n = cost_plan.max_probes
    # Pin the screened block-to-day assignments in the common roster before
    # deriving any tapes. A different adjacent pair in the same mask cannot
    # then be substituted by recomputing just the individual case.
    record = dict(roster.record, sources={rank: dict(source) for rank, source in sources.items()})
    cohorts = []
    for j in prior._CASES:
        b = roster.statistical[j]
        rank, split = b["group"], b["split"]
        eligible = sorted(blocks[rank, split], key=lambda block: block[0][3:])
        proofs = {}
        if rank in _CALENDAR_LAGGED:
            scope = _population_scope(rank, split)
            for block in eligible[:n]:
                if days := calendar_days.get(tuple(block)):
                    proofs[_digest((PROTOCOL_VERSION, scope, block))] = list(days)
            if proofs:
                source = record["sources"][rank]
                source.setdefault("calendar_predecessors_sha256", {})[split] = _digest(proofs)
        cohorts.append((b, eligible, proofs))
    cases = [_prepare_allocation(b, eligible[:n], arena_a_roster=record, available=len(eligible),
                                 calendar_predecessors=proofs, inventory_digest=_digest(eligible),
                                 m_j=m_j, cost_plan=cost_plan)
             for b, eligible, proofs in cohorts]
    return dict(
        arena_a_roster=record, arena_a_roster_sha256=_digest(record),
        evidence_views={view: dict(count=len(records), sha256=_digest(sorted(records)))
                        for view, records in views.items()},
        cases=cases, **_power_terms(cost_plan))


def _power_terms(cost_plan):
    n = cost_plan.max_probes
    return dict(
        applies_to="all arms", cost_plan=asdict(cost_plan), n=n, predictor=_PREDICTOR,
        paid_action_schedule=dict(fixed_unit="episode initialization and frozen-predictor registration",
                                  fixed_cost=cost_plan.fixed_cost, probes=n, probe_cost=cost_plan.probe_cost,
                                  free_fits=0, free_checks=0, free_recovery_probes=0,
                                  zero_spare_capacity=cost_plan == _PAID),
        alternatives=_alternative_laws())


def _finalize_allocation(case, entropy):
    inferential = entropy is not None
    ids = case["block_ids"]
    provenance = _schedule_provenance(case, ids, "k0_v2_paid", entropy)
    order = list(canonical_reveal_order(ids, provenance["rng_tape"]))
    return dict(
        case, **provenance, reveal_order=order,
        inferential_finite_population_allowed=inferential,
        finite_population=_finite_alternative(case, entropy),
        paid_probes=[dict(slot=i, block_id=key, cost=case["cost_plan"]["probe_cost"])
                     for i, key in enumerate(order, start=1)],
        status=case["status"] if inferential else "HOLD")


def _finalize_power_plan(plan, entropy):
    """Permute only the already committed cohorts. Never repeat row selection."""
    inferential = entropy is not None
    mode = INDEPENDENT_ENTROPY_COMMITTED if inferential else DETERMINISTIC_DESCRIPTIVE
    cases = [_finalize_allocation(case, entropy) for case in plan["cases"]]
    return dict(plan, randomization_mode=mode, randomization_entropy_hex=entropy,
                inferential_finite_population_allowed=inferential, cases=cases,
                verdict="PASS" if all(c["status"] == "PASS" for c in cases) else "HOLD")


def _schedule_roster(record) -> _ArenaARoster:
    roster = _replay_arena_a_roster(record["arena_a_roster"], roster_only=True)
    if record["arena_a_roster_sha256"] != roster.sha256:
        raise ValueError("invalid Arena A roster commitment")
    return roster


def _validate_v2_case(schedule: Mapping, cost_plan: CostPlan) -> bytes:
    """Detach the standalone case and independently reconstruct its assignment."""
    try:
        if not isinstance(schedule, Mapping):
            raise ValueError
        case = json.loads(canonical_json(dict(schedule)))
        return _validate_replayed_case(case, cost_plan, _schedule_roster(case))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError("invalid v2 allocation schedule") from exc


def _validate_replayed_case(case, cost_plan, roster: _ArenaARoster) -> bytes:
    """Replay both schedules against the assignment derived from split ownership.

    Full inventory and archive authentication belongs to manifest verification.
    """
    if (cost_plan != _PAID or type(case["j"]) is not int
            or case["arena_a_roster"] != roster.record or case["arena_a_roster_sha256"] != roster.sha256):
        raise ValueError
    entropy = case["randomization_entropy_hex"]
    _validate_entropy(entropy)
    bundle = roster.statistical[case["j"]]
    rank, split = bundle["group"], bundle["split"]
    available, inventory_digest = case["eligible_blocks_available"], case["eligible_blocks_sha256"]
    ids = case["block_ids"]
    if ((case["project_rank"], case["split"], case["client_id"], case["bundle_id"])
            != (rank, split, bundle["client"], bundle["id"])
            or type(available) is not int or available < cost_plan.max_probes
            or not re.fullmatch("[0-9a-f]{64}", inventory_digest)
            or len(ids) != cost_plan.max_probes or len(set(ids)) != len(ids)):
        raise ValueError
    selected = [case["block_rows"][key] for key in ids]
    if available == len(selected) and inventory_digest != _digest(selected):
        raise ValueError("eligible inventory digest mismatch")
    if available > len(selected) and any(
            inventory_digest == _digest(selected[:k]) for k in range(len(selected) + 1)):
        raise ValueError("eligible inventory digest equals strict prefix")
    source = roster.record["sources"][rank]
    owners = source["bundles"]
    proofs = case["calendar_predecessors"]
    if (not isinstance(proofs, dict)
            or source.get("calendar_predecessors_sha256", {}).get(split) != (_digest(proofs) if proofs else None)):
        raise ValueError
    required_proofs = set()
    seen = set()
    last_index = {}
    for key, block in zip(ids, selected, strict=True):
        if len(block) != (2 if rank in _LAGGED else 1):
            raise ValueError
        for row in block:
            owner = tuple(row[:4])
            if (row[:2] != [rank, split] or row[:4] != block[0][:4]
                    or owners.get(row[2]) != split or (rank, row[2]) in roster.excluded
                    or row_view(row) != CONFIRMATION_STAT_VIEW or row[4] in seen
                    or row[4] <= last_index.get(owner, -1)):
                raise ValueError
            seen.add(row[4])
            last_index[owner] = row[4]
        if rank in _LAGGED:
            days = proofs.get(key)
            if not _valid_history(*block, source, days):
                raise ValueError("invalid confirmation history")
            if days is not None:
                required_proofs.add(key)
    if proofs.keys() != required_proofs or selected != sorted(selected, key=lambda block: block[0][3:]):
        raise ValueError
    allocation = _prepare_allocation(bundle, selected, arena_a_roster=roster.record,
                                     calendar_predecessors=proofs, available=available,
                                     inventory_digest=inventory_digest)
    snapshot = canonical_json(case)
    if (allocation["status"] != "PASS"
            or canonical_json(_finalize_allocation(allocation, entropy)) != snapshot):
        raise ValueError
    return snapshot


class _V2Ownership(NamedTuple):
    parser_rows: frozenset[tuple[str, int]]
    client_splits: Mapping[tuple[str, str], str]
    bundle_ids: frozenset[str]
    eligible_digests: frozenset[str]
    entropy: str
    arena_a_roster_sha256: str


def _validate_v2_ownership(cases, *, parser_rows=(), client_splits=(), bundle_ids=(),
                           eligible_digests=(), entropy=None, arena_a_roster_sha256=None) -> _V2Ownership:
    """Extend detached ownership records with complete authenticated parent cases."""
    rows, splits, bundles = set(parser_rows), dict(client_splits), set(bundle_ids)
    inventories = set(eligible_digests)

    def claim(rank, client, split):
        if splits.setdefault((rank, client), split) != split:
            raise ValueError("conflicting v2 client split ownership")

    for case in cases:
        if entropy is None:
            entropy = case["randomization_entropy_hex"]
        if case["randomization_entropy_hex"] != entropy:
            raise ValueError("v2 schedules must share the same committed entropy")
        if arena_a_roster_sha256 is None:
            arena_a_roster_sha256 = case["arena_a_roster_sha256"]
        if case["arena_a_roster_sha256"] != arena_a_roster_sha256:
            raise ValueError("v2 schedules must share the same Arena A roster")
        # The canonical intervened ID also identifies the (rank, split, client) tuple.
        if case["bundle_id"] in bundles:
            raise ValueError("repeated v2 allocation bundle")
        bundles.add(case["bundle_id"])
        if case["eligible_blocks_sha256"] in inventories:
            raise ValueError("repeated v2 eligible inventory digest")
        inventories.add(case["eligible_blocks_sha256"])
        for client in (case["nominal_bundle_client_id"], *case["represented_clients_in_selected"]):
            claim(case["project_rank"], client, case["split"])
        for block in case["block_rows"].values():
            for rank, split, client, _, index in block:
                claim(rank, client, split)
                if (rank, index) in rows:
                    raise ValueError("repeated v2 parser row")
                rows.add((rank, index))
    return _V2Ownership(frozenset(rows), MappingProxyType(splits), frozenset(bundles),
                        frozenset(inventories), entropy, arena_a_roster_sha256)


def _validate_v2_power_audit(power_audit: Mapping, cost_plan: CostPlan) -> tuple[
        bytes, Mapping[int, bytes], _V2Ownership]:
    """Authenticate and detach both evidence views and the complete ordered schedule."""
    try:
        if not isinstance(power_audit, Mapping):
            raise ValueError
        audit = dict(power_audit)
        views = audit.get("evidence_views")
        if not isinstance(views, Mapping) or set(views) != {K0_C0_WITNESS_VIEW, CONFIRMATION_STAT_VIEW}:
            raise ValueError
        audit["evidence_views"] = {}
        for name, view in views.items():
            if not isinstance(view, Mapping) or set(view) != {"count", "sha256"}:
                raise ValueError
            count, digest = view["count"], view["sha256"]
            if (type(count) is not int or count < 0 or type(digest) is not str
                    or not re.fullmatch("[0-9a-f]{64}", digest)
                    or (count == 0) != (digest == _digest([]))):
                raise ValueError
            audit["evidence_views"][name] = dict(count=count, sha256=digest)

        snapshot = canonical_json(audit)
        audit = json.loads(snapshot)
        witness = audit["evidence_views"][K0_C0_WITNESS_VIEW]
        confirmation = audit["evidence_views"][CONFIRMATION_STAT_VIEW]
        if witness["count"] > 0 and witness["sha256"] == confirmation["sha256"]:
            raise ValueError("identical commitments for disjoint nonempty evidence views")
        terms = _power_terms(_PAID)
        if (audit["verdict"] != "PASS" or audit["randomization_mode"] != INDEPENDENT_ENTROPY_COMMITTED
                or audit["inferential_finite_population_allowed"] is not True
                or canonical_json({key: audit[key] for key in terms}) != canonical_json(terms)):
            raise ValueError
        entropy = audit["randomization_entropy_hex"]
        _validate_entropy(entropy)
        roster = _schedule_roster(audit)
        schedules = {}
        for j, case in zip(prior._CASES, audit["cases"], strict=True):
            schedules[j] = _validate_replayed_case(case, cost_plan, roster)
            if case["j"] != j:
                raise ValueError
        ownership = _validate_v2_ownership(audit["cases"], entropy=entropy,
                                           arena_a_roster_sha256=roster.sha256)
        count = confirmation["count"]
        # Each slot owns a disjoint project/split inventory, including lag
        # buffers. Even the unselected eligible blocks need rows in this view.
        eligible_rows = sum(case["eligible_blocks_available"] * case["population_scope"]["stride"]
                            for case in audit["cases"])
        # Ownership replay has already established uniqueness of the selected rows.
        case_rows = [sorted(row for block in case["block_rows"].values() for row in block)
                     for case in audit["cases"]]
        selected = sorted(row for group in case_rows for row in group)
        if (count == 0 or count < max(len(selected), eligible_rows)
                or (count == len(selected)) != (confirmation["sha256"] == _digest(selected))):
            raise ValueError("inconsistent confirmation inventory")
        n, digest = witness["count"], witness["sha256"]
        if n == 1 and any(digest == _digest([row]) for row in selected):
            raise ValueError("confirmation row committed as witness")
        if 1 < n <= len(selected) and (
                digest in (_digest(selected[:n]), _digest(selected[-n:]))
                or any(digest == _digest(group) for group in case_rows)):
            raise ValueError("confirmation subset committed as witness")
        return snapshot, MappingProxyType(schedules), ownership
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError("invalid v2 schedule audit") from exc


def compute_v2_power_plan(cost_plan: CostPlan = _PAID, *, arena_a, rows, m_j: int = 1,
                          lag_predecessors=None, randomization_entropy_hex: str | None = None) -> dict:
    """Replay all 20 allocations. Without independent entropy the plan is descriptive.

    Pass LagPredecessors populated by _row_identities to retain screened
    calendar evidence. Plain identity mappings require consecutive ordinals.
    """
    if randomization_entropy_hex is not None:
        _validate_entropy(randomization_entropy_hex)
    plan = _prepare_deterministic_plan(cost_plan, arena_a=arena_a, rows=rows, m_j=m_j,
                                       lag_predecessors=lag_predecessors)
    return _finalize_power_plan(plan, randomization_entropy_hex)


@dataclass(frozen=True)
class ReleaseAuthorization:
    git_head: str
    manifest_sha256: str
    tier1_report_path: str
    tier1_report_sha256: str
    tier1_audit_pid: int
    tier2_ruling_path: str
    tier2_ruling_sha256: str
    protocol_version: str = PROTOCOL_VERSION


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("ambiguous release authorization")
    return fields


@contextmanager
def _open_regular(path):
    """Walk every component by descriptor. Reject links, FIFOs and parent escapes."""
    path = Path(path).absolute()
    if not path.name or ".." in path.parts:
        raise ValueError("invalid release path")
    with ExitStack() as stack:
        parent = None
        for component in path.parts[:-1]:
            parent = os.open(component, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular release file")
        yield fd


def _read_snapshot(fd, path, limit):
    info = os.fstat(fd)
    if not 0 < info.st_size <= limit:
        raise ValueError("invalid release file size")
    raw = os.pread(fd, info.st_size + 1, 0)
    with _open_regular(path) as current:
        after = os.fstat(current)
        if (not os.path.samestat(info, after) or info.st_ctime_ns != after.st_ctime_ns
                or len(raw) != info.st_size or after.st_size != len(raw)):
            raise ValueError("release file changed")
    return raw


def _document(path, expected):
    with _open_regular(path) as fd:
        raw = _read_snapshot(fd, path, 16 << 20)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("release document digest mismatch")
    return raw.decode("utf-8")


class _VisibleText(HTMLParser):
    """Keep inline text contiguous and record where markup can start a directive."""

    _blocks = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "tr",
               "td", "th", "ul", "ol", "table", "thead", "tbody", "tfoot", "caption", "section",
               "article", "header", "footer", "nav", "aside", "main", "dl", "dt", "dd", "details",
               "summary", "figure", "figcaption", "address", "fieldset", "legend", "form", "hr",
               "dialog", "menu", "hgroup", "search", "center", "dir"}
    _hidden = {"script", "style", "template", "head"}
    _void = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
             "param", "source", "track", "wbr"}
    _hidden_style = re.compile(r"(?i)\b(?:display\s*:\s*none|visibility\s*:\s*hidden)\b")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.length = 0
        self.inline_boundaries: set[int] = set()
        self.pre_depth = 0
        self.hidden_tag: str | None = None
        self.hidden_depth: int = 0

    def _append(self, data):
        self.parts.append(data)
        self.length += len(data)

    def _boundary(self):
        if self.parts and not self.parts[-1].endswith("\n"):
            self._append("\n")

    def _inline_boundary(self):
        self.inline_boundaries.add(self.length)

    def handle_starttag(self, tag, attrs):
        if self.hidden_depth:
            if tag == self.hidden_tag and tag not in self._void:
                self.hidden_depth += 1
            return
        if tag in self._hidden or any(
            k == "hidden" or (k == "style" and v and self._hidden_style.search(v)) for k, v in attrs
        ):
            if tag in self._void:
                self._inline_boundary()
            else:
                self.hidden_tag = tag
                self.hidden_depth = 1
            return
        if tag in self._blocks:
            self._boundary()
            if tag == "pre":
                self.pre_depth += 1
        elif tag == "br":
            self._append("\n")
        else:
            self._inline_boundary()
            if tag == "img":
                # Include fallback text that can be displayed in place of the image.
                self.handle_data(dict(attrs).get("alt") or "")
                self._inline_boundary()

    def handle_endtag(self, tag):
        if tag in self._void:
            return
        if self.hidden_depth:
            if tag != self.hidden_tag:
                return
            self.hidden_depth -= 1
            if not self.hidden_depth:
                self.hidden_tag = None
                self._inline_boundary()
            return
        if tag in self._blocks:
            self._boundary()
            if tag == "pre":
                self.pre_depth = max(0, self.pre_depth - 1)
        else:
            self._inline_boundary()

    def handle_comment(self, data):
        if not self.hidden_depth:
            self._inline_boundary()

    handle_pi = handle_decl = handle_comment

    def handle_data(self, data):
        if self.hidden_depth:
            return
        # The renderer itself emits a newline after block tags and hard breaks.
        if (not self.pre_depth and data.startswith("\n")
                and (not self.parts or self.parts[-1].endswith("\n"))):
            data = data[1:]
        if data:
            self._append(data)

    def visible(self):
        visible = "".join(self.parts)
        return visible.splitlines(), visible, frozenset(self.inline_boundaries)


def _parse_commonmark(text: str) -> _VisibleText:
    # Custody path resolution must work even without user-site packages.
    try:
        from markdown_it import MarkdownIt
    except ImportError as error:
        raise ValueError("CommonMark renderer unavailable") from error

    parser = _VisibleText()
    parser.feed(MarkdownIt("commonmark").render(text))
    parser.close()
    return parser


def _render_commonmark_visible(text: str) -> tuple[list[str], str, frozenset[int]]:
    return _parse_commonmark(text).visible()


def _render_commonmark_visible_lines(text: str, *, separate_inline: bool = False) -> list[str]:
    lines, visible, boundaries = _render_commonmark_visible(text)
    if not separate_inline:
        return lines
    offsets = [0, *sorted(boundaries), len(visible)]
    return " ".join(visible[a:b] for a, b in zip(offsets, offsets[1:])).splitlines()


def _fuzzy_key_regex(expected_keys):
    """Match each key through literal emphasis, keeping its separators mandatory."""
    markers = r"[*`~_]"
    # Inside a word an underscore must have an underscore neighbour. Consume
    # one character per step, with disjoint alternatives even on long runs.
    gap = r"(?:[*`~]|_(?=_)|(?<=_)_(?!_))*"
    separator = r"[*`~]*_[*`~_]*"
    branches = []
    for key in expected_keys:
        words = (gap.join(map(re.escape, word)) for word in key.split("_"))
        branches.append(rf"(?P<{key}>{separator.join(words)})")
    # Try a leading run only once. Its internal boundaries are checked below.
    return re.compile(rf"(?<!{markers}){markers}*(?ai:{'|'.join(branches)}){markers}*(?=\s*[=:—–])")


def _require_directives(text, expected, result_keys, binding_keys):
    """Scan even inline contradictions. Only complete assignment lines authorize a release."""
    names = {key.casefold(): key for key in expected}
    keys = rf"(?ai:{'|'.join(expected)})"
    suffix = re.compile(r"\s*([=:—–])\s*([^\s,;|]*)")
    assignment = re.compile(rf"({keys}){suffix.pattern}")
    scan = _fuzzy_key_regex(expected)

    def check_contradictions(visible, boundaries, assignments=None):
        def at_boundary(pos):
            return (pos == 0 or not re.match(r"[A-Za-z0-9_]", visible[pos - 1])
                    or (visible[pos - 1].islower() and visible[pos].isupper())
                    or pos in boundaries)

        for match in scan.finditer(visible):
            key = match.lastgroup
            if not any(at_boundary(pos) for pos in range(match.start(), match.start(key) + 1)):
                continue
            # Read values separately so they cannot consume a subsequent key.
            separator, raw_value = suffix.match(visible, match.end()).groups()
            if raw_value.rstrip(".,;)]") != expected[key]:
                raise ValueError(f"contradictory {key}")
            if assignments is not None:
                assignments.append((match[key], separator, raw_value))

    lines, visible, boundaries = _render_commonmark_visible(text)
    # Masking is only needed for documents that contain encoded underscores.
    masked = re.sub(r"\\_|&(?:#0*95|#[xX]0*5[fF]|lowbar);", "?", text)
    assignments = [] if masked != text else None
    check_contradictions(visible, boundaries, assignments)

    # A second escaped separator, strike markers or an intervening autolink can
    # obscure a directive. Such ambiguous text cannot support authorization.
    if re.search(rf"\b{keys}(?:&(?:colon|equals);|(?:~~|https?://\S+)\s*[=:—–])", visible):
        raise ValueError("ambiguous release directive")

    # Encoded identifiers cannot be used even for agreeing assignments. Check
    # whether masking encoded underscores actually removes a visible assignment,
    # so escapes in comments, destinations or ordinary prose do not interfere.
    if assignments is not None:
        _, literal, literal_boundaries = _render_commonmark_visible(masked)
        literal_assignments = []
        check_contradictions(literal, literal_boundaries, literal_assignments)
        if assignments != literal_assignments:
            raise ValueError("encoded release directive")

    bindings, block = set(), set()
    complete = False
    for line in lines:
        field = assignment.fullmatch(line.strip())
        if not field or field[2] not in ("=", ":"):
            block.clear()
            continue
        key = names[field[1].casefold()]
        if field[3] != expected[key]:
            block.clear()
            continue
        if key in binding_keys:
            bindings.add(key)
        elif key in result_keys and field[2] == "=" and field[1] == key:
            block.add(key)
            if block == result_keys:
                complete = True
        else:
            block.clear()
    if not complete or bindings != binding_keys:
        raise ValueError("missing release result block or explicit binding")


def _authenticate_documents(record):
    report = _document(record.tier1_report_path, record.tier1_report_sha256)
    result = dict(P0_COUNT="0", P1_COUNT="0", P2_COUNT="0", VERDICT="APPROVE_FOR_TIER2_TURN6")
    expected = dict(result, git_head=record.git_head, manifest_sha256=record.manifest_sha256,
                    K0_V2_PRODUCTION_CENSUS="GO")
    _require_directives(report, expected, set(result), {"git_head"})
    pid = record.tier1_audit_pid
    if type(pid) is not int or pid <= 1:
        raise ValueError("invalid audit process")
    try:
        os.kill(pid, 0)
    except OSError as error:
        if not isinstance(error, ProcessLookupError) and error.errno != errno.ESRCH:
            raise
    else:
        raise ValueError("audit is still active")
    ruling = _document(record.tier2_ruling_path, record.tier2_ruling_sha256)
    _require_directives(ruling, expected, {"K0_V2_PRODUCTION_CENSUS"}, {"git_head", "manifest_sha256"})


def _release_snapshot(path, fd=None):
    """Authenticate the authorization, its supporting documents and process exit."""
    try:
        with ExitStack() as stack:
            if fd is None:
                fd = stack.enter_context(_open_regular(path))
            raw = _read_snapshot(fd, path, 8192)
            fields = json.loads(raw, object_pairs_hook=_unique_fields)
            if fields.get("protocol_version") != PROTOCOL_VERSION:
                return None
            record = ReleaseAuthorization(**fields)
            if (not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", record.git_head)
                    or not all(re.fullmatch("[0-9a-f]{64}", s) for s in (
                        record.manifest_sha256, record.tier1_report_sha256, record.tier2_ruling_sha256))):
                return None
            _authenticate_documents(record)
            if _read_snapshot(fd, path, 8192) == raw:
                return record, sha256(raw).hexdigest()
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
        return None
    return None


def verify_release_authorization(path, git_head, manifest_sha256, tier1_report_sha256) -> bool:
    """Verify the actual release evidence against the independent panel anchors."""
    snapshot = _release_snapshot(path)
    if snapshot is None:
        return False
    record, _ = snapshot
    return (record.git_head, record.manifest_sha256, record.tier1_report_sha256) == (
        git_head, manifest_sha256, tier1_report_sha256)


def _validate_calendar_mask(mask):
    if not isinstance(mask, dict) or not mask:
        raise ValueError("invalid eligibility mask units")
    for unit, days in mask.items():
        if (type(unit) is not str or not unit or not isinstance(days, list) or not days
                or days != sorted(set(days))
                or any(type(d) is not str or date.fromisoformat(d).isoformat() != d for d in days)):
            raise ValueError("invalid eligibility day")


def _eligibility_payload(arena_a, masks, screening_digest):
    """Bind only the three screened calendar projections and their provenance."""
    if not isinstance(masks, dict) or masks.keys() != set(_CALENDAR_RANKS):
        raise ValueError("invalid eligibility mask ranks")
    archives = {}
    for rank, mask in masks.items():
        source = arena_a["sources"][rank]
        receipts = [asset["receipt"] for asset in source["assets"]]
        archives[rank] = {r["url"]: r["sha256"] for r in receipts}
        if (not receipts or len(archives[rank]) != len(receipts)
                or not all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in receipts)):
            raise ValueError("invalid eligibility archive receipts")
        _validate_calendar_mask(mask)
        if len(mask) != source["units"]:
            raise ValueError("invalid eligibility mask units")
        rows = sum(map(len, mask.values()))
        if rows != source["rows"] or rows != sum(s["rows"] for s in source["splits"].values()):
            raise ValueError("eligibility mask count mismatch")
    return dict(protocol_version=PROTOCOL_VERSION, source_screening_sha256=screening_digest,
                raw_archive_sha256s=archives, masks=masks, masks_sha256=_digest(masks))


def _admission_dates(input_root, rank, source):
    """Replay one frozen K0-2 table inside the admission-only custodian."""
    from .arena_a_parsers import parse_arena_a
    from .k0_admission import _table_hash, assign_bundles
    from .k0_v2_census import _assets, _target_day
    from .run_k0_2_arena_a import _summarize

    paths = {url: asset.path for url, asset in _assets(input_root, source).items()}
    rows = tuple(parse_arena_a(rank, paths)["measurements"])
    if _table_hash(rows) != source["table_sha256"] or len(rows) != source["rows"]:
        raise ValueError("K0-2 admission table mismatch")
    periods, mask = {}, defaultdict(list)
    for row in rows:
        day = _target_day(rank, row.fields)
        mask[row.unit_id].append(day.isoformat())
        period = day.year
        if rank == "8":
            period += day.month >= 10
        elif rank == "R1":
            period = day.year * 4 + (day.month - 1) // 3
        first, last = periods.get(row.group_id, (period, period))
        periods[row.group_id] = min(first, period), max(last, period)
    bundles = assign_bundles(rank, periods, periods=periods)
    summary = _summarize(rank, rows, bundles)
    if any(summary[key] != source[key] for key in ("bundles", "splits", "rows", "units")):
        raise ValueError("K0-2 admission split mismatch")
    return {unit: sorted(days) for unit, days in mask.items()}


def export_k0_2_eligibility_masks(input_root=INPUT_ROOT, output_path=ROOT / ELIGIBILITY_MASKS_FILE,
                                 *, screening=None):
    """Admission only. This is the sole response-reading path for calendar exclusions."""
    input_root, output_path = Path(input_root), Path(output_path)
    if os.path.lexists(output_path):
        raise FileExistsError(output_path)
    if screening is None:
        digest = prior._INPUTS[prior._A]
        screening = json.loads(prior._pinned(input_root / prior._A, digest))
        for name, key in (("arena_a_parsers", "parser"), ("k0_admission", "admission"),
                          ("run_k0_2_arena_a", "runner")):
            prior._pinned(Path(__file__).with_name(name + ".py"), screening[key + "_sha256"])
    else:
        # An injected screening owns its canonical digest, never the production pin.
        digest = _digest(screening)
    masks = {rank: _admission_dates(input_root, rank, screening["sources"][rank])
             for rank in _CALENDAR_RANKS}
    payload = _eligibility_payload(screening, masks, digest)
    output_path.parent.mkdir(mode=0o700, exist_ok=True)
    directory = os.open(output_path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        # Publish a fully durable inode with an atomic, exclusive hard link.
        with NamedTemporaryFile(dir=output_path.parent) as temporary:
            os.fchmod(temporary.fileno(), 0o600)
            temporary.write(canonical_json(payload))
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, output_path.name, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        os.close(directory)
    return payload


def _validate_masks_anchor(expected_masks_sha256: str):
    if type(expected_masks_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", expected_masks_sha256):
        raise ValueError("invalid eligibility mask file digest")


def load_v2_eligibility_masks(masks_path, arena_a, *, expected_masks_sha256: str):
    """Authenticate the exact admission snapshot before interpreting its contents."""
    _validate_masks_anchor(expected_masks_sha256)
    try:
        with _open_regular(masks_path) as fd:
            raw = _read_snapshot(fd, masks_path, 64 << 20)
        if sha256(raw).hexdigest() != expected_masks_sha256:
            raise ValueError("eligibility mask file digest mismatch")
        payload = json.loads(raw, object_pairs_hook=_unique_fields)
        digest = arena_a.get("source_screening_sha256") or _digest(arena_a)
        expected = _eligibility_payload(arena_a, payload["masks"], digest)
        if raw != canonical_json(expected):
            raise ValueError("eligibility mask authentication failed")
        return expected
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as error:
        raise ValueError("missing or invalid frozen eligibility mask") from error


def _build(root=ROOT, eligibility_masks_path=None, *, expected_masks_sha256: str,
           randomization_entropy_hex: str | None = None):
    """Authenticate the fixed inputs before drawing or replaying independent entropy."""
    from .k0_v2_census import _row_identities, enumerator_spec

    _validate_masks_anchor(expected_masks_sha256)
    head, closure = prior._git_snapshot(True)
    docs = prior._REPO / "docs/architecture"
    for version, expected in prior._PROTOCOL.items():
        suffix = "PROTOCOL_V1" if version == "V1.0" else f"K0_ADDENDUM_{version}"
        prior._pinned(docs / f"HEGEL_DUAL_STAGE0_{suffix}.md", expected)
    prior._pinned(docs / "HEGEL_DUAL_STAGE0_K0_V2_0.md", SPEC_SHA256)
    a, b = prior._screenings(INPUT_ROOT)
    for name, key in (("arena_a_parsers", "parser"), ("k0_admission", "admission"),
                      ("run_k0_2_arena_a", "runner")):
        if closure[f"hegel_dual/stage0/{name}.py"] != a[f"{key}_sha256"]:
            raise ValueError("admission implementation changed")
    if eligibility_masks_path is None:
        eligibility_masks_path = Path(root) / ELIGIBILITY_MASKS_FILE
    # _screenings authenticates the original file before enriching its metadata.
    a["source_screening_sha256"] = prior._INPUTS[prior._A]
    payload = load_v2_eligibility_masks(eligibility_masks_path, a,
                                        expected_masks_sha256=expected_masks_sha256)
    for rank, mask in payload["masks"].items():
        a["sources"][rank].update(eligible_dates=mask, eligible_dates_sha256=_digest(mask))
    prior._assign("A", a)
    prior._assign("B", b)
    archive = prior._pinned(INPUT_ROOT / b["archive"], b["archive_sha256"])
    with ZipFile(BytesIO(archive)) as release:
        members = {}
        for member in release.infolist():
            if member.is_dir():
                continue
            if member.filename in members:
                raise ValueError("duplicate Batteries member")
            members[member.filename] = sha256(release.read(member)).hexdigest()
        b["member_sha256"] = members
    b["exposed_m0_targets"] = sorted(_exposed_m0_targets())
    b["exposed_m0_targets_sha256"] = _digest(b["exposed_m0_targets"])
    predecessors = LagPredecessors()
    rows = tuple(_row_identities(INPUT_ROOT, a, lag_predecessors=predecessors))
    plan = _prepare_deterministic_plan(arena_a=a, rows=rows, lag_predecessors=predecessors)
    # Keep archive pins out of both tapes. Bind the complete assignment here,
    # including excluded rows, temporal links and the unshuffled cohorts.
    fields = ("j", "bundle_id", "population_scope", "eligible_blocks_sha256", "block_ids",
              "block_rows", "predictor_spec_sha256", "loss_spec_sha256", "missingness",
              "commitment_digest")
    commitment = _digest(dict(
        archive_sha256s={rank: [asset["receipt"]["sha256"] for asset in a["sources"][rank]["assets"]]
                         for rank in a["selected"]},
        formal_archive_sha256=b["archive_sha256"], eligibility_masks_file_sha256=expected_masks_sha256,
        parser_rows_sha256=_digest(sorted(rows)), lag_predecessors_sha256=_digest(sorted(predecessors.items())),
        evidence_views=plan["evidence_views"], cost_plan=plan["cost_plan"],
        allocations=[{key: case[key] for key in fields} for case in plan["cases"]]))
    if randomization_entropy_hex is None:
        randomization_entropy_hex = secrets.token_hex(32)
    _validate_entropy(randomization_entropy_hex)
    audit = _finalize_power_plan(plan, randomization_entropy_hex)
    manifest = dict(
        protocol_version=PROTOCOL_VERSION, git_head=head, code_closure_sha256=closure,
        pre_randomization_commitment_sha256=commitment,
        randomization_mode=audit["randomization_mode"], randomization_entropy_hex=randomization_entropy_hex,
        eligibility_masks_file_sha256=expected_masks_sha256, eligibility_masks_sha256=_digest(payload),
        protocol_sha256={**prior._PROTOCOL, PROTOCOL_VERSION: SPEC_SHA256},
        inputs_sha256=dict(prior._INPUTS), arena_a=a, arena_b=b, enumerator=enumerator_spec(),
        evidence_views=audit["evidence_views"], cost_plan=audit["cost_plan"],
        power_audit=audit, power_audit_sha256=_digest(audit), one_shot_lock=LOCK_FILE)
    manifest["manifest_sha256"] = _digest(manifest)
    if (head, closure) != prior._git_snapshot(True):
        raise ValueError("implementation changed during replay")
    return manifest


def freeze_v2_panel_manifest(root=ROOT, *, expected_masks_sha256: str,
                             randomization_entropy_hex: str | None = None) -> dict:
    """Freeze against the complete file digest supplied independently by admission."""
    from .k0_3_census import _active_pytest

    _validate_masks_anchor(expected_masks_sha256)
    if randomization_entropy_hex is not None:
        _validate_entropy(randomization_entropy_hex)
    root = Path(root).absolute()
    if (root.resolve() != root or
            root != ROOT and not (_active_pytest() and Path("/tmp") in root.parents)):
        raise ValueError("untrusted output directory")
    root.mkdir(mode=0o700, exist_ok=True)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        files = (POWER_FILE, MANIFEST_FILE, LOCK_FILE, REPORT_FILE, AUDITOR_FILE)
        if any(os.path.lexists(root / f) for f in files):
            raise FileExistsError("panel or census already exists")
        manifest = _build(root, expected_masks_sha256=expected_masks_sha256,
                          randomization_entropy_hex=randomization_entropy_hex)
        if not os.path.samestat(os.fstat(directory), root.lstat()):
            raise ValueError("panel directory replaced")
        prior._publish(directory, POWER_FILE, manifest["power_audit"])
        prior._publish(directory, MANIFEST_FILE, manifest)
        os.fsync(directory)
    finally:
        os.close(directory)
    return json.loads(canonical_json(manifest))


def verify_v2_panel_manifest(root=ROOT) -> dict:
    """Compare both exact files against an independent replay, including the Git closure."""
    root = Path(root)
    serialized = (root / MANIFEST_FILE).read_bytes()
    frozen = json.loads(serialized, object_pairs_hook=_unique_fields)
    if not isinstance(frozen, dict):
        raise ValueError("invalid v2.0 panel manifest")
    # Admission exports are canonical JSON, so both pins must match the same bytes.
    anchor = frozen.get("eligibility_masks_file_sha256")
    if frozen.get("eligibility_masks_sha256") != anchor:
        raise ValueError("frozen eligibility mask digest mismatch")
    if frozen.get("randomization_mode") != INDEPENDENT_ENTROPY_COMMITTED:
        raise ValueError("invalid frozen randomization mode")
    entropy = frozen.get("randomization_entropy_hex")
    _validate_entropy(entropy)
    expected = _build(root, expected_masks_sha256=anchor, randomization_entropy_hex=entropy)
    if ((root / POWER_FILE).read_bytes() != canonical_json(expected["power_audit"])
            or serialized != canonical_json(expected)):
        raise ValueError("v2.0 panel or prospective power audit mismatch")
    return frozen
