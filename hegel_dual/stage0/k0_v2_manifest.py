"""Frozen v2.0 roster, disjoint evidence views and prospective paid designs.

All scheduling inputs are screened row identities. No outcome, test result,
or predictor fit participates in the partition or prospective power audit.
"""

from __future__ import annotations

import json
import os
import random
import re
import stat
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from ..core.betting import alpha_spend
from . import CostPlan, k0_3_manifest as prior
from .authority import CoherentFinitePopulationDesign
from .k0_admission import _exposed_m0_targets, prospective_crossing_power
from .k0_3_manifest import _digest, canonical_json


ROOT = prior._REPO / "workflow/stage0_k0_v2"
INPUT_ROOT = prior._REPO / "workflow/stage0_k0"
DEFAULT_V2_CUSTODY_DIR = Path.home() / ".config/hegel_dual/stage0_k0_custody"
LOCK_FILE = "k0_v2_census_oneshot.lock"
MANIFEST_FILE = "k0_v2_frozen_panel_manifest.json"
POWER_FILE = "k0_v2_power_audit.json"
REPORT_FILE = "k0_v2_census_report.json"
AUDITOR_FILE = "k0_v2_census_auditor_log.jsonl"
PROTOCOL_VERSION = "v2.0"
SPEC_SHA256 = "4884e63d2f24048717fe3d967bae8d489c424c75ff6805fb47be7acdee8557f2"
K0_C0_WITNESS_VIEW = "K0_C0_WITNESS_VIEW"
CONFIRMATION_STAT_VIEW = "CONFIRMATION_STAT_VIEW"
_PAID = CostPlan(51, 1, 2)
_PREDICTOR = "frozen zero predictor"
_LOSS = "absolute error on the prespecified block score in [0,1]"
_MISSINGNESS = "post-exclusion records only, eligibility fixed before shuffling, no replacement probes"
RowIdentity = tuple[str, str, str, int]


def row_view(identity: RowIdentity) -> str | None:
    """Use the low bit of SHA-256 over the UTF-8 canonical JSON array."""
    rank, split, unit, index = identity
    if (any(type(v) is not str or not v for v in (rank, split, unit))
            or split not in ("D1", "D2", "Cal", "Eval") or type(index) is not int or index < 0):
        raise ValueError("invalid row identity")
    if split == "Cal":
        return None
    if split == "Eval":
        return CONFIRMATION_STAT_VIEW
    bit = sha256(canonical_json(("k0_v2_view", *identity))).digest()[-1] & 1
    return CONFIRMATION_STAT_VIEW if bit else K0_C0_WITNESS_VIEW


def partition_evidence_views(rows) -> dict[str, frozenset[RowIdentity]]:
    """Reject even a second assignment of the same parser row to another unit."""
    witness, confirmation = set(), set()
    seen = set()
    for identity in rows:
        identity = tuple(identity)
        view = row_view(identity)
        key = identity[0], identity[3]
        if key in seen:
            raise ValueError("repeated parser row")
        seen.add(key)
        if view == K0_C0_WITNESS_VIEW:
            witness.add(identity)
        elif view == CONFIRMATION_STAT_VIEW:
            confirmation.add(identity)
    if not witness.isdisjoint(confirmation) or any(r[1] not in ("D1", "D2") for r in witness):
        raise ValueError("overlapping or unauthorized witness evidence")
    return {K0_C0_WITNESS_VIEW: frozenset(witness), CONFIRMATION_STAT_VIEW: frozenset(confirmation)}


def _blocks(views):
    """Thin consecutive windows on original parser order, before view filtering.

    Fan uses the preceding window. Beijing and Electricity span two days.
    Requiring both rows in the same view prevents sharing a response via a
    lag. Gaps can only separate the retained measurements further.
    """
    confirmation = views[CONFIRMATION_STAT_VIEW]
    units = defaultdict(list)
    for (rank, split, _), group in groupby(sorted(confirmation | views[K0_C0_WITNESS_VIEW]),
                                          key=lambda row: row[:3]):
        stride = 2 if rank in ("6", "7", "R1") else 1
        rows = list(group)
        for i in range(0, len(rows) - stride + 1, stride):
            block = rows[i:i + stride]
            if all(r in confirmation for r in block):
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


def _finite_alternative(ids, tape):
    """Reconstruct the prescribed 11/9 hypothetical finite population."""
    population = ids[:prior._POPULATION_SIZE]
    if len(population) < prior._POPULATION_SIZE:
        return {"status": "HOLD"}
    design = CoherentFinitePopulationDesign(
        raw_blocks=population, null_p=prior._P, predictor_digest=_digest(_PREDICTOR), rng_tape=tape,
        committed_losses={key: int(i < prior._FINITE_COUNTS[1]) for i, key in enumerate(population)},
    )
    return dict(scope="prospective alternative only", raw_blocks=list(design.raw_blocks),
                eligible_blocks=list(design.eligible_blocks), unavailable_blocks=[],
                N_eligible=design.N_eligible, predictor_digest=design.predictor_digest,
                rng_tape=design.rng_tape, reveal_order=list(design.reveal_order),
                committed_losses={k: str(v) for k, v in design.committed_losses})


def compute_v2_power_plan(cost_plan: CostPlan = _PAID, *, arena_a, rows, m_j: int = 1) -> dict:
    """Independently replay all 20 allocations on their final eligible blocks."""
    if type(cost_plan) is not CostPlan or type(m_j) is not int or m_j < 1:
        raise ValueError("expected a frozen cost plan and integer multiplicity")
    views = partition_evidence_views(rows)
    blocks = _blocks(views)
    bundles = sorted((b for b in arena_a["base_bundles"] if b["stratum"] == "S-"),
                     key=lambda b: b["j"])
    if (any(type(b["j"]) is not int for b in bundles)
            or [b["j"] for b in bundles] != list(prior._CASES)
            or len({b["id"] for b in bundles}) != len(prior._CASES)):
        raise ValueError("one statistical allocation required for every j in 1..20")
    owners = Counter((b["group"], b["split"]) for b in bundles)
    n = cost_plan.max_probes
    cases = []
    for b in bundles:
        rank, split, j = b["group"], b["split"], b["j"]
        source = arena_a["sources"][rank]
        scope = dict(project_rank=rank, split=split, table_sha256=source["table_sha256"],
                     view=CONFIRMATION_STAT_VIEW, order="unit_id, parser_row_index",
                     stride=2 if rank in ("6", "7", "R1") else 1)
        eligible = blocks[rank, split]
        selected = eligible[:_PAID.max_probes]
        ids = [_digest((scope, block)) for block in selected]
        tape = _digest(("k0_v2_without_replacement", j, b["id"], ids))
        order = ids.copy()
        random.Random(tape).shuffle(order)
        valid = (owners[rank, split] == 1 and split in ("D1", "D2", "Eval")
                 and source["bundles"].get(b["client"]) == split
                 and len(eligible) >= max(_PAID.max_probes, prior._POPULATION_SIZE, n))
        checks = {}
        for law in (*prior._LAWS, "finite_population"):
            c = _crossing(law, j, m_j, cost_plan)
            checks[law] = dict(n=c.n, threshold=int(c.threshold), power=str(c.power),
                               lower_bound=str(c.lower_bound), status=c.status)
        passed = valid and cost_plan == _PAID and m_j == 1 and all(
            v["status"] == "PASS" for v in checks.values())
        cases.append(dict(
            j=j, bundle_id=b["id"], client_id=b["client"], project_rank=rank, split=split,
            population_scope=scope, eligible_blocks_available=len(eligible),
            eligible_blocks_sha256=_digest(eligible), N_eligible=prior._POPULATION_SIZE,
            block_ids=ids, block_rows={key: [list(r) for r in block]
                                       for key, block in zip(ids, selected, strict=True)},
            m_j=m_j, alpha_j=str(alpha_spend(j, m_j)), p_j=str(prior._P), stake=str(prior._STAKE),
            predictor_digest=_digest(_PREDICTOR), bounded_loss=_LOSS, missingness=_MISSINGNESS,
            rng_tape=tape, reveal_order=order, sampling="without replacement",
            finite_population=_finite_alternative(ids, _digest((tape, "finite"))),
            required_probes=n, schedule_feasible=valid, cost_plan=asdict(cost_plan),
            paid_probes=[dict(slot=i, block_id=key, cost=cost_plan.probe_cost)
                         for i, key in enumerate(order[:n], start=1)],
            checks=checks, status="PASS" if passed else "HOLD"))
    return dict(
        evidence_views={view: dict(count=len(records), sha256=_digest(sorted(records)))
                        for view, records in views.items()},
        applies_to="all arms", cost_plan=asdict(cost_plan), n=n, predictor=_PREDICTOR,
        paid_action_schedule=dict(fixed_unit="episode initialization and frozen-predictor registration",
                                  fixed_cost=cost_plan.fixed_cost, probes=n, probe_cost=cost_plan.probe_cost,
                                  free_fits=0, free_checks=0, free_recovery_probes=0,
                                  zero_spare_capacity=cost_plan == _PAID),
        alternatives={law: {str(z): str(mass) for z, mass in weights.items()}
                      for law, weights in prior._LAWS.items()},
        cases=cases, verdict="PASS" if all(c["status"] == "PASS" for c in cases) else "HOLD")


@dataclass(frozen=True)
class ReleaseAuthorization:
    protocol_version: str
    git_head: str
    manifest_sha256: str
    tier1_report_sha256: str
    tier1_p0: int
    tier1_p1: int
    tier1_p2: int
    tier1_audit_terminated: bool
    tier2_go_verified: bool


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("ambiguous release authorization")
    return fields


def _release_snapshot(path):
    """Return the statement and digest of the very same owner-provided bytes."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 8192:
                return None
            raw = handle.read(8193)
        record = ReleaseAuthorization(**json.loads(raw, object_pairs_hook=_unique_fields))
        if (len(raw) == info.st_size and record.protocol_version == PROTOCOL_VERSION
                and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", record.git_head)
                and all(re.fullmatch("[0-9a-f]{64}", s)
                        for s in (record.manifest_sha256, record.tier1_report_sha256))
                and all(type(p) is int and p == 0 for p in (record.tier1_p0, record.tier1_p1, record.tier1_p2))
                and record.tier1_audit_terminated is True and record.tier2_go_verified is True):
            return record, sha256(raw).hexdigest()
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    return None


def verify_release_authorization(path, git_head, manifest_sha256, tier1_report_sha256) -> bool:
    """Compare all three independently supplied release anchors before reservation."""
    snapshot = _release_snapshot(path)
    if snapshot is None:
        return False
    record, _ = snapshot
    return (record.git_head, record.manifest_sha256, record.tier1_report_sha256) == (
        git_head, manifest_sha256, tier1_report_sha256)


def _build():
    """Replay the immutable admission and deterministic assignments without a census."""
    from .k0_v2_census import _row_identities, enumerator_spec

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
    audit = compute_v2_power_plan(arena_a=a, rows=_row_identities(INPUT_ROOT, a))
    manifest = dict(
        protocol_version=PROTOCOL_VERSION, git_head=head, code_closure_sha256=closure,
        protocol_sha256={**prior._PROTOCOL, PROTOCOL_VERSION: SPEC_SHA256},
        inputs_sha256=dict(prior._INPUTS), arena_a=a, arena_b=b, enumerator=enumerator_spec(),
        evidence_views=audit["evidence_views"], cost_plan=audit["cost_plan"],
        power_audit=audit, power_audit_sha256=_digest(audit), one_shot_lock=LOCK_FILE)
    manifest["manifest_sha256"] = _digest(manifest)
    if (head, closure) != prior._git_snapshot(True):
        raise ValueError("implementation changed during replay")
    return manifest


def freeze_v2_panel_manifest(root=ROOT) -> dict:
    """Publish a write-once manifest and power audit in the separate namespace."""
    from .k0_3_census import _active_pytest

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
        manifest = _build()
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
    expected = _build()
    if ((root / POWER_FILE).read_bytes() != canonical_json(expected["power_audit"])
            or serialized != canonical_json(expected)):
        raise ValueError("v2.0 panel or prospective power audit mismatch")
    return json.loads(serialized)
