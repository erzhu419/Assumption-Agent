"""Frozen v2.0 roster, disjoint evidence views and prospective paid designs.

All scheduling inputs are screened row identities. No outcome, test result,
or predictor fit participates in the partition or prospective power audit.
"""

from __future__ import annotations

import errno
import json
import os
import pwd
import random
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from pathlib import Path
from types import MappingProxyType
from zipfile import ZipFile

from ..core.betting import alpha_spend
from . import CostPlan, k0_3_manifest as prior
from .arena_a_v2_models import ARENA_A_V2_SPECS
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
POWER_FILE = "k0_v2_power_audit.json"
REPORT_FILE = "k0_v2_census_report.json"
AUDITOR_FILE = "k0_v2_census_auditor_log.jsonl"
PROTOCOL_VERSION = "v2.0"
SPEC_SHA256 = "34e8e841f4d0857e7ac5b1aa7f5e5946d9909e0f1c9ceeea8581ea73682e60f1"
K0_C0_WITNESS_VIEW = "K0_C0_WITNESS_VIEW"
CONFIRMATION_STAT_VIEW = "CONFIRMATION_STAT_VIEW"
_PAID = CostPlan(51, 1, 2)
_PREDICTOR = "frozen zero predictor"
_LOSS = "min(1, abs(y_scored - f_0(x_scored)) / S_rank)"
_MISSINGNESS = "post-exclusion records only, eligibility fixed before shuffling, no replacement probes"
_LAGGED = frozenset(("6", "7", "R1"))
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


def _blocks(views, excluded_clients, lag_predecessors):
    """Thin consecutive windows on original parser order, before view filtering.

    Raw replay supplies exact temporal links across interleaved units and
    missing dates. In an ordinal-only fixture require adjacent row indices.
    """
    confirmation = views[CONFIRMATION_STAT_VIEW]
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
                contiguous = (buffer[-1] + 1 == score[-1] if lag_predecessors is None
                              else lag_predecessors.get(score) == buffer)
                if not contiguous:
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


def _finite_alternative(ids, tape, order, predictor_digest):
    """Restrict the single paid permutation to the first N eligible blocks."""
    population = ids[:prior._POPULATION_SIZE]
    if len(population) < prior._POPULATION_SIZE:
        return {"status": "HOLD"}
    losses = {key: str(int(i < prior._FINITE_COUNTS[1])) for i, key in enumerate(population)}
    return dict(scope="prospective alternative only", raw_blocks=population,
                eligible_blocks=population, unavailable_blocks=[],
                N_eligible=len(population), predictor_digest=predictor_digest,
                rng_tape=tape, reveal_order=[key for key in order if key in losses],
                committed_losses=losses)


def compute_v2_power_plan(cost_plan: CostPlan = _PAID, *, arena_a, rows, m_j: int = 1,
                          lag_predecessors=None) -> dict:
    """Independently replay all 20 allocations on their final eligible blocks."""
    if type(cost_plan) is not CostPlan or type(m_j) is not int or m_j < 1:
        raise ValueError("expected a frozen cost plan and integer multiplicity")

    def owned_rows():
        for identity in rows:
            rank, split, client, _, _ = identity
            if arena_a["sources"][rank]["bundles"].get(client) != split:
                raise ValueError("row owner outside authenticated split")
            yield identity

    excluded = {(item["group"], item["client"])
                for kind in ("transition_clients", "impossible_twins", "resolvable_twins")
                for item in arena_a[kind]}
    views = partition_evidence_views(owned_rows(), excluded_clients=excluded)
    blocks = _blocks(views, excluded, lag_predecessors)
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
        spec = ARENA_A_V2_SPECS[rank]
        archive_hashes = sorted(asset["receipt"]["sha256"] for asset in source["assets"])
        if not archive_hashes or not all(re.fullmatch("[0-9a-f]{64}", h) for h in archive_hashes):
            raise ValueError("missing frozen raw archive digest")
        scope = dict(project_rank=rank, split=split, raw_archive_sha256s=archive_hashes,
                     view=CONFIRMATION_STAT_VIEW, order="client_id, unit_id, parser_row_index",
                     excluded_clients=sorted(c for g, c in excluded if g == rank),
                     stride=2 if rank in _LAGGED else 1)
        eligible = blocks[rank, split]
        selected = eligible[:n]
        ids = [_digest((scope, block)) for block in selected]
        tape = _digest((PROTOCOL_VERSION, j, b["id"], archive_hashes, selected))
        order = ids.copy()
        random.Random(tape).shuffle(order)
        roles = (["HISTORY_BUFFER_ONLY", "SCORED"] if rank in _LAGGED else ["SCORED"])
        predictor = dict(name=_PREDICTOR, value="0", covariate=spec.covariate,
                         covariate_unit=spec.covariate_unit, response_unit=spec.response_unit)
        predictor_digest = _digest(predictor)
        loss = dict(formula=_LOSS, project_rank=rank, response=spec.response,
                    response_unit=spec.response_unit, scale=str(NORMALIZATION_SCALES[rank]),
                    score_index=-1, roles=roles, arithmetic="exact rational")
        valid = (owners[rank, split] == 1 and split in ("D1", "D2", "Eval")
                 and source["bundles"].get(b["client"]) == split
                 and (rank, b["client"]) not in excluded
                 and len(selected) == n and n >= prior._POPULATION_SIZE)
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
            block_roles={key: [dict(role=role, identity=list(r))
                               for role, r in zip(roles, block, strict=True)]
                         for key, block in zip(ids, selected, strict=True)},
            m_j=m_j, alpha_j=str(alpha_spend(j, m_j)), p_j=str(prior._P), stake=str(prior._STAKE),
            predictor_digest=predictor_digest, predictor_spec=predictor, predictor_spec_sha256=predictor_digest,
            bounded_loss=_LOSS, loss_spec=loss, loss_spec_sha256=_digest(loss),
            normalization_scales={k: str(v) for k, v in NORMALIZATION_SCALES.items()},
            missingness=_MISSINGNESS,
            rng_tape=tape, reveal_order=order, sampling="without replacement",
            finite_population=_finite_alternative(ids, tape, order, predictor_digest),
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


def _require_statement(text, key, value):
    # A conflicting second assignment must never be hidden by a later approval.
    assignments = re.findall(rf"(?m)^[ \t]*{key}[ \t]*=[ \t]*(.*)$", text)
    if [v.strip() for v in assignments] != [value]:
        raise ValueError(f"missing or contradictory {key}")


def _require_binding(text, key, values, *, explicit=False):
    if not any(re.search(rf"(?<![0-9a-zA-Z]){value}(?![0-9a-zA-Z])", text) for value in values):
        raise ValueError(f"missing {key} binding")
    bindings = re.findall(rf"(?im)^[ \t]*`?{key}`?[ \t]*[=:][ \t]*(\S+)", text)
    if (explicit and len(bindings) != 1) or any(value.strip("`") not in values for value in bindings):
        raise ValueError(f"missing or contradictory {key} binding")


def _authenticate_documents(record):
    report = _document(record.tier1_report_path, record.tier1_report_sha256)
    for key in ("P0_COUNT", "P1_COUNT", "P2_COUNT"):
        _require_statement(report, key, "0")
    _require_statement(report, "VERDICT", "APPROVE_FOR_TIER2_TURN6")
    _require_binding(report, "git_head", (record.git_head, record.git_head[:9]))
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
    _require_statement(ruling, "K0_V2_PRODUCTION_CENSUS", "GO")
    _require_binding(ruling, "git_head", (record.git_head,), explicit=True)
    _require_binding(ruling, "manifest_sha256", (record.manifest_sha256,), explicit=True)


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
    predecessors = {}
    rows = _row_identities(INPUT_ROOT, a, lag_predecessors=predecessors)
    audit = compute_v2_power_plan(arena_a=a, rows=rows, lag_predecessors=predecessors)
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
