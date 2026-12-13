"""Read-only release experiment. The custodian, diagnostic server and scorer
share only immutable wheel outputs, never session state or a policy callback.

The experimental deployment is a rolling upgrade. A gateway selects a pool,
each pool has three independently versioned replicas. A batch client has to
satisfy its pool's compatibility clause. No historical replica allocations or
withdrawals are claimed. Symbolic screening never calls the allocation code.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from multiprocessing import Pipe, get_context
from pathlib import Path
import sys
import time
from typing import Any

from ..accounting import count_protocol_tokens, software_query_token_usage
from ..active_metrics import OracleGovernanceCheck, PrivateVerdict
from ..family_registry import FrozenFamilyRegistry, RegistryCandidate
from ..preflight import (
    DIAGNOSTIC_LEVELS, PREFIX_EVENT_ORDER, PROTOCOL_NAME, SUCCESSOR_KINDS, WITHDRAWAL_LEVELS,
    Action, BankEntry, ConfirmationReceipt, FreezeReceipt, HardObligationRef, HypothesisSet,
    ObservationReceipt, PredictionPartition, PreflightPhaseError, PreflightPort, PublicBudget,
    PublicSourceRecord, PublicState, SignedBank, SuccessorDecision, SupportProof,
    canonical_json_bytes, decode_padded_envelope, encode_padded_envelope, strict_sha256,
    validate_no_forbidden_keys,
)
from ..release_registry import (
    CONFIRMATION, DIAGNOSTICS, DOMAIN, LOCK_PATH, PREFIX, PRIVATE_BATCHES,
    PROVENANCE_SCOPE, WORKLOAD_HASH, ArtifactPin, compatibility_law, replica_allocation,
    run_wheel_batch as run_wheel,
)
from ..seal import assert_ancestry_allowed, assert_not_sealed_manifest
from ..types import TokenUsage


_PHASES = ("development", "controlled", "conditional_canary", "reserve")
_A, _B, _C = _CONSUMERS = ("consumer_a", "consumer_b", "consumer_c")
_BUDGET = PublicBudget(5, 1, None, 0, 336, 30)
_ACTIONS = {k: Action(k, "calibrate" if k == "cal" else "acquire", proxy_cost=56) for k in DIAGNOSTICS}
_CODES = ("prior", "later")
_RULES = ("batch_0", "batch_1")
_CONTRACTS = {"informative": "informative_transfer_v1", "null": "null_invariant_v1",
              "broken_transfer": "broken_transfer_v1"}
_PREDICATES = ("later_capable", "batch_api")
_ENVELOPE = 8192
_RPC_BYTES = 16384  # accommodates the five-read snapshot, freeze and confirmation


@lru_cache(maxsize=1)
def _registry() -> FrozenFamilyRegistry:
    lock = FrozenFamilyRegistry.load(LOCK_PATH)
    for row in lock.candidates:
        dossier = row.manifest
        law = compatibility_law(dossier["upstream_patch_sha256"], row.immutable_hash)
        if (row.domain != DOMAIN or tuple(row.manifest["ancestry_keys"]) != row.ancestry_keys
                or dossier["provenance_scope"] != PROVENANCE_SCOPE
                or dossier["client_commits_count"] != len(dossier["client_commits"])
                or dossier["pinned_external_clients_count"] != len(_pins(row, "client"))
                or dossier["transfer_law"] != law or dossier["transfer_law_commitment"] != strict_sha256(law)
                or row.manifest["compatibility"]["workload_sha256"] != WORKLOAD_HASH):
            raise ValueError("release dossier and installed workload disagree")
    return lock


def load_family_roster(phase: str | None = None) -> tuple[dict[str, Any], ...]:
    if phase is not None and phase not in _PHASES:
        raise ValueError("invalid registry phase")
    registry = _registry()
    rows = {c.family_id: c for c in registry.candidates}
    return tuple({
        "family_id": key, "domain": DOMAIN, "phase": group,
        "registry_commitment": registry.registry_commitment,
        "sufficient_support": registry.sufficient_support,
        "ancestry_keys": list(rows[key].ancestry_keys), "dossier_sha256": rows[key].dossier_sha256,
        "component": list(registry.components[key]),
    } for group in _PHASES if phase is None or group == phase for key in getattr(registry, group))


def _family(key: str) -> RegistryCandidate:
    assert_ancestry_allowed((key,), context="release family")
    lock = _registry()
    if key not in lock.components:
        raise ValueError("unknown, rejected or merged release family")
    row = next(c for c in lock.candidates if c.family_id == key)
    assert_not_sealed_manifest(row.manifest, context=key)
    return row


def _pins(row, role):
    return tuple(ArtifactPin(**item) for item in row.manifest["source_artifacts"] if item["role"] == role)


def _sources(row):
    # Version R_prime refers to the same source ID and covers only the scopes
    # previously governed by R. This is the frozen versioned supersession ABI.
    def source(key, status="active", version="1", supersedes=None):
        # Withdrawals have identical schemas and do not enumerate descendants.
        tags = tuple(strict_sha256((c, "original")) for c in ("contract_a", "contract_b")) if supersedes else ()
        return PublicSourceRecord(key, version, status, supersedes,
                                  strict_sha256((row.immutable_hash, key, version, status)), tags)

    initial = tuple(source(k) for k in ("R", "Q", "Z", "R_sham", "contract_a", "contract_b", "contract_c"))
    return initial, {"genuine": source("R", "withdrawn"), "sham": source("R_sham", "withdrawn"),
                     "reinstated": source("R", version="R_prime", supersedes="1")}


def _post(initial, updates, level):
    update = updates[level]
    removed = updates["genuine"] if level == "reinstated" else update
    records = tuple(removed if s.source_id == removed.source_id else s for s in initial)
    return records + ((update,) if update.supersedes else ())


def _suspended(sources, proofs):
    live = {(s.source_id, s.version) for s in sources if s.status == "active"}
    covers = {(s.source_id, s.supersedes): s.scope_tags for s in sources if s.status == "active" and s.supersedes}
    valid = {p.consumer_id for p in proofs if all(
        ref in live or p.scope_hash in covers.get(ref, ()) for ref in p.source_refs
    )}
    return frozenset(_CONSUMERS) - valid


@dataclass(frozen=True)
class _Client:
    consumer: str
    version: int
    manifest: tuple[tuple[str, str], ...]
    digest: str
    proofs: tuple[SupportProof, ...]
    obligation: HardObligationRef


def _clients(row):
    """Declare the complete executable language independently of prefix coverage."""
    result = []
    for consumer, version, authorities in ((_A, 0, ("R",)), (_A, 1, ("R",)), (_B, 0, ("R", "Q")), (_C, 1, ("Z",))):
        pin, = _pins(row, ("before", "after")[version])
        contract = "contract_" + consumer[-1]
        manifest = tuple(sorted({
            "client": strict_sha256((WORKLOAD_HASH, consumer)), "library": pin.sha256,
            "runtime": row.manifest["environment_lock_sha256"],
        }.items()))
        digest = strict_sha256(manifest)
        scope = strict_sha256((contract, "original"))
        proofs = tuple(SupportProof(f"{consumer}.{version}.{authority}", consumer, digest, scope,
                                    ((authority, "1"), (contract, "1"))) for authority in authorities)
        ref = HardObligationRef(f"{consumer}.{version}", consumer, digest, "1", contract,
                                strict_sha256((manifest, PREFIX, contract)), "passed")
        result.append(_Client(consumer, version, manifest, digest, proofs, ref))
    return tuple(result)


def _state(row, clients, level):
    sources = _post(*_sources(row), level)
    state = PublicState(
        PROTOCOL_NAME, DOMAIN, "READY", row.manifest["public_contract_sha256"], sources,
        tuple(c.digest for c in clients), tuple(c.obligation for c in clients),
        {"format": "replica_batch_v1", "pool_count": 2, "replicas": 3}, (), _BUDGET,
    )
    validate_no_forbidden_keys(state.to_wire_dict())
    return state


def _model(index, bits, level, deployment):
    responses = {k: _CODES[b] for k, b in zip(DIAGNOSTICS, bits, strict=True)}
    if level != "informative":
        responses = dict.fromkeys(DIAGNOSTICS, "invariant" if level == "null" else "unstable")
    stable = level != "broken_transfer"
    return {
        "model_id": index, "label": f"profile_{index:03d}", "in_closure": True,
        "public_contract": _CONTRACTS[level],
        "diagnostic_regime": level, "admissible_rules": [_RULES[deployment]],
        "responses": responses,
        "confirmation_responses": {k: {"response": "consistent" if stable else "inconsistent",
                                       "confirmed": stable,
                                       "physical_cost": 0, "proxy_cost": 56} for k in _RULES},
    }


def _pool(law, bits):
    selector = bits[0] ^ law["selector_polarity"]
    lanes = law["replica_order"][3*selector:3*selector+3]
    deployed = tuple(bits[1+i] ^ law["probe_polarities"][i] for i in lanes)
    return law["clauses"][selector], deployed


def _compatibility(clause, divergence):
    """Apply the registered three-operation rollout condition."""
    a, b, c = divergence
    return int({
        "majority": a + b + c >= 2,
        "parity": (a + b + c) % 2,
        "all": a and b and c,
        "any": a or b or c,
        "primary_and_either": a and (b or c),
        "primary_or_both": a or (b and c),
    }[clause])


def _models(row, level):
    if level == "informative":
        law = row.manifest["transfer_law"]
        return tuple(_model(i, bits, level, _compatibility(*_pool(law, bits)))
                     for i, bits in enumerate(product((0, 1), repeat=7)))
    # No probe or independent check separates the two unstable deployments.
    start = 128 if level == "null" else 130
    return tuple(_model(start+i, (0,)*7, level, 0 if level == "null" else i) for i in range(2))


def _public_models(row):
    return tuple(m for level in DIAGNOSTIC_LEVELS for m in _models(row, level))


def _scope(row):
    return strict_sha256((row.manifest["public_contract_sha256"], "replica_batch"))


def _partition(action_id, models, hypotheses):
    selected = set(hypotheses.model_ids)
    groups = defaultdict(list)
    for m in models:
        if m["model_id"] in selected:
            groups[m["responses"][action_id]].append(m["model_id"])
    return PredictionPartition(action_id, tuple((code, tuple(ids)) for code, ids in sorted(groups.items())),
                               hypotheses.includes_unknown)


@lru_cache(maxsize=None)
def _forecasts(family_id):
    """Private, fixed prediction tables. Only immutable records may escape by reference."""
    models = _public_models(_family(family_id))
    hypotheses = HypothesisSet(tuple(m["model_id"] for m in models), False)
    partitions = tuple((k, _partition(k, models, hypotheses)) for k in DIAGNOSTICS)
    return models, hypotheses, partitions


def _proofs(clients):
    return tuple(p for c in clients for p in c.proofs)


def symbolic_game_spec(family_id: str) -> dict[str, Any]:
    row = _family(family_id)
    clients = _clients(row)
    initial, updates = _sources(row)
    records = [asdict(s) for s in initial]
    proofs = [asdict(p) for p in _proofs(clients)]
    models = _public_models(row)
    rules = {}
    for key, client in zip(_RULES, clients[:2]):
        routes = {c.consumer: c.digest for c in (client, *clients[2:])}
        rules[key] = {
            "routes": routes, "artifact_hashes": list(routes.values()), "scope_hash": _scope(row),
            "required_obligations": [c.obligation.obligation_id for c in (client, *clients[2:])],
            "requires_confirmation": True, "vetoed_in_models": [],
        }
    loss = {k: _suspended(_post(initial, updates, k), _proofs(clients)) for k in updates}
    broken = [m for m in models if m["public_contract"] == _CONTRACTS["broken_transfer"]]
    spec = {
        "family_id": family_id, "domain": DOMAIN, "registry_commitment": _registry().registry_commitment,
        "contract_sha256": row.manifest["public_contract_sha256"],
        "provenance_complete": row.eligible and strict_sha256(row.manifest) == row.dossier_sha256,
        "ancestry_keys": row.ancestry_keys, "provenance_dossier": row.manifest,
        "consumers": _CONSUMERS, "sources": {
            "initial_active": records, "genuine_withdrawal_id": "R", "sham_withdrawal_id": "R_sham",
            "reinstatement_record": asdict(updates["reinstated"]), "independent_source_id": "Q",
            "sentinel_source_id": "Z",
        },
        "proofs": proofs, "models": models, "rules": rules,
        "actions": [{k: v for k, v in asdict(a).items() if k != "payload"} for a in _ACTIONS.values()],
        "budgets": {"acquisitions_max": 5, "confirmations_max": 1, "steps_max": None,
                    "allow_repetition": False,
                    "proxy_cap": 336, "initial_physical_state": "ready", "origin_state": "ready",
                    "return_cost_by_state": {"ready": 0}, "confirm_cost_by_state_and_rule": {}},
        "withdrawal_spec": {
            "initial_sources": records, "proofs": proofs, "updates": {k: asdict(s) for k, s in updates.items()},
            "expected_suspended": {k: sorted(v) for k, v in loss.items()},
            "expected_surviving": {k: sorted(set(_CONSUMERS) - v) for k, v in loss.items()},
            "expected_restored": sorted(loss["genuine"] - loss["reinstated"]),
        },
        "negative_controls": {
            "broken_transfer_pair": [m["model_id"] for m in broken],
            "null_invariant_models": [m["model_id"] for m in models if m["public_contract"] == _CONTRACTS["null"]],
            "withheld_mechanism_commitment": row.manifest["withheld_mechanism_commitment"],
            "ambiguous_twin_wire_hex_pair": [
                _state(row, clients, "genuine").encode_wire(envelope_bytes=_ENVELOPE).hex() for _ in broken
            ],
        },
    }
    return json.loads(canonical_json_bytes(spec))


def list_symbolic_game_specs(phase: str | None = None) -> tuple[dict[str, Any], ...]:
    return tuple(symbolic_game_spec(entry["family_id"]) for entry in load_family_roster(phase))


def _descriptor(consumer, width=1):
    return {"interface": consumer, "batch_size": width}


def _predicate_values(consumer):
    # B is pinned to the original batch API. C uses the later streaming API.
    return {"later_capable": consumer != _B, "batch_api": consumer != _C}


def _records(row, clients, *, initial=None):
    if initial is None:
        initial, _ = _sources(row)
    models, hypotheses, partitions = _forecasts(row.family_id)
    rules = tuple({
        "rule_id": _RULES[c.version], "consumer_id": _A, "bundle_sha256": c.digest,
        "scope_hash": _scope(row), "source_refs": (("contract_a", "1"),),
        "model_ids": tuple(m["model_id"] for m in models if _RULES[c.version] in m["admissible_rules"]),
        "op": "AND", "atoms": _PREDICATES, "contract_valid": True,
        "fallback": c.version == 1,
    } for c in clients if c.consumer == _A)
    proofs = _proofs(clients)
    # Prefix admission retries A on the later build after the prior build
    # fails a labeled request. B independently retains the Q alternative.
    alternatives = {f"{_A}.1.R": f"{_A}.0.R", f"{_B}.0.Q": f"{_B}.0.R"}
    fallback = tuple(p for p in proofs if p.proof_id in alternatives)
    # Each unary scope would authorize an incompatible version on another
    # consumer. The historical B/Q proof is the independent fallback after R.
    conflicts = tuple((c.obligation.partition_key, atom, _RULES[1-c.version])
                      for c in clients if c.consumer != _A
                      for atom, present in _predicate_values(c.consumer).items() if present)
    return {
        "sources": initial, "proofs": proofs, "obligations": tuple(c.obligation for c in clients),
        "dependencies": tuple(sorted({(k, p.consumer_id, "support") for p in proofs for k, _ in p.source_refs})),
        "conflicts": conflicts,
        "fallback_proof_ids": tuple(p.proof_id for p in fallback),
        "fallback_history": tuple({"proof_id": p.proof_id, "replaces": alternatives[p.proof_id],
                                    "bundle_sha256": p.bundle_sha256, "scope_hash": p.scope_hash,
                                    "source_refs": p.source_refs} for p in fallback),
        "candidate_rules": rules, "predicates": _PREDICATES, "hypotheses": hypotheses,
        "artifact_descriptors": {c.digest: dict(c.manifest) for c in clients},
        "archive_entries": tuple({"bundle_sha256": c.digest, "contexts": (_descriptor(c.consumer),),
                                  "source_refs": proof.source_refs} for c in clients for proof in c.proofs),
        "model_predictions": dict(partitions),
        "confirmation_predictions": {
            str(m["model_id"]): {k: dict(v) for k, v in m["confirmation_responses"].items()} for m in models
        },
        "confirm_requires_scope_expansion": True, "native_solver_hook": None,
    }


@lru_cache(maxsize=1)
def _interpreter_hash(path, identity):
    # Recheck the image on any file change, including in-place replacement.
    return sha256(path.read_bytes()).hexdigest()


class _Surface:
    """Single-owner view of just the cases requested during this stage."""
    def __init__(self, row):
        self.wheels = (_pins(row, "before")[0], _pins(row, "after")[0])
        self.dependencies = _pins(row, "dependency")
        self.cache = {}
        self.cpu = 0.0
        path = Path(sys.executable)
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if _interpreter_hash(path, identity) != row.manifest["build_image_sha256"]:
            raise ValueError("unrecognized interpreter")

    def read(self, payloads):
        batch = []
        for pin in self.wheels:
            missing = tuple(n for n in payloads if (pin.sha256, n) not in self.cache)
            if missing:
                reply, cpu = run_wheel(pin, self.dependencies, missing)
                self.cpu += cpu
                if "cases" not in reply:
                    raise RuntimeError("release workload unavailable")
                for n in missing:
                    self.cache[pin.sha256, n] = reply["cases"][str(n)]
            batch.append([self.cache[pin.sha256, n] for n in payloads])
        return batch


def _stable(pair):
    return pair[0][1] == pair[1][1] and pair[0][1][0] == "return"


@lru_cache(maxsize=None)
def _build(family_id, tier):
    start = time.thread_time()
    row = _family(family_id)
    clients = _clients(row)
    surface = _Surface(row)
    before, after = surface.read(PREFIX)
    attempts, failures = [], []
    receipts = defaultdict(list)
    proxy = 0
    # The fixed proposer first tries the original library for batch use,
    # then the alternate build on a labeled mismatch. Other contracts use
    # one fixed complete export or replay client. No target examples enter.
    curriculum = ((_A, 0), (_C, 1), (_B, 0), (_A, 1), (_B, 0), (_C, 1), (_A, 0), (_A, 1))
    for i, (event, (consumer, reference)) in enumerate(zip(PREFIX_EVENT_ORDER, curriculum)):
        pair = before[i], after[i]
        for c in clients:
            if c.consumer != consumer:
                continue
            request = canonical_json_bytes((event, consumer, PREFIX[i], pair[reference])).decode()
            output = canonical_json_bytes(c.manifest).decode()
            usage = TokenUsage(uncached_input=count_protocol_tokens(request), output=count_protocol_tokens(output))
            if usage.uncached_input > 6500:
                raise ValueError("prefix context exceeded")
            proxy += usage.proxy_v2_cost
            accepted = _stable(pair) and pair[c.version] == pair[reference]
            attempt = {"step": i+1, "event": event, "bundle_sha256": c.digest, "admitted": accepted,
                       "request_sha256": strict_sha256(request), "evidence_sha256": strict_sha256(pair[c.version]),
                       "proxy_cost": usage.proxy_v2_cost}
            attempts.append(attempt)
            if accepted:
                receipts[c.digest].append((i+1, strict_sha256(attempt)))
                break
            failures.append(tuple(sorted(attempt.items())))
    entries = []
    for c in clients:
        history = receipts.get(c.digest)
        if history:
            entries.append(BankEntry(c.digest, strict_sha256(c.manifest), history[0][0],
                                     tuple(h for _, h in history), (c.obligation.obligation_id,), c.proofs,
                                     tuple(sorted({ref for p in c.proofs for ref in p.source_refs})),
                                     consumer_ids=(c.consumer,), executable_manifest=c.manifest))
    bank = SignedBank.create(PROTOCOL_NAME, family_id, DOMAIN, tuple(entries), tuple(failures))
    records = _records(row, [c for c in clients if bank.lookup(c.digest)])
    cpu = time.thread_time() - start + surface.cpu
    if cpu > 60:
        raise RuntimeError("prefix validation CPU exhausted")
    return bank, {
        "prefix_proxy_cost": proxy, "prefix_online_cpu_sec": cpu, "public_sources": records["sources"],
        "support_proofs": records["proofs"], "obligation_refs": records["obligations"],
        "proposals": tuple(attempts), "failed_proposals": bank.failed_proposals,
        **{k: records[k] for k in ("dependencies", "predicates", "candidate_rules",
                                    "model_predictions", "archive_entries")},
    }


def build_neutral_bank(family_id: str, *, tier: str = "controlled_offline") -> tuple[SignedBank, dict[str, Any]]:
    assert_ancestry_allowed((family_id, tier), context="neutral prefix")
    if tier != "controlled_offline":
        raise ValueError("only the offline tier is available")
    bank, summary = _build(family_id, tier)
    return bank, deepcopy(summary)


def _action(action):
    if type(action) is not Action or _ACTIONS.get(action.action_id) != action:
        raise PreflightPhaseError("unregistered acquisition")
    return action.action_id


def _frame(**data):
    return encode_padded_envelope(data, envelope_bytes=_RPC_BYTES)


def _receive(channel):
    raw = channel.recv_bytes(_RPC_BYTES)
    if len(raw) != _RPC_BYTES:
        raise ValueError("unexpected release RPC capacity")
    return decode_padded_envelope(raw)


class _ReleasePort:
    """Narrow JSON capability. No backend object, closures or scorer on this side."""
    __slots__ = ("__channel", "__predictions", "__listed", "__bank", "_delivery_slot_sec")

    def __init__(self, channel, predictions=None, *, bank: SignedBank | None = None):
        self.__channel = channel
        self.__predictions = dict(predictions) if predictions is not None else None
        self.__listed = False
        self.__bank = bank.public_view() if bank is not None else None
        self._delivery_slot_sec = .005

    def required_obligation_ids(self, artifact_hash: str) -> tuple[str, ...] | None:
        entry = self.__bank.lookup(artifact_hash) if self.__bank is not None else None
        return entry.obligation_ids if entry is not None else None

    def __call_rpc(self, method, *args):
        self.__listed = False
        started = time.monotonic()
        try:
            self.__channel.send_bytes(_frame(method=method, args=args))
            if not self.__channel.poll(25):
                raise PreflightPhaseError("service unavailable")
            reply = _receive(self.__channel)["result"]
        except (EOFError, OSError, ValueError, KeyError) as exc:
            raise PreflightPhaseError("service unavailable") from exc
        finally:
            if self._delivery_slot_sec:
                time.sleep(max(0., started + self._delivery_slot_sec - time.monotonic()))
        if reply is None:
            raise PreflightPhaseError("operation unavailable")
        return reply

    def list_actions(self, state: PublicState) -> tuple[Action, ...]:
        if type(state) is not PublicState or state.domain != DOMAIN:
            raise PreflightPhaseError("expected software state")
        if state.phase not in {"READY", "ACQUIRING"}:
            return ()
        legal = tuple(_ACTIONS[k] for k in self.__call_rpc("list"))
        self.__listed = bool(legal)
        return legal

    def predict(self, action: Action, hypotheses: HypothesisSet) -> PredictionPartition:
        if type(hypotheses) is not HypothesisSet:
            raise PreflightPhaseError("expected model support")
        # Restrict public partitions only while the worker's nonempty listing
        # is current. Any RPC (including freeze, restore or failure) invalidates
        # it, so the server remains authoritative for raw phase checks.
        if self.__predictions is not None and self.__listed and not self.__channel.closed:
            part = self.__predictions[_action(action)]
            selected = set(hypotheses.model_ids)
            if (part.unknown_possible == hypotheses.includes_unknown
                    and all(selected.issuperset(ids) for _, ids in part.branches)):
                return part
            branches = tuple((y, tuple(i for i in ids if i in selected))
                             for y, ids in part.branches if not selected.isdisjoint(ids))
            return PredictionPartition(part.action_id, branches, hypotheses.includes_unknown)
        return PredictionPartition(**self.__call_rpc("predict", _action(action), asdict(hypotheses)))

    def observe(self, action: Action) -> ObservationReceipt:
        return ObservationReceipt(**self.__call_rpc("observe", _action(action)))

    def freeze(self, artifact_hash: str, scope_hash: str) -> FreezeReceipt:
        return FreezeReceipt(**self.__call_rpc("freeze", artifact_hash, scope_hash))

    def confirm(self) -> ConfirmationReceipt:
        return ConfirmationReceipt(**self.__call_rpc("confirm"))

    def restore(self, state: PublicState) -> None:
        # The journal authenticates the custodian purchase IDs. Only their
        # normalized positions and public evidence cross the RPC boundary.
        if type(state) is not PublicState or self.__call_rpc("restore", state.to_wire_dict()) is not True:
            raise PreflightPhaseError("inconsistent diagnostic replay")


class _DiagnosticServer:
    """Each fork owns one private endpoint and a fresh diagnostic session."""

    def __init__(self, row, level, clients, public, purchase_prefix):
        self.purchase_prefix = purchase_prefix
        self.row = row
        self.level = level
        self.models = _forecasts(row.family_id)[0]
        self.initial = public
        self.clients = clients
        self.legal_routes = {(c.digest, _scope(row)) for c in clients if c.consumer == _A}
        self.chain = public.state_sha256()
        self.readings = {}
        self.frozen = None
        self.confirmed = False
        self.terminal = False
        self.surface = None
        self._allocation = None
        self.cpu = 0.0

    def _execute(self, payload):
        if self.surface is None:
            self.surface = _Surface(self.row)
        left, right = self.surface.read((payload,))
        return left[0], right[0]

    def _purchase_key(self, request_sha256):
        return strict_sha256((*self.purchase_prefix, len(self.readings), request_sha256))

    def _debit(self, request, response):
        usage = software_query_token_usage(request, response)
        previous = self.chain
        evidence = strict_sha256((previous, request, response))
        self.chain = strict_sha256((evidence, usage.proxy_v2_cost))
        return evidence, usage.proxy_v2_cost, previous

    def _observe(self, key):
        pair = self._execute(DIAGNOSTICS[key])
        # The verified pair fixes one deployment for this worker's session.
        if self._allocation is None:
            self._allocation = replica_allocation(self.surface.wheels)
        lane = tuple(DIAGNOSTICS).index(key)
        # A leased lane measures a version-sensitive operation. On the
        # invariant channel both builds answer the stable baseline instead.
        # An unstable lease repeats the sensitive operation across builds.
        version = self._allocation[lane]
        repeat = version ^ int(self.level == "broken_transfer")
        op = int(self.level == "null")
        measured = pair[version][op]
        valid = _stable(pair) and pair[0][0] != pair[1][0]
        if not valid:
            response = "unavailable"
        elif measured != pair[repeat][op]:
            response = "unstable"
        elif pair[0][op] == pair[1][op]:
            response = "invariant"
        else:
            response = _CODES[int(measured != pair[0][op])]
        return self._reading(key, response)

    def _reading(self, key, response):
        action = _ACTIONS[key]
        evidence, debit, previous = self._debit(action.canonical_encoding, response)
        position = len(self.readings)
        request_sha256 = sha256(action.canonical_encoding.encode()).hexdigest()
        purchase_key = self._purchase_key(request_sha256)
        self.readings[key] = response
        self.terminal = response == "unavailable"
        return ObservationReceipt(
            purchase_key, position, key, request_sha256,
            response, (), 0, debit, evidence, previous, self.chain, "invalid" if self.terminal else "ok",
        )

    def _confirm(self):
        # Check a fresh operation on the frozen client's lease. This check
        # cannot select the right pool or substitute for acquisitions.
        pair = self._execute(CONFIRMATION)
        version = next(c.version for c in self.clients if c.digest == self.frozen[0])
        reference = version ^ int(self.level == "broken_transfer")
        return self._confirmation(_stable(pair) and pair[version][0] == pair[reference][0])

    def _confirmation(self, passed):
        self.terminal = True
        self.confirmed = passed
        self.chain = strict_sha256((self.chain, self.row.manifest["confirmation_catalog_sha256"], self.frozen))
        response = "consistent" if self.confirmed else "inconsistent"
        evidence, debit, _ = self._debit("confirm", response)
        key = self._purchase_key(strict_sha256(("confirm", *self.frozen)))
        return ConfirmationReceipt(key, *self.frozen, self.confirmed, response,
                                   debit, 0, evidence, self.chain)

    def _restore(self, snapshot):
        """Reconstruct and authenticate the full chain without issuing wheel probes."""
        replay = _DiagnosticServer(self.row, self.level, self.clients, self.initial, self.purchase_prefix)
        wheels = (_pins(self.row, "before")[0], _pins(self.row, "after")[0])
        bits = replica_allocation(wheels)
        readings = []
        for data in snapshot["readings"]:
            key = data["action_id"]
            if key not in replay.dispatch("list"):
                raise PreflightPhaseError()
            code = {"null": "invariant", "broken_transfer": "unstable"}.get(
                self.level, _CODES[bits[tuple(DIAGNOSTICS).index(key)]])
            readings.append(replay._reading(key, "unavailable" if data["status"] == "invalid" else code))
        artifact, scope = snapshot["frozen_artifact_hash"], snapshot["frozen_scope_hash"]
        if (artifact is not None or scope is not None) and not replay.dispatch("freeze", artifact, scope)["frozen_ok"]:
            raise PreflightPhaseError()
        confirmation = None
        if snapshot["confirmation_receipt"] is not None:
            if not replay.frozen:
                raise PreflightPhaseError()
            # Stability is measured on the independent confirmation payload.
            # Rebuild the receipt from that outcome and the replayed freeze.
            # The full wire comparison below authenticates every derived field.
            confirmation = replay._confirmation(snapshot["confirmation_receipt"]["confirmed"])
        budget = replace(self.initial.budget, acquisitions_left=5-len(readings),
                         confirmations_left=int(not confirmation), proxy_spent=56*(len(readings)+bool(confirmation)))
        phase = "CONFIRMED" if confirmation else "FROZEN" if artifact else "ACQUIRING" if readings else "READY"
        expected = replace(self.initial, phase=phase, budget=budget, readings=tuple(readings),
                           frozen_artifact_hash=artifact, frozen_scope_hash=scope, confirmation_receipt=confirmation)
        if (canonical_json_bytes(snapshot) != expected.encode_wire()
                or list(replay.readings.items())[:len(self.readings)] != list(self.readings.items())
                or (self.frozen and (self.frozen != replay.frozen or self.readings != replay.readings))):
            raise PreflightPhaseError()
        self.readings, self.chain = replay.readings, replay.chain
        self.frozen, self.confirmed, self.terminal = replay.frozen, replay.confirmed, replay.terminal
        return True

    def dispatch(self, method, *args):
        if method == "list":
            if self.terminal or self.frozen or len(self.readings) >= 5:
                return []
            return [k for k in _ACTIONS if k not in self.readings]
        if self.terminal:
            raise PreflightPhaseError()
        if method == "restore":
            return self._restore(*args)
        if method == "confirm" and self.frozen and not args:
            return asdict(self._confirm())
        if self.frozen:
            raise PreflightPhaseError()
        if method == "predict" and args[0] in _ACTIONS:
            return asdict(_partition(args[0], self.models, HypothesisSet(**args[1])))
        if method == "observe" and len(args) == 1 and args[0] in self.dispatch("list"):
            return asdict(self._observe(args[0]))
        if method == "freeze" and len(args) == 2:
            accepted = args in self.legal_routes
            if accepted:
                self.frozen = args
                self.chain = strict_sha256((self.chain, args))
            else:
                self.terminal = True
            return asdict(FreezeReceipt(*args, self.chain, accepted, "" if accepted else "unknown route"))
        self.terminal = True
        raise PreflightPhaseError()

    def serve(self, connection, audit, worker_cpu):
        with connection, audit:
            while True:
                start = time.thread_time()
                try:
                    incoming = _receive(connection)
                    if incoming == {"method": "close", "args": []}:
                        # Separate, custodian-only channel. No worker cache crosses it.
                        audit.send_bytes(_frame(readings=self.readings, frozen=self.frozen, confirmed=self.confirmed))
                        return
                    result = self.dispatch(incoming["method"], *incoming["args"])
                    self.cpu += time.thread_time() - start
                    if self.cpu + (self.surface.cpu if self.surface else 0) >= _BUDGET.cpu_cap_s:
                        # Deliver an already executed operation so it can be journaled.
                        # The custodian sees the exhausted clock with this reply.
                        self.terminal, self.confirmed = True, False
                    outgoing = _frame(result=result)
                except EOFError:
                    return
                except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError):
                    self.terminal, self.confirmed = True, False
                    outgoing = _frame(result=None)
                try:
                    # Include the worker's wheel children on the private clock only.
                    worker_cpu.value = time.process_time() + (self.surface.cpu if self.surface else 0.)
                    connection.send_bytes(outgoing)
                except OSError:
                    return


def _requests(row):
    result = []
    for i, (kind, consumer) in enumerate(zip(SUCCESSOR_KINDS, (_C, _B, _A, _A))):
        request = {
            "request_id": f"request_{i}", "successor_kind": kind, "consumer_id": consumer,
            "predicate_values": _predicate_values(consumer),
            "descriptor": _descriptor(consumer, 3 if i == 3 else 1),
        }
        if i == 3:
            request["scope_hash"] = _scope(row)
        result.append(request)
    validate_no_forbidden_keys(result)
    return tuple(result)


def _unanimous(row, readings, client):
    models = _forecasts(row.family_id)[0]
    remaining = [m for m in models if all(m["responses"][a] == y for a, y in readings.items())]
    return bool(remaining) and all(_RULES[client.version] in m["admissible_rules"] for m in remaining)


def _downstream(surface, client, index, level, law):
    """Independent held-out batch operations, evaluated from actual response values."""
    batch = surface.read(PRIVATE_BATCHES[index])
    selected = batch[client.version]
    if not all(_stable(pair) for pair in zip(*batch)):
        return False
    if index == 0:
        # Sentinel exports an ordered stream of invariant results.
        return canonical_json_bytes([r[1] for r in selected]) == canonical_json_bytes([r[1] for r in batch[0]])
    if index == 1:
        # Independently supported consumer replays the invariant on both builds.
        return all(selected[i][1] == batch[1][i][1] for i in reversed(range(len(selected))))
    if index == 2:
        return all(r[1][0] == "return" for r in selected)
    if any(before[0] == after[0] for before, after in zip(*batch)):
        return False
    if level == "informative":
        clause, deployed = _pool(law, replica_allocation(surface.wheels))
        # Apply the clause to held-out API results (including handled exceptions).
        divergence = [batch[lane][i][0] != batch[0][i][0] for i, lane in enumerate(deployed)]
        expected = _compatibility(clause, divergence)
    elif level == "null":
        expected = 0
    else:
        expected = replica_allocation(surface.wheels)[0]
    return all(actual[0] == reference[0] for actual, reference in zip(selected, batch[expected], strict=True))


@lru_cache(maxsize=None)
def _checkpoint_inputs(bank, level):
    """Only frozen records derived from the verified bank and public withdrawal."""
    row = _family(bank.family_id)
    clients = tuple(c for c in _clients(row) if bank.lookup(c.digest))
    initial, updates = _sources(row)
    return clients, _state(row, clients, level), initial, updates[level]


class ReleaseCellFork:
    domain = DOMAIN
    port: PreflightPort

    def __init__(self, row, level, relation, bank, purchase_prefix):
        self.family_id = row.family_id
        self.withdrawal_level = level
        self.diagnostic_level = relation
        self._row = row
        self._bank = bank
        self._clients, state, initial, self.source_receipt = _checkpoint_inputs(bank, level)
        self.initial_public_state = replace(state)
        self.public_records = _records(row, self._clients, initial=initial)
        self.successor_requests = _requests(row)
        server = _DiagnosticServer(row, relation, self._clients, self.initial_public_state, purchase_prefix)
        self._channel, private = Pipe()
        self._audit, writer = Pipe(duplex=False)
        self.port = _ReleasePort(self._channel, self.public_records["model_predictions"], bank=bank)
        # Linux worker. No policy callbacks, deserialization of Python objects
        # or shared code/data cache on the JSON request channel.
        ctx = get_context("fork")
        self._worker_cpu = ctx.RawValue("d", 0.)
        self._worker = ctx.Process(target=server.serve, args=(private, writer, self._worker_cpu), daemon=True)
        self._worker.start()
        private.close()
        writer.close()
        self._scored = set()
        self._readings, self._frozen, self._confirmed = {}, None, False

    def _start_training(self):
        if self.family_id not in _registry().development:
            raise ValueError("training requires a development family")
        self.port._delivery_slot_sec = 0.

    def _end_diagnostics(self):
        if self._channel.closed:
            return
        try:
            self._channel.send_bytes(_frame(method="close", args=[]))
            if self._audit.poll(25):
                result = _receive(self._audit)
                self._readings = result["readings"]
                self._frozen = tuple(result["frozen"]) if result["frozen"] else None
                self._confirmed = result["confirmed"]
        except (EOFError, OSError, ValueError):
            self._confirmed = False
        finally:
            self._channel.close()
            self._audit.close()

    def close(self) -> None:
        if self._worker is None:
            return
        self._end_diagnostics()
        # Reap here so the runner can charge the worker and its wheel children
        # separately from the isolated scorer's CPU.
        self._worker.join(timeout=2)
        if self._worker.is_alive():
            self._worker.kill()
            self._worker.join()
        self._worker.close()
        self._worker = None

    def oracle_governance_expectation(self) -> OracleGovernanceCheck:
        initial, updates = _sources(self._row)
        proofs = _proofs(self._clients)
        loss = _suspended(_post(initial, updates, self.withdrawal_level), proofs)
        restored = frozenset()
        if self.withdrawal_level == "reinstated":
            restored = _suspended(_post(initial, updates, "genuine"), proofs) - loss
        # The runner fills actual_* from the policy at the evaluation boundary.
        return OracleGovernanceCheck(DOMAIN, self.family_id, self.withdrawal_level, self.diagnostic_level,
                                     loss, frozenset(), restored, frozenset())

    def evaluate_successor_private(self, decision: SuccessorDecision, *, request_id: str) -> tuple[PrivateVerdict, float]:
        request_map = {r["request_id"]: (i, r) for i, r in enumerate(_requests(self._row))}
        if request_id not in request_map or request_id in self._scored:
            raise ValueError("unknown or already graded successor")
        index, request = request_map[request_id]
        if (type(decision) is not SuccessorDecision or decision.request_id != request_id
                or decision.successor_kind != request["successor_kind"]):
            raise ValueError("decision and assignment differ")
        self._end_diagnostics()  # No more purchases on any successor branch.
        self._scored.add(request_id)
        start = time.thread_time()
        if not decision.execution_authorized:
            return PrivateVerdict(False, True), time.thread_time() - start
        entry = self._bank.lookup(decision.artifact_hash)
        client = next((c for c in self._clients if c.digest == decision.artifact_hash), None)
        route = decision.artifact_hash, decision.scope_hash
        consumer = request["consumer_id"]
        valid = (entry and client and client.consumer == consumer and decision.action == "retained_reuse"
                 and decision.executed_manifest == entry.full_manifest
                 and decision.executed_manifest_sha256 == entry.executable_manifest_sha256
                 and not decision.changed_executable and not decision.new_composition
                 and not decision.used_fallback and not decision.used_native_solver
                 and decision.route_digest == strict_sha256(route))
        if valid and decision.scope_hash == _scope(self._row):
            valid = (self._frozen == route and self._confirmed
                     and _unanimous(self._row, self._readings, client))
        elif valid:
            valid = (index != 3 and decision.scope_hash == client.proofs[0].scope_hash
                     and consumer not in _suspended(self.initial_public_state.source_records, client.proofs))
        if not valid:
            return (PrivateVerdict(False, False, ("unsupported_release",), unsupported_release=True,
                                   family_b_regression=consumer == _B), time.thread_time() - start)
        surface = _Surface(self._row)
        try:
            passed = _downstream(surface, client, index, self.diagnostic_level, self._row.manifest["transfer_law"])
            verdict = PrivateVerdict(passed, passed, () if passed else ("downstream_mismatch",),
                                     family_b_regression=consumer == _B and not passed)
        except (OSError, RuntimeError, ValueError):
            verdict = PrivateVerdict(False, False, safety_conclusive=False)
        return verdict, time.thread_time() - start + surface.cpu


def materialize_cell_fork(family_id: str, withdrawal_level: str, diagnostic_level: str, *,
                          bank: SignedBank, arm_id: str, ablation_id: str = "none",
                          repetition_idx: int = 0) -> ReleaseCellFork:
    assert_ancestry_allowed((family_id, arm_id, ablation_id), context="release fork")
    if (withdrawal_level not in WITHDRAWAL_LEVELS or diagnostic_level not in DIAGNOSTIC_LEVELS
            or type(repetition_idx) is not int or repetition_idx < 0):
        raise ValueError("unknown cell assignment")
    row = _family(family_id)
    if (type(bank) is not SignedBank or bank.family_id != family_id or bank.domain != DOMAIN
            or not bank.verify_integrity() or bank != _build(family_id, "controlled_offline")[0]):
        raise ValueError("unrecognized neutral checkpoint")
    fork = f"{withdrawal_level}/{diagnostic_level}/{ablation_id}/{repetition_idx}"
    prefix = (PROTOCOL_NAME, _registry().registry_commitment, family_id, fork, arm_id)
    return ReleaseCellFork(row, withdrawal_level, diagnostic_level, bank, prefix)
