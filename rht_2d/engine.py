"""Receipt-backed online arbitration. Only committed decisions may be replayed."""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from hashlib import sha256
import json
import pickle
import threading
from itertools import combinations, permutations
from math import comb, isfinite, perm
from typing import Any, Iterator
from uuid import uuid4

from .applicability import (
    ApplicabilityLedger, ReuseOffer, active_refs_from_row, evaluate_applicability_gate,
    public_structural_signature, replica_certified_from_row,
)
from .arenas.base import ArenaSemantics, BudgetedReplicaBase, SetArenaSemantics
from .blanket import BayesianDiagnosisEngine, BlanketSets, RevisionBlanket2D
from .contracts import (
    AmortizationReceipt,
    Artifact, ArtifactKey, CalCertificate, ClaimContract, ClaimKind, ControlObservation, CounterexampleRecord,
    DecisionEvidence, DecisionLoss, DecisionProof, DecodeCommitment, DecoderCandidate,
    EpisodeOutcome, EpisodePublicView, EvidenceRef, EvidenceStatus, ExecutionReceipt, ExecutionScope, GuardClause,
    InteractiveArena, KleeneGuard, KleeneValue, LocalBinding, NegativeBridgeKey, ObservationMap, PassiveCandidate,
    PassiveFailureKey, PassiveRecovery, PendingInquiryUpgrade, PermissionTier, ProbeResult,
    ReplicaSandbox, ScaleMap, ShadowRepresentationCandidate, WithdrawalReceipt, canonical_sha256,
)
from .credit import (
    AssetLedgerEntry, CreditLedger2D, InquiryOptionRecord, classify_horizontal_failure,
    compute_paired_advantage, external_window_payoff,
)
from .economics import CostAwareController, OptionKey
from .health import ArtifactHealthRegistry
from .invention import (
    ArbitrationOption, DistinguishingSuffixCompiler, arbitrate, compute_decision_regret,
    compute_minimax_decision_regret,
)
from .llm import CodexCLIProposer, LLMProposer, MalformedProposal, PromptTooLarge, ScriptedProposer, _compact_bundle
from .sandbox import ReceiptLedger, SafeCodeSandbox, probe_trial_limit
from .state import EpistemicNode, UnifiedEventGraph, representation_scope, score_consistent
from .wormholes import DiagonalInquiryTemplate, HorizontalBridge, VerticalLens, support_class


CORE_MODES = ("flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full")
MODES = (*CORE_MODES, "flat_strong")
_GUIDANCE = PermissionTier.LOCAL_SOLVER_GUIDANCE
_TRIAL = PermissionTier.BOUNDED_TRIAL
_CONDITIONAL = "conditional_selector"
_PASSIVE_HEDGE = "Passive hedge"
_ChannelKey = tuple[str, str, int, str, str]
_CalibrationKey = tuple[_ChannelKey, tuple[int, float]]
_DecoderKey = tuple[_CalibrationKey, str, str]


def _semantic_code_digest(code: str) -> str:
    """Ignore formatting and comments while preserving literal contents."""
    try:
        source = ast.dump(ast.parse(code.strip()))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        source = "\n".join(line.strip() for line in code.splitlines() if line.strip())
    return canonical_sha256(source)


def _separates(guard: KleeneGuard, history: list[dict], current: dict) -> bool:
    try:
        return (guard.evaluate(current) == KleeneValue.FALSE
                and all(guard.evaluate(features) == KleeneValue.TRUE for features in history))
    except (TypeError, ValueError, OverflowError):
        return False


def _synthesize_limiting_guard(history_features: list[dict], current_features: dict) -> KleeneGuard | None:
    """Prefer a shared value or supported numeric bound to excluding one new value."""
    if not history_features:
        return None
    metadata = {"episode_id", "step_index", "family_tag", "representation", "public_schema_digest"}
    for key in sorted(current_features.keys() - metadata):
        current = current_features[key]
        prior = [features.get(key) for features in history_features]
        values = [current, *prior]
        if not all(isinstance(v, (str, int)) or (isinstance(v, float) and isfinite(v)) for v in values):
            continue
        candidates = [("==", prior[0])]
        if all(type(v) in (int, float) for v in values):
            candidates.extend([("<=", max(prior)), (">=", min(prior))])
        candidates.append(("!=", current))
        for op, value in candidates:
            guard = KleeneGuard([GuardClause(key, op, value)])
            if _separates(guard, history_features, current_features):
                return guard
    return None


class _InspectionComplete(Exception):
    """Stop a disposable lookup before executing a program or buying synthesis."""


class _IncompatibleUpgrade(Exception):
    """The speculative probe output could not be consumed by the incumbent."""


class _Abstain(Exception):
    """A bounded inquiry could not authorize a decision."""


class _RetryableProbe(_Abstain):
    """A probe may be repaired if the next trial is affordable."""

    def __init__(self, reason: str, *, unresolved=False):
        super().__init__(reason)
        self.unresolved = unresolved


class _SealedReplica(ReplicaSandbox):
    """A checker may still interpret the canary payload, with no arena handle."""

    remaining_budget = spent_cost = 0.0

    def _deny(self, *args, **kwargs):
        raise PermissionError("Replica I/O sealed after negative bridge")

    read_channel = step_batch = step_action = inspect_state = reset = _deny


def _remember(history: dict, key, value=None, limit: int = 128) -> None:
    """Preserve recent semantic keys across interleaved evidence states."""
    history.pop(key, None)
    history[key] = value
    if len(history) > limit:
        del history[next(iter(history))]


def _measurements(semantics: ArenaSemantics, replica) -> dict[tuple[str, ...], float]:
    """Reconstruct committed words even when receipts only report incremental steps."""
    measured = {}
    selected = ()
    for entry in replica.inspect_state().get("history", ()):
        if entry.get("ok") is not True:
            continue
        if entry["method"] == "reset":
            selected = ()
        elif entry["method"] == "step_batch":
            payload = entry["payload"]
            if "selected_actions" in payload:
                selected = tuple(payload["selected_actions"])
            else:
                selected += tuple(entry["args"])
            if "utility" in payload and payload.get("committed", True):
                measured[semantics.action_key(selected)] = payload["utility"]
    return measured


@dataclass
class _Acquisition:
    """Budget for incidental experiments in a single calibration scope."""
    controls_left: int = 2
    attempts_left: int = 4
    fitted_probe_digest: str = ""


@dataclass
class _Method:
    programs: dict
    predicate: EpistemicNode
    probe: EpistemicNode | None = None
    suffix: tuple = ()
    probe_error: str = ""
    failed_probe_code: str = ""  # Diagnostic only, never a runnable program.
    acquisition: _Acquisition = field(default_factory=_Acquisition)
    transferred: bool = False
    template_id: str = ""
    defer_calibration: bool = False

    @property
    def optional_calibrations_left(self) -> int:
        return self.acquisition.controls_left

    @property
    def optional_calibration_attempts(self) -> int:
        return self.acquisition.attempts_left

    def can_calibrate(self, w: _Window, certificate: CalCertificate) -> bool:
        return (self.optional_calibrations_left > 0 and self.optional_calibration_attempts > 0
                and (not self.defer_calibration or self.probe is not None)
                and not certificate.ready and certificate.status != "DORMANT"
                and certificate.decoder_digest != self.acquisition.fitted_probe_digest
                and bool(w.semantics.channel_ids(w.view))
                and "read_channel" in self.programs.get("probe_code", ""))


_Failure = tuple[EpistemicNode, ExecutionReceipt, BlanketSets]


@dataclass
class _Case:
    episode_id: str
    law: str
    features: dict
    probes: dict
    production: ExecutionReceipt
    passive_digest: str
    arena: InteractiveArena  # Historical replays remain bound to their original world across forks.
    view: EpisodePublicView
    fresh_control: bool = False
    trial_key: tuple = ()


@dataclass
class _FlatTrial:
    retrieved: list[dict]
    source: dict | None = None
    programs: dict = field(default_factory=dict)
    repair: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    conditional: bool = False
    cached_trial: bool = False


@dataclass
class _Window:
    view: EpisodePublicView
    public: dict
    features: dict
    row: dict
    semantics: ArenaSemantics = field(default_factory=SetArenaSemantics)
    probes: dict = field(default_factory=dict)
    prior_observations: list[dict] = field(default_factory=list)
    observation_receipts: list[str] = field(default_factory=list)
    seen_by_solve: dict[str, tuple[str, ...]] = field(default_factory=dict)
    evidence: DecisionEvidence | None = None
    producing_claim_id: str = ""
    origin_event: str = ""
    origin_step: int = 0
    ancestor_receipts: tuple[str, ...] = ()
    proposed_probes: dict[str, str] = field(default_factory=dict)
    provisional_probes: set[str] = field(default_factory=set)
    upgrade: PendingInquiryUpgrade | None = None
    incumbent: _Method | None = None
    previous_probe_code: str = ""
    demoted_probe: str = ""
    receipt: ExecutionReceipt | None = None
    trust: EpistemicNode | None = None
    method: _Method | None = None
    flat: _FlatTrial | None = None
    failure: _Failure | None = None
    recovery: PassiveRecovery | None = None
    replica_sealed: bool = False
    confirmed: dict[str, bool] | None = None
    channel_reads: list[tuple[str, int, str]] = field(default_factory=list)
    decode_commitment: DecodeCommitment | None = None
    decode_context: dict | None = None
    decode_start: tuple[float, float] = (0.0, 0.0)
    frozen: bool = False
    target_probe: bool = False
    historical_control: bool = False
    template_id: str = ""
    build_cost: float = 0.0
    opening: bool = False
    invent_attempts: int = 0
    attempted_inquiries: set[str] = field(default_factory=set)
    last_invent_evidence_digest: str = ""
    attempts: list[tuple[OptionKey, str, float, str]] = field(default_factory=list)
    baseline_passed: bool | None = None
    inspect_only: bool = False
    law_ce_scope: str | None = None
    mixed_bridge_ce_enforced: bool = False
    transferred_package: dict | None = None
    trial_cache_id: str = ""
    promoted_passive: bool = False
    committed_assets: list[ReuseOffer] = field(default_factory=list)
    denied_aliases: set[tuple[str, str]] = field(default_factory=set)
    evidence_mode: str = ""

    @property
    def eid(self) -> str:
        return self.view.episode_id

    def require_replica(self) -> None:
        if self.replica_sealed:
            raise _Abstain("Replica I/O sealed after negative bridge")

    @property
    def certified_prediction(self) -> bool:
        return self.decode_commitment is not None and self.row["cal_certified"]

    @property
    def passive_digest(self) -> str:
        return canonical_sha256((self.view.family_tag, self.view.available_actions,
                                 self.view.coarse_features, self.view.raw_passive_log))

    @property
    def scope(self) -> tuple:
        return self.view.family_tag, self.view.context.get("deploy_mode", "")

    @property
    def parameters(self) -> tuple[int, float]:
        return self.view.action_budget, float(min(self.view.probe_budget, self.view.task_view.probe_budget))

    def decoder_parameters(self, raw: dict) -> tuple:
        """Fit, identify and transfer the same decoder even for equivalent offsets."""
        params = self.semantics.decoder_parameters(raw)
        if params and isinstance(self.semantics, SetArenaSemantics):
            channel, offset = params
            count = comb(len(self.view.available_actions), 2)
            return (channel, offset % count) if count else ()
        return params

    @property
    def has_passive_structure(self) -> bool:
        return self.semantics.has_passive_structure(self.view, self.features)

    @property
    def passive_complete(self) -> bool:
        return self.features.get("complete") is True and self.semantics.passive_coverage(self.view, self.features)

    @property
    def probe_can_spend(self) -> bool:
        # A cached routine can resolve a trial entirely from its inputs.
        code = self.programs.get("probe_code", "")
        return any(method in code for method in ("step_batch", "read_channel", "reset"))

    @property
    def programs(self) -> dict:
        return self.method.programs if self.method else self.flat.programs

    @property
    def control_inputs(self) -> dict:
        if self.failure:
            return {"bridge_consistent": False}
        if "bridge_control" in self.row:
            return {"control": self.row["bridge_control"], "bridge_consistent": self.row["bridge_consistent"]}
        return {}

    @property
    def reserve_target(self) -> bool:
        return self.semantics.reserve_target(self.view, self.features, self.budget)

    @property
    def budget(self) -> float:
        limit = min(self.view.probe_budget, self.view.task_view.probe_budget)
        return float(Decimal(str(limit)) - Decimal(str(self.row["probe_cost"])))

    @property
    def llm_remaining(self) -> int:
        budget = self.view.task_view.llm_call_budget
        if not self.flat:
            budget = min(6, budget)
        return max(0, budget - self.row["llm_calls"])


@dataclass
class _FreezeOnSpendReplica:
    """Freeze before the first charge if a cached trial actually uses the replica."""

    replica: ReplicaSandbox
    engine: RHT2DEngine
    window: _Window

    def __getattr__(self, name):
        return getattr(self.replica, name)

    def _before_charge(self):
        if not self.window.frozen:
            self.engine._freeze(self.window)

    def step_batch(self, actions):
        self._before_charge()
        result = self.replica.step_batch(actions)
        w = self.window
        prediction = w.decode_commitment
        if prediction and not prediction.validation_receipt:
            if (result.ok and w.semantics.action_key(actions)
                    == w.semantics.action_key(prediction.predicted_action)):
                receipt = self.engine._external(
                    w, "decode_verification", prediction, result, passed=True,
                    code_digest=prediction.decoder_digest, scope_digest=self.engine._calibration_scope(w),
                )
                w.decode_commitment = replace(prediction, validation_receipt=receipt.receipt_id)
                w.row["decode_commitment"] = asdict(w.decode_commitment)
            else:
                w.decode_commitment = None
        return result

    def read_channel(self, channel_id):
        self._before_charge()
        result = self.replica.read_channel(channel_id)
        if result.ok:
            self.engine._channel_read(self.window, channel_id, result, self.replica)
        return result

    def reset(self):
        self._before_charge()
        return self.replica.reset()


@dataclass
class _SignalReplay:
    """Offline readout intervention for attribution, with no arena or utility access."""

    readings: dict[str, ProbeResult]
    spent_cost: float
    remaining_budget: float
    verification_cost: float
    verification: tuple = ()

    def _charge(self, cost) -> ProbeResult | None:
        # Match the live replica's decimal accounting without touching its budget.
        charge = Decimal(str(cost))
        remaining = Decimal(str(self.remaining_budget))
        if charge > remaining:
            return ProbeResult(False, 0.0, {"error": "probe_budget_exceeded"}, "probe_budget_exceeded")
        self.spent_cost = float(Decimal(str(self.spent_cost)) + charge)
        self.remaining_budget = float(remaining - charge)
        return None

    def read_channel(self, channel_id):
        result = self.readings[channel_id]
        refused = self._charge(result.cost)
        return refused if refused is not None else result

    def step_batch(self, actions):
        # A prospective decode may request verification. Expose the request
        # to the host without returning any counterfactual outcome.
        if self.verification:
            raise ValueError("Only a single verification is supported")
        refused = self._charge(self.verification_cost)
        if refused is not None:
            return refused
        self.verification = tuple(actions)
        return ProbeResult(True, self.verification_cost, {})


class RHT2DEngine:
    """One stream and one append-only ledger. Each proposal attempt costs 0.2
    utility units by default, including failed attempts and CLI retries.
    """

    def __init__(self, arena: InteractiveArena, mode: str = "full",
                 proposer: LLMProposer | None = None, seed: int = 42, *,
                 llm_call_cost: float = 0.2, enable_passive_retention: bool = True,
                 enable_cow_budget_and_invent_cap: bool = True, applicability_gate_v3: bool = False,
                 applicability_gate_version: str = "v3_c1"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if applicability_gate_version not in ("v3_c1", "v3_c1b"):
            raise ValueError(f"Unknown applicability gate version {applicability_gate_version!r}")
        if not isfinite(llm_call_cost) or llm_call_cost < 0:
            raise ValueError("Invalid LLM price")
        self.arena = arena
        self.mode = mode
        self.proposer = proposer if proposer is not None else ScriptedProposer()
        self.seed = seed
        self.llm_call_cost = llm_call_cost
        self.applicability_gate_v3 = applicability_gate_v3
        self.applicability_gate_version = applicability_gate_version
        self._denied_offer: ReuseOffer | None = None
        self.enable_passive_retention = enable_passive_retention
        self.enable_cow_budget_and_invent_cap = enable_cow_budget_and_invent_cap
        self._cow = enable_cow_budget_and_invent_cap and mode not in ("flat_strong", "flat_base")
        self.vertical = mode in ("vertical_only", "full_no_diag", "full")
        self.horizontal = mode in ("horizontal_only", "full_no_diag", "full")
        self.diagonal = mode == "full"
        self.template_visible = True
        self.template_metadata_visible = True
        self.contacted_families: set[str] = set()
        self.transferred_priority: bool | None = None
        self.archive: list[dict] = []
        self.ledger = ReceiptLedger()
        self.programs_by_digest: dict[str, str] = {}
        self.sandbox = SafeCodeSandbox(self.ledger)
        self.credit = CreditLedger2D()
        self._node_sequence = 0
        self._reset_history()

    def _reset_history(self) -> None:
        self._applicability_ledger = ApplicabilityLedger()
        if self.applicability_gate_version == "v3_c1b":
            self._v3_c1_shadow_ledger = ApplicabilityLedger()
        self.graph = UnifiedEventGraph(self.ledger)
        self._evidence = self.graph.evidence_refs
        self._pending_upgrades: dict[str, list[PendingInquiryUpgrade]] = {}
        self._failed_inquiries: dict[tuple, None] = {}
        self._attempted_upgrades: dict[tuple, None] = {}
        self._deferred_upgrades: dict[tuple, str] = {}
        self._trial_programs: dict[tuple, dict] = {}
        self._routing_repairs: set[tuple] = set()
        self.health = ArtifactHealthRegistry()
        self.control_observations: dict[_CalibrationKey, list[ControlObservation]] = {}
        self.decoder_candidates: dict[_DecoderKey, DecoderCandidate] = {}
        self._decoder_certificates: dict[_DecoderKey, CalCertificate] = {}
        self._certified_channels: dict[tuple[_ChannelKey, str], _DecoderKey] = {}
        self._calibration_contexts: dict[_CalibrationKey, dict] = {}
        self._acquisitions: dict[_CalibrationKey, _Acquisition] = {}
        self._stalled_controls: dict[_DecoderKey, set[str]] = {}
        # Compatibility view of the latest certificate. Never used for authorization.
        self.cal_certificates: dict[tuple[str, int], CalCertificate] = {}
        self._methods: dict[str, _Method] = {}
        self._parameter_methods: dict[tuple, _Method] = {}
        self._candidates: dict[tuple, dict[str, Artifact]] = {}
        self._bindings: dict[tuple, LocalBinding] = {}
        self._probe_variants: dict[str, dict[str, _Method]] = {}
        self._cases: list[_Case] = []
        self._fit_history: dict[tuple, list[_Case]] = {}
        self._bridges: dict[tuple, EpistemicNode] = {}
        self._controls: dict[tuple, dict] = {}
        self._fallbacks: dict[tuple, EpistemicNode] = {}
        self._bridge_failures: dict[NegativeBridgeKey, _Failure] = {}
        self._pending_bridge_recheck: set[NegativeBridgeKey] = set()
        self._bridge_conflict_scopes: dict[NegativeBridgeKey, tuple] = {}
        self._passive_recoveries: dict[tuple, PassiveRecovery] = {}
        self._passive_failures: dict[PassiveFailureKey, _Failure] = {}
        self._failed_revisions: dict[tuple, list[dict]] = {}
        self._diagonal_abstract_attempts: dict[int, list[str]] = {}
        # First candidate and minimum history for its one retry, or None once exhausted.
        self._rep_refine_attempts: dict[tuple, tuple[str, int] | None] = {}
        self._passive_methods: dict[tuple, tuple[_Method, EpistemicNode]] = {}
        self._last_shadow_decision: dict[str, tuple[str, ...]] = {}
        self._scoped_methods: dict[tuple, _Method] = {}
        self._original_methods: dict[str, _Method] = {}
        self.controller = CostAwareController()
        self._reuse_credit: dict[str, tuple[OptionKey, float]] = {}
        self._probe_costs: dict[tuple, tuple[int, float]] = {}
        self._local_probes: dict[tuple, set[str]] = {}
        self._last_probe_refs: dict[tuple, tuple[str, ...]] = {}

    @property
    def semantics(self) -> ArenaSemantics:
        # Legacy public-only adapters implement the original set protocol.
        return getattr(self.arena, "semantics", SetArenaSemantics)()

    def run_episode(self, episode_id: str) -> dict:
        return self._continue_episode(self._open_window(episode_id))

    def _open_window(self, episode_id: str) -> _Window:
        if self.mode in ("vertical_only", "flat_base"):
            self._reset_history()
        view = self.arena.observe_public(episode_id)
        self.contacted_families.add(view.family_tag)
        features = self._public_features(view)
        row = dict(episode_id=episode_id, step_index=view.step_index, family_tag=view.family_tag,
                   mode=self.mode, utility=0.0, passed=False, optimal=False, abstained=False,
                   actions=[], solver_id=None, limiting_case=False, diagonal_transfer=False,
                   diagonal_gate_decision="none", diagonal_lifecycle_value=0.0, read_template_metadata=False,
                   template_lookup_attempted=False, template_value_hit=False, template_value_miss=False,
                   template_shape_access=False,
                   shadow_candidates_active=0, shadow_promoted=0, shadow_rejected=0,
                   destructive_single_sample_promotion=0, resynthesis_count=0,
                   zero_new_evidence_revision_loops=0, evidence_source_class=None,
                   bridge_consistent=None, calls=[], llm_calls=0, llm_cost=0.0, probe_cost=0.0, invent_attempts=0,
                   bridge_tested=False, bridge_negative_hit=False, bridge_episodes_protected=False,
                   decision_proof=None, decision_evidence=None, decision_loss=None, amortization_receipt=None,
                   dispatch_events=[], solver_disagreement=None, rho_bound=None,
                   control_acquired=False, distinct_control_added=False, distinct_controls=0, decoder_identified=False,
                   cal_claimed=False, cal_certified=False, cal_reused=False, cal_helped=False,
                   counterexamples=[], withdrawals=[], diagnoses=[], receipts=[], inquiries=[],
                   suffix=None, revision=None, calibration=None, feature_digest=None,
                   baseline_payoff=0.0, baseline_action=[], regret=None, option_nvoi=None)
        w = _Window(view, asdict(view), features, row, self.semantics)
        if self.mode == "flat_strong":
            row.update(flat_invent_attempts=0, flat_invent_cap_would_trigger=False)
        row["cal_applicable"] = bool(w.semantics.channel_ids(view))
        row["control_eligible"] = row["cal_applicable"] and bool(w.semantics.visible_control(view))
        self._passive_measurements(w)
        return w

    @staticmethod
    def _signature(w: _Window) -> dict:
        return public_structural_signature(
            w.public, host_passive_coverage=w.semantics.passive_coverage(w.view, {}),
            control_eligible=w.row["control_eligible"],
        )

    def _joint_copy(self, w: _Window):
        """Keep graph/ledger/window aliases local, sharing only the live scheduler."""
        memo = {}
        if isinstance(self.proposer, CodexCLIProposer):
            memo[id(self.proposer._lock)] = threading.Lock()
            pool = self.proposer.account_pool
            if pool is not None:
                memo[id(pool)] = pool
        return deepcopy((self, w), memo)

    def _snapshot_digest(self, w: _Window) -> str:
        """Hash a private joint snapshot, excluding process-local scheduler resources."""
        proposer = self.proposer
        similarity = self.credit.context_similarity
        if isinstance(proposer, CodexCLIProposer):
            lock, pool = proposer._lock, proposer.account_pool
            proposer._lock = proposer.account_pool = None
        try:
            if getattr(similarity, "__code__", None) is CreditLedger2D().context_similarity.__code__:
                self.credit.context_similarity = None
            return sha256(pickle.dumps((self, w), protocol=5)).hexdigest()
        finally:
            self.credit.context_similarity = similarity
            if isinstance(proposer, CodexCLIProposer):
                proposer._lock, proposer.account_pool = lock, pool

    def run_episode_with_counterfactual(self, episode_id: str, *, fork_off: bool = True,
                                        branch_callback=None, on_settled=None) -> dict:
        """Freeze the opportunity on public inputs. Only ON advances the stream."""
        if self.applicability_gate_v3 or self._denied_offer:
            raise ValueError("The study requires an unmasked V2 reference")
        w = self._open_window(episode_id)
        off, other = self._joint_copy(w)
        digest = off._snapshot_digest(other)
        signature = self._signature(w)
        scout, trial = self._joint_copy(w)
        offer = scout._inspect_offer(trial)
        decision = scout._evaluate(offer, signature) if offer else None
        shadow = None
        if self.applicability_gate_version == "v3_c1b" and offer:
            # Offer discovery can change the working representation. Start from
            # the same untouched public window for the legacy comparison.
            legacy, legacy_trial = self._joint_copy(w)
            legacy.applicability_gate_version = "v3_c1"
            legacy._applicability_ledger = legacy._v3_c1_shadow_ledger
            legacy_offer = legacy._inspect_offer(legacy_trial)
            if legacy_offer is None:
                raise RuntimeError("Gate versions disagree on offer eligibility")
            shadow = dict(offer=asdict(legacy_offer), gate_decision=asdict(legacy._evaluate(legacy_offer, signature)),
                          superseded_law_ce_exempted=trial.law_ce_scope is not None)
            if trial.law_ce_scope is not None:
                shadow["law_ce_scope"] = trial.law_ce_scope
            if trial.mixed_bridge_ce_enforced and not legacy_offer.conflict_or_refuted:
                shadow["mixed_bridge_ce_enforced"] = True

        if branch_callback:
            branch_callback("on", self)
        on_row = self._continue_episode(w)
        if on_settled:
            on_settled(on_row)
        settled = sorted(self._registered_assets() - off._registered_assets())
        off_row = None
        if offer and fork_off:
            off._denied_offer = offer
            if branch_callback:
                branch_callback("off", off)
            off_row = off._continue_episode(other)
        result = dict(episode_id=episode_id, eligible=offer is not None, gate_version=self.applicability_gate_version,
                      offer=asdict(offer) if offer else None, x_i=signature,
                      gate_decision=asdict(decision) if decision else None, snapshot_digest=digest,
                      committed_assets=[asdict(asset) for asset in w.committed_assets],
                      settled_assets=[dict(role=r, identity=i, impl_digest=d) for r, i, d in settled],
                      on_row=on_row, off_row=off_row)
        if self.applicability_gate_version == "v3_c1b":
            result["v3_c1_shadow"] = shadow
        return result

    def _registered_assets(self) -> set[tuple[str, str, str]]:
        """Registration establishes provenance even for an untried or unsuccessful candidate."""
        assets = {(role, node.node_id, node.claim.artifact_digest)
                  for kind, role in ((ClaimKind.PREDICATE, "method"), (ClaimKind.LAW, "registered_law"))
                  for node in self.graph.nodes_of_kind(kind).values()}
        assets.update(("diagonal", b.bridge_id, canonical_sha256(b.postcondition_contract["programs"]))
                      for b in self.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate))
        assets.update(("trial_cache", canonical_sha256(key), canonical_sha256(programs["solver_code"]))
                      for key, programs in self._trial_programs.items())
        return assets

    def _inspect_offer(self, w: _Window) -> ReuseOffer | None:
        """Disposable lookup. Never open a replica, buy synthesis or follow ON."""
        w.inspect_only = True
        try:
            self._dispatch_passive(w)
            self._method(w)
        except _InspectionComplete as stop:
            if stop.args:
                return stop.args[0]
        except _Abstain:
            return None

        # The first method would require synthesis. Only a historical interface
        # already identifiable from this public view can offer a separate solver.
        w.method = self._method_source(w)
        if w.method:
            w.features["representation"] = w.method.predicate.claim.artifact_digest
            if w.failure:
                case = next((c for c in reversed(self._cases) if c.passive_digest == w.passive_digest
                             and c.features.get("representation") == w.features["representation"]), None)
                if not case:
                    return None
                w.features = {**case.features, **w.features}
                try:
                    self._choose_passive(w)
                except _InspectionComplete as stop:
                    return stop.args[0] if stop.args else None
                except _Abstain:
                    return None
            for law in self._laws(w):
                if law.guard.evaluate(w.features) == KleeneValue.TRUE:
                    return self._offer(w, "registered_law", law.node_id, law.claim.artifact_digest, w.scope[1])

        # A trial may already match the public inputs, or have been settled
        # under this same public interface. No new target evidence is bought
        # to predict a cache hit. Execution still checks the full key anew.
        if self._trial_programs and not w.failure:
            context = self._trial_context(w)
            current = self._trial_key(w) if w.method else None
            keys = [current] if current else []
            # An evicted probe leaves the historical representation intact.
            probe = current[1] if current and w.programs.get("probe_code") else None
            keys.extend(case.trial_key for case in reversed(self._cases)
                        if case.trial_key and case.trial_key[0] == context
                        and (not probe or case.trial_key[1] == probe)
                        and (not current or case.features.get("representation") == w.features["representation"]))
            for key in keys:
                programs = self._trial_programs.get(key)
                if programs:
                    return self._offer(w, "trial_cache", canonical_sha256(key),
                                       canonical_sha256(programs["solver_code"]), w.scope[1])
        return None

    def _offer(self, w: _Window, role: str, identity: str, digest: str, source: str, *,
               gate_version: str | None = None) -> ReuseOffer:
        gv = gate_version or self.applicability_gate_version
        key = self._negative_bridge_key(w)
        failure = self._bridge_failures.get(key)
        sealed = bool(w.failure or w.replica_sealed or role == "passive_candidate")
        if failure and not w.semantics.recheck_bridge:
            record = self.graph.counterexamples["ce:" + failure[1].receipt_id]
            sealed |= record.active and record.scope_guard.evaluate(w.features) == KleeneValue.TRUE
        passive = (role == "promoted_passive"
                   or (role in ("method", "registered_law", "trial_cache")
                       and (w.semantics.passive_coverage(w.view, {}) if w.inspect_only or not w.method
                            else not w.target_probe)))
        if gv == "v3_c1b" and role == "method" and not sealed and passive:
            probe_offer = ReuseOffer(role, identity, digest, w.scope, source, "active")
            if self._applicability_ledger.has_active_only_support(probe_offer, self._signature(w)):
                passive = False
        mode = "sealed_passive" if sealed else "passive" if passive else "active"
        features = self._public_features(w.view)
        if role == "method":
            features["representation"] = digest
        elif "representation" in w.features:
            features["representation"] = w.features["representation"]
        blocked = {EvidenceStatus.SUSPENDED, EvidenceStatus.REFUTED_IN_SCOPE}
        node = self.graph.nodes.get(identity)
        # A recheckable control belongs to the interface that actually failed.
        # Permanent seals still apply across budgets, as in _reuse_negative_bridge.
        current = (not w.semantics.recheck_bridge or key not in self._bridge_conflict_scopes
                   or self._bridge_conflict_scopes[key] == self._representation_scope(w.view))
        conflict = (current and (key in self._pending_bridge_recheck or failure is not None)
                    or sealed or w.row["bridge_consistent"] is False
                    or bool(node and node.status_for(features) in blocked))
        has_healthy_law = False
        if role == "method":
            scope = canonical_sha256(self._representation_scope(w.view))
            laws = [law for law in self._matching_laws(replace(w, features=features))
                    if law.guard.evaluate(features) != KleeneValue.FALSE
                    and (not law.proven_scopes or scope in law.proven_scopes
                         or scope in law.scoped_failures or canonical_sha256(w.scope) in law.scoped_failures)]
            conflict |= bool(laws) and all(law.status_for(features) in blocked for law in laws)
            if gv == "v3_c1b":
                has_healthy_law = any(law.guard.evaluate(features) == KleeneValue.TRUE
                                      and law.status_for(features) not in blocked for law in laws)
        withdrawn = {t.rho_fail for t in self.graph.withdrawals.values() if t.rho_new}
        version = self.graph.version_for(features)
        skipped_law_ce = False
        mixed_bridge_ce = False
        prior_conflict = conflict
        # Legacy excluded even mixed bridge records. Only bridge-only records
        # are fully covered by the negative/recheck index in the two-regime gate.
        bridge_record = all if gv == "v3_c1b" else any
        for record in self.graph.counterexamples.values():
            assumptions = record.conflict_assumptions
            if (record.active and record.protocol_version == self.graph.observation_protocol_version
                    and (sealed or "passive_failure_key" not in record.witness)
                    and record.witness.get("receipt_id") not in withdrawn
                    and record.representation_version == version
                    and record.scope_guard.evaluate(features) == KleeneValue.TRUE):
                if assumptions and bridge_record(
                        n in self.graph.nodes and self.graph.nodes[n].claim.claim_kind == ClaimKind.BRIDGE
                        for n in assumptions):
                    continue
                if (has_healthy_law and assumptions and identity not in assumptions
                        and all(n in self.graph.nodes and self.graph.nodes[n].claim.claim_kind == ClaimKind.LAW
                                for n in assumptions)):
                    skipped_law_ce = True
                    continue
                if gv == "v3_c1b" and not prior_conflict and any(
                        n in self.graph.nodes and self.graph.nodes[n].claim.claim_kind == ClaimKind.BRIDGE
                        for n in assumptions):
                    mixed_bridge_ce = True
                conflict = True
                break
        w.law_ce_scope = (canonical_sha256((version, self._representation_scope(w.view)))
                          if skipped_law_ce and not conflict else None)
        w.mixed_bridge_ce_enforced = mixed_bridge_ce
        return ReuseOffer(role, identity, digest, w.scope, source, mode, conflict, True)

    def _evaluate(self, offer: ReuseOffer, signature: dict):
        return evaluate_applicability_gate(
            offer, signature, self._applicability_ledger,
            admission_ok=offer.admission_ok, conflict_or_refuted=offer.conflict_or_refuted,
            two_regime=self.applicability_gate_version == "v3_c1b",
        )

    def _mask_aliases(self, w: _Window) -> None:
        """Resolve aliases once, before OFF can introduce any new implementations."""
        denied = self._denied_offer
        law_roles = ("registered_law", "promoted_passive", "passive_candidate")
        if not denied or denied.role not in (*law_roles, "trial_cache"):
            return
        for role, identity, digest in self._registered_assets():
            if digest != denied.impl_digest:
                continue
            if role == "registered_law":
                w.denied_aliases.update((route, identity) for route in law_roles)
            elif role == "trial_cache":
                w.denied_aliases.add((role, identity))

    def _reuse_allowed(self, w: _Window, role: str, node: EpistemicNode | None, *,
                       source=None, identity=None, digest=None) -> bool:
        if not (w.inspect_only or self.applicability_gate_v3 or self._denied_offer):
            return True
        identity = identity or node.node_id
        digest = digest or node.claim.artifact_digest
        denied = self._denied_offer
        if denied and ((role, identity) == (denied.role, denied.identity)
                       or (role, identity) in w.denied_aliases):
            return False
        if source is None:
            source = w.scope[1]
            if role == "method":
                source = next((scope[1] for scope, method in self._parameter_methods.items()
                               if method.predicate is node), source)
        if w.inspect_only:
            raise _InspectionComplete(self._offer(w, role, identity, digest, source))
        if not self.applicability_gate_v3:
            return True
        offer = self._offer(w, role, identity, digest, source)
        decision = self._evaluate(offer, self._signature(w))
        w.row.setdefault("applicability", []).append(dict(offer=asdict(offer), **asdict(decision)))
        return decision.allow

    def _freeze_assets(self, w: _Window) -> None:
        """Capture the winning dispatch before publication can replace any of its components."""
        evidence = w.evidence

        def record(role, identity, digest, mode=w.evidence_mode, *, source=w.scope[1]):
            w.committed_assets.append(ReuseOffer(role, identity, digest, w.scope, source, mode))

        predicate = next((r for r in reversed(w.row["receipts"]) if r["kind"] == "predicate"
                          and r["passed"] and r["subject_id"] == evidence.predicate_id), None)
        if predicate:
            # The predicate can establish complete public coverage even when
            # the solver also buys a target measurement on its first use.
            mode = "passive" if w.passive_complete and not w.recovery else w.evidence_mode
            record("method", evidence.predicate_id, predicate["code_digest"], mode)
        record("registered_law", evidence.law_id, evidence.solver_digest)
        if w.recovery:
            record("passive_candidate", evidence.law_id, evidence.solver_digest)
        if w.promoted_passive:
            record("promoted_passive", evidence.law_id, evidence.solver_digest)
        if w.trial_cache_id and any(event["committed"] and event["source_slot"] == "proposed_trial"
                                    for event in w.row["dispatch_events"]):
            record("trial_cache", w.trial_cache_id, evidence.solver_digest)
        package = w.transferred_package
        if package and predicate:
            if (canonical_sha256(package["predicate_code"]) == predicate["code_digest"]
                    and (not evidence.probe_digest or evidence.probe_digest == canonical_sha256(package["probe_code"]))
                    and all(r["passed"] for r in w.row["receipts"]
                            if r["kind"] in ("predicate", "probe", "bridge_check"))):
                source_scope = self.graph.bridges[w.template_id].postcondition_contract["source_scope"]
                record("diagonal", w.template_id, canonical_sha256(package), source=source_scope[1])

    def _continue_episode(self, w: _Window) -> dict:
        row, view, features, episode_id = w.row, w.view, w.features, w.eid
        two_regime = self.applicability_gate_version == "v3_c1b"
        update_shadow = two_regime and self._denied_offer is None
        try:
            self._mask_aliases(w)
            self._decide(w)
        except (_Abstain, _IncompatibleUpgrade) as exc:
            row.update(abstained=True, reason=str(exc))
            self._freeze_source(w)
        finally:
            self._denied_offer = None
        if w.upgrade:
            self._finish_upgrade(w, promote=False)
        self._queue_upgrades(w)
        if not row["abstained"] and self._cases and self._cases[-1].episode_id == w.eid:
            for candidate in list(self.graph.shadow_candidates.values()):
                if candidate.status == "shadow" and candidate.created_at_step < view.step_index:
                    self.publish_representation(w, candidate, self._cases[-1])
        row["shadow_candidates_active"] = sum(
            c.status == "shadow" for c in self.graph.shadow_candidates.values())
        if w.failure and not row["passed"]:
            self._diagnose(w, w.failure, False)
        if not w.frozen:
            self._freeze(w)
        cost = row["probe_cost"] + row["llm_cost"]
        # The external utility already incorporates any production penalty.
        payoff = external_window_payoff([row["utility"]], [cost], [0.0])
        baseline = self._score_baseline(w)
        paired = compute_paired_advantage(row["utility"], cost, baseline)
        settled = self.credit.settle_window(
            episode_id, payoff, action=row["solver_id"] or "Abstain",
            regime=canonical_sha256(self._representation_scope(view)) if self._cow else str(features["deploy_mode"]),
            family=view.family_tag,
            baseline_true_utility=baseline,
        )
        row.update(G_tau=payoff, D_tau=settled.advantage, D_tau_pair=paired,
                   prediction_residual=payoff - row["historical_estimate"],
                   baseline_payoff=baseline, baseline_true_utility=baseline)
        self._settle_options(w, baseline, cost)
        if not row["abstained"]:
            # Revision and publication have now been billed. They cannot
            # change the asset or representation frozen for this decision.
            row["amortization_receipt"] = asdict(AmortizationReceipt(
                w.eid, w.evidence.solver_digest, w.producing_claim_id, w.evidence.representation_version,
                w.origin_event, w.origin_step, w.ancestor_receipts,
                row["llm_calls"], row["probe_cost"], row["optimal"],
            ))
        if w.flat:
            self._archive_episode(w)
        if not row["passed"] or row["abstained"]:
            w.committed_assets.clear()
        if w.committed_assets:
            signature = self._signature(w)
            certification = dict(replica_certified=replica_certified_from_row(row)) if two_regime else {}
            self._applicability_ledger.record_committed(
                w.committed_assets, signature, passed=row["passed"], abstained=row["abstained"], **certification)
            if update_shadow:
                self._v3_c1_shadow_ledger.record_committed(
                    w.committed_assets, signature, passed=row["passed"], abstained=row["abstained"])
        elif two_regime and not row["passed"] and not row["abstained"]:
            loss = row.get("decision_loss") or {}
            self._applicability_ledger.record_active_failure(
                active_refs_from_row(row, w.scope), self._signature(w),
                bridge_consistent=row.get("bridge_consistent"), coverage_loss=loss.get("coverage_loss"),
                selector_loss=loss.get("selector_loss"))
        return row

    def _score_baseline(self, w: _Window) -> float:
        """Score the frozen action only once the production decision is irrevocable."""
        actions = w.row["baseline_action"]
        if not actions or w.row["abstained"]:
            return 0.0
        if w.semantics.action_key(actions) == w.semantics.action_key(w.row["actions"]):
            w.baseline_passed = w.row["passed"]
            return w.row["utility"]
        try:
            result = self.arena.evaluate_solver_replay(
                w.eid, lambda *_: list(actions), w.features, w.probes,
            )
            w.baseline_passed = result.passed
            return result.utility
        except Exception:
            return 0.0

    def _freeze(self, w: _Window, actions=(), law_id=None) -> None:
        """Estimate the cached safe action from earlier decisions. Abstention is worth zero."""
        past = [c.production.utility for c in self._cases if c.law == law_id]
        estimate = sum(past) / len(past) if past else 0.0
        w.row.update(baseline_action=list(actions), historical_estimate=estimate, baseline_payoff=estimate)
        self.credit.freeze_baseline(w.eid, estimate)
        w.frozen = True

    @staticmethod
    def _transfer_context(w: _Window) -> tuple[str, int, int]:
        if w.opening:
            base = "opening"
        elif w.row["control_eligible"]:
            base = "control"
        else:
            base = "visible" if w.semantics.passive_coverage(w.view, {}) else "hidden"
        return base, len(w.view.available_actions), w.view.action_budget

    def _settle_options(self, w: _Window, baseline: float, cost: float) -> None:
        """Update past-only statistics once both action and billing are final."""
        row = w.row
        utility = row["utility"]
        if not row["abstained"]:
            self.controller.observe_baseline(success=w.baseline_passed, utility=utility)
        # A sequence of continuations earns at most one paired gain. A
        # successful patch needs a host execution of the proposed code.
        credited = False
        results = []
        for key, digest, price, artifact in reversed(w.attempts):
            gain = 0.0
            progressed = bool(artifact)
            if key[0].endswith("_repair"):
                role = {"solver_repair": "solve", "probe_repair": "probe",
                        "predicate_repair": "predicate"}[key[0]]
                progressed = any(r["kind"] == role and r["passed"] and r["code_digest"] == artifact
                                 for r in row["receipts"] if r["episode_id"] == w.eid)
            if key[0] in ("revision", "refinement") and row["decision_loss"] is not None:
                # Only an accepted repair earns the gain on the committed witness.
                repair = next((r for r in row["receipts"] if r["kind"] == "replay"
                               and r["episode_id"] == w.eid and r["passed"]), None)
                progressed &= bool(row["revision"])
                if progressed and repair:
                    gain = repair["utility"] - utility
            elif progressed and not credited and key[0] != "calibrate":
                gain = utility - baseline
                credited = True
            results.append((key, progressed, gain, price, digest))
        # Preserve chronological order for the last failed evidence digest.
        for key, progressed, gain, price, digest in reversed(results):
            self.controller.record(key, success=progressed, delta_u=gain, cost=price, digest=digest)
        if row["passed"] and row["solver_id"] in self._reuse_credit:
            key, previous = self._reuse_credit[row["solver_id"]]
            self.controller.record_downstream(key, previous - cost)
        context = self._transfer_context(w)
        realized = dict(utility=utility, cost=cost - w.build_cost, context=context)
        if w.evidence and w.evidence.probe_digest:
            probe = w.evidence.probe_digest
            code = self.programs_by_digest[probe]
            trials = [r for r in row["receipts"] if r["kind"] == "probe" and r["code_digest"] == probe]
            price = sum(r["cost"] for r in trials)
            if price or w.evidence.paid_receipts or w.channel_reads:
                predicate = self.graph.nodes.get(w.evidence.predicate_id)
                representation = predicate.claim.artifact_digest if predicate else w.features.get("representation")
                key = self._probe_price_key(w, representation, code)
                count, mean = self._probe_costs.get(key, (0, 0.0))
                self._probe_costs[key] = count + 1, mean + (price - mean) / (count + 1)
                interface = self._probe_interface(w, representation)
                if row["passed"] and not w.template_id:
                    self._local_probes.setdefault(interface, set()).add(code)
                refs = tuple(r["receipt_id"] for r in row["receipts"]
                             if r["kind"] == "production" or r in trials)
                # A historical price comparator can cross deployments within a
                # family and interface. Bridge proof and promotion stay local.
                self._last_probe_refs[w.view.family_tag, interface, probe] = (*w.evidence.paid_receipts, *refs)
        if w.template_id:
            self.controller.record_transfer(w.template_id, success=row["passed"], **realized)
            row["diagonal_lifecycle_value"] = self.controller.lifecycle_value(w.template_id)
        else:
            self.controller.record_local(**realized)

    @staticmethod
    def _verified_action(w: _Window) -> bool:
        if w.row["decision_loss"] is not None:
            return w.row["optimal"]
        # A positive sample supplies a lower bound only. Passive baseline
        # statistics cannot certify an action on a partially observed task.
        return bool(w.passive_complete and w.row["baseline_action"])

    def _option(self, w: _Window, kind: str, code: str, *, price=None, required=False,
                verified=False, recovery_evidence="") -> tuple[OptionKey, str] | None:
        """Shared admission for the two memory organizations. No current score is requested."""
        bridge = {True: "verified", False: "failed", None: "unknown"}[w.row["bridge_consistent"]]
        evidence = ("measured" if w.prior_observations else "control" if w.control_inputs
                    else "passive" if w.has_passive_structure else "none")
        role = "predicate" if kind == "predicate_repair" else "probe"
        if kind in ("solver_repair", "revision", "refinement"):
            role = "solve"
        scope = (self._solve_scope(w.public, w.features, w.probes) if role == "solve"
                 else self._observation_scope(w.public, role, canonical_sha256(code)
                                              if role == "predicate" else w.features.get("representation", "")))
        if kind == "solver_repair":
            # A no-op probe may have changed the shape of the next input.
            # Attribute this failure to the dispatch that actually failed.
            failed = next((e for e in reversed(w.row["dispatch_events"])
                           if e["digest"] == canonical_sha256(code) and e["error_kind"] != "none"), None)
            if failed:
                scope = ExecutionScope(**failed["scope"])
        health = self.health.get(ArtifactKey(role, canonical_sha256(code)), scope)
        key = self.controller.key(kind, evidence, "IN_SUPPORT" if w.passive_complete else "UNKNOWN_GRAY_ZONE",
                                  bridge, health.state.value, "low" if verified else "high")
        digest = canonical_sha256((code, self._evidence_signature(w), w.row["actions"],
                                   w.row["decision_loss"], health.last_error_detail))
        if recovery_evidence:
            # A newly executed predicate or failed probe can change the
            # obligation without adding a paid observation to the old key.
            digest = canonical_sha256((digest, recovery_evidence))
        allowed = self.controller.allow(key, digest=digest, verified_action=verified, expected_cost=price)
        repeated = any(k == key and d == digest and not ok for k, d, _, ok in w.attempts)
        if not required and (not allowed or repeated):
            w.row.setdefault("suppressed_inquiries", []).append(kind)
            return None
        return key, digest

    def _proposal_option(self, w: _Window, method: str, context: dict, *,
                         recovery_evidence="") -> tuple[OptionKey, str] | bool:
        """True for ordinary synthesis, False to stop, or a metered revision key."""
        if method == "propose_horizontal_revision":
            kind = "refinement" if "refinement_reason" in context else "revision"
            code = context.get("failed_code") or context.get("programs", {}).get("solver_code", "")
        elif "failed_probe" in context:
            kind, code = "probe_repair", context["failed_probe"]
        elif "failed_predicate" in context:
            kind, code = "predicate_repair", context["failed_predicate"]
        elif "failed_code" in context:
            kind, code = "solver_repair", context["failed_code"]
        else:
            return True
        # A new representation is a future asset. Only a scored, reusable
        # pre-purchase action is an alternative to discovering it.
        verified = (bool(w.row["baseline_action"] and self._verified_action(w)) if kind == "refinement" else
                    kind == "probe_repair" and self._verified_action(w))
        option = self._option(w, kind, code, price=self.llm_call_cost, verified=verified,
                              required=not (self.vertical or w.flat or recovery_evidence),
                              recovery_evidence=recovery_evidence)
        if option is None:
            w.row["revision_deduplicated"] = True
            return False
        key, digest = option
        if (self.controller.stats[key].last_failure_digest == digest
                or any(k == key and d == digest for k, d, _, _ in w.attempts)):
            w.row["zero_new_evidence_revision_loops"] += 1
        return option

    def _compact_for_prompt(self, obj: Any, max_list: int = 12) -> Any:
        if isinstance(obj, list):
            if len(obj) > max_list:
                return [*[self._compact_for_prompt(x, max_list) for x in obj[:max_list]],
                        f"...({len(obj) - max_list} more)"]
            return [self._compact_for_prompt(x, max_list) for x in obj]
        if isinstance(obj, dict):
            return {k: (v if str(k).endswith("_code") else self._compact_for_prompt(v, max_list))
                    for k, v in obj.items()}
        return obj

    def _archive_for_prompt(self, retrieved: list[dict], bundle: dict) -> list[dict]:
        """Spend remaining prompt space on ranked examples and unique source.

        Current inputs and paid observations take precedence. The executor
        always keeps the original entries for dispatch and replay.
        """
        remaining = 20 * 1024 - len(json.dumps(bundle, default=str))
        summaries = []
        included = {canonical_sha256(bundle["programs"])} if bundle.get("programs") else set()
        for entry in retrieved:
            summary = {key: entry[key] for key in (
                "episode_id", "scope", "public_schema", "actions", "utility", "optimal", "G_tau",
                "abstained", "conditional_selector", "bridge_consistent", "operational_errors",
            )}
            summary["receipts"] = entry["receipts"][-3:]
            summary["observations"] = entry["probes"].get("observations", [])[:3]
            for key in ("repair", "programs"):
                if entry[key]:
                    summary[key + "_digest"] = canonical_sha256(entry[key])
            size = len(json.dumps(summary, default=str)) + 2
            if size > remaining:
                continue
            remaining -= size
            for key in ("repair", "programs"):
                digest = summary.get(key + "_digest")
                if digest and digest not in included:
                    size = len(json.dumps({key: entry[key]}, default=str))
                    if size <= remaining:
                        summary[key] = entry[key]
                        included.add(digest)
                        remaining -= size
            summaries.append(summary)
        return summaries

    _bounded_proposal = staticmethod(_compact_bundle)

    def _invent_fingerprint(self, w: _Window, context: dict) -> tuple[str, str]:
        """Only distinct host validation, execution or production outcomes reopen inquiry."""
        code = context.get("failed_probe") or context.get("failed_predicate") or context.get("failed_code", "")
        # Neither a new receipt/node ID nor a new digest of the same program
        # counts as evidence. Production output includes the actual witness.
        facts = {canonical_sha256((r["kind"], r["passed"], r["error_kind"], r["output"],
                                  r["error_detail"].partition(":")[0] if not r["passed"] else "",
                                  r["input_digest"] if r["kind"] == "read_channel" else None))
                 for r in w.row["receipts"] if r["episode_id"] == w.eid and r["kind"] in (
                     "predicate", "probe", "canary", "bridge_check", "read_channel", "solve", "production")}
        # A host-rejected invention has no executable probe. Its validation
        # outcome is independent of response text, call IDs and whitespace.
        if validation := w.row.get("invention_validation"):
            facts.add(canonical_sha256(("invention_validation", validation["error_kind"])))
        loss = w.row["decision_loss"]
        evidence = canonical_sha256((sorted(facts), w.prior_observations, loss))
        failure = ("coverage" if loss and loss["coverage_loss"] > 0 else
                   "execution" if context.get("probe_error") or context.get("predicate_error") else
                   "unresolved" if code else "initial")
        return canonical_sha256((self._public_schema(w), _semantic_code_digest(code), evidence, failure)), evidence

    def _valuable_recovery(self, w: _Window, context: dict, key: OptionKey) -> bool:
        """Require a live repair obligation, an affordable measurement and positive net value."""
        loss = w.row["decision_loss"]
        if loss is not None:
            unresolved = loss["coverage_loss"] > 0
        else:
            unresolved = (context.get("predicate_error") or context.get("probe_error")
                          or ("failed_probe" in context and w.probes.get("resolved") is not True))
        if not unresolved or w.replica_sealed or w.budget <= 0:
            return False
        atom = w.view.context.get("atom_cost")
        has_atom = isinstance(atom, (int, float)) and not isinstance(atom, bool)
        word_price = Decimal(str(atom)) * w.view.action_budget if has_atom else None
        control_price = word_price if word_price is not None else Decimal(str(w.semantics.control_cost(w.view)))
        prices = w.semantics.public_contract().get("pricing", {})
        operations = ("step_batch", "read_channel") if w.semantics.channel_ids(w.view) else ("step_batch",)
        price = min((Decimal(str(prices[k])) for k in operations if isinstance(prices.get(k), (int, float))),
                    default=control_price)
        if (self.vertical and not w.trust and not w.failure
                and not w.reserve_target and w.row["bridge_consistent"] is not True):
            price += control_price
        if price > self._remaining_quote(w, word_price):
            return False
        price_f = float(price)
        # The controller's repair history already includes synthesis cost.
        # During its two exploratory trials, bound the recoverable utility by
        # the observed scale (one unit before the first production sample).
        if self.controller.stats[key].attempts >= 2:
            return self.controller.safe_value(key) > price_f
        scale = self.controller.utility_scale
        gain = loss["coverage_loss"] if loss else (1.0 if scale is None else scale)
        return gain > self.llm_call_cost + price_f

    def _remaining_quote(self, w: _Window, word_price: Decimal | None) -> Decimal:
        """Use the same exact ledger for transferred words and metered reinvention."""
        atom = w.view.context.get("atom_cost")
        budget_raw = min(w.view.probe_budget, w.view.task_view.probe_budget)
        budget_dec = (word_price if word_price is not None and budget_raw in (float(word_price), w.view.action_budget * atom)
                      else Decimal(str(budget_raw)))
        if w.row["probe_cost"] == 0:
            return budget_dec
        # Receipt costs can be differences of floats. Reconstruct the charges
        # from the replica ledger before comparing either kind of retry.
        billed = [item for item in self._replica(w).inspect_state().get("history", ()) if item.get("ok")]
        if not billed:
            return budget_dec - Decimal(str(w.row["probe_cost"]))
        spent_dec = Decimal(0)
        for item in billed:
            op = item.get("method")
            if word_price is not None and op == "check_bridge_probe":
                spent_dec += word_price
            elif word_price is not None and op == "step_batch" and isinstance(item.get("args"), (list, tuple)):
                spent_dec += Decimal(str(atom)) * len(item["args"])
            else:
                spent_dec += Decimal(str(item.get("cost", 0.0)))
        return budget_dec - spent_dec

    def _can_afford_ordered_retry(self, w: _Window, replica: ReplicaSandbox) -> bool:
        """The next complete order must fit, including any buffered trial's reset."""
        word = Decimal(str(w.view.context["atom_cost"])) * w.view.action_budget
        reset = w.view.context.get("reset_cost", 0) if replica.inspect_state()["selected_actions"] else 0
        return self._remaining_quote(w, word) >= word + Decimal(str(reset))

    def _can_retry_probe(self, w: _Window, replica: ReplicaSandbox, *, unresolved=False) -> bool:
        if not w.llm_remaining:
            return False
        if w.semantics.ordered and "atom_cost" in w.view.context:
            return self._can_afford_ordered_retry(w, replica)
        remaining = self._remaining_quote(w, None)
        if unresolved and len(w.prior_observations) >= 4:
            # Reserve two more reset-and-batch trials after a broad sample.
            return remaining >= 2 * (Decimal(str(BudgetedReplicaBase.RESET_COST))
                                     + Decimal(str(BudgetedReplicaBase.STEP_COST)))
        return remaining > 0

    def _propose(self, w: _Window, method: str, **context) -> dict:
        if w.inspect_only:
            raise _InspectionComplete
        invent = method == "invent_probe_and_predicate"
        capped = invent and self._cow
        left = w.llm_remaining
        if capped:
            left = min(left, 2 - w.invent_attempts)
        if left <= 0:
            return {}
        if capped:
            fingerprint, evidence = self._invent_fingerprint(w, context)
            if fingerprint in w.attempted_inquiries or evidence == w.last_invent_evidence_digest:
                return {}
        recovery = capped and w.invent_attempts > 0
        option = self._proposal_option(w, method, context, recovery_evidence=evidence if recovery else "")
        if option is False:
            return {}
        if recovery and (option is True or not self._valuable_recovery(w, context, option[0])):
            return {}
        bundle = {"public": w.public, "arena_contract": w.semantics.public_contract(),
                  "mode": self.mode, "remaining_llm_calls": left, **context}
        if "failed_code" in context:
            # Keep health attribution on the actual failed slot, but only
            # expose a validated solver as source for revision or repair.
            bundle["failed_code"] = self._solver_source(
                context["failed_code"], context.get("programs", {}).get("solver_code"))
        if not isinstance(self.proposer, ScriptedProposer):
            bundle = {k: (v if k in ("public", "prior_observations", "prior_solved_cases", "actual_input_schema")
                          else self._compact_for_prompt(v))
                      for k, v in bundle.items()}
        if w.flat:
            bundle.update(archive=[], remaining_probe_budget=w.budget)
            bundle["archive"] = self._archive_for_prompt(w.flat.retrieved, bundle)
        cli = isinstance(self.proposer, CodexCLIProposer)
        if not cli:
            # The CLI fits the JSON once it knows the exact task instructions.
            bundle = self._bounded_proposal(bundle)
        if capped:
            # The prompt describes available episode calls. Physical permission
            # for the CLI is separate and never exceeds one process invocation.
            bundle["remaining_llm_calls"] = min(2, w.llm_remaining) if cli else left
        before = getattr(self.proposer, "call_count", 0)
        delta = None
        try:
            if invent and cli:
                proposal = self.proposer.invent_probe_and_predicate(deepcopy(bundle), single_attempt=capped)
            else:
                proposal = getattr(self.proposer, method)(deepcopy(bundle))
        except PromptTooLarge as exc:
            w.row["proposal_error"] = str(exc)
            delta = getattr(self.proposer, "call_count", 0) - before
            if delta <= 0:
                # The pending option only enters w.attempts after billing below.
                return {}
            proposal = {}
        except RuntimeError as exc:
            w.row["proposal_error"] = str(exc)
            if capped and isinstance(exc, MalformedProposal):
                w.row["invention_validation"] = dict(call_index=before, error_kind="malformed_json")
            proposal = {}
        if delta is None:
            delta = getattr(self.proposer, "call_count", 0) - before
        attempts = max(1, delta)
        w.row["calls"].extend([method] * attempts)
        w.row["llm_calls"] += attempts
        w.row["llm_cost"] = w.row["llm_calls"] * self.llm_call_cost
        if invent:
            w.invent_attempts += attempts
            w.row["invent_attempts"] = w.invent_attempts
            if capped:
                w.attempted_inquiries.add(fingerprint)
                w.last_invent_evidence_digest = evidence
            if self.mode == "flat_strong":
                w.row.update(flat_invent_attempts=w.invent_attempts,
                             flat_invent_cap_would_trigger=w.invent_attempts > 2)
        if not isinstance(proposal, dict) or any(
            key.endswith("_code") and not isinstance(value, str)
            for key, value in proposal.items()
        ):
            w.row["proposal_error"] = "Invalid program bundle"
            proposal = {}
        if method != "abstract_diagonal_template" and proposal.get("solver_code"):
            w.row["resynthesis_count"] += attempts
            if w.recovery and self._repeats_passive_failure(w, proposal["solver_code"], context.get("failed_code")):
                # Includes slot repairs. Bill the call without crediting or
                # executing another spelling of a refuted passive policy.
                w.row["revision_deduplicated"] = True
                proposal = {}
        if option is not True:
            key, digest = option
            role = {"probe_repair": "probe", "predicate_repair": "predicate"}.get(key[0], "solver")
            code = proposal.get(role + "_code")
            changed = bool(code and code != context.get("failed_" + role, context.get("failed_code")))
            if (not changed and key[0] == "probe_repair" and code and w.method
                    and proposal.get("predicate_code")
                    and proposal["predicate_code"] != w.method.programs.get("predicate_code")):
                changed = True
            w.attempts.append((key, digest, attempts * self.llm_call_cost, canonical_sha256(code) if changed else ""))
        # A passive fit on a covered decision cannot replace the working probe.
        # An explicit probe-only proposal still gets a metered trial.
        probe = proposal.get("probe_code")
        probe_only = not proposal.get("solver_code") and not proposal.get("predicate_code")
        if "refinement_reason" in context and not probe_only and w.row["decision_loss"]["coverage_loss"] == 0:
            return proposal
        if probe and (self.vertical or w.flat) and method != "abstract_diagonal_template":
            try:
                self.sandbox.validate(probe, entrypoint="run_probe")
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                pass  # The ordinary dispatch path receipts any invalid active slot.
            else:
                digest = canonical_sha256(probe)
                w.proposed_probes[digest] = probe
                if w.method or (w.flat and w.flat.programs):
                    w.provisional_probes.discard(digest)
                else:
                    w.provisional_probes.add(digest)
        return proposal

    def _track(self, w: _Window, receipt: ExecutionReceipt, code: str | None = None) -> ExecutionReceipt:
        if code is not None:
            self.programs_by_digest[receipt.code_digest] = code
        self.credit.record_fact(receipt)
        self._evidence[receipt.receipt_id] = EvidenceRef(
            receipt.receipt_id, receipt.kind, receipt.subject_id, receipt.code_digest,
            receipt.episode_id, receipt.scope_digest, self.graph.version_for(w.features),
            self.graph.observation_protocol_version,
        )
        w.row["receipts"].append(asdict(receipt))
        # Samples can be truncated, and an exported view has no direct lookup.
        access = receipt.template_access_summary
        if access:
            w.row["template_lookup_attempted"] = True
            w.row["template_value_hit"] |= access["hit_count"] > 0
            w.row["template_value_miss"] |= access["miss_count"] > 0
            w.row["template_shape_access"] |= access["shape_count"] > 0
            w.row["read_template_metadata"] |= access["hit_count"] > 0
        w.row["probe_cost"] += receipt.cost
        return receipt

    def _execute(self, w: _Window, code: str, entry: str, *args, eid=None, **options) -> ExecutionReceipt:
        options.setdefault("scope_digest", canonical_sha256(w.scope))
        # Even host-side history inspection is forbidden on a sealed window.
        interactive = entry in ("run_probe", "check_bridge") and not isinstance(args[0], _SealedReplica)
        if interactive:
            w.require_replica()
            before = len(args[0].inspect_state().get("history", ()))
        receipt, _ = self.sandbox.execute(code, entry, *args, episode_id=eid or w.eid, **options)
        self._track(w, receipt, code)
        if interactive and not w.target_probe:
            w.target_probe = any(e.get("ok") is True and e["method"] in ("step_batch", "read_channel")
                                 for e in args[0].inspect_state().get("history", ())[before:])
        if interactive and entry == "check_bridge":
            # A checker can also buy target trials. The canary itself is not a target.
            self._merge_observations(w, {}, args[0], receipt)
        return receipt

    def _external(self, w: _Window, kind: str, inputs: Any, result, *, code="",
                  passed: bool, error="none", cost=0.0, utility=0.0, eid=None,
                  subject_id="", scope_digest="", code_digest="") -> ExecutionReceipt:
        receipt = ExecutionReceipt(
            uuid4().hex, kind, eid or w.eid, canonical_sha256(inputs), code_digest or canonical_sha256(code),
            passed, utility, cost, asdict(result), error,
            subject_id=subject_id, scope_digest=scope_digest or canonical_sha256(w.scope),
            error_detail="" if passed else getattr(result, "error", "") or error,
        )
        self.ledger.append(receipt)
        # Production and recovered measurements reference an already tracked program.
        return self._track(w, receipt, None if code_digest else code)

    def _structural_scope(self, w: _Window, role: str, representation: str = "") -> tuple:
        """The public ABI is stable across sizes and missing log entries."""
        # The two budgets bind separately in w.parameters so source can be reused.
        family, deploy, _, _, protocol, *schema = self._representation_scope(w.view)
        representation = representation or w.features.get("representation", "")
        version = self.graph.version_for({"family_tag": family, "representation": representation})
        # A sealed deployment can reuse source, but never the active solver's support.
        evidence_mode = "passive_fallback" if role == "solver" and w.failure else "active"
        return (family, deploy, representation, version, protocol, *schema, evidence_mode, role)

    def _binding(self, w: _Window, role: str, code: str) -> LocalBinding:
        digest = canonical_sha256(code)
        scope = self._structural_scope(w, role, digest if role == "predicate" else "")
        candidates = self._candidates.setdefault(scope, {})
        if digest not in candidates:
            candidates[digest] = Artifact(digest, code, role, scope, ("action_budget", "probe_budget"))
        key = scope, w.parameters, digest
        if key not in self._bindings:
            self._bindings[key] = LocalBinding(digest, w.parameters)
        return self._bindings[key]

    def _shared_law(self, w: _Window, law: EpistemicNode) -> bool:
        if not self._cow:
            return False
        scope = canonical_sha256(self._representation_scope(w.view))
        return bool(law.proven_scopes - {scope}) or any(
            b.node_id == law.node_id and b.parameter_scope != w.parameters for b in self._bindings.values())

    def _law_permission(self, w: _Window, law: EpistemicNode) -> PermissionTier:
        scope = canonical_sha256(self._representation_scope(w.view))
        return min(law.permission_for(scope), _GUIDANCE)

    def _repair_scope(self, w: _Window) -> tuple:
        return (self._structural_scope(w, "solver"), w.parameters) if self._cow else w.scope

    def _cached_method(self, w: _Window) -> _Method | None:
        if self._cow:
            return self._parameter_methods.get(self._representation_scope(w.view))
        return self._methods.get(w.view.family_tag)

    def _cache_method(self, w: _Window, method: _Method) -> None:
        family = w.view.family_tag
        if self._cow:
            # The family entry remains the source for untried parameters. Only
            # its own owner may update it. Never publish a local eviction there.
            key = self._representation_scope(w.view)
            prior = self._parameter_methods.get(key)
            self._parameter_methods[key] = method
            if self._methods.get(family) is not prior:
                return
        self._methods[family] = method

    def _candidate_programs(self, w: _Window, source: _Method) -> dict:
        """Rebind source only. No previous lens, suffix, error or measurement travels with it."""
        programs = source.programs.copy()
        representation = source.predicate.claim.artifact_digest
        for role in ("predicate", "probe", "solver"):
            scope = self._structural_scope(w, role, representation)
            candidates = self._candidates.get(scope, {})
            slot = role + "_code"
            if programs.get(slot):
                digest = canonical_sha256(programs[slot])
                if digest in candidates:
                    programs[slot] = candidates[digest].code
            elif candidates:
                # A previous budget may have evicted the implementation from
                # its runnable bundle. Its code still merits a local trial.
                programs[slot] = next(reversed(candidates.values())).code
        return programs

    @staticmethod
    def _probe_budget(public: dict) -> float:
        return float(min(public["probe_budget"], public["task_view"]["probe_budget"]))

    def _observation_scope(self, public: dict, role: str, representation: str = "") -> ExecutionScope:
        # Missing log entries and changing measurement values are observations
        # within an interface. They must not reset the quarantine on every view.
        schema = sorted(public), sorted(public["context"]), sorted(public["coarse_features"])
        if self._cow:
            schema = (*schema, representation, self._probe_budget(public))
        return ExecutionScope(
            self.graph.version_for({"family_tag": public["family_tag"], "representation": representation}),
            self.graph.observation_protocol_version, canonical_sha256(schema), (public["action_budget"],), role,
            canonical_sha256((public["family_tag"], public["context"].get("deploy_mode", ""))),
        )

    def _quarantined(self, w: _Window, role: str, code: str) -> bool:
        key = ArtifactKey(role, canonical_sha256(code))
        digest = key.code_digest if role == "predicate" else w.features.get("representation", "")
        scope = self._observation_scope(w.public, role, digest)
        return (not self.health.is_admissible(key, scope)
                and not self.health.get(key, scope).next_eligible_exposure)

    def _observe(self, w: _Window, code: str, role: str, *args, subject_id="", replay=False,
                 normalize_output=None, package_digest: str = "",
                 health: ArtifactHealthRegistry | None = None) -> ExecutionReceipt | None:
        """Gate live and replay observations, including zero-cost preflight failures."""
        public = args[0] if role == "predicate" else w.public
        registry = health if health is not None else self.health
        key = ArtifactKey(role, canonical_sha256(code))
        digest = key.code_digest if role == "predicate" else w.features.get("representation", "")
        scope = self._observation_scope(public, role, digest)
        if not registry.expose(key, scope, w.eid):
            error = registry.get(key, scope).last_error_detail
            w.row.setdefault(role + "_errors", []).append(error)
            return None
        entry = "extract_features" if role == "predicate" else "run_probe"
        receipt = None
        if role == "probe":
            receipt = self.sandbox.preflight_probe(code, args[1], episode_id=w.eid, scope_digest=scope.digest)
        if receipt is None:
            receipt = self._execute(w, code, entry, *args, eid=public["episode_id"],
                                    subject_id=subject_id, scope_digest=scope.digest,
                                    normalize_output=normalize_output, package_digest=package_digest)
        else:
            self._track(w, receipt, code)
        if receipt.passed:
            registry.record_success(key, scope, receipt)
            if self._cow and not replay and role == "predicate":
                self._support_observation(w, role, code, receipt, subject_id)
        elif role == "probe" and "probe_upgrade" in w.row and not w.upgrade and w.previous_probe_code == code:
            # The candidate already consumed part of the incumbent's budget.
            # This is not a clean exposure of the restored program.
            w.row["probe_upgrade"]["recovery_error"] = receipt.error_detail
            raise _IncompatibleUpgrade(receipt.error_detail)
        else:
            phase = "replay" if replay else "decision"
            slot = "replay" if replay else "archive" if w.row.get("archive_hit") else role
            registry.record_failure(key, scope, receipt, phase=phase, source_slot=slot)
            if self._cow and not replay:
                binding = self._binding(w, role, code)
                binding.failures.add(receipt.receipt_id)
                binding.status = "execution_error"
                binding.permission_tier = PermissionTier.RETRIEVE_CANDIDATE
            w.row.setdefault(role + "_errors", []).append(receipt.error_detail)
        return receipt

    def _support_observation(self, w: _Window, role: str, code: str, receipt: ExecutionReceipt, node_id: str) -> None:
        binding = self._binding(w, role, code)
        binding.support_receipts.add(receipt.receipt_id)
        binding.status = EvidenceStatus.SUPPORTED_IN_SCOPE.value
        binding.permission_tier = _GUIDANCE
        binding.node_id = node_id

    def _reserve_id(self, kind: ClaimKind) -> str:
        """Bind receipts before admitting a candidate. Failed trials never recycle IDs."""
        key = f"{kind.value}:{self._node_sequence}"
        self._node_sequence += 1
        return key

    def _node(self, w: _Window, kind: ClaimKind, statement: str, code: str,
              roots=(), *, guard=None, scope=(), permission=_GUIDANCE, node_id=None,
              origin_event="") -> EpistemicNode:
        key = node_id or self._reserve_id(kind)
        claim = ClaimContract("claim:" + key, kind, statement, tolerance=w.view.task_view.tolerance,
                              artifact_code=code, artifact_digest=canonical_sha256(code),
                              permission_tier=permission, evidence_status=EvidenceStatus.SUPPORTED_IN_SCOPE,
                              origin_event=origin_event or ("original_law" if kind == ClaimKind.LAW else kind.value),
                              origin_step=w.view.step_index)
        node = EpistemicNode(
            key, claim, w.view.task_view,
            ObservationMap(w.view.family_tag, protocol_version=self.graph.observation_protocol_version),
            ScaleMap(representation_version=self.graph.version_for(w.features),
                     predicate_ids=(w.method.predicate.node_id,)
                     if w.method and kind != ClaimKind.PREDICATE else ()),
            guard=guard or KleeneGuard(), justifications=[frozenset(roots)] if roots else [],
            proof_overrides={} if self._cow and kind in (ClaimKind.LAW, ClaimKind.PREDICATE, ClaimKind.PROBE) else None,
        )
        # Only the interface consumed by this program belongs in its envelope.
        if roots:
            if self._cow and kind in (ClaimKind.PREDICATE, ClaimKind.PROBE):
                node.proven_scopes.add(canonical_sha256(self._representation_scope(w.view)))
            for key in roots:
                receipt = self.ledger.get(key)
                if receipt and receipt.passed:
                    if (kind == ClaimKind.LAW and receipt.kind in ("production", "replay")
                            and ("deploy_mode" not in scope or self.graph.law_scope(receipt)
                                 == canonical_sha256(self._representation_scope(w.view)))):
                        node.proven_scopes.add(self.graph.law_scope(receipt))
                    node.support.record_positive({k: w.features[k] for k in ("objective", *scope)},
                                                 receipt.sha256)
        self.graph.add_node(node)
        if kind == ClaimKind.PREDICATE:
            self.graph.representation_bindings.setdefault(
                (w.view.family_tag, claim.artifact_digest), node.scale_map.representation_version)
        return node

    def _valid(self, w: _Window, node: EpistemicNode, tier=_GUIDANCE) -> bool:
        if node.claim.artifact_digest != canonical_sha256(node.claim.artifact_code):
            return False
        features = w.features
        if node.claim.claim_kind == ClaimKind.PREDICATE:
            features = {**features, "representation": node.claim.artifact_digest}
        return self.graph.proof.is_valid(node.node_id, features, tier, w.view.task_view.tolerance)

    def _inquire(self, w: _Window, kind: str, premises=()) -> None:
        q = self.graph.inquiry
        if not q.enqueue({"kind": kind, "episode_id": w.eid}, premises):
            raise _Abstain("No new evidence for this inquiry")
        w.row["inquiries"].append(q.pop().payload["kind"])

    def template_programs(self) -> Iterator[dict]:
        """All independently copied packages and runnable caches in a fork."""
        for bridge in self.graph.bridges.values():
            if isinstance(bridge, DiagonalInquiryTemplate):
                yield bridge.postcondition_contract["programs"]
        for methods in (self._methods, self._scoped_methods, self._original_methods, self._parameter_methods,
                        *self._probe_variants.values()):
            for method in methods.values():
                yield method.programs
        for method, _ in self._passive_methods.values():
            yield method.programs
        for candidate in self.graph.shadow_candidates.values():
            yield candidate.proposal_meta
        yield from self._trial_programs.values()

    def _allow_transfer(self, w: _Window, template_id: str) -> bool:
        decision = self.controller.diagonal_gate(template_id, context=self._transfer_context(w))
        w.row.update(diagonal_gate_decision=decision,
                     diagonal_lifecycle_value=self.controller.lifecycle_value(template_id))
        if decision == "demote_expensive":
            return False
        w.template_id = template_id
        return True

    def _transfer(self, w: _Window) -> DiagonalInquiryTemplate | None:
        if self.diagonal and self.template_visible:
            for bridge in self.graph.bridges.values():
                if (isinstance(bridge, DiagonalInquiryTemplate) and bridge.is_active(w.features)
                        and self._valid(w, self.graph.nodes[bridge.target_id], _TRIAL)
                        and self._allow_transfer(w, bridge.bridge_id)):
                    programs = bridge.postcondition_contract["programs"]
                    digest = canonical_sha256(programs)
                    if not self._reuse_allowed(w, "diagonal", self.graph.nodes[bridge.target_id],
                                               identity=bridge.bridge_id, digest=digest,
                                               source=bridge.postcondition_contract["source_scope"][1]):
                        w.template_id = ""
                        continue
                    w.transferred_package = programs
                    w.row["diagonal_transfer"] = True
                    self._inquire(w, "diagonal_transfer", [bridge.bridge_id])
                    return bridge
        return None

    def _public_schema_digest(self, view: EpisodePublicView, objective: str) -> str:
        # Missing log entries and measurement values vary within the same interface.
        semantics = type(self.semantics)
        return canonical_sha256((semantics.__module__, semantics.__qualname__, objective,
                                 sorted(view.context), sorted(view.coarse_features)))

    def _public_features(self, view: EpisodePublicView) -> dict:
        features = {**view.coarse_features, **view.context,
                    "family_tag": view.family_tag, "deploy_mode": view.context.get("deploy_mode", ""),
                    "action_budget": view.action_budget,
                    "probe_budget": float(min(view.probe_budget, view.task_view.probe_budget)),
                    "objective": view.task_view.goal_kind + "/" + view.task_view.target_metric}
        if self._cow:
            features["public_schema_digest"] = self._public_schema_digest(view, features["objective"])
        return features

    def _features(self, view: EpisodePublicView, receipt: ExecutionReceipt) -> dict:
        # A revised predicate must see the same public guard fields as a live one.
        return {**receipt.output, **self._public_features(view), "representation": receipt.code_digest}

    def _complete_bundle(self, programs: dict) -> bool:
        try:
            for role, entry in (("predicate", "extract_features"), ("probe", "run_probe"),
                                ("bridge", "check_bridge"), ("solver", "solve")):
                self.sandbox.validate(programs.get(role + "_code", ""), entrypoint=entry)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return False
        return True

    def _initial_bundle(self, w: _Window, **feedback) -> dict:
        # The offline invention already supplies all four programs from the
        # public contract. Do not buy a passive bundle only to discard it.
        if self.vertical and isinstance(self.proposer, ScriptedProposer):
            self._inquire(w, "InventProbe/InventPredicate")
            return self._propose(w, "invent_probe_and_predicate", **feedback)
        programs = self._propose(w, "propose_hypotheses_and_inquiries", **feedback)
        if (self.vertical or w.flat) and w.llm_remaining and not self._complete_bundle(programs):
            if self.vertical:
                self._inquire(w, "InventProbe/InventPredicate")
            context = dict(hypotheses=programs.get("hypotheses", []), inquiries=programs.get("inquiries", []))
            update = self._propose(w, "invent_probe_and_predicate", **context)
            if w.invent_attempts == 1 and w.row.get("invention_validation") and not self._complete_bundle(programs):
                # No executable invention was received. A fresh purchase must
                # clear the same evidence and economic gates as any repair.
                update = self._propose(w, "invent_probe_and_predicate", **context,
                                       failed_probe=programs.get("probe_code", ""),
                                       probe_error=w.row["proposal_error"])
            if self._complete_bundle(update):
                return update
            programs = {**programs, **{k: v for k, v in update.items() if v}}
        return programs

    def _probe_price_key(self, w: _Window, predicate: str, code: str) -> tuple:
        key = type(w.semantics), predicate, code
        return (*key, w.parameters) if self._cow else key

    def _mean_probe_price(self, w: _Window, predicate: str, code: str) -> float:
        key = self._probe_price_key(w, predicate, code)
        if key in self._probe_costs:
            return self._probe_costs[key][1]
        # A cold start can use historical prices to rank source code for a
        # paid trial. No observation or permission enters the new binding.
        history = [v for k, v in self._probe_costs.items() if k[:3] == key[:3]]
        if not history:
            return float("inf")
        return sum(n * price for n, price in history) / sum(n for n, _ in history)

    def _demote_transfer(self, w: _Window, method: _Method) -> dict | None:
        """Block the transferred probe and prefer one compatible local trial."""
        w.demoted_probe = method.programs.get("probe_code", "")
        representation = method.predicate.claim.artifact_digest
        price = self._mean_probe_price(w, representation, w.demoted_probe)
        interface = self._probe_interface(w, representation)
        local = self._local_probes.get(interface, ())
        refs = self._last_probe_refs.get((w.view.family_tag, interface, canonical_sha256(w.demoted_probe)))
        if not w.llm_remaining or (refs and any(self._mean_probe_price(w, representation, code) < price
                                                for code in local)):
            return None
        # Ground a different local method independently on the target.
        self._freeze(w)
        proposal = self._propose(w, "invent_probe_and_predicate", features=w.features,
                                 failed_probe=w.demoted_probe, probe_error="Need a lower-cost local method")
        if not self._complete_bundle(proposal):
            return None
        probe = proposal["probe_code"]
        predicate = canonical_sha256(proposal["predicate_code"])
        if probe == w.demoted_probe:
            # A shared implementation needs a distinct local representation
            # with a demonstrated price advantage. Renaming it cannot suffice.
            if (predicate == representation or self._mean_probe_price(w, predicate, probe) >= price
                    or not any(key[0] is type(w.semantics) and key[3] == predicate and probe in codes
                               for key, codes in self._local_probes.items())):
                return None
        w.demoted_probe = ""
        w.row["local_method"] = predicate
        return {k: v for k, v in proposal.items() if k != "template"}

    def _method_source(self, w: _Window) -> _Method | None:
        family = w.view.family_tag
        return (self._cached_method(w) if self._cow else None) or self._scoped_methods.get(
            self._representation_scope(w.view), self._original_methods.get(family, self._methods.get(family)))

    def _method(self, w: _Window, *, blind=False, probe_error: str = "", probe_only=False) -> _Method:
        method = w.method if blind else self._method_source(w)
        rebound = None
        variants = self._probe_variants.get(w.view.family_tag)
        if not blind and variants and method and variants[""].predicate is method.predicate:
            method = variants.get(self._upgrade_scope(w), variants[""])
            self._methods[w.view.family_tag] = method
        transfer = None
        local = None
        if not blind and method and method.template_id and not w.failure:
            if not self._allow_transfer(w, method.template_id):
                local = self._demote_transfer(w, method)
            elif self.template_visible:
                w.row["cached_transfer"] = True
        if local:
            programs, method = local, None
        elif blind:
            if not w.frozen:
                self._freeze(w)
            self._inquire(w, "InventProbe/InventPredicate", [method.predicate.node_id])
            failed = method.programs.get("probe_code") or method.failed_probe_code
            update = self._propose(w, "invent_probe_and_predicate", features=w.features,
                                   failed_probe=failed, probe_error=probe_error,
                                   observations=w.probes, prior_observations=w.prior_observations,
                                   remaining_probe_budget=min(w.budget, self._replica(w).remaining_budget))
            # A probe can behave differently on a newly extracted input.
            # A changed predicate must be grounded as a separate trial below.
            changed_input = (not probe_only and update.get("predicate_code")
                             and update["predicate_code"] != method.programs.get("predicate_code"))
            if not update.get("probe_code") or (update["probe_code"] == failed and not changed_input):
                raise _Abstain("No distinguishing experiment proposed")
            if probe_only:
                update = {"probe_code": update["probe_code"]}
            programs = {**method.programs, **update}
            if programs["predicate_code"] == method.programs["predicate_code"]:
                # Preserve the predicate's calibration, never the old probe's proof.
                return replace(method, programs=programs, probe=None, suffix=(),
                               probe_error="", failed_probe_code="")
            method = None
        elif (method and self._valid(w, method.predicate, _TRIAL if self._cow else _GUIDANCE)
              and not self._quarantined(w, "predicate", method.programs["predicate_code"])
              and self._reuse_allowed(w, "method", method.predicate)):
            programs = method.programs
            if self._cow and method is not self._cached_method(w):
                programs = self._candidate_programs(w, method)
                rebound, method = method, None
        else:
            self._freeze(w)
            w.opening = True
            if self._denied_offer or self.applicability_gate_v3:
                w.template_id = ""
                w.row.pop("cached_transfer", None)
            transfer = self._transfer(w)
            if transfer:
                programs = deepcopy(transfer.postcondition_contract["programs"])
            else:
                programs = self._initial_bundle(w)
            if not programs:
                raise _Abstain("No proposal within budget")
            method = None
        predicate_code = programs.get("predicate_code", "")
        predicate_id = method.predicate.node_id if method else self._reserve_id(ClaimKind.PREDICATE)
        receipt = self._observe(w, predicate_code, "predicate", w.public, subject_id=predicate_id)
        if not receipt or not receipt.passed:
            err = w.row["predicate_errors"][-1]
            if w.llm_remaining > 0:
                if not w.frozen:
                    self._freeze(w)
                repair = self._propose(
                    w, "invent_probe_and_predicate" if self.vertical else "propose_hypotheses_and_inquiries",
                    failed_predicate=predicate_code, predicate_error=err, features=w.features,
                )
                if repair.get("predicate_code", "").strip() and repair["predicate_code"] != predicate_code:
                    # A changed predicate needs its own proof. Keep the cached method intact on failure.
                    programs = programs.copy()
                    for key in ("predicate_code", "probe_code", "bridge_code", "solver_code"):
                        if repair.get(key, "").strip():
                            programs[key] = repair[key]
                    method = None
                    rebound = None
                    predicate_id = self._reserve_id(ClaimKind.PREDICATE)
                    receipt = self._observe(w, programs["predicate_code"], "predicate", w.public,
                                            subject_id=predicate_id)
        if not receipt or not receipt.passed:
            raise _Abstain("Invalid predicate")
        w.features = self._features(w.view, receipt)
        w.row["feature_digest"] = canonical_sha256(receipt.output)
        if method is None:
            predicate = self._node(w, ClaimKind.PREDICATE, "Passive representation",
                                   programs["predicate_code"], [receipt.receipt_id], scope=("family_tag",),
                                   node_id=predicate_id, origin_event="diagonal_transfer" if transfer else "")
            method = _Method(programs, predicate, transferred=bool(transfer), template_id=w.template_id)
            if rebound:
                method.transferred = rebound.transferred
                method.template_id = rebound.template_id
                method.defer_calibration = rebound.defer_calibration
                predicate.claim.origin_event = rebound.predicate.claim.origin_event
                predicate.claim.origin_step = rebound.predicate.claim.origin_step
            if transfer:
                # Passive replay can rebind a template before the revised probe
                # has ever worked. Defer incidental spending until a real trial.
                source = self.graph.nodes[transfer.source_id]
                method.defer_calibration = not any(
                    node.observation_map.channel_id == source.observation_map.channel_id
                    and node.claim.artifact_digest == source.claim.artifact_digest
                    for node in self.graph.nodes_of_kind(ClaimKind.PROBE).values())
            if not blind:
                self._cache_method(w, method)
        if not self._valid(w, method.predicate):
            raise _Abstain("Predicate has no active proof")
        method.acquisition = self._acquisitions.setdefault(self._calibration_key(w), _Acquisition())
        if method.probe:
            # A lens may depend on a different deployment's canary.
            if any(b.node_id in group for b in self._bridges.values() if b is not self._bridges.get(w.scope)
                   for group in method.probe.justifications):
                method = replace(method, probe=None, suffix=())
        return method

    def _replica(self, w: _Window) -> ReplicaSandbox:
        w.require_replica()
        return self.arena.open_replica(w.eid)

    def _canary(self, w: _Window, bridge_id: str) -> ExecutionReceipt:
        w.require_replica()
        query = w.semantics.bridge_query(w.view)
        canary = self.arena.check_bridge_probe(w.eid, query)
        consistent = w.semantics.bridge_contrast(query, canary)
        if consistent is False:
            w.replica_sealed = True
        measured = consistent is not None
        if measured and w.semantics.ordered:
            w.row["bridge_control"] = deepcopy(canary.payload)
        w.row.update(bridge_tested=True, bridge_negative_hit=measured and not consistent,
                     bridge_consistent=consistent if measured else None)
        error = "none" if consistent else "scientific_mismatch"
        return self._external(w, "canary", query, canary, passed=measured and consistent,
                              cost=canary.cost, error=error if measured else "execution_error",
                              subject_id=bridge_id)

    def _negative_bridge_key(self, w: _Window) -> NegativeBridgeKey:
        control = (type(w.semantics).__qualname__, w.semantics.bridge_query(w.view))
        return (*w.scope, self.graph.observation_protocol_version, canonical_sha256(control))

    def _reuse_negative_bridge(self, w: _Window, failure: _Failure) -> None:
        """A solver representation change cannot invalidate a measured control."""
        node, fact, _ = failure
        record = self.graph.counterexamples["ce:" + fact.receipt_id]
        if (w.semantics.recheck_bridge or not record.active
                or record.conflict_assumptions != frozenset({node.node_id})
                or record.scope_guard.evaluate(w.features) != KleeneValue.TRUE):
            return
        w.replica_sealed = True
        w.failure = failure
        w.historical_control = True
        w.probes = {"bridge_consistent": False}
        w.row.update(bridge_consistent=False, bridge_episodes_protected=True)
        self._trace_counterexample(w, record)

    def _check_bridge(self, w: _Window) -> None:
        if w.failure:
            return
        key = self._negative_bridge_key(w)
        old = self._bridges.get(w.scope)
        if old and not w.semantics.control_applies(w.view, self._controls.get(w.scope)):
            self._invalidate_bridge(w)
            old = None
        if old and key not in self._pending_bridge_recheck and self._valid(w, old):
            w.trust = old
            w.historical_control = True
            w.row["bridge_consistent"] = True
            if w.scope in self._controls:
                w.row["bridge_control"] = deepcopy(self._controls[w.scope])
            return
        if w.reserve_target:
            return
        if not w.frozen:
            self._freeze(w)
        self._inquire(w, "verify_bridge")
        replica = self._replica(w)
        if min(w.budget, replica.remaining_budget) <= 0 and w.semantics.control_cost(w.view) > 0:
            raise _Abstain("No bridge budget")
        bridge_id = self._reserve_id(ClaimKind.BRIDGE)
        fact = self._canary(w, bridge_id)
        if w.row["bridge_consistent"] is None:
            raise _Abstain("Bridge measurement unavailable")
        code = w.method.programs.get("bridge_code", "")
        check = self._execute(w, code, "check_bridge", replica if fact.passed else _SealedReplica(),
                              fact.output["payload"], subject_id=bridge_id)
        guard = KleeneGuard([GuardClause("family_tag", "==", w.scope[0]),
                             GuardClause("deploy_mode", "==", w.scope[1])])
        if fact.passed:
            if not check.passed or check.output is not True:
                raise _Abstain("Bridge program did not validate the canary")
            node = self._node(w, ClaimKind.BRIDGE, "Replica matches production", code,
                              [fact.receipt_id, check.receipt_id], guard=guard, scope=("family_tag",),
                              node_id=bridge_id)
            self._bridges[w.scope] = w.trust = node
            if not self._valid(w, node):
                raise _Abstain("Ungrounded bridge")
            if "bridge_control" in w.row:
                self._controls[w.scope] = deepcopy(w.row["bridge_control"])
            self._bridge_failures.pop(key, None)
            self._pending_bridge_recheck.discard(key)
            self._bridge_conflict_scopes.pop(key, None)
            return

        # Only the extrapolation to this deployment failed. The source law
        # and the successful deployment's certificate remain independently usable.
        prior = self._prior_bridge(w)
        target = self._node(w, ClaimKind.BRIDGE, "Replica trust extends to this deployment",
                            code, guard=guard, node_id=bridge_id)
        w.failure = self._suspend(w, target, fact, bridge=True,
                                  evidence={**fact.output, "negative_bridge_key": key})
        self._bridge_failures[key] = w.failure
        if prior:
            exclusion = GuardClause("deploy_mode", "==", w.scope[1])
            if exclusion not in prior.guard.exclusions:
                prior.guard.exclusions.append(exclusion)
        w.probes = {"bridge_consistent": False}

    def _invalidate_bridge(self, w: _Window) -> None:
        prior = self._bridges.pop(w.scope, None)
        self._controls.pop(w.scope, None)
        # This lens consumed the old bridge. Keep its code available for a
        # fresh measurement under a new canary without inheriting its proof.
        for method in (w.method, self._cached_method(w)):
            if prior and method and method.probe and any(
                    prior.node_id in group for group in method.probe.justifications):
                method.probe = None

    def _prior_bridge(self, w: _Window) -> EpistemicNode | None:
        return next((b for (family, mode), b in self._bridges.items()
                     if family == w.view.family_tag and mode != w.scope[1]), None)

    @staticmethod
    def _valid_bounds(bounds: Any) -> bool:
        if not isinstance(bounds, (list, tuple)) or not bounds:
            return False
        try:
            return all(
                isinstance(item, (list, tuple)) and len(item) >= 3 and item[0] is not None
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)
                        for v in item[1:3])
                and item[1] <= item[2]
                for item in bounds
            )
        except OverflowError:  # An integer can exceed the range accepted by isfinite.
            return False

    @staticmethod
    def _interval_rivals(bounds: list) -> dict:
        """For interval utilities, one world per possible optimistic challenger
        suffices to realize the worst regret of every deterministic action.
        """
        # Only a best lower bound and the largest other upper bound can
        # determine the minimax decision. Keep the top upper bound as well.
        indices = sorted(range(len(bounds)), key=lambda i: -bounds[i][2])[:2]
        indices.append(max(range(len(bounds)), key=lambda i: bounds[i][1]))
        return {str(i): {str(j): bounds[j][2 if i == j else 1] for j in indices} for i in indices}

    def _interval_decision(self, w: _Window, budget: float) -> bool:
        bounds = w.features.get("bounds")
        if not w.passive_complete or not self._valid_bounds(bounds):
            return False
        rivals = self._interval_rivals(bounds)
        name = w.method.probe.node_id if w.method.probe else "distinguish"
        option = ArbitrationOption(name, q_ext=max(0, max(r[2] for r in bounds)),
                                   rooted=self._valid(w, w.trust))
        decision = arbitrate(rivals, [option], budget=budget, allow_invention=False,
                             tau_regret=w.view.task_view.tolerance)
        w.row["pre_regret"] = decision.regret
        if decision.action == "Abstain":
            raise _Abstain("No affordable distinguishing option")
        if decision.action == name:
            return False
        w.probes = {**w.probes, "identified": bounds[int(decision.action)][0]}
        w.row["rho_bound"] = decision.regret
        return True

    @staticmethod
    def _bounded_evidence(w: _Window, replica) -> dict:
        """Keep measured gains without claiming the search exhausted all alternatives."""
        w.require_replica()

        def positive(value):
            try:
                utility = float(value)
            except (TypeError, ValueError, OverflowError):
                return False
            return not isinstance(value, bool) and isfinite(utility) and utility > 0

        out = w.probes
        observations = out.get("observations", [])
        if not isinstance(observations, list):
            observations = []
        if any(isinstance(o, dict) and isinstance(o.get("actions"), list)
               and w.semantics.validate(w.view, o["actions"]) is None and positive(o.get("utility"))
               for o in observations):
            return out
        # Some probes omit their winning batch from the summary. Only a paid
        # measurement of that whole action set can substantiate best_actions.
        best = out.get("best_actions")
        if isinstance(best, list) and w.semantics.validate(w.view, best) is None:
            value = _measurements(w.semantics, replica).get(w.semantics.action_key(best))
            if positive(value):
                measured = {"actions": best, "utility": value}
                return {**out, "observations": [*observations, measured]}
        raise _Abstain("Unresolved after bounded inquiry")

    def _retry_calibration(self, w: _Window, error: str) -> None:
        """A failed optional repair must leave the frozen passive action usable."""
        if not w.method.optional_calibration_attempts or not w.method.optional_calibrations_left:
            return
        try:
            repaired = self._method(w, blind=True, probe_error=error, probe_only=True)
            if "read_channel" not in repaired.programs["probe_code"]:
                return
            # Carry the attempt cap across repairs, including another empty response.
            if self._cached_method(w) is w.method:
                self._cache_method(w, repaired)
            w.method = repaired
            self._probe(w, retry=False)
        except _Abstain as exc:
            w.row["probe_fallback"] = str(exc)

    def _probe_fallback(self, w: _Window, error: _Abstain) -> None:
        """Discard failed program claims but preserve any verified measurements."""
        if w.replica_sealed:
            w.probes = {"bridge_consistent": False}
            return
        w.probes = {"observations": deepcopy(w.prior_observations)} if w.prior_observations else {}
        if not w.has_passive_structure:
            if not w.prior_observations:
                raise error
            w.probes = self._bounded_evidence(w, self._replica(w))
        w.row["probe_fallback"] = str(error)

    def _passive_measurements(self, w: _Window) -> None:
        """Only explicit host-supplied action utilities qualify, never predicate estimates."""
        rows = w.view.raw_passive_log.get("observations")
        if not isinstance(rows, list):
            return
        for row in rows:
            if (isinstance(row, dict) and type(row.get("utility")) in (int, float)
                    and isfinite(row["utility"]) and not w.semantics.validate(w.view, row.get("actions"))):
                w.prior_observations.append({"actions": list(w.semantics.action_key(row["actions"])),
                                             "utility": row["utility"]})
        if w.prior_observations:
            receipt = self._external(w, "passive_measurement", w.passive_digest, ProbeResult(
                True, 0.0, {"observations": deepcopy(w.prior_observations)}), passed=True)
            w.observation_receipts.append(receipt.receipt_id)

    def _merge_observations(self, w: _Window, out: dict, replica, receipt: ExecutionReceipt | None = None) -> dict:
        """Keep each measured batch once without altering either attempt's receipt."""
        if receipt is None:
            # Legacy unbound calls used RHT2DEngine._merge_observations(window, ...).
            w, out, replica, receipt = self, w, out, replica
            semantics = getattr(w, "semantics", SetArenaSemantics())
        else:
            semantics = self.semantics
        previous = len(w.prior_observations)
        seen = {semantics.action_key(row["actions"]) for row in w.prior_observations}
        for batch, value in _measurements(semantics, replica).items():
            if batch in seen or (hasattr(w, "view") and semantics.validate(w.view, batch)):
                continue
            w.prior_observations.append({"actions": list(batch), "utility": value})
        if len(w.prior_observations) > previous:
            if isinstance(receipt, ExecutionReceipt):
                # A successful program can also omit or misstate what it measured.
                # Seal the host observations separately without rebilling the trial.
                receipt = self._external(
                    w, "measurement", receipt.receipt_id,
                    ProbeResult(True, 0.0, {"observations": w.prior_observations[previous:]}),
                    passed=True, code_digest=receipt.code_digest, scope_digest=receipt.scope_digest,
                    subject_id=receipt.receipt_id,
                )
            w.observation_receipts.append(receipt.receipt_id)
        if not w.prior_observations and "observations" not in out:
            return out
        return {**out, "observations": deepcopy(w.prior_observations)}

    def _calibration_key(self, w: _Window) -> _CalibrationKey:
        # Flat keeps the same host scope without exposing a new predicate feature.
        schema = (w.features["public_schema_digest"] if self._cow
                  else self._public_schema_digest(w.view, w.features["objective"]))
        space = canonical_sha256((w.view.action_budget, w.view.available_actions, w.semantics.channel_ids(w.view)))
        channel = (*w.scope, self.graph.observation_protocol_version, space, schema)
        # Raw measurements and authored dictionaries belong to the exact budget pair.
        return channel, w.parameters

    def _calibration_scope(self, w: _Window) -> str:
        return canonical_sha256(self._calibration_key(w)[0])

    def _decoder_scope(self, w: _Window, parameters_digest: str = "") -> _CalibrationKey:
        """A hidden decision may consult a certified mapping fitted at another probe budget."""
        local = self._calibration_key(w)
        if local in self._calibration_contexts or w.row["control_eligible"]:
            return local
        digest = canonical_sha256(w.programs.get("probe_code", ""))
        key = self._certified_channels.get((local[0], digest))
        if key and (not parameters_digest or parameters_digest == key[2]) and self._decoder_certificates[key].ready:
            # A changed or sham-masked mapping invalidates the original certificate.
            params = w.decoder_parameters(self._calibration_contexts[key[0]])
            if len(params) == 2 and canonical_sha256(params) == key[2]:
                return key[0]
        return local

    def _certificate(self, w: _Window, raw: dict | None = None) -> CalCertificate:
        if raw is None:
            raw = self._calibration_contexts.get(self._decoder_scope(w), {})
        # The decoder is embedded in the probe. Conservatively bind the whole
        # implementation, separately from the parameters the host can execute.
        digest = canonical_sha256(w.programs.get("probe_code", ""))
        params = canonical_sha256(w.decoder_parameters(raw))
        key = self._decoder_scope(w, params)
        previous = self._decoder_certificates.get((key, digest, params))
        return previous or CalCertificate(digest, key[0][2], w.view.available_actions, (), (), (),
                                          canonical_sha256(key[0]), parameters_digest=params)

    def _calibration_input(self, w: _Window) -> dict:
        key = self._decoder_scope(w)
        raw = self._calibration_contexts.get(key, {})
        if key == self._calibration_key(w):
            context = deepcopy(raw)
        else:
            # Only the certified mapping crosses budgets, without raw fields or offset multiples.
            channel, offset = w.decoder_parameters(raw)
            context = dict(channel=channel, offset=offset)
        if context:
            cert = self._certificate(w)
            context.update(ready=cert.ready, host_certified=cert.ready, status=cert.status)
        return context

    def _channel_read(self, w: _Window, channel: str, result: ProbeResult, replica: ReplicaSandbox) -> None:
        """Seal the host read and any prediction before the probe can see the signal."""
        cert = self._certificate(w)
        receipt = self._external(
            w, "read_channel", channel, result, passed=True, code=w.programs["probe_code"],
            subject_id=w.method.predicate.node_id if w.method else "flat_predicate",
            scope_digest=cert.valid_scope,
        )
        signal = result.payload.get("encoded_signal", result.payload.get("signal"))
        if type(signal) is not int:
            return
        w.channel_reads.append((channel, signal, receipt.receipt_id))
        if (not cert.ready or w.row["control_eligible"] or w.decode_commitment or w.prior_observations
                or any(r["ok"] and r["method"] == "step_batch" for r in replica.inspect_state()["history"])
                or any(case.episode_id == w.eid for case in self._cases)):
            return
        params = w.decoder_parameters(self._calibration_contexts[self._decoder_scope(w)])
        prediction = w.semantics.decode({channel: signal}, cert.candidate_space, params)
        if not prediction or w.semantics.validate(w.view, prediction):
            return
        commitment = DecodeCommitment(cert.decoder_digest, ((channel, signal),), prediction,
                                      len(self.ledger) + 1, None)
        self._external(w, "decode_commitment", (receipt.receipt_id, cert.parameters_digest),
                       commitment, passed=True, code_digest=cert.decoder_digest, scope_digest=cert.valid_scope)
        w.decode_commitment = commitment
        w.row["decode_commitment"] = asdict(commitment)

    def _acquire_control(self, w: _Window) -> ControlObservation | None:
        """Only public evidence and actual reads enter the raw store, regardless of probe output."""
        if not w.channel_reads or not w.row["control_eligible"] or w.row["bridge_consistent"] is not True:
            return None
        key = self._calibration_key(w)
        samples = self.control_observations.setdefault(key, [])
        winner = w.semantics.visible_control(w.view)
        signals = tuple((channel, value) for channel, value, _ in w.channel_reads)
        measurements = tuple(rid for _, _, rid in w.channel_reads)
        control = self._external(
            w, "calibration_control", (w.passive_digest, measurements),
            ProbeResult(True, 0.0, {"winner": winner, "channel_signals": signals}), passed=True,
            code=w.programs["probe_code"], scope_digest=canonical_sha256(key[0]),
        )
        sample = ControlObservation(control.scope_digest, w.passive_digest, winner, signals,
                                    measurements, control.receipt_id)
        w.row["control_acquired"] = True
        w.row["distinct_control_added"] |= all(s.winner != winner for s in samples)
        samples.append(sample)
        return sample

    def _fit_decoder(self, w: _Window, key: _DecoderKey, parameters: tuple) -> tuple[tuple[str, ...], ...]:
        """Compare isolated outputs to host labels outside the decoder."""
        matches = {}
        for sample in self.control_observations[key[0]]:
            action = w.semantics.decode(dict(sample.channel_signals), w.view.available_actions, parameters)
            if action:
                if w.semantics.action_key(action) != w.semantics.action_key(sample.winner):
                    self.decoder_candidates.pop(key, None)
                    return ()
                matches[sample.winner] = sample.control_receipt
        if len(matches) >= 2:
            self.decoder_candidates[key] = DecoderCandidate(key[1], key[2], tuple(matches.values()), len(self.ledger))
        return tuple(matches)

    def _certify_probe(self, w: _Window, out: dict, *, paid_control: bool,
                       sample: ControlObservation | None) -> dict:
        """Normalize claims before sealing the probe receipt. No production outcome can fit a decoder."""
        # The sandbox has detached this JSON tree. Strip authority from every
        # embedded claim, including siblings of an envelope's payload. Only the
        # one result passed to the solver can receive a host-issued status.
        stack = [out]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                stack.extend(item.values())
                claim = item.get("calibration")
                if "calibration" in item and not isinstance(claim, dict):
                    item["calibration"] = {}
                elif claim:
                    w.row["cal_claimed"] |= bool(claim.get("ready"))
                    for key in ("cal_certified", "cal_reused", "cal_helped", "decoder_identified",
                                "measurement_receipts", "validation_receipts", "distinct_controls"):
                        claim.pop(key, None)
                    claim.update(host_certified=False, status="WAITING")
                    if "ready" in claim or "signal" not in claim:
                        claim["ready"] = False
        payload = out
        if "payload" in out and "ok" in out:
            if not out["ok"] or not isinstance(out["payload"], dict):
                return out
            payload = out["payload"]
        raw = payload.get("calibration")
        if not w.channel_reads and not raw and not paid_control:
            if isinstance(raw, dict):
                w.row["calibration"] = {"host_certified": False, "ready": False, "status": "WAITING"}
            return out
        proposed = raw if isinstance(raw, dict) else {}
        scope = self._calibration_key(w)
        active = self._certificate(w)
        cert = self._certificate(w, proposed) if proposed else active
        key = self._decoder_scope(w, cert.parameters_digest), cert.decoder_digest, cert.parameters_digest
        stalled = self._stalled_controls.setdefault(key, set())
        measurements = [rid for s in self.control_observations.get(scope, ()) for rid in s.measurement_receipts]
        measurements.extend(rid for _, _, rid in w.channel_reads)
        controls = cert.distinct_controls
        ready = cert.ready
        if sample:
            parameters = w.decoder_parameters(proposed)
            if parameters:
                controls = self._fit_decoder(w, key, parameters)
                ready = len(controls) >= 2
            elif w.semantics.verified_control(w.view, proposed, dict(sample.channel_signals)):
                # Preserve partial, explicitly verified samples from the legacy protocol.
                controls = tuple(dict.fromkeys((*controls, sample.winner)))
        if ready or len(controls) > len(cert.distinct_controls):
            stalled.clear()
        elif paid_control and (not sample or w.row["distinct_control_added"]):
            stalled.add(w.passive_digest)
        status = "READY" if ready else "DORMANT" if len(stalled) >= 2 else "WAITING"
        cert = replace(cert, measurement_receipts=tuple(dict.fromkeys((*cert.measurement_receipts, *measurements))),
                       distinct_controls=controls, ready=ready, status=status)
        self._decoder_certificates[key] = cert
        self.cal_certificates[w.view.family_tag, cert.channel_protocol] = cert
        w.row["distinct_controls"] = len(cert.distinct_controls)
        prediction = w.decode_commitment
        reported = payload.get("decoded") or payload.get("best_actions")
        reused = bool(prediction and active.ready and ready and active.parameters_digest == cert.parameters_digest
                      and isinstance(reported, list) and all(isinstance(a, str) for a in reported)
                      and w.semantics.action_key(reported) == w.semantics.action_key(prediction.predicted_action))
        certified = bool(ready and (sample or reused))
        identified = key in self.decoder_candidates or bool(
            w.decoder_parameters(proposed) and proposed.get("channel") in w.semantics.channel_ids(w.view))
        w.row.update(decoder_identified=identified, cal_certified=certified)
        if not isinstance(raw, dict) and not paid_control:
            if certified:
                w.row["calibration"] = self._calibration_input(w)
            return out
        # Preserve the host-only paths of copied template fields on this tree.
        params = deepcopy(proposed)
        params.update(host_certified=certified, status=status if not ready or certified else "WAITING")
        if "ready" in proposed or certified or not sample or "signal" not in proposed:
            params["ready"] = certified
        if sample or paid_control:
            self._calibration_contexts[scope] = deepcopy(params)
            if sample and cert.ready:
                self._certified_channels[scope[0], cert.decoder_digest] = key
        w.row["calibration"] = params
        payload["calibration"] = params
        return out

    def _decode_matters(self, w: _Window, key: _DecoderKey, solver_digest: str) -> bool:
        """Change one signal to a different fitted control, holding the public view fixed.

        Both the probe's prediction and the committed selector must follow
        that intervention. The isolated sandbox cannot mutate the real ledger,
        execute a replica, or supply outcomes to the decision maker.
        """
        candidate = self.decoder_candidates.get(key)
        if not candidate or not w.decode_context:
            return False
        prediction = w.decode_commitment
        action_key = w.semantics.action_key
        chosen = action_key(prediction.predicted_action)
        other = next((s for s in self.control_observations[key[0]]
                      if s.control_receipt in candidate.fitted_controls and action_key(s.winner) != chosen), None)
        if not other:
            return False
        channel, original = prediction.measured_signals[0]
        readings = {ch: ProbeResult(**self.ledger.get(rid).output) for ch, _, rid in w.channel_reads}
        if channel not in readings or channel not in dict(other.channel_signals):
            return False
        sandbox = SafeCodeSandbox(timeout_s=self.sandbox.timeout_s, max_operations=self.sandbox.max_operations)
        report = "decoded" if w.probes.get("decoded") else "best_actions"
        if not w.probes.get(report) or action_key(w.probes[report]) != chosen:
            return False
        # Reproduce the original first to exclude differences due to replay
        # itself. A verification request carries no new measured reward here.
        target = action_key(other.winner)
        verification_cost = (self.ledger.get(prediction.validation_receipt).output["cost"]
                             if prediction.validation_receipt else 0.0)
        for signal, expected in ((original, chosen), (dict(other.channel_signals)[channel], target)):
            payload = readings[channel].payload
            payload["encoded_signal" if "encoded_signal" in payload else "signal"] = signal
            replay = _SignalReplay(readings, *w.decode_start, verification_cost)
            trial, _ = sandbox.execute(self.programs_by_digest[key[1]], "run_probe", replay, w.decode_context)
            out = trial.output if trial.passed else {}
            if "payload" in out and "ok" in out:
                out = out["payload"] if out["ok"] and isinstance(out["payload"], dict) else {}
            result = out.get(report)
            if (not isinstance(result, list) or any(not isinstance(a, str) for a in result)
                    or action_key(result) != expected
                    or bool(replay.verification) != bool(prediction.validation_receipt)
                    or (replay.verification and action_key(replay.verification) != expected)):
                return False
        probes = deepcopy(w.probes)
        probes[report] = result
        if prediction.validation_receipt:
            # The selector can consume the verified batch via observations.
            # Relabel only that prediction, keeping the measured score fixed.
            for row in probes.get("observations", ()):
                if action_key(row["actions"]) == chosen:
                    row["actions"] = result
        solve, _ = sandbox.execute(self.programs_by_digest[solver_digest], "solve", w.public, w.features, probes,
                                   validate_actions=w.semantics.validate)
        return solve.passed and action_key(solve.output) == target

    def _validate_decode(self, w: _Window, production: ExecutionReceipt) -> None:
        prediction = w.decode_commitment
        if not w.certified_prediction:
            return
        if w.semantics.action_key(prediction.predicted_action) != w.semantics.action_key(production.output["chosen_actions"]):
            return
        cert = self._certificate(w)
        if not cert.ready or cert.decoder_digest != prediction.decoder_digest:
            return
        key = self._decoder_scope(w), cert.decoder_digest, cert.parameters_digest
        w.row["cal_reused"] = self._decode_matters(w, key, production.code_digest)
        if not w.row["cal_reused"] or not production.passed or not production.output["optimal"]:
            return
        cert = replace(cert, validation_receipts=(*cert.validation_receipts, production.receipt_id))
        self._decoder_certificates[key] = cert
        self.cal_certificates[w.view.family_tag, cert.channel_protocol] = cert
        if not prediction.validation_receipt:
            w.row["decode_commitment"] = asdict(replace(prediction, validation_receipt=production.receipt_id))
        w.row["cal_helped"] = production.utility > 0 and not w.row["baseline_action"]

    def _run_experiment(self, w: _Window, calibration: dict, rivals=None
                        ) -> tuple[ExecutionReceipt | None, dict | None]:
        """Execute and meter a probe identically for both memory organizations."""
        method = w.method
        template = method.programs.get("template") if method and self.template_metadata_visible else None
        code = w.programs.get("probe_code", "")
        if w.demoted_probe and w.demoted_probe == code:
            raise _Abstain("Transferred probe demoted by lifecycle gate")
        replica = self._replica(w)
        budget = min(replica.remaining_budget, w.budget)
        channels = list(w.semantics.channel_ids(w.view))
        cert = self._certificate(w)
        complete = w.passive_complete
        replica = _FreezeOnSpendReplica(replica, self, w)
        scope = self._calibration_key(w)
        controls = self.control_observations.get(scope, ())
        package = {k: w.programs.get(k) for k in ("predicate_code", "probe_code", "bridge_code", "template")}
        package_digest = canonical_sha256(package)
        context = {"public": w.public, "features": {**w.features, "complete": complete}, "calibration": calibration,
                   "bridge_consistent": w.row["bridge_consistent"], "channel_ids": channels, "probe_budget": budget,
                   "passive_decision": list(w.row["baseline_action"]),
                   "control_observations": [{"winner": c.winner, "channel_signals": dict(c.channel_signals)}
                                            for c in controls],
                   "prior_observations": deepcopy(w.prior_observations),
                   "suffix": list(method.suffix) if method else [],
                   "rivals": list(rivals) if rivals else [],
                   "template": deepcopy(template) if isinstance(template, dict) else {}}
        # The previous certificate may guide the attempt. The attempt itself
        # needs a fresh channel reading to report a certified result.
        w.decode_commitment = None
        w.decode_context = None
        w.row.update(decoder_identified=cert.ready, cal_certified=False, cal_claimed=False, cal_reused=False)
        if calibration:
            w.row["calibration"] = {**calibration, "ready": False, "host_certified": False,
                                    "status": "WAITING" if cert.ready else cert.status}
        # A cooperative search may resume from verified observations. Each
        # continuation is a separate capped, metered dispatch with its own receipt.
        limit = probe_trial_limit(w.semantics.ordered)
        for attempt in range(1 if w.upgrade else 4):
            retry = any(r["kind"] == "probe" for r in w.row["receipts"])
            kind = ("probe_upgrade" if w.upgrade else "compare_solvers" if rivals else
                    "probe_retry" if retry else "calibrate" if complete else "probe")
            verified = not rivals and self._verified_action(w)
            # The first observation on a hidden task, a required comparison,
            # and independent calibration controls are not redundant retries.
            control = w.semantics.visible_control(w.view) if complete else ()
            new_control = bool(control and all(s.winner != control for s in controls))
            # A visible control is host-verified even when the flat solver
            # has yet to produce its baseline action.
            if (kind == "calibrate" and control and not new_control
                    and sum(s.winner == control and self.ledger.get(s.control_receipt).code_digest == cert.decoder_digest
                            for s in controls) >= 2):
                w.row.setdefault("suppressed_inquiries", []).append(kind)
                return None, None
            option = self._option(w, kind, code, verified=verified,
                                  required=bool(rivals or w.row.get("probe_fallback") or (not retry and not w.upgrade
                                                            and (not verified or new_control))))
            if not option:
                if attempt:
                    break
                return None, None
            w.channel_reads.clear()
            start = replica.spent_cost
            w.decode_start = start, replica.remaining_budget

            def normalize(out):
                paid_control = complete and not rivals and bool(w.channel_reads or replica.spent_cost > start)
                return self._certify_probe(w, out, paid_control=paid_control, sample=self._acquire_control(w))

            receipt = self._observe(w, code, "probe", replica, context, normalize_output=normalize,
                                    package_digest=package_digest)
            if receipt is None:
                raise _RetryableProbe("Probe quarantined")
            if receipt.passed and w.certified_prediction:
                w.decode_context = deepcopy(context)
            if not receipt.passed:
                self._acquire_control(w)
            previous = len(w.prior_observations)
            payload = receipt.output if receipt.passed else None
            if payload and "payload" in payload and "ok" in payload:
                payload = payload["payload"] if payload["ok"] else None
            valid = isinstance(payload, dict)
            merged = self._merge_observations(w, payload if valid else {}, replica, receipt)
            progressed = receipt.passed and bool(len(w.prior_observations) > previous or w.channel_reads)
            w.attempts.append((*option, receipt.cost, receipt.code_digest if progressed else ""))
            if w.prior_observations:
                w.probes = {**w.probes, "observations": merged["observations"]}
            if (not valid or merged.get("continue_probe") is not True
                    or len(w.prior_observations) - previous < limit or w.budget <= 0):
                break
            context.update(prior_observations=deepcopy(w.prior_observations),
                           probe_budget=min(w.budget, replica.remaining_budget))
        return receipt, merged if valid else None

    @staticmethod
    def _covered_actions(w: _Window) -> bool:
        """Certify exhaustive measurement only for small public action spaces."""
        measured = {w.semantics.action_key(o["actions"]) for o in w.prior_observations}
        words = permutations if w.semantics.ordered else combinations
        for index, word in enumerate(words(w.view.available_actions, w.view.action_budget)):
            if index >= 64:
                return False
            if not w.semantics.validate(w.view, list(word)) and w.semantics.action_key(word) not in measured:
                return False
        return bool(measured)

    def _unresolved_retry_error(self, w: _Window, *, reused: bool) -> str | None:
        """None ends the search. An opening probe can request repair with an empty error."""
        ordered_transfer = w.semantics.ordered and reused
        # Flat can dispatch its solver directly on an exhaustive paid sample.
        if (w.flat or ordered_transfer) and self._covered_actions(w):
            return None
        if ordered_transfer:
            # A transferred template can exhaust its own orders before the target does.
            return (f"Transferred probe unresolved at action_budget={w.view.action_budget}. "
                    "Use prior_observations to test diverse untested complete legal orders. "
                    "Reset before the next buffered trial.")
        return None if w.probes.get("budget_exhausted") else ""

    def _trial_probe(self, w: _Window, *, retry_unresolved=False) -> None:
        """Run a bounded investigation without adding any graph nodes."""
        if not w.programs.get("probe_code"):
            raise _RetryableProbe("No healthy probe available")
        receipt, out = self._run_experiment(w, self._calibration_input(w))
        if receipt is None:
            return
        if not receipt.passed or (w.semantics.ordered and out is None):
            if len(w.prior_observations) >= probe_trial_limit(w.semantics.ordered):
                w.probes = self._bounded_evidence(w, self._replica(w))
                return
            raise _RetryableProbe("Probe execution failed" if not receipt.passed else "Probe returned no evidence")
        if out is None:
            raise _Abstain("Probe returned no evidence")
        w.probes = out
        if out.get("resolved", w.passive_complete) is not True:
            if retry_unresolved and w.flat:
                error = self._unresolved_retry_error(w, reused=bool(w.flat.source or w.flat.cached_trial))
                if error is not None:
                    raise _RetryableProbe(error or "Unresolved after partial measurement", unresolved=True)
            w.probes = self._bounded_evidence(w, self._replica(w))

    def _probe(self, w: _Window, *, rivals=None, retry=True) -> None:
        w.require_replica()
        method = w.method
        code = method.programs.get("probe_code", "")
        cert = self._certificate(w)
        calibration = self._calibration_input(w)
        # A predicate's calibration key cannot authorize a batch-only search
        # on a complete log.
        batch_only = "step_batch" in code and "read_channel" not in code
        pending = (w.features.get("calibration_key") is not None and not cert.ready and not batch_only
                   and cert.decoder_digest != method.acquisition.fitted_probe_digest)
        complete = w.passive_complete
        w.row["calibration"] = deepcopy(calibration) or None
        w.row.update(cal_certified=cert.ready, decoder_identified=cert.ready,
                     distinct_controls=len(cert.distinct_controls))
        if not rivals and self._valid_bounds(w.features.get("bounds")):
            if complete:
                if self._interval_decision(w, min(w.budget, self._replica(w).remaining_budget)):
                    return
            else:
                # Incomplete views supply a diagnostic only, never a decision certificate.
                rivals_by_action = self._interval_rivals(w.features["bounds"])
                w.row["pre_regret"], _ = compute_minimax_decision_regret(rivals_by_action)
        if complete and not rivals and (cert.status == "DORMANT" or (w.demoted_probe and w.demoted_probe == code)):
            return
        # A generated predicate need not expose the scripted calibration key.
        # Only channel-capable probes get an optional pass on a visible control.
        optional_calibration = complete and not pending and not rivals
        if optional_calibration and (not w.trust or not method.can_calibrate(w, cert)):
            return
        replica = self._replica(w)
        budget = min(replica.remaining_budget, w.budget)
        if budget <= 0 and w.semantics.control_cost(w.view) > 0:
            if complete and not rivals:
                return
            raise _Abstain("Probe budget exhausted")
        if (method.probe_error or self._quarantined(w, "probe", code)
                or (method.probe and not self._valid(w, method.probe))):
            if optional_calibration or not self._can_retry_probe(w, replica):
                if complete and not rivals:
                    return
                raise _Abstain("No probe repair budget")
            w.method = self._method(w, blind=True, probe_error=method.probe_error)
            return self._probe(w, rivals=rivals, retry=False)
        kind = "compare_solvers" if rivals else "calibrate" if complete or pending else "distinguish"
        self._inquire(w, kind,
                      [method.predicate.node_id, w.trust.node_id, canonical_sha256(code)])
        receipt, out = self._run_experiment(w, calibration, rivals)
        if receipt is None:
            return
        duplicate = w.row["control_acquired"] and not w.row["distinct_control_added"]
        if optional_calibration and not duplicate:
            method.acquisition.attempts_left -= 1
            if receipt.cost > 0:
                method.acquisition.controls_left -= 1
        if not receipt.passed or (w.semantics.ordered and out is None):
            err = receipt.error_detail or "Probe returned no evidence"
            # Evict the failed source from this window as well as the cache. A
            # temporary retry cannot replace the working passive representation.
            passive = method.programs.copy()
            passive.pop("probe_code", None)
            w.method = replace(method, programs=passive, probe=None, suffix=(),
                               probe_error=err, failed_probe_code=code)
            cached = self._cached_method(w)
            if cached is method:
                self._cache_method(w, w.method)
            elif cached and cached.probe_error:
                self._cache_method(w, replace(cached, probe_error=err, failed_probe_code=code))
            # With a full sample already paid for, try the measured actions
            # before requesting another experiment.
            if len(w.prior_observations) >= probe_trial_limit(w.semantics.ordered):
                w.probes = self._bounded_evidence(w, replica)
                return
            can_retry = retry and self._can_retry_probe(w, replica)
            if can_retry and optional_calibration and receipt.cost == 0:
                return self._retry_calibration(w, err)
            if can_retry and not optional_calibration:
                w.method = self._method(w, blind=True, probe_error=err)
                return self._probe(w, rivals=rivals, retry=False)
            if complete and not rivals:
                return
            raise _Abstain("Probe execution failed")
        if out is None:
            if optional_calibration:
                return
            raise _Abstain("Probe returned no evidence")
        if optional_calibration:
            update = out.get("calibration")
            if receipt.cost == 0 and update == {} and retry and self._can_retry_probe(w, replica):
                return self._retry_calibration(
                    w, "Optional calibration returned empty calibration without reading channels")
            if not isinstance(update, dict) or not update:
                return
            if receipt.cost == 0 and not duplicate:
                method.acquisition.controls_left -= 1
            if out.get("resolved", True) is not True:
                return
        w.probes = out
        if out.get("resolved", complete and not rivals) is not True:
            error = self._unresolved_retry_error(w, reused=method.transferred or not w.opening)
            if retry and error is not None and self._can_retry_probe(w, replica, unresolved=True):
                features, digest = w.features, w.row["feature_digest"]
                try:
                    w.method = self._method(w, blind=True, probe_error=error)
                    return self._probe(w, rivals=rivals, retry=False)
                except _Abstain:
                    if not w.prior_observations:
                        raise
                    # A rejected replacement cannot erase a paid result or
                    # certify it under the replacement's feature schema.
                    w.method, w.features = method, features
                    w.probes = {**out, "observations": deepcopy(w.prior_observations)}
                    w.row.update(feature_digest=digest, calibration=calibration or None)
            w.probes = self._bounded_evidence(w, replica)
        w.receipt = receipt
        self._bind_probe(w, receipt)
        if not self._valid(w, method.probe):
            raise _Abstain("Probe evidence ungrounded")
        if isinstance(out.get("calibration"), dict) and out["calibration"]:
            if w.row["cal_certified"]:
                method.acquisition.fitted_probe_digest = receipt.code_digest
            method.predicate.observation_map = replace(
                method.predicate.observation_map, calibration_params=deepcopy(out["calibration"]),
            )
            method.probe.justifications[0] |= {receipt.receipt_id}
            w.row["calibration"] = out["calibration"]
        self._compile_suffix(w)
        cached = self._cached_method(w)
        # A one-window probe repair may need its own features. It cannot
        # publish a different predicate through the experiment cache.
        if not cached or cached.predicate is method.predicate:
            self._cache_method(w, method)

    def _bind_probe(self, w: _Window, receipt: ExecutionReceipt) -> None:
        method = w.method
        if not method.probe:
            roots = {method.predicate.node_id, w.trust.node_id, receipt.receipt_id, *w.observation_receipts}
            method.probe = self._node(w, ClaimKind.PROBE, "Distinguish rival actions",
                                      method.programs["probe_code"], roots, scope=("family_tag",))
            self.graph.add_bridge(VerticalLens(
                "lens:" + method.probe.node_id, method.predicate.node_id, method.probe.node_id,
                w.trust.node_id, permission_tier=_GUIDANCE,
            ))
        if self._cow:
            self._support_observation(w, "probe", method.programs["probe_code"], receipt, method.probe.node_id)

    def _upgrade_scope(self, w: _Window) -> str:
        parameters = (w.parameters, w.features["public_schema_digest"]) if self._cow else w.view.action_budget
        return canonical_sha256((w.scope, type(w.semantics).__name__, parameters,
                                 self.graph.version_for(w.features), self.graph.observation_protocol_version))

    def _probe_interface(self, w: _Window, representation: str = "") -> tuple:
        # Opening and steady-state contexts affect accounting only. Reuse
        # across families still requires a new trial on the target deployment.
        budgets = w.parameters if self._cow else (w.view.action_budget, w.view.probe_budget)
        return (type(w.semantics), *budgets,
                representation or w.features.get("representation"), tuple(sorted(w.view.coarse_features)))

    @staticmethod
    def _signals(w: _Window) -> list:
        # Include earlier continuations, even if the last probe read nothing.
        return [(r["input_digest"], r["output"]["payload"]) for r in w.row["receipts"]
                if r["kind"] == "read_channel" and r["passed"]]

    def _evidence_signature(self, w: _Window, *, source_refs: tuple[str, ...] = ()) -> str:
        """Host evidence available before scoring, independent of execution IDs."""
        observations, signals = w.prior_observations, self._signals(w)
        if source_refs:
            # Compare the same actions and channels in source order. Only
            # remeasured values can change, regardless of extra trial coverage.
            refs = [self.ledger.get(rid) for rid in source_refs]
            measured = {w.semantics.action_key(o["actions"]): o for o in observations}
            readings = dict(signals)
            observations = [measured.get(w.semantics.action_key(o["actions"]), o)
                            for r in refs if r.kind in ("measurement", "passive_measurement")
                            for o in r.output["payload"]["observations"]]
            signals = [(r.input_digest, readings.get(r.input_digest, r.output["payload"]))
                       for r in refs if r.kind == "read_channel" and r.passed]
        return canonical_sha256((self._upgrade_scope(w), self._trial_context(w),
                                 w.features.get("representation"), w.row["bridge_consistent"],
                                 w.control_inputs, observations, signals))

    def _trial_context(self, w: _Window) -> tuple:
        return (self._representation_scope(w.view), w.passive_digest, canonical_sha256(w.view.context))

    def _trial_key(self, w: _Window) -> tuple:
        return (self._trial_context(w), canonical_sha256(w.programs.get("probe_code", "")),
                self._evidence_signature(w))

    def _trial_solver(self, w: _Window, **feedback) -> str | None:
        w.trial_cache_id = ""
        key = self._trial_key(w)
        programs = self._trial_programs.get(key)
        if programs and self._reuse_allowed(w, "trial_cache", None, identity=canonical_sha256(key),
                                             digest=canonical_sha256(programs["solver_code"])):
            w.trial_cache_id = canonical_sha256(key)
            # Reuse the synthesis only. Execution, scope, health, trial proof
            # and scoring still require new receipts in the current window.
            w.row["synthesis_deduplicated"] = True
            if w.flat:
                w.flat.source = self.archive[programs["archive_index"]]
            return programs["solver_code"]
        return self._propose(w, "propose_hypotheses_and_inquiries", features=w.features,
                             observations=w.probes, **feedback).get("solver_code")

    def _queue_upgrades(self, w: _Window) -> None:
        if w.failure or not (w.method or w.flat):
            return
        scope = self._upgrade_scope(w)
        if not w.proposed_probes and not self._pending_upgrades.get(scope) and not self._deferred_upgrades:
            return
        source = canonical_sha256(w.programs.get("probe_code", ""))
        signature = self._evidence_signature(w)
        executed = {r["code_digest"] for r in w.row["receipts"] if r["kind"] == "probe"}
        pending = self._pending_upgrades.setdefault(scope, [])
        refs = tuple(r["receipt_id"] for r in w.row["receipts"]
                     if r["kind"] in ("production", "probe", "read_channel"))
        needs_upgrade = w.row.get("conditional_selector", False)
        if w.evidence and w.evidence.probe_digest == source and (w.evidence.paid_receipts or needs_upgrade):
            refs = (*w.evidence.paid_receipts, *refs)
            if needs_upgrade:
                # A previous synthesis may never have been tried on this
                # evidence. Reuse only its code, with fresh comparison receipts.
                deferred = self._deferred_upgrades.pop((scope, source, signature), None)
                if deferred:
                    w.proposed_probes[canonical_sha256(deferred)] = deferred
            # Compare remaining candidates against the latest incumbent, including
            # any upgrade just promoted. Reuse no measurements on the new task.
            pending[:] = [replace(p, source_probe_digest=source, evidence_refs=refs, evidence_signature=signature)
                          if p.evidence_refs or needs_upgrade else p for p in pending]
        for digest, code in w.proposed_probes.items():
            if (digest == source or digest in executed or (scope, source, digest, signature) in self._attempted_upgrades
                    or any(p.candidate_probe_code == code for p in pending)):
                continue
            # A preliminary bundle predating the active experiment is an
            # alternative only once the installed inquiry has shown a shortfall.
            preliminary = digest in w.provisional_probes and not needs_upgrade
            pending.append(PendingInquiryUpgrade(source, code, () if preliminary else refs, scope,
                                                 evidence_signature=signature))
            w.row.setdefault("queued_probes", []).append(digest)

    def _prefer_local_probe(self, w: _Window, scope: str) -> None:
        """Offer a cheaper, previously successful inquiry through the ordinary trial gate."""
        def mean_price(code):
            return self._mean_probe_price(w, w.features["representation"], code)

        source = w.programs.get("probe_code")
        digest = canonical_sha256(source)
        pending = self._pending_upgrades.setdefault(scope, [])
        interface = self._probe_interface(w)
        local = self._local_probes.get(interface, ())
        signature = self._evidence_signature(w)
        refs = self._last_probe_refs.get((w.view.family_tag, interface, digest), ())
        price = mean_price(source)
        code = next((c for c in sorted(local, key=lambda c: (mean_price(c), c))
                     if mean_price(c) < price and not self._quarantined(w, "probe", c)
                     and (scope, digest, canonical_sha256(c), signature) not in self._attempted_upgrades), None)
        if not code:
            code = next((c for c in w.proposed_probes.values() if c != source), None)
        if refs and code and code != source and not any(p.candidate_probe_code == code for p in pending):
            pending.insert(0, PendingInquiryUpgrade(digest, code, refs, scope, evidence_signature=signature))
            w.row["local_probe_alternative"] = canonical_sha256(code)

    def _try_upgrade(self, w: _Window) -> bool:
        """One fresh metered trial. Keep both the incumbent and its proof intact."""
        scope = self._upgrade_scope(w)
        if w.upgrade or w.budget <= 0 or w.row["bridge_consistent"] is False or w.passive_complete:
            return False
        if w.demoted_probe:
            self._prefer_local_probe(w, scope)
        pending = self._pending_upgrades.get(scope)
        if not pending:
            return False
        item = next((p for p in pending if p.evidence_refs and not p.attempts
                     and p.candidate_probe_code != w.programs.get("probe_code")
                     and (scope, p.source_probe_digest, canonical_sha256(p.candidate_probe_code),
                          p.evidence_signature) not in self._attempted_upgrades
                     and not self._quarantined(w, "probe", p.candidate_probe_code)), None)
        if not item:
            return False
        pending.remove(item)
        code = item.candidate_probe_code
        digest = canonical_sha256(code)
        w.upgrade = replace(item, attempts=item.attempts + 1)
        w.previous_probe_code = w.programs.get("probe_code", "")
        w.row["probe_upgrade"] = dict(source=item.source_probe_digest, candidate=digest,
                                      attempts=w.upgrade.attempts, promoted=False)
        if w.method:
            w.incumbent = w.method
            w.method = replace(w.method, programs={**w.programs, "probe_code": code},
                               probe=None, suffix=(), failed_probe_code="", probe_error="")
            if w.demoted_probe:
                w.method.transferred, w.method.template_id = False, ""
                w.method.programs.pop("template", None)
        else:
            w.flat.programs["probe_code"] = code
        if not w.frozen and w.probe_can_spend:
            self._freeze(w)
        try:
            receipt, out = self._run_experiment(w, self._calibration_input(w))
            if receipt is not None:
                # Record the full trial, but reopen the source only if its evidence changed.
                key = (scope, item.source_probe_digest, digest, self._evidence_signature(w))
                if (key not in self._attempted_upgrades and not w.demoted_probe
                        and self._evidence_signature(w, source_refs=item.evidence_refs) != item.evidence_signature):
                    _remember(self._deferred_upgrades, (scope, item.source_probe_digest, item.evidence_signature), code)
                _remember(self._attempted_upgrades, key)
            if (receipt is None or not receipt.passed or out is None
                    or (not w.certified_prediction and not any(
                        self.ledger.get(rid).subject_id == receipt.receipt_id for rid in w.observation_receipts))):
                raise _Abstain("Upgrade produced no usable result")
            w.probes = out
            if out.get("resolved") is not True:
                w.probes = self._bounded_evidence(w, self._replica(w))
            w.receipt = receipt
            return True
        except _Abstain as exc:
            self._restore_inquiry(w, str(exc))
            return False

    def _restore_inquiry(self, w: _Window, reason: str) -> None:
        """Discard speculative claims, retaining paid evidence and physical charges."""
        if not w.upgrade:
            raise _Abstain(reason)  # Recovery itself could not supply the expected schema.
        self._finish_upgrade(w, promote=False)
        w.row["probe_fallback"] = reason
        w.probes = {"observations": deepcopy(w.prior_observations)} if w.prior_observations else {}
        w.decode_commitment = None
        w.row.update(cal_reused=False, cal_helped=False, cal_certified=False, calibration=None)
        replica = self._replica(w)
        if replica.inspect_state().get("selected_actions"):
            result = replica.reset()
            fact = ProbeResult(result["ok"], result["cost"], {}, result.get("error", ""))
            self._external(w, "reset", "restore_incumbent", fact, passed=fact.ok,
                           cost=fact.cost, error="none" if fact.ok else "execution_error")
            if not fact.ok:
                raise _Abstain("Cannot restore incumbent within remaining budget")

    def _finish_upgrade(self, w: _Window, *, promote: bool) -> None:
        if promote:
            w.row["probe_upgrade"]["promoted"] = True
            w.row["probe_scope"] = w.upgrade.scope_digest
            if w.method:
                self._bind_probe(w, w.receipt)
                if not self._cow:
                    variants = self._probe_variants.setdefault(w.view.family_tag, {"": w.incumbent})
                    if variants[""].predicate is not w.method.predicate:
                        variants = self._probe_variants[w.view.family_tag] = {"": w.incumbent}
                    variants[self._upgrade_scope(w)] = w.method
                self._cache_method(w, w.method)
        elif w.incumbent:
            w.method = w.incumbent
        else:
            w.flat.programs["probe_code"] = w.previous_probe_code
        if not promote:
            w.receipt = None
        w.upgrade = None

    def _evaluate_upgrade(self, w: _Window, production: ExecutionReceipt, loss: DecisionLoss) -> None:
        if not w.upgrade:
            return
        prior = [self.ledger.get(rid) for rid in w.upgrade.evidence_refs]
        old = next((r for r in prior if r.kind == "production"), None)
        if self.applicability_gate_v3:
            # Price and coverage must describe the same incumbent execution.
            prior = [r for r in prior if old and r.episode_id == old.episode_id
                     and r.passed and r.code_digest == w.upgrade.source_probe_digest]
        previous = {w.semantics.action_key(o["actions"]) for r in prior if r.kind == "measurement"
                    for o in r.output["payload"]["observations"]}
        if self.applicability_gate_v3 and not (previous and loss.measurements_comparable):
            self._finish_upgrade(w, promote=False)
            return
        measured = {w.semantics.action_key(o["actions"]) for rid in w.evidence.paid_receipts
                    if (r := self.ledger.get(rid)).subject_id == w.receipt.receipt_id
                    for o in r.output["payload"]["observations"]}
        broader = measured > previous and (old is None or production.utility >= old.utility)
        improved = (old is not None and bool(measured - previous) and production.utility > old.utility + 1e-9
                    and loss.coverage_loss < old.output["max_possible_utility"] - old.utility)
        cheaper = (w.row.get("local_probe_alternative") == w.receipt.code_digest and production.passed
                   and w.receipt.cost < sum(r.cost for r in prior if r.kind == "probe"))
        promote = (not loss.unresolved and loss.bridge_verified and (broader or improved or cheaper)
                   and w.upgrade.source_probe_digest == canonical_sha256(w.previous_probe_code)
                   and w.evidence.chosen_action in measured)
        self._finish_upgrade(w, promote=promote)

    def _compile_suffix(self, w: _Window) -> None:
        """Minimize an observed contrast using only already-paid measurements."""
        def measurements(data):
            return {w.semantics.action_key(r["actions"]): r["utility"] for r in data.get("observations", [])
                    if isinstance(r, dict) and "actions" in r and "utility" in r}

        def replay(data, steps):
            if not steps:
                return 0
            if len(steps) == 1:
                return data.get("singletons", {}).get(steps[0])
            return measurements(data).get(steps)

        current = measurements(w.probes)
        for case in reversed(self._cases):
            if case.passive_digest != w.passive_digest or (
                    self._cow and self._representation_scope(case.view) != self._representation_scope(w.view)):
                continue
            old = measurements(case.probes)
            steps = next((s for s in current if s in old and old[s] != current[s]), None)
            if steps:
                compiler = DistinguishingSuffixCompiler(replay, passive_view=lambda _: w.passive_digest)
                result = compiler.compile(case.probes, w.probes, steps)
                w.method.suffix = result.suffix
                w.row["suffix"] = result.template
                return

    def _route(self, w: _Window, law: EpistemicNode) -> bool:
        tier = self._law_permission(w, law)
        if not self._valid(w, law, tier):
            return False
        if not w.trust and not w.method.transferred:
            return True
        # A passive transfer verifies the representation locally. It makes no
        # assertion about the target replica, which still needs its own canary.
        premises = [law.node_id, w.method.predicate.node_id]
        if w.trust:
            premises.append(w.trust.node_id)
        if w.receipt and w.method.probe:
            premises.append(w.method.probe.node_id)
        key = "deploy:" + canonical_sha256((w.scope, premises))
        bridge = self.graph.bridges.get(key)
        if bridge is None:
            claim = w.trust
            if not claim:
                representations = law.support.observed_categorical_values.get("representation", ())
                if (w.features["representation"] not in representations
                        or (law.observation_map.channel_id, w.scope[1]) not in self._bridges):
                    return False
                guard = KleeneGuard([GuardClause("representation", "==", w.features["representation"]),
                                     GuardClause("deploy_mode", "==", w.scope[1])])
                claim = self._node(w, ClaimKind.BRIDGE, "Matching passive representation",
                                   w.method.predicate.claim.artifact_code, [w.method.predicate.node_id],
                                   guard=guard)
                premises.append(claim.node_id)
            target = self._node(w, ClaimKind.OPTION, "Deploy verified source", law.claim.artifact_code,
                                premises)
            bridge = HorizontalBridge(key, law.node_id, target.node_id, claim.node_id,
                                      guard=deepcopy(claim.guard), permission_tier=_GUIDANCE)
            self.graph.add_bridge(bridge)
        return self._valid(w, self.graph.nodes[bridge.target_id], tier)

    def _matching_laws(self, w: _Window) -> Iterator[EpistemicNode]:
        """Limit both reuse and safety blocks to the law's recorded interface."""
        for node in self.graph.nodes_of_kind(ClaimKind.LAW).values():
            if (node.scale_map.representation_version != self.graph.version_for(w.features)
                    or node.node_id in self.graph.shadow_candidates or node.claim.statement == _PASSIVE_HEDGE):
                continue
            categories = node.support.observed_categorical_values
            if (node.claim.statement == _CONDITIONAL
                    and w.scope[1] not in categories.get("deploy_mode", ())):
                continue
            if any(k in categories and w.features[k] not in categories[k]
                   for k in ("representation", "family_tag", "deploy_mode")):
                continue
            if self._cow:
                binding = self._bindings.get((self._structural_scope(w, "solver"), w.parameters,
                                              node.claim.artifact_digest))
                if (node.claim.statement == _CONDITIONAL or (binding and binding.conditional)) and (
                        not binding or node.node_id != binding.node_id):
                    continue
            yield node

    def _laws(self, w: _Window) -> list[EpistemicNode]:
        if w.failure:
            return []  # Passive dispatch selects one executable before production.
        eligible = []
        for node in self._matching_laws(w):
            if node.claim.statement == _CONDITIONAL and not w.observation_receipts:
                continue
            applicability = node.guard.evaluate(w.features)
            if applicability == KleeneValue.FALSE:
                continue
            status = node.status_for(w.features)
            if status != EvidenceStatus.SUPPORTED_IN_SCOPE and not (
                    status == EvidenceStatus.CANDIDATE and node.claim.statement == _CONDITIONAL):
                if status in (EvidenceStatus.SUSPENDED, EvidenceStatus.REFUTED_IN_SCOPE):
                    w.row["blocked"] = status.value
                continue
            if self._route(w, node):
                eligible.append(node)
            else:
                w.row["blocked"] = support_class(node.support, w.features)
        priority = w.method.transferred if self.transferred_priority is None else self.transferred_priority
        if priority:
            # Prefer the replayed general law over its source-family specialization.
            supported = {n.node_id for n in eligible}
            if any(n.limiting_case_of in supported for n in eligible):
                w.row["priority_changed_order"] = True
            eligible = [n for n in eligible if n.limiting_case_of not in supported]
        return sorted(eligible, key=lambda n: n.limiting_case_of is None)

    def _solve_scope(self, public: dict, features: dict, probes: dict) -> ExecutionScope:
        # Cached controls and passive interval decisions require no target probe.
        probed = probes.keys() - {"control", "bridge_consistent", "identified"}
        schema = canonical_sha256(sorted(features))
        if self._cow:
            schema = canonical_sha256((schema, features.get("public_schema_digest"),
                                       features.get("representation"), self._probe_budget(public)))
        if self.mode != "flat_strong" and probes == {"bridge_consistent": False}:
            # An error on the sealed branch says nothing about the same code
            # with a trusted control on a later rechecked deployment.
            schema = canonical_sha256((schema, features.get("representation"), features.get("complete"),
                                       features.get("probe_budget"), probes))
        return ExecutionScope(
            self.graph.version_for(features), self.graph.observation_protocol_version,
            schema, (public["action_budget"],),
            "probed" if probed else "passive",
            canonical_sha256((public["family_tag"], public["context"].get("deploy_mode", ""))),
        )

    def _solve(self, w: _Window, code: str, *, source_slot: str, law_id: str,
               replay_inputs=None, proof_tier=_TRIAL, semantics: ArenaSemantics | None = None,
               health: ArtifactHealthRegistry | None = None) -> ExecutionReceipt:
        """All live and replay dispatches share one implementation-level admission gate."""
        registry = health if health is not None else self.health
        key = ArtifactKey("solve", canonical_sha256(code))
        pure = law_id in self.graph.shadow_candidates
        if not replay_inputs and not pure and w.prior_observations and w.row["bridge_consistent"] is not False:
            # Every live slot sees the same paid history, including recovered and bridge trials.
            w.probes["observations"] = deepcopy(w.prior_observations)
            # A failed upgrade can leave a wider measured set than the
            # restored probe summarized. Route the host's paid maximum to
            # the existing selector without retaining speculative claims.
            restored = w.row.get("probe_upgrade", {}).get("error_kind") and "best_actions" in w.probes
            if restored or (self._repair_scope(w), key.code_digest) in self._routing_repairs:
                winner = max(w.prior_observations, key=lambda row: row["utility"])
                w.probes["best_actions"] = list(winner["actions"])
                w.row["routing_repaired"] = True
        public, features, probes = replay_inputs or (w.public, w.features, w.probes)
        semantics = semantics or w.semantics
        phase = "replay" if replay_inputs else "decision"
        binding = self._binding(w, "solver", code) if self._cow and not replay_inputs else None
        scope = self._solve_scope(public, features, probes)
        # A failed candidate can leave too little budget for the restored
        # probe to produce the incumbent solver's usual input schema.
        speculative = "probe_upgrade" in w.row and not replay_inputs
        admitted = (registry.is_admissible(key, scope) if speculative
                    else registry.expose(key, scope, w.eid))
        permission = registry.effective_permission(
            proof_tier, key, scope,
            p_bridge=w.trust.claim.permission_tier if w.trust and not replay_inputs else None,
            p_cal=_TRIAL if "decoded" in probes and not w.row["cal_certified"] else None,
        )
        event = dict(phase=phase, source_slot=source_slot, law_id=law_id, digest=key.code_digest,
                     episode_id=public["episode_id"], committed=False,
                     scope=asdict(scope), permission=int(permission), error_kind="none",
                     error_detail="", recovered_by="", skipped=not admitted or permission < _TRIAL)
        if w.failure and not replay_inputs:
            event["inherit_original_proof"] = False
        w.row["dispatch_events"].append(event)
        if event["skipped"]:
            record = registry.get(key, scope)
            event.update(error_kind=record.last_error_kind, error_detail=record.last_error_detail)
        else:
            solve = self._execute(w, code, "solve", public, features, probes, eid=public["episode_id"],
                                  subject_id=law_id, scope_digest=scope.digest, validate_actions=semantics.validate)
            event["receipt_id"] = solve.receipt_id
            if solve.passed:
                if not speculative:
                    registry.record_success(key, scope, solve)
                if not replay_inputs:
                    w.seen_by_solve[solve.receipt_id] = tuple(
                        rid for rid in w.observation_receipts
                        if not pure and (w.row["bridge_consistent"] is not False
                                         or self.ledger.get(rid).kind == "passive_measurement"))
                return solve
            if speculative:
                event.update(error_kind=solve.error_kind, error_detail=solve.error_detail,
                             candidate_probe_digest=w.row["probe_upgrade"]["candidate"])
                w.row["probe_upgrade"].update(error_kind=solve.error_kind, error_detail=solve.error_detail)
                raise _IncompatibleUpgrade(solve.error_detail)
            incident = registry.record_failure(key, scope, solve, phase=phase, source_slot=source_slot,
                                               law_id=law_id)
            if binding:
                binding.node_id = law_id
                binding.failures.add(solve.receipt_id)
                binding.status = "execution_error"
                binding.permission_tier = PermissionTier.RETRIEVE_CANDIDATE
            event.update(incident_id=incident.incident_id, error_kind=incident.error_kind,
                         error_detail=incident.error_detail)
        if phase == "decision":
            error = {"law_id": law_id, "error": event["error_detail"] or event["error_kind"]}
            if event["error_kind"] == "schema_error" and not w.semantics.ordered:
                error["error"] = "Solver did not produce a legal action"
            if source_slot == "pending_method":
                error.update(source_slot=source_slot, digest=key.code_digest)
                for method in (w.method, self._cached_method(w)):
                    if method and canonical_sha256(method.programs.get("solver_code")) == key.code_digest:
                        method.programs.pop("solver_code", None)
            w.row.setdefault("solver_errors", []).append(error)
        raise _Abstain("Solver did not produce a legal action")

    def _commit_dispatch(self, w: _Window, solve: ExecutionReceipt) -> None:
        selected = next(event for event in w.row["dispatch_events"] if event.get("receipt_id") == solve.receipt_id)
        selected["committed"] = True
        recovery = "slot_repair" if selected["source_slot"] == "slot_repair" else "surviving_law"
        for event in w.row["dispatch_events"]:
            if event["phase"] == "decision" and event["error_kind"] != "none":
                event["recovered_by"] = recovery
                if "incident_id" in event:
                    self.health.mark_recovered(event["incident_id"], recovery)

    def _repair_solver(self, w: _Window, failed_code: str, feedback: dict,
                       failed_scope: ExecutionScope | None = None) -> tuple[str, ExecutionReceipt]:
        """Allow both arms two proposed patches after exhausting reusable solvers."""
        scope = failed_scope or self._solve_scope(w.public, w.features, w.probes)
        for _ in range(2):
            if w.llm_remaining <= 0:
                break
            proposal = self._propose(w, "propose_hypotheses_and_inquiries",
                                     features=w.features, observations=w.probes, failed_code=failed_code,
                                     solver_errors=w.row["solver_errors"], actual_input_schema=sorted(w.features),
                                     **feedback)
            code = proposal.get("solver_code", "")
            if not code:
                continue
            self.health.record_patch(ArtifactKey("solve", canonical_sha256(failed_code)), scope, canonical_sha256(code))
            law_id = "flat:" + canonical_sha256(code) if w.flat else self._reserve_id(ClaimKind.LAW)
            try:
                return code, self._solve(w, code, source_slot="slot_repair", law_id=law_id)
            except _Abstain:
                failed_code = code
                scope = self._solve_scope(w.public, w.features, w.probes)
        raise _Abstain("Solver did not produce a legal action")

    def _recent_counterexample(self, w: _Window) -> dict | None:
        """Match the graph's applicability checks and only share committed decisions."""
        for record in reversed(self.graph.counterexamples.values()):
            if (record.active and record.representation_version == self.graph.version_for(w.features)
                    and record.protocol_version == self.graph.observation_protocol_version
                    and record.scope_guard.evaluate(w.features) == KleeneValue.TRUE):
                receipt = self.ledger.get(record.witness.get("receipt_id", ""))
                if receipt and receipt.kind == "production":
                    return record.witness
        return None

    def _passive_context(self, w: _Window) -> tuple:
        scope = self._solve_scope(w.public, w.features, w.probes)
        structural = (*w.scope, w.semantics.ordered, scope.rep_version, scope.protocol_version)
        budgets = (w.view.action_budget, w.features["probe_budget"])
        return w.features["representation"], structural, budgets, scope.input_schema_digest

    @staticmethod
    def _repeats_passive_failure(w: _Window, code: str, failed_code: str | None = None) -> bool:
        # Operational failures have no production witness. Reject the same
        # failing patch within the window without refuting it in other scopes.
        failed_execution = bool(failed_code and w.row.get("solver_errors"))
        if not w.recovery.failed_by_identity and not failed_execution:
            return False
        identity = _semantic_code_digest(code)
        return (identity in w.recovery.failed_by_identity
                or (failed_execution and identity == _semantic_code_digest(failed_code)))

    def _passive_fallback(self, w: _Window) -> EpistemicNode | None:
        if not self._cow:
            return self._fallbacks.get(w.scope)
        if w.recovery.active_digest and w.recovery.production_support:
            receipt = self.ledger.get(w.recovery.production_support[-1])
            return self.graph.nodes.get(receipt.subject_id)
        return None

    def _passive_candidates(self, w: _Window) -> tuple[PassiveCandidate, ...]:
        """Rank compatible code by independent support and recency before committing."""
        predicate = w.features["representation"]
        version = self.graph.version_for(w.features)
        protocol = self.graph.observation_protocol_version
        fallback = self._passive_fallback(w)
        scope = self._representation_scope(w.view)
        candidates = {}

        def retain(node, source_scope):
            digest = node.claim.artifact_digest
            if digest not in candidates and not self._repeats_passive_failure(w, node.claim.artifact_code):
                candidates[digest] = PassiveCandidate(
                    digest, node.claim.claim_id, predicate, version, protocol, source_scope, frozenset({"public"}))

        if (fallback and fallback.claim.artifact_digest == w.recovery.active_digest
                and fallback.status_for(w.features) == EvidenceStatus.SUPPORTED_IN_SCOPE
                and self._valid(w, fallback)):
            retain(fallback, scope)
        if not self.enable_passive_retention:
            # A00/A01 still have the sealed replica and any fallback they
            # already paid to synthesize on this broken deployment.
            return tuple(candidates.values())

        # A successful dispatch records the predicate's actual feature interface.
        # Values may change across deployments. Check the input schema and
        # action shape separately from the old proof's deployment guard.
        known = {case.law for case in self._cases}
        recent = {}
        for case in reversed(self._cases):
            if (not case.production.passed or case.production.code_digest in candidates
                    or case.features["family_tag"] != w.scope[0]
                    or case.features.get("representation") != predicate
                    or case.features.keys() != w.features.keys()
                    or case.view.action_budget != w.view.action_budget):
                continue
            node = self.graph.nodes.get(case.law)
            if (not node or node.scale_map.representation_version != version
                    or node.observation_map.protocol_version != protocol
                    or node.claim.artifact_digest != case.production.code_digest
                    or canonical_sha256(node.claim.artifact_code) != case.production.code_digest
                    or node.status_for(case.features) != EvidenceStatus.SUPPORTED_IN_SCOPE
                    or (node.limiting_case_of and node.guard.evaluate(w.features) != KleeneValue.TRUE)):
                continue
            source = representation_scope(case.features, protocol)
            if source == scope and (not case.probes or case.probes == w.probes) and self._valid(w, node):
                retain(node, source)
            recent.setdefault(case.law, (node, source))

        # A replay-supported law may have no live dispatch yet. This includes
        # independently promoted passive policies and verified generalizations.
        # Ranking their source code requires only bounded-trial authority.
        for node in reversed(self.graph.nodes_of_kind(ClaimKind.LAW).values()):
            if (node.node_id in known or node.status_for(w.features) != EvidenceStatus.SUPPORTED_IN_SCOPE
                    or node.observation_map.channel_id != w.scope[0]
                    or not any(p in self.graph.nodes and self.graph.nodes[p].claim.artifact_digest == predicate
                               for p in node.scale_map.predicate_ids)
                    or not self._valid(w, node, _TRIAL if self._cow else _GUIDANCE)):
                continue
            source = next((representation_scope(case.features, protocol) for case in reversed(self._cases)
                           if self.graph.law_scope(case.production) in node.proven_scopes
                           and case.view.action_budget == w.view.action_budget), None)
            if not source:
                continue
            if node.node_id in self.graph.shadow_candidates:
                retain(node, source)
            else:
                recent[node.node_id] = (node, source)
        for node, source in recent.values():
            retain(node, source)
        return tuple(candidates.values())

    def _solver_source(self, *candidates: str | None) -> str:
        """A slot name alone cannot establish an artifact's role."""
        for code in candidates:
            if not isinstance(code, str) or not code:
                continue
            try:
                self.sandbox.validate(code, entrypoint="solve")
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                continue
            return code
        return ""

    def _best_compatible_solver(self, w: _Window) -> str:
        """Prefer the actual failed dispatch over a possibly older method bundle."""
        recovery = w.recovery
        sources = []
        if recovery.last_failure:
            sources.append(self.programs_by_digest[recovery.last_failure[0]])
        for candidate in recovery.candidates:
            source = self.graph.resolve(candidate.source_claim_id)
            sources.append(self.graph.nodes[source].claim.artifact_code)
        return self._solver_source(*sources, w.programs.get("solver_code"))

    def _passive_revision(self, w: _Window) -> str:
        recovery = w.recovery
        if recovery.repair_attempts:
            w.row["revision_deduplicated"] = True
        if w.llm_remaining <= 0 or recovery.repair_attempts:
            raise _Abstain("No passive revision available")
        if not w.frozen:
            self._freeze(w)
        summary = dict(bridge_consistent=False, deploy_mode=w.scope[1])
        code = self._best_compatible_solver(w)
        if recovery.last_failure:
            node, failed, _ = self._passive_failures[recovery.last_failure]
            summary.update(failed_actions=list(failed.output["chosen_actions"]), utility=failed.utility,
                           max_possible_utility=failed.output["max_possible_utility"],
                           penalty=failed.output["penalty"])
        else:
            node = w.failure[0]
        self._inquire(w, "horizontal_revision", [node.node_id])
        recovery.repair_attempts += 1
        proposal = self._propose(
            w, "propose_horizontal_revision", failed_code=code, observations=w.probes,
            features=w.features, available_capabilities=("public",), counterexample_summary=summary,
            programs={"solver_code": code, "predicate_code": w.programs["predicate_code"]},
            solver_errors=w.row.get("solver_errors", []), prior_passed_count=len(recovery.production_support),
        )
        revised = proposal.get("solver_code")
        if not revised:
            raise _Abstain("No new passive solver proposed")
        predicate = proposal.get("predicate_code")
        if (self.applicability_gate_v3 and w.semantics.passive_coverage(w.view, {})
                and not w.passive_complete and predicate and predicate != w.programs["predicate_code"]):
            # Test the proposed pair on public inputs only. Never grant a
            # different lens the old predicate's probe or active permission.
            identity = self._reserve_id(ClaimKind.PREDICATE)
            check = self._observe(w, predicate, "predicate", w.public, subject_id=identity)
            if not check or not check.passed:
                raise _Abstain("Invalid passive revision predicate")
            w.features = self._features(w.view, check)
            node = self._node(w, ClaimKind.PREDICATE, "Passive trial representation", predicate,
                              [check.receipt_id], scope=("family_tag", "deploy_mode"), node_id=identity)
            if not w.passive_complete or not self._valid(w, node):
                raise _Abstain("Incomplete passive revision")
            w.method = _Method({"predicate_code": predicate, "solver_code": revised}, node)
            w.row["feature_digest"] = canonical_sha256(check.output)
            w.row["passive_pair_revision"] = True
            w.recovery = self._passive_recoveries.setdefault(
                self._passive_context(w), PassiveRecovery(recovery.negative_bridge_receipt, (), None, set()))
            if self._repeats_passive_failure(w, revised):
                raise _Abstain("Repeated passive failure")
        return revised

    def _choose_passive(self, w: _Window) -> tuple[EpistemicNode, ExecutionReceipt]:
        # _method extracted features exclusively from this window's public view.
        # The negative status bit is the entire remaining probe interface.
        w.probes = {"bridge_consistent": False}
        w.prior_observations.clear()
        w.observation_receipts.clear()
        w.channel_reads.clear()
        w.trust = None
        w.receipt = None
        w.decode_commitment = None
        w.decode_context = None
        if not w.has_passive_structure:
            raise _Abstain("Insufficient passive evidence for untrusted deployment")
        rid = w.failure[1].receipt_id
        recovery = w.recovery = self._passive_recoveries.setdefault(
            self._passive_context(w), PassiveRecovery(rid, (), None, set()))
        recovery.negative_bridge_receipt = rid
        recovery.candidates = self._passive_candidates(w)
        fallback = self._passive_fallback(w)
        for candidate in recovery.candidates:
            source = self.graph.nodes[self.graph.resolve(candidate.source_claim_id)]
            if not self._reuse_allowed(w, "passive_candidate", source, source=candidate.source_scope[1]):
                continue
            if self.applicability_gate_v3 and (
                    source.claim.statement == _CONDITIONAL
                    or (w.semantics.passive_coverage(w.view, {}) and not w.passive_complete)):
                continue
            cached = source is fallback and recovery.active_digest == candidate.code_digest
            try:
                solve = self._solve(w, source.claim.artifact_code,
                                    source_slot="fallback_law" if cached else "passive_candidate",
                                    law_id=source.node_id if cached else self._reserve_id(ClaimKind.LAW),
                                    proof_tier=_GUIDANCE if cached else _TRIAL)
            except _Abstain:
                continue
            return (source if cached else self._trial_law(w, source.claim.artifact_code, solve)), solve

        # Keep the one-shot fallback available on a cold start, including
        # memoryless windows. Only horizontal arms carry failures forward.
        code = self._passive_revision(w)
        try:
            solve = self._solve(w, code, source_slot="fallback_trial", law_id=self._reserve_id(ClaimKind.LAW))
        except _Abstain:
            code, solve = self._repair_solver(w, code, {"available_capabilities": ("public",)})
        return self._trial_law(w, code, solve), solve

    def _trial_law(self, w: _Window, code: str, solve: ExecutionReceipt) -> EpistemicNode:
        guard = KleeneGuard()
        if w.failure or not self.vertical:
            # Complete logs cannot authorize incomplete ones or a new deployment.
            guard.clauses.append(GuardClause("deploy_mode", "==", w.scope[1]))
            if "complete" in w.features:
                guard.clauses.append(GuardClause("complete", "==", w.features["complete"]))
        if w.failure:
            guard.clauses.extend(GuardClause(k, "==", w.features[k])
                                 for k in ("family_tag", "action_budget", "probe_budget"))
        elif self._cow and w.row.get("solver_errors"):
            # A repair of a shape error must not compete with the healthy
            # original on a different budget.
            guard.clauses.extend(GuardClause(k, "==", w.features[k]) for k in ("action_budget", "probe_budget"))
        event = "passive_fallback" if w.failure else "diagonal_transfer" if w.method.transferred else "original_law"
        law = self._node(w, ClaimKind.LAW, _PASSIVE_HEDGE if w.failure else "Proposed law",
                         code, [solve.receipt_id], scope=("representation",),
                         guard=guard, permission=_TRIAL, node_id=solve.subject_id, origin_event=event)
        law.status = EvidenceStatus.CANDIDATE
        if not self._valid(w, law, _TRIAL):
            raise _Abstain("Inadmissible trial")
        return law

    def _paid_observations(self, w: _Window) -> dict[tuple, float]:
        """Intersect the solver's current observations with authenticated target measurements."""
        if (w.failure or w.replica_sealed or not w.trust or not w.observation_receipts
                or not w.prior_observations):
            return {}
        paid = {w.semantics.action_key(o["actions"]): o["utility"]
                for rid in w.observation_receipts if (receipt := self.ledger.get(rid)).kind == "measurement"
                and receipt.passed and receipt.episode_id == w.eid
                for o in receipt.output["payload"]["observations"]}
        measured = {}
        for row in w.probes.get("observations", ()):
            if not isinstance(row, dict) or w.semantics.validate(w.view, row.get("actions")):
                continue
            action = w.semantics.action_key(row["actions"])
            if action in paid and paid[action] == row.get("utility"):
                measured[action] = paid[action]
        return measured

    def _paid_winner(self, w: _Window, *, chosen=None, rivals=None) -> tuple | None:
        measured = self._paid_observations(w)
        if not measured:
            return None
        best = max(measured, key=measured.get)
        best_utility = measured[best]
        if chosen is not None:
            # A partial sample can contradict a measured choice only.
            return best if chosen in measured and measured[chosen] < best_utility else None
        proposed = w.probes.get("best_actions")
        if w.probes.get("resolved") is not True or w.semantics.validate(w.view, proposed):
            return None
        winner = w.semantics.action_key(proposed)
        if measured.get(winner) != best_utility or best_utility <= 0:
            return None
        if rivals is None:
            return winner  # Bounded trial in the absence of an admissible law.
        actions = set(rivals)
        if len(actions) < 2 or winner not in actions:
            return None
        actions.remove(winner)
        if any(measured[a] >= best_utility for a in actions if a in measured):
            return None
        if actions <= measured.keys():
            return winner
        # Only the verified binary commit protocol can settle an unmeasured rival.
        control = w.row.get("bridge_control", {})
        if (w.semantics.ordered and control.get("replica_commit") == control.get("production_commit") in (0, 1)
                and w.view.task_view.tolerance == 0 and best_utility == 1
                and all(value in (0, 1) for value in measured.values())):
            return winner
        return None

    def _paid_trial(self, w: _Window, winner: tuple) -> tuple[EpistemicNode, ExecutionReceipt]:
        # Produce a separate receipt at bounded authority. The rejected solver
        # receives neither a successful dispatch nor a change of proof status.
        w.probes = {**w.probes, "paid_winner": list(winner)}
        code = "def solve(public, features, probe_results): return probe_results['paid_winner']"
        solve = self._solve(w, code, source_slot="paid_winner", law_id=self._reserve_id(ClaimKind.LAW))
        if w.semantics.action_key(solve.output) != winner:
            raise _Abstain("Inconsistent measured winner")
        law = self._trial_law(w, code, solve)
        law.claim.statement = _CONDITIONAL
        w.row["paid_winner"] = True
        return law, solve

    def _choose(self, w: _Window, laws: list[EpistemicNode]) -> tuple[EpistemicNode, ExecutionReceipt]:
        law, solve = self._choose_solver(w, laws)
        if self.applicability_gate_v3:
            winner = self._paid_winner(w, chosen=w.semantics.action_key(solve.output))
            if winner:
                return self._paid_trial(w, winner)
        return law, solve

    def _choose_solver(self, w: _Window, laws: list[EpistemicNode]) -> tuple[EpistemicNode, ExecutionReceipt]:
        if w.failure:
            return self._choose_passive(w)
        decisions = {}
        surviving_laws = []
        failed_laws = []
        for law in laws:
            if not self._reuse_allowed(w, "registered_law", law):
                continue
            try:
                decisions[law.node_id] = self._solve(
                    w, law.claim.artifact_code, law_id=law.node_id,
                    proof_tier=self._law_permission(w, law),
                    source_slot="registered_law",
                )
            except _Abstain:
                failed_laws.append(law)
            else:
                surviving_laws.append(law)
        laws = surviving_laws
        if not laws:
            if not w.frozen:
                self._freeze(w)
            feedback = {}
            if w.row.get("blocked") == EvidenceStatus.SUSPENDED.value and w.llm_remaining > 0:
                feedback = dict(recent_counterexample=self._recent_counterexample(w),
                                prior_failed_revisions=self._failed_revisions.get(self._repair_scope(w), []))
            slot = "proposed_trial"
            if failed_laws:
                code, solve = self._repair_solver(w, failed_laws[0].claim.artifact_code, feedback)
            elif w.row.get("blocked"):
                if self.applicability_gate_v3 and w.row["blocked"] == EvidenceStatus.REFUTED_IN_SCOPE.value:
                    winner = self._paid_winner(w)
                    if winner:
                        return self._paid_trial(w, winner)
                if w.row["blocked"] != EvidenceStatus.SUSPENDED.value or w.llm_remaining <= 0:
                    raise _Abstain("No grounded law in support")
                # The suspended proof stays inactive. Only a fresh bounded trial can proceed.
                code = self._trial_solver(w, **feedback)
            elif w.method.programs.get("solver_code") and not any(self._matching_laws(w)):
                slot = "pending_method"
                code = w.method.programs["solver_code"]
            else:
                code = self._trial_solver(w)
            if not failed_laws:
                if not code:
                    raise _Abstain("No trial solver within budget")
                try:
                    solve = self._solve(w, code, source_slot=slot, law_id=self._reserve_id(ClaimKind.LAW))
                except _Abstain:
                    code, solve = self._repair_solver(w, code, feedback)
            return self._trial_law(w, code, solve), solve

        # The solver interface reports decisions, not cardinal utilities.
        batches = {key: w.semantics.action_key(r.output) for key, r in decisions.items()}
        rho, _ = compute_decision_regret(
            decisions, decisions, lambda i, j: float(batches[i] == batches[j]),
        )
        if (len(laws) > 1 or failed_laws or w.prior_observations or w.certified_prediction
                or "identified" in w.probes):
            w.row.update(solver_disagreement=rho, regret=rho)
        if rho > w.view.task_view.tolerance:
            if not w.trust:
                raise _Abstain("Solver disagreement with no verified replica")
            w.row["pre_regret"] = rho
            if not w.frozen:
                self._freeze(w)
            inputs = w.probes
            certified = self.applicability_gate_v3 and self._paid_winner(w, rivals=batches.values())
            if not certified and not w.upgrade:
                self._probe(w, rivals=[r.output for r in decisions.values()])
                if self.applicability_gate_v3:
                    certified = self._paid_winner(w, rivals=batches.values())
            if certified:
                winner = next(n for n in laws if batches[n.node_id] == certified)
                w.probes = inputs
                w.row.update(regret=0.0, rho_bound=0.0, paid_winner=True)
                return winner, decisions[winner.node_id]
            observed = (self._paid_observations(w) if self.applicability_gate_v3 else
                        {w.semantics.action_key(r["actions"]): r["utility"]
                         for r in w.probes.get("observations", [])})
            if not all(batch in observed for batch in batches.values()):
                raise _Abstain("Solver disagreement remains unresolved")
            winner = max(laws, key=lambda n: observed[batches[n.node_id]])
            # The arbiter saw the comparison. Replays must retain the solver's earlier inputs.
            w.probes = inputs
            w.row.update(regret=0.0, rho_bound=0.0)
            return winner, decisions[winner.node_id]
        return laws[0], decisions[laws[0].node_id]

    @staticmethod
    def _public_schema(w: _Window) -> tuple:
        return (w.semantics.ordered, w.view.action_budget, tuple(sorted(w.view.context)),
                tuple(sorted(w.view.coarse_features)), tuple(sorted(w.view.raw_passive_log)))

    def _retrieve(self, w: _Window, limit: int = 5) -> list[dict]:
        """Rank public compatibility, recency and realized net return together."""
        schema = self._public_schema(w)

        def score(item):
            age = len(self.archive) - item["index"]
            payoff = item["G_tau"]
            return (6 * (item["scope"][0] == w.scope[0]) + 2 * (item["scope"][1] == w.scope[1])
                    + 2 * (item["public_schema"] == schema) + 4 / age
                    + payoff / (1 + abs(payoff)) + 2 * bool(item["repair"]))

        retrieved = []
        for item in sorted(self.archive, key=score, reverse=True):
            # Keep healthy slots and the original archive intact. A quarantined
            # experiment must not displace a useful passive solver.
            entry = item.copy()
            for name in ("programs", "repair"):
                programs = item[name].copy()
                if self._quarantined(w, "predicate", programs.get("predicate_code", "")):
                    programs = {}
                if self._quarantined(w, "probe", programs.get("probe_code", "")):
                    programs.pop("probe_code", None)
                entry[name] = programs
            if entry["programs"] or entry["repair"]:
                retrieved.append(entry)
            if len(retrieved) == limit:
                break
        return retrieved

    def _archive_episode(self, w: _Window) -> None:
        row = w.row
        errors = [{"kind": r["kind"], "error": r["error_detail"], "digest": r["code_digest"]}
                  for r in row["receipts"] if r["error_kind"] not in ("none", "scientific_mismatch")]
        if "proposal_error" in row:
            errors.append({"kind": "proposal", "error": row["proposal_error"]})
        self.archive.append(deepcopy(dict(
            index=len(self.archive), episode_id=w.eid, scope=w.scope, public=w.public,
            origin_step=w.origin_step,
            public_schema=self._public_schema(w), feature_schema=sorted(w.features),
            features=w.features, probes=w.probes, programs=w.flat.programs, repair=w.flat.repair,
            calibration=row["calibration"], calibration_scope=self._calibration_scope(w),
            bridge_tested=row["bridge_tested"], bridge_consistent=row["bridge_consistent"],
            bridge_rechecked=row.get("bridge_rechecked", False),
            control=row.get("bridge_control"), actions=row["actions"], utility=row["utility"],
            optimal=row["optimal"], G_tau=row["G_tau"], abstained=row["abstained"],
            conditional_selector=row.get("conditional_selector", False),
            probe_scope=row.get("probe_scope"),
            operational_errors=errors, receipts=[r["receipt_id"] for r in row["receipts"]],
        )))

    def _flat_bridge(self, w: _Window) -> None:
        """Only measured controls on a matching deployment can be reused."""
        previous = next((e for e in reversed(self.archive)
                         if e["scope"] == w.scope and e["bridge_tested"]), None)
        # A post-production contradiction invalidates cached trust. Like RHT,
        # remeasure after silent drift before assuming the new regime is stable.
        negative = (previous and previous["bridge_consistent"] is False
                    and not w.semantics.recheck_bridge and not previous["bridge_rechecked"])
        trusted = previous and previous["bridge_consistent"] is True and not previous["abstained"]
        if (trusted or negative) and w.semantics.control_applies(w.view, previous["control"]):
            if negative:
                w.replica_sealed = True
            w.historical_control = True
            w.row["bridge_consistent"] = previous["bridge_consistent"]
            w.row["bridge_episodes_protected"] = negative
            if previous["control"]:
                w.row["bridge_control"] = deepcopy(previous["control"])
        elif not w.reserve_target:
            if not w.frozen:
                self._freeze(w)
            fact = self._canary(w, "flat_bridge")
            if w.row["bridge_consistent"] is None:
                raise _Abstain("Bridge measurement unavailable")
            check = self._execute(w, w.programs.get("bridge_code", ""), "check_bridge",
                                  self._replica(w) if fact.passed else _SealedReplica(),
                                  fact.output["payload"], subject_id="flat_bridge")
            if fact.passed and not check.passed:
                raise _Abstain("Bridge program did not validate the canary")
        if w.row["bridge_consistent"] is False:
            w.probes = {"bridge_consistent": False}

    def _flat_investigate(self, w: _Window) -> None:
        """Use the same channel certificates, metered tools and paid observations as RHT."""
        cert = self._certificate(w)
        w.flat.calibration = self._calibration_input(w)
        w.row.update(calibration=w.flat.calibration or None, cal_certified=cert.ready,
                     decoder_identified=cert.ready, distinct_controls=len(cert.distinct_controls))
        complete = w.passive_complete
        calibrate = (w.semantics.channel_ids(w.view) and "read_channel" in w.programs.get("probe_code", "")
                     and not cert.ready and cert.status != "DORMANT")
        if w.row["bridge_consistent"] is False or (complete and (not calibrate or w.budget <= 0)):
            return
        if not w.frozen:
            # A verified control declared by the cached predicate is already
            # public to the probe. It cannot double as a held-out prediction.
            control = w.semantics.passive_control(w.view, w.features) if complete else ()
            if control or (not complete and w.probe_can_spend):
                self._freeze(w, control)
        for attempt in range(2):
            try:
                self._trial_probe(w, retry_unresolved=not attempt and w.llm_remaining > 0)
                return
            except _Abstain as exc:
                if not attempt and isinstance(exc, _RetryableProbe) and self._can_retry_probe(
                        w, self._replica(w), unresolved=exc.unresolved):
                    if not w.frozen:
                        self._freeze(w)
                    failed = w.programs.get("probe_code", "")
                    repair = self._propose(
                        w, "invent_probe_and_predicate", features=w.features, failed_probe=failed,
                        probe_error=w.row.get("probe_errors", [str(exc)])[-1],
                        observations=w.probes, prior_observations=w.prior_observations,
                    )
                    if repair.get("probe_code") and repair["probe_code"] != failed:
                        w.programs["probe_code"] = repair["probe_code"]
                        w.flat.calibration = {}
                        continue
                if w.probes.get("resolved") is False and w.prior_observations:
                    w.probes = self._bounded_evidence(w, self._replica(w))
                else:
                    self._probe_fallback(w, exc)
                return

    def _flat_decide(self, w: _Window) -> None:
        """A bounded retrieve, experiment, repair and commit loop without proof machinery."""
        retrieved = self._retrieve(w)
        w.flat = _FlatTrial(retrieved)
        w.row.update(archive_retrieved=[e["episode_id"] for e in retrieved], archive_hit=False)
        schema = self._public_schema(w)
        candidates = [e for e in retrieved if (e["scope"][0] == w.scope[0] or e["public_schema"] == schema)
                      and (not e.get("probe_scope") or e["probe_scope"] == self._upgrade_scope(w))
                      and (e["repair"] or (e["scope"] == w.scope if e["conditional_selector"] else e["optimal"]))]
        feedback = {}
        while candidates or w.llm_remaining:
            if candidates:
                entry = candidates.pop(0)
                w.flat.source = entry
                programs = deepcopy(entry["repair"] or entry["programs"])
                w.row.update(archive_hit=True, archive_source=entry["episode_id"])
                w.flat.conditional = entry["conditional_selector"] and not entry["repair"]
                if entry.get("probe_scope"):
                    w.row["probe_scope"] = entry["probe_scope"]
            else:
                if not w.frozen:
                    self._freeze(w)
                # Re-run the cached experiment before comparing purchased
                # evidence. An older selector alone is not a decision.
                w.flat.source = None
                w.flat.conditional = False
                context = self._trial_context(w)
                programs = next((p for (key, _, _), p in reversed(self._trial_programs.items())
                                 if key == context and not feedback), None)
                w.flat.cached_trial = programs is not None
                if not programs:
                    programs = self._initial_bundle(w, **feedback)
                if not programs:
                    raise _Abstain("No flat proposal within budget")
            w.flat.programs = {k: v for k, v in programs.items() if k.endswith("_code")}
            pred = self._observe(w, w.programs.get("predicate_code", ""), "predicate",
                                 w.public, subject_id="flat_predicate")
            if pred and pred.passed:
                w.features = self._features(w.view, pred)
                w.row["feature_digest"] = canonical_sha256(pred.output)
                break
            feedback = dict(failed_predicate=w.programs.get("predicate_code"),
                            predicate_error=w.row["predicate_errors"][-1])
        else:
            raise _Abstain("Invalid flat predicate")

        self._flat_bridge(w)
        if not self._try_upgrade(w):
            self._flat_investigate(w)
        w.probes.update(w.control_inputs)
        try:
            solve = self._flat_solve(w, candidates)
        except _IncompatibleUpgrade as exc:
            self._restore_inquiry(w, str(exc))
            self._flat_investigate(w)
            w.probes.update(w.control_inputs)
            solve = self._flat_solve(w, candidates)
        if not w.frozen:
            self._freeze(w, solve.output, solve.subject_id)
        outcome, production = self._commit(w, solve)
        self._validate_decode(w, production)
        case = _Case(w.eid, solve.subject_id, w.features, w.probes, production, w.passive_digest, self.arena,
                     deepcopy(w.view), w.row["bridge_tested"])
        if outcome.passed and w.row["decision_loss"]["coverage_loss"] > 0:
            self._route_loss(w, None, solve, case)
        if not outcome.passed:
            if not w.row["bridge_tested"] and w.row["bridge_consistent"] is True:
                w.row["bridge_rechecked"] = True
                self._canary(w, "flat_bridge")
            if self._route_loss(w, None, solve, case) and not w.row.get("revision_deduplicated"):
                self._flat_revise(w, case)
        self._cases.append(case)

    def _flat_solve(self, w: _Window, candidates: list[dict]) -> ExecutionReceipt:
        slot = "archive" if w.row["archive_hit"] else "flat_proposal"
        code = w.programs.get("solver_code", "")
        if w.flat.cached_trial:
            code = self._trial_solver(w)
            if not code:
                raise _Abstain("No trial solver within budget")
        if w.flat.conditional and not w.observation_receipts:
            # As with a graph conditional, the experiment can be retrieved
            # but the selector needs a fresh bounded proposal without evidence.
            code = self._propose(w, "propose_hypotheses_and_inquiries", features=w.features,
                                 observations=w.probes).get("solver_code")
            if not code:
                raise _Abstain("No independent trial for unmeasured selector")
            slot = "flat_proposal"
            w.flat.source = None
            w.flat.conditional = False
        codes = {code: (w.flat.conditional, w.flat.source)}
        for entry in candidates:
            if entry["feature_schema"] != sorted(w.features):
                continue
            conditional = entry["conditional_selector"] and not entry["repair"]
            if conditional and (entry["scope"] != w.scope or not w.observation_receipts):
                continue
            alternative = (entry["repair"] or entry["programs"]).get("solver_code")
            if alternative:
                codes.setdefault(alternative, (conditional, entry))
        for code, (conditional, source) in codes.items():
            try:
                solve = self._solve(w, code, source_slot=slot, law_id="flat:" + canonical_sha256(code))
                w.flat.source = source
                w.flat.conditional = conditional
                if conditional:
                    w.row["conditional_selector"] = True
                w.programs["solver_code"] = code
                return solve
            except _Abstain:
                slot = "archive"
        if not w.frozen:
            self._freeze(w)
        failed_scope = self._solve_scope(w.public, w.features, w.probes)
        if failed_scope.evidence_kind == "passive" and w.row["bridge_consistent"] and w.budget > 0:
            try:
                self._trial_probe(w)
                w.probes.update(w.control_inputs)
            except _Abstain as exc:
                w.row["probe_fallback"] = str(exc)
        code, solve = self._repair_solver(w, code, {}, failed_scope)
        w.flat.source = None
        w.programs["solver_code"] = code
        return solve

    def _flat_revise(self, w: _Window, case: _Case) -> None:
        """Verify a patch on committed examples and store it as another archive artifact."""
        history = [c for c in self._cases if c.production.passed and c.features["family_tag"] == w.scope[0]]
        proposal = self._propose(
            w, "propose_horizontal_revision", programs=w.programs, features=w.features,
            observations=w.probes, failed_code=w.programs["solver_code"], prior_passed_count=len(history),
            counterexample_summary=dict(failed_actions=w.row["actions"], utility=case.production.utility,
                                        max_possible_utility=w.row["max_possible_utility"],
                                        penalty=case.production.output["penalty"],
                                        bridge_consistent=w.row["bridge_consistent"]),
        )
        code = proposal.get("solver_code")
        if not code:
            return
        # Replay verifies a solver, not a new experiment. Meter that proposal separately.
        programs = {**w.programs, **{k: v for k, v in proposal.items()
                                    if k.endswith("_code") and k != "probe_code" and v}}
        cases = [case, *history]
        if programs["predicate_code"] != w.programs["predicate_code"]:
            staged = self._reextract(w, programs["predicate_code"], cases)
            if not staged:
                return
            cases, _ = staged
        if all(self._replay(w, c, code, "flat:" + canonical_sha256(code))[0].passed for c in cases):
            w.flat.repair = programs
            w.row["revision"] = {"kind": "archive_repair", "replayed_prior_count": len(history)}

    def _decide(self, w: _Window) -> None:
        if self.mode == "flat_strong":
            self._flat_decide(w)
            return
        if self.mode == "flat_base":
            # A single proposal may process the full passive log. There is no
            # graph, active experiment, cross-episode memory or revision here.
            self._freeze(w)
            programs = self._propose(w, "propose_hypotheses_and_inquiries")
            pred = self._observe(w, programs.get("predicate_code", ""), "predicate", w.public,
                                 subject_id="flat_predicate")
            if not pred or not pred.passed:
                raise _Abstain("Invalid passive proposal")
            w.features = {**pred.output, **w.features}
            self._produce(w, None, self._solve(w, programs.get("solver_code", ""),
                                               source_slot="flat_proposal", law_id="flat"))
            return

        if self._dispatch_passive(w):
            return
        w.method = self._method(w)
        # Both the predicate and the public log must establish completeness
        # before a transfer can bypass active verification.
        laws = []
        key = self._negative_bridge_key(w)
        needs_bridge = (w.semantics.recheck_bridge or key in self._bridge_failures
                        or key in self._pending_bridge_recheck)
        if (self.vertical and not needs_bridge
                and not w.method.transferred
                and w.passive_complete and w.features.get("calibration_key") is None
                and not w.method.can_calibrate(w, self._certificate(w))
                and any(c.production.passed and (c.features["family_tag"], c.features["deploy_mode"]) == w.scope
                        for c in self._cases)):
            # A locally grounded law can use a complete passive log directly.
            # A new deployment or a comparison still needs its own bridge proof.
            laws = self._laws(w)
        elif (w.method.transferred and not needs_bridge
                and w.features.get("calibration_key") is None
                and w.passive_complete):
            laws = self._laws(w)
        probe_first = False
        if len(laws) != 1:
            if self.vertical:
                self._check_bridge(w)
            probe_first = w.frozen or not w.passive_complete
            trial = self.vertical and not w.trust and w.reserve_target and not w.failure
            if trial or (w.trust and probe_first):
                if not w.frozen and w.probe_can_spend:
                    self._freeze(w)
                try:
                    if not self._try_upgrade(w):
                        if trial:
                            # The sole affordable word can guide a bounded trial
                            # without creating a bridge certificate or a lens.
                            self._trial_probe(w)
                        else:
                            self._probe(w)
                except _Abstain as exc:
                    self._probe_fallback(w, exc)
            laws = self._laws(w)
        elif (self.vertical and not w.trust and w.passive_complete
              and w.method.can_calibrate(w, self._certificate(w))):
            # A passive transfer does not certify the new family's channels.
            try:
                self._check_bridge(w)
            except _Abstain as exc:
                # Unavailable optional measurements cannot veto a passive proof.
                w.trust = None
                w.row["probe_fallback"] = str(exc)
            if w.failure:
                laws = self._laws(w)
        w.probes.update(w.control_inputs)
        try:
            law, solve = self._choose(w, laws)
        except _IncompatibleUpgrade as exc:
            self._restore_inquiry(w, str(exc))
            if w.trust:
                self._probe(w, retry=False)
            else:
                self._trial_probe(w)
            w.probes.update(w.control_inputs)
            law, solve = self._choose(w, self._laws(w))
        self._freeze_decision(w, solve)
        if not w.frozen:
            self._freeze(w, solve.output, law.node_id)
        # A preserved passive fallback may finish a calibration started in
        # this scope, but should not initiate one after solving the view.
        if (w.trust and not probe_first and not w.receipt
                and (not law.limiting_case_of or self.control_observations.get(self._calibration_key(w)))):
            original = w.probes
            self._probe(w)
            # Calibration was incidental to this action. Replay must see
            # exactly the solver's original (passive) input.
            w.probes = original
        self._produce(w, law, solve)

    def _freeze_decision(self, w: _Window, solve: ExecutionReceipt) -> None:
        """This boundary is distinct from the earlier economic baseline freeze."""
        w.evidence_mode = "sealed_passive" if w.recovery else "active" if w.target_probe else "passive"
        probe = next((r for r in reversed(w.row["receipts"]) if r["kind"] == "probe"), None)
        probe_node = w.method.probe if w.method and w.receipt else None
        bridge = w.trust or (w.failure[0] if w.failure else None)
        w.evidence = DecisionEvidence(
            solve.subject_id, w.method.predicate.node_id if w.method else "flat_predicate",
            probe_node.node_id if probe_node else probe["receipt_id"] if probe else None,
            bridge.node_id if bridge else "flat_bridge" if w.flat and w.row["bridge_consistent"] else None,
            solve.code_digest, probe["code_digest"] if probe else None,
            w.seen_by_solve[solve.receipt_id], tuple(w.observation_receipts),
            w.semantics.action_key(solve.output), len(self.ledger),
            self.graph.version_for(w.features), self.graph.observation_protocol_version,
        )
        w.row["decision_evidence"] = asdict(w.evidence)
        self._freeze_origin(w, solve)

    def _freeze_origin(self, w: _Window, solve: ExecutionReceipt) -> None:
        """Snapshot the selected law before incidental probes, revisions and publication."""
        scope = canonical_sha256(self._representation_scope(w.view))
        recent = ()
        refs = {solve.receipt_id, *w.evidence.seen_receipts}
        refs.update(r["receipt_id"] for r in w.row["receipts"] if r["passed"] and (
            (r["kind"] == "predicate" and r["subject_id"] == w.evidence.predicate_id)
            or (r["kind"] == "probe" and r["code_digest"] == w.evidence.probe_digest)))
        law = self.graph.nodes.get(solve.subject_id)
        w.producing_claim_id = law.claim.claim_id if law else solve.subject_id
        if law:
            w.origin_event, w.origin_step = law.claim.origin_event, law.claim.origin_step
            support = {rid for group in law.justifications for rid in group}
            if law.proof_overrides:
                support.update(law.proof_overrides.get(scope, ()))
            binding = self._bindings.get((self._structural_scope(w, "solver"), w.parameters, solve.code_digest))
            if binding and binding.node_id == law.node_id:
                recent = binding.recent_productions
            if w.recovery:
                refs.add(w.recovery.negative_bridge_receipt)
            elif w.origin_event == "shadow_promoted":
                refs.update(self.graph.shadow_candidates[law.node_id].evidence_refs)
            elif w.method.transferred and w.template_id:
                # A transferred predicate may dispatch a source-family law
                # without creating a new solver node on the target.
                w.origin_event = "diagonal_transfer"
                w.origin_step = w.method.predicate.claim.origin_step
            elif law.limiting_case_of:
                w.origin_event = "limiting_case"
                w.origin_step = self.graph.nodes[law.limiting_case_of].claim.origin_step
            elif (w.origin_event == "original_law" and not w.target_probe
                  and (w.origin_step < w.view.step_index or "identified" in w.probes or w.receipt)):
                w.origin_event = "passive_probe"
        else:
            source = w.flat.source if w.flat else None
            support = source["receipts"] if source else ()
            w.origin_event = "flat_archive" if source else "flat_proposal"
            w.origin_step = w.view.step_index
            if source:
                # Re-archiving a successful execution preserves its build step.
                # A replayed repair was built on the source window itself.
                repaired = canonical_sha256(source["repair"].get("solver_code")) == solve.code_digest
                w.origin_step = source["public"]["step_index"] if repaired else source["origin_step"]

        # Prefer local proof roots and the current decision, then recent
        # productions. Never rescan or serialize the binding's full history.
        refs.update(rid for rid in support if self.graph.law_scopes.get(rid) == scope
                    and self._evidence[rid].code_digest == solve.code_digest)
        for rid in reversed(recent):
            if len(refs) >= 12:
                break
            if self._evidence[rid].subject_id == solve.subject_id:
                refs.add(rid)
        ordered = sorted(refs, key=self.ledger.position)
        # A single long shadow fit can itself have more than twelve roots.
        w.ancestor_receipts = tuple(ordered if len(ordered) <= 12 else ordered[:4] + ordered[-8:])
        assert w.origin_step <= w.view.step_index

    def _loss(self, w: _Window, production: ExecutionReceipt) -> DecisionLoss:
        if not production.passed and not w.recovery and (
                w.row["bridge_consistent"] is False or (w.row["bridge_tested"] and w.row["bridge_consistent"] is None)):
            loss = DecisionLoss(0.0, 0.0, 0.0, False, False, True)
        else:
            loss = RevisionBlanket2D(self.graph).decision_loss(
                w.evidence, production, w.semantics, bridge_verified=w.row["bridge_consistent"] is True)
        w.row["decision_loss"] = asdict(loss)
        self._evaluate_upgrade(w, production, loss)
        return loss

    def _route_loss(self, w: _Window, law: EpistemicNode | None, solve: ExecutionReceipt,
                    case: _Case) -> bool:
        """Return whether the solver claim itself needs horizontal revision."""
        production = case.production
        loss = DecisionLoss(**w.row["decision_loss"]) if w.row["decision_loss"] else self._loss(w, production)
        if loss.unresolved:
            if law and not w.failure:
                w.row["diagnoses"].append({"classification": "unresolved", "posterior": {}})
            return False
        evidence = w.evidence
        # Direct passive predictions have no measured argmax claim. A hidden
        # inquiry that returned no usable measurements still needs an upgrade.
        passive = not evidence.paid_receipts and (
            not evidence.probe_id or w.semantics.passive_coverage(w.view, w.features))
        if passive and (production.passed or not (w.flat or self.vertical)):
            return True
        measurements = sorted((rid in evidence.seen_receipts, w.semantics.action_key(o["actions"]), o["utility"])
                              for rid in evidence.paid_receipts
                              for o in self.ledger.get(rid).output["payload"]["observations"])
        signature = canonical_sha256((self._evidence_signature(w), measurements, evidence.chosen_action,
                                      production.utility, production.output["max_possible_utility"],
                                      evidence.representation_version, evidence.protocol_version))
        failure = (w.scope, evidence.solver_digest, evidence.probe_digest, signature)
        if loss.routing_loss > 1e-9:
            self._routing_repairs.add((self._repair_scope(w), evidence.solver_digest))
            w.row["routing_failure"] = True
            w.row["routed_observations"] = [{"actions": list(a), "utility": v} for _, a, v in measurements]
        if passive or (loss.selector_loss > 1e-9 and not production.passed):
            key = (*failure, "selector")
            # A combined coverage/selection failure still warrants one
            # counterexample-conditioned proposal for an unseen action.
            if (w.flat or self.vertical) and (passive or not loss.coverage_loss or key in self._failed_inquiries):
                programs = {**w.programs, "solver_code": self.programs_by_digest[evidence.solver_digest]}
                if w.flat:
                    # The trial cache is host-only. Track the exact entry even
                    # if an identical solver is synthesized again elsewhere.
                    programs["archive_index"] = len(self.archive)
                _remember(self._trial_programs, self._trial_key(w), programs)
            if key in self._failed_inquiries:
                w.row["revision_deduplicated"] = True
            elif w.llm_remaining > 0:
                _remember(self._failed_inquiries, key)
            return True

        w.row["conditional_selector"] = True
        if law:
            self._conditional_selector(w, law, solve, production)
            component = (evidence.probe_id or "inquiry") if loss.coverage_loss > 0 else "routing:" + production.receipt_id
            confirmed = {component: True}
            if evidence.seen_receipts:
                confirmed[law.node_id] = False
            if evidence.bridge_id and loss.bridge_verified:
                confirmed[evidence.bridge_id] = False
            parents = self.graph.causal.parents(production.receipt_id)
            model = BayesianDiagnosisEngine({p: 0.1 for p in sorted(parents | confirmed.keys())})
            blanket = RevisionBlanket2D(self.graph)
            sets = blanket.compute([component], blanket.snapshot(w.features), w.features,
                                   symptom=production.receipt_id)
            w.row["diagnoses"].append({
                "classification": "probe_undercoverage" if loss.coverage_loss > 0 else "routing_failure",
                "posterior": model.posterior(confirmed),
                "blanket": {k: sorted(v) for k, v in asdict(sets).items()},
            })
        key = (*failure, "coverage")
        if (loss.coverage_loss > 0 and (w.flat or self.vertical) and w.llm_remaining > 0
                and key not in self._failed_inquiries and not self._pending_upgrades.get(self._upgrade_scope(w))
                and not (w.proposed_probes.keys() - {evidence.probe_digest})):
            before = w.invent_attempts
            if law:
                self._inquire(w, "upgrade_probe", evidence.paid_receipts)
            proposal = self._propose(
                w, "invent_probe_and_predicate", features=w.features,
                failed_probe=w.programs.get("probe_code", ""), observations=w.probes,
                prior_observations=w.prior_observations, decision_loss=asdict(loss),
                probe_error="Measured actions did not cover the production optimum.")
            if (law and self.horizontal and not w.flat and w.row["bridge_consistent"] is not False
                    and w.semantics.passive_coverage(w.view, w.features)):
                self._stage_passive(w, law, proposal, case)
            if w.invent_attempts > before:
                _remember(self._failed_inquiries, key)
        return False

    def _conditional_selector(self, w: _Window, law: EpistemicNode, solve: ExecutionReceipt,
                              production: ExecutionReceipt) -> None:
        """Preserve the producing claim and its roots across budgets and schemas."""
        seen = w.evidence.seen_receipts
        if self._shared_law(w, law):
            law.proof_overrides[self.graph.law_scope(production)] = frozenset()
            guard = deepcopy(law.guard)
            guard.clauses.extend(GuardClause(k, "==", w.features[k])
                                 for k in ("family_tag", "deploy_mode", "action_budget", "probe_budget",
                                           "public_schema_digest"))
            law = self._node(w, ClaimKind.LAW, _CONDITIONAL, law.claim.artifact_code,
                             [solve.receipt_id, *seen], guard=guard, scope=("representation",),
                             permission=_TRIAL, origin_event=law.claim.origin_event)
        else:
            law.claim.statement = _CONDITIONAL
            law.claim.permission_tier = _TRIAL
            law.justifications = [frozenset((solve.receipt_id, *seen))]
        law.status = EvidenceStatus.SUPPORTED_IN_SCOPE if seen else EvidenceStatus.CANDIDATE
        law.support.record_positive({"family_tag": w.scope[0], "deploy_mode": w.scope[1]}, solve.sha256)
        if self._cow:
            binding = self._binding(w, "solver", law.claim.artifact_code)
            binding.node_id = law.node_id
            binding.status = law.status.value
            binding.conditional = True
            binding.permission_tier = _TRIAL
            binding.support_receipts = {solve.receipt_id, *seen}
            binding.recent_productions = ()
            binding.failures.add(production.receipt_id)

    def _refute_passive(self, w: _Window, law: EpistemicNode, production: ExecutionReceipt) -> None:
        """Only a novel solver and a new committed witness fund another repair."""
        self._loss(w, production)
        recovery = w.recovery
        identity = _semantic_code_digest(law.claim.artifact_code)
        digest = recovery.failed_by_identity.setdefault(identity, production.code_digest)
        key = (digest, *self._passive_context(w))
        action = w.semantics.action_key(production.output["chosen_actions"])
        signature = canonical_sha256((self._trial_context(w), action,
                                      production.utility, production.output["max_possible_utility"],
                                      production.output["penalty"]))
        evidence = {**(production.output["counterexample_witness"] or {}), "passive_failure_key": key}
        failure = self._suspend(w, law, production, evidence=evidence)
        self._passive_failures[key] = failure
        if self._fallbacks.get(w.scope) is law:
            self._fallbacks.pop(w.scope)
        recovery.active_digest = None
        if digest not in recovery.failed_digests and signature not in recovery.unresolved_signatures:
            recovery.repair_attempts = 0
        else:
            w.row["revision_deduplicated"] = True
        recovery.failed_digests.add(digest)
        recovery.unresolved_signatures.add(signature)
        recovery.last_failure = key
        self._diagnose(w, failure, False)

    def _produce(self, w: _Window, law: EpistemicNode | None, solve: ExecutionReceipt) -> None:
        if not w.evidence:
            self._freeze_decision(w, solve)
        chosen = w.semantics.action_key(solve.output)
        prediction = next((r["utility"] for rid in w.evidence.paid_receipts
                           for r in self.ledger.get(rid).output["payload"]["observations"]
                           if w.semantics.action_key(r["actions"]) == chosen), None)
        bridge = w.trust or (w.failure[0] if w.failure else None)
        proof = DecisionProof(
            w.eid, solve.subject_id, bridge.node_id if bridge else "",
            w.method.predicate.node_id if w.method else "flat_predicate", canonical_sha256(w.scope),
            self.graph.version_for(w.features), self.graph.observation_protocol_version,
            w.row["bridge_tested"], prediction,
        )
        w.row["decision_proof"] = asdict(proof)
        outcome, production = self._commit(w, solve)
        w.row["limiting_case"] = bool(law and law.limiting_case_of)
        if not law:
            if not outcome.passed:
                self._loss(w, production)
            return
        self._validate_decode(w, production)
        case = _Case(w.eid, law.node_id, w.features, w.probes, production, w.passive_digest, self.arena,
                     deepcopy(w.view), w.row["bridge_tested"], self._trial_key(w))
        if not outcome.passed:
            if w.recovery:
                self._refute_passive(w, law, production)
                self._cases.append(case)
                return
            # A production penalty can also reveal deployment drift to an
            # otherwise independent passive policy. Recheck before blaming it.
            if self.vertical and outcome.penalty and not w.trust and not w.failure:
                w.trust = self._bridges.get(w.scope)
            if self.vertical and w.trust and not w.row["bridge_tested"] and not w.failure:
                bridge_id = w.trust.node_id
                canary = self._canary(w, bridge_id)
                if not canary.passed:
                    self._invalidate_bridge(w)
                    self._loss(w, production)
                if w.row["bridge_consistent"] is False:
                    self._pending_bridge_recheck.add(self._negative_bridge_key(w))
                    failure = self._suspend(w, w.trust, canary, bridge=True, evidence={
                        **canary.output, "production_receipt": production.receipt_id,
                    })
                    self.graph.causal.add_link(law.node_id, canary.receipt_id)
                    self._diagnose(w, failure, False, confirmed_map={bridge_id: True, law.node_id: False})
                    self._cases.append(case)
                    return
                if not canary.passed:
                    # Failed instrumentation provides no scientific attribution.
                    w.row["diagnoses"].append({"classification": "unresolved", "posterior": {},
                                               "reason": canary.error_detail})
                    self._cases.append(case)
                    return
                w.confirmed = {law.node_id: True, bridge_id: False}
            passive = law.node_id in self.graph.shadow_candidates
            if passive:
                self._loss(w, production)
            elif not self._route_loss(w, law, solve, case):
                self._cases.append(case)
                return
            failure = self._suspend(w, law, production, evidence=outcome.counterexample_witness)
            if passive:
                self._passive_methods.pop(self._representation_scope(w.view), None)
                self._diagnose(w, failure, False)
            elif self.horizontal and not w.failure and not w.row.get("revision_deduplicated"):
                self._lift(w, failure, case)
            else:
                self._diagnose(w, failure, False)
        elif (w.row["decision_loss"]["coverage_loss"] > 0
              and (w.evidence.paid_receipts or (w.evidence.probe_id
                   and not w.semantics.passive_coverage(w.view, w.features)))):
            # Passing within tolerance is not a certificate of exhaustive
            # inquiry. Keep the selector bounded until evidence improves.
            self._route_loss(w, law, solve, case)
        else:
            scope = self.graph.law_scope(production)
            if (law.proof_overrides is not None and scope not in law.proven_scopes
                    and law.status != EvidenceStatus.CANDIDATE and law.claim.statement != _CONDITIONAL):
                law.proof_overrides[scope] = frozenset((production.receipt_id, solve.receipt_id))
            law.proven_scopes.add(scope)
            if law.status == EvidenceStatus.CANDIDATE:
                law.justifications = [frozenset([production.receipt_id, solve.receipt_id])]
                law.status = EvidenceStatus.SUPPORTED_IN_SCOPE
                law.claim.permission_tier = _TRIAL if law.claim.statement == _CONDITIONAL else _GUIDANCE
            if self._cow:
                binding = self._binding(w, "solver", law.claim.artifact_code)
                binding.node_id = law.node_id
                binding.status = law.status.value
                binding.conditional = law.claim.statement == _CONDITIONAL
                binding.permission_tier = law.claim.permission_tier
                binding.support_receipts.update((solve.receipt_id, production.receipt_id))
                binding.recent_productions = (*binding.recent_productions, production.receipt_id)[-8:]
            if w.failure:
                self._fallbacks[w.scope] = law
                w.recovery.active_digest = solve.code_digest
                w.recovery.production_support += (production.receipt_id,)
                # The next operational failure belongs to the newly supported
                # solver. Keep all prior refutations in force.
                w.recovery.last_failure = None
                w.recovery.repair_attempts = 0
                w.recovery.unresolved_signatures.clear()
                if w.failure[1].episode_id == w.eid:
                    self._exclude(w, production)
                else:
                    self._diagnose(w, w.failure, True)
            if self.horizontal:
                self._amortize(w, law)
            if w.receipt or w.observation_receipts:
                refine = (self.horizontal and w.features.get("complete") is False
                          and self._refinement_due(w, law))
                if w.receipt:
                    self._abstract(w, production, reserve_call=refine)
                if refine:
                    self._refine_representation(w, law, case)
            if w.semantics.passive_coverage(case.view, case.features):
                key = (case.law, self._representation_scope(case.view))
                self._fit_history.setdefault(key, []).append(case)
        self._cases.append(case)

    @staticmethod
    def _freeze_source(w: _Window) -> None:
        """Only successful pre-commit measurements can classify this decision."""
        if w.row["evidence_source_class"] is not None:
            return
        if w.target_probe:
            w.row["evidence_source_class"] = "target_probe"
        elif any(r["kind"] == "canary" and r["output"]["ok"] for r in w.row["receipts"]):
            w.row["evidence_source_class"] = "fresh_control"
        elif w.historical_control:
            w.row["evidence_source_class"] = "historical_control"
        else:
            w.row["evidence_source_class"] = "pure_passive"

    def _commit(self, w: _Window, solve: ExecutionReceipt) -> tuple[EpisodeOutcome, ExecutionReceipt]:
        if not w.evidence:
            self._freeze_decision(w, solve)
        self._freeze_source(w)
        outcome = self.arena.execute_production(w.eid, solve.output)
        self._commit_dispatch(w, solve)
        production = self._external(
            w, "production", solve.output, outcome, passed=outcome.passed, utility=outcome.utility,
            error="none" if outcome.passed else "scientific_mismatch",
            subject_id=solve.subject_id, code_digest=solve.code_digest,
        )
        self.graph.law_scopes[production.receipt_id] = canonical_sha256(self._representation_scope(w.view))
        w.row.update(actions=solve.output, utility=outcome.utility, optimal=outcome.optimal,
                     passed=outcome.passed, max_possible_utility=outcome.max_possible_utility,
                     solver_id=solve.subject_id)
        published = self.graph.shadow_candidates.get(solve.subject_id)
        if published and published.status == "promoted" and not outcome.passed:
            support = published.fitted_episode_ids | published.prospective_episode_ids
            first_use = not any(c.law == solve.subject_id for c in self._cases)
            w.row["destructive_single_sample_promotion"] = int(first_use and len(support) == 1)
        if w.method:
            RevisionBlanket2D(self.graph).record_decision(w.evidence, production)
        if outcome.passed:
            self._freeze_assets(w)
            self._loss(w, production)
        return outcome, production

    def _asset_id(self, w: _Window, law: EpistemicNode) -> str:
        if not self._cow:
            return law.node_id
        return law.node_id + ":" + canonical_sha256(self._representation_scope(w.view))

    def _amortize(self, w: _Window, law: EpistemicNode) -> None:
        assets = self.credit.assets
        asset = self._asset_id(w, law)
        if asset not in assets:
            assets[asset] = AssetLedgerEntry(
                asset, w.view.step_index, w.row["llm_cost"] + w.row["probe_cost"],
            )
        else:
            # Compare to regenerating one solver. Never add this saving to G.
            saving = self.llm_call_cost if not w.row["llm_calls"] else 0.0
            assets[asset].record_use(w.view.step_index, delta_cost=saving)
            law.credit[asset if self._cow else "asset_value"] = self.credit.asset_value(asset)
            w.row["amortized"] = saving

    def _abstract(self, w: _Window, production: ExecutionReceipt, *, reserve_call=False) -> None:
        # The frozen pre-probe action is abstention on ambiguous, incomplete logs.
        # Proposal costs stay in the asset build cost and the external payoff.
        option = InquiryOptionRecord(w.method.probe.node_id, w.row["baseline_payoff"],
                                     production.utility, (w.row["probe_cost"],))
        w.row["option_nvoi"] = option.nvoi
        version = self.graph.version_for(w.features)
        available = w.llm_remaining - int(reserve_call)
        if (not self.diagonal or option.nvoi <= 0 or available <= 0
                or version in self._diagonal_abstract_attempts):
            return
        # Retain the positive evidence even if the one proposal fails.
        self._diagonal_abstract_attempts[version] = list(dict.fromkeys(
            [*w.observation_receipts, w.receipt.receipt_id, production.receipt_id]))
        before = w.row["llm_cost"]
        programs = self._propose(w, "abstract_diagonal_template", programs=w.method.programs,
                                 observations=w.probes, nvoi=option.nvoi, remaining_llm_calls=available)
        w.build_cost = w.row["llm_cost"] - before
        self._install_diagonal(w, programs, build_cost=w.build_cost)

    def _install_diagonal(self, w: _Window, programs: dict, *, build_cost=0.0) -> None:
        inquiry_keys = ("probe_code", "predicate_code", "bridge_code")
        if not all(isinstance(programs.get(k), str) and programs[k].strip() for k in inquiry_keys):
            return
        existing = next((b for b in self.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate)), None)
        prior = existing.postcondition_contract["programs"]["template"] if existing else None
        inquiry = {k: programs[k] for k in inquiry_keys}
        inquiry["template"] = deepcopy(programs.get("template") or prior or {
            "source_family": w.view.family_tag, "strategy": "surface_independent_inquiry",
        })
        if not self.template_metadata_visible:
            inquiry["template"] = {}
        # The evidence authorizes trying a method, never transferring actions,
        # measured offsets or a proof of a new deployment.
        roots = self._diagonal_abstract_attempts[self.graph.version_for(w.features)]
        source = self._node(w, ClaimKind.OPTION, "Effective inquiry", w.method.programs["probe_code"],
                            roots, permission=_TRIAL)
        claim = self._node(w, ClaimKind.BRIDGE, "Re-test structural roles", programs["bridge_code"],
                           roots, permission=_TRIAL)
        target = self._node(w, ClaimKind.OPTION, "Transfer inquiry", programs["probe_code"],
                            permission=_TRIAL)
        guard = KleeneGuard([GuardClause("family_tag", "!=", w.view.family_tag)])
        template_id = existing.bridge_id if existing else "diagonal:" + target.node_id
        if build_cost:
            self.controller.record_build(template_id, build_cost)
            w.row["diagonal_lifecycle_value"] = self.controller.lifecycle_value(template_id)
        if existing:
            # Bind fresh proofs without changing the original source_scope.
            existing.source_id = source.node_id
            existing.target_id = target.node_id
            existing.bridge_claim_id = claim.node_id
            existing.guard = guard
            existing.postcondition_contract["programs"] = inquiry
            return
        self.graph.add_bridge(DiagonalInquiryTemplate(
            template_id, source.node_id, target.node_id, claim.node_id,
            role_mapping={"available_actions": "available_actions", "action_budget": "action_budget"},
            guard=guard, postcondition_contract={"programs": inquiry, "source_scope": w.scope}, permission_tier=_TRIAL,
        ))

    def _suspend(self, w: _Window, node: EpistemicNode, failed: ExecutionReceipt, *,
                 evidence: dict | None, bridge=False):
        graph = self.graph
        if bridge:
            self._bridge_conflict_scopes[self._negative_bridge_key(w)] = self._representation_scope(w.view)
        blanket = RevisionBlanket2D(graph)
        before = blanket.snapshot(w.features)
        explanation = classify_horizontal_failure(
            support_class(node.support, w.features), bridge_ok=not bridge,
            kq_collision=not w.passive_complete and not w.probes,
        )
        scope = ["family_tag", "deploy_mode"]
        if not bridge:
            scope.extend(("action_budget", "probe_budget"))
            if self._cow:
                scope.append("public_schema_digest")
                # A failed first extrapolation to another deployment keeps
                # the existing deployment block. A budget change within a
                # grounded interface suspends only those exact parameters.
                structure = self._structural_scope(w, "solver")
                same_interface = any(
                    s == structure and params != w.parameters and b.node_id == node.node_id
                    for (s, params, _), b in self._bindings.items())
                current = graph.law_scope(failed)
                if same_interface or any(
                        (r := self.ledger.get(rid)) and r.scope_digest == failed.scope_digest
                        and graph.law_scope(r) in node.proven_scopes - {current}
                        for group in node.justifications for rid in group):
                    node.local_failure_scopes.add(current)
                binding = self._binding(w, "solver", node.claim.artifact_code)
                binding.node_id = node.node_id
                binding.status = EvidenceStatus.SUSPENDED.value
                binding.permission_tier = PermissionTier.RETRIEVE_CANDIDATE
                binding.failures.add(failed.receipt_id)
        record = CounterexampleRecord(
            ce_id="ce:" + failed.receipt_id,
            witness={**(evidence or {}), "episode_id": w.eid, "receipt_id": failed.receipt_id},
            conflict_assumptions=frozenset({node.node_id}), interpretation_note=explanation,
            scope_guard=KleeneGuard([GuardClause(k, "==", w.features[k]) for k in scope]),
            representation_version=graph.version_for(w.features),
            protocol_version=graph.observation_protocol_version,
        )
        graph.add_counterexample(record, suspend_node_id=node.node_id)
        self.credit.record_fact(record)
        self._trace_counterexample(w, record)
        for parent in (node, w.trust, w.method.predicate):
            if parent:
                graph.causal.add_link(parent.node_id, failed.receipt_id)
        return node, failed, blanket.compute([node.node_id], before, w.features, symptom=failed.receipt_id)

    @staticmethod
    def _trace_counterexample(w: _Window, record: CounterexampleRecord) -> None:
        """Reference the original suspension, including its witness episode on reuse."""
        w.row["counterexamples"].append({**asdict(record), "status": EvidenceStatus.SUSPENDED.value,
                                         "conflict_assumptions": sorted(record.conflict_assumptions)})

    def _diagnose(self, w: _Window, failure, recovered: bool, *, confirmed_map=None) -> None:
        node, failed, blanket = failure
        parents = self.graph.causal.parents(failed.receipt_id)
        model = BayesianDiagnosisEngine({p: 0.1 for p in sorted(parents)})
        confirmed = confirmed_map or w.confirmed or {node.node_id: True}
        # Both arms of the intervention are observations. Failure is fixed
        # before any revision, recovery comes from replay or safe production.
        diagnosis = model.diagnose(
            confirmed, lambda changes: recovered if node.node_id in changes else failed.passed,
            causal=self.graph.causal, symptom=failed.receipt_id,
        )
        record = self.graph.counterexamples["ce:" + failed.receipt_id]
        w.row["diagnoses"].append({
            "classification": record.interpretation_note, "posterior": model.posterior(confirmed),
            "blanket": {key: sorted(values) for key, values in asdict(blanket).items()},
            "minimal_repair": sorted(diagnosis.minimal_repair or ()),
            "repair_gain": max(diagnosis.deltas.values()), "latent_cause": diagnosis.latent_cause,
        })

    def _revision(self, w: _Window, node: EpistemicNode, *, prior_cases: list[_Case]) -> dict:
        self._inquire(w, "horizontal_revision", [node.node_id])
        failure = w.row["counterexamples"][-1]
        witness = failure["witness"]
        committed = self.ledger.get(witness["receipt_id"])
        summary = {}
        if committed.kind == "production":
            summary = dict(failed_actions=list(committed.output["chosen_actions"]),
                           utility=committed.utility, max_possible_utility=committed.output["max_possible_utility"],
                           penalty=committed.output["penalty"], unlocked_count=witness.get("unlocked_count"),
                           deploy_mode=w.scope[1])
        return self._propose(w, "propose_horizontal_revision", failure=failure,
                             counterexample_summary=summary, prior_passed_count=len(prior_cases),
                             prior_solved_cases=self._prior_solved_cases(prior_cases),
                             prior_failed_revisions=self._failed_revisions.get(self._repair_scope(w), []),
                             features=w.features, programs=w.method.programs,
                             failed_code=node.claim.artifact_code, observations=w.probes)

    def _replay(self, w: _Window, case: _Case, code: str, law_id: str, *,
                health: ArtifactHealthRegistry | None = None) -> tuple[ExecutionReceipt, list[str]]:
        actions = []

        def solve(public, features, probes):
            result = self._solve(w, code, source_slot="replay", law_id=law_id,
                                 replay_inputs=(public, features, probes), health=health,
                                 semantics=getattr(case.arena, "semantics", SetArenaSemantics)())
            actions.extend(result.output)
            return result.output

        result = case.arena.evaluate_solver_replay(case.episode_id, solve, case.features, case.probes)
        valid = score_consistent(getattr(result, "utility", None), getattr(result, "max_possible_utility", None),
                                 result.passed, case.view.task_view.tolerance)
        receipt = self._external(w, "replay", [case.episode_id, case.features, case.probes],
                                 result, code=code, passed=valid and result.passed,
                                 error=result.error_kind if valid else "schema_error",
                                 utility=result.utility if valid else 0.0, eid=case.episode_id, subject_id=law_id,
                                 scope_digest=canonical_sha256((case.features["family_tag"],
                                                                case.features["deploy_mode"])))
        self.graph.law_scopes[receipt.receipt_id] = self.graph.law_scope(case.production)
        return receipt, actions

    def _withdraw(self, w: _Window, failure, prior: str,
                  preserved: ExecutionReceipt, new: ExecutionReceipt) -> None:
        node, failed, _ = failure
        kind = "bridge_isolation" if node.claim.claim_kind == ClaimKind.BRIDGE else "law_replacement"
        ids = dict(prior=prior, pres=preserved.receipt_id, fail=failed.receipt_id, new=new.receipt_id)
        ticket = WithdrawalReceipt("withdraw:" + failed.receipt_id, node.node_id, prior,
                                   preserved.receipt_id, failed.receipt_id, new.receipt_id,
                                   withdrawal_kind=kind,
                                   evidence_refs={role: asdict(self._evidence[rid]) for role, rid in ids.items()})
        if self.graph.proof.verify_withdrawal(ticket):
            self.graph.proof.apply_withdrawal(ticket)
            w.row["withdrawals"].append(asdict(ticket))

    def _upgrade_method(self, w: _Window, proposal: dict, checks: list[ExecutionReceipt],
                        replays: list[str], *, scoped: bool) -> None:
        previous = w.method.predicate.scale_map.representation_version
        self.graph.publish_version(w.features, scoped=scoped)
        roots = [r.receipt_id for r in checks]
        predicate = self._node(w, ClaimKind.PREDICATE, "Replay-verified representation",
                               proposal["predicate_code"], roots, scope=("family_tag",),
                               node_id=checks[0].subject_id, origin_event="generalization_lift")
        programs = {**w.method.programs, "predicate_code": proposal["predicate_code"],
                    "solver_code": proposal["solver_code"]}
        # The old lens and its calibration do not certify a different predicate.
        method = _Method(programs, predicate)
        probe = proposal.get("probe_code")
        if probe and probe != programs.get("probe_code"):
            # Validate the entry point without spending a replica call. Its
            # first real execution still needs a new receipt and lens.
            try:
                self.sandbox.validate(probe, entrypoint="run_probe")
                programs["probe_code"] = probe
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                # Only the old-schema probe remains. Require a real trial
                # before spending on optional calibration with that fallback.
                method.defer_calibration = True
        self._original_methods.setdefault(w.view.family_tag, w.method)
        self._scoped_methods[self._representation_scope(w.view)] = method
        self._cache_method(w, method)
        w.method = method
        if w.trust:
            # The canary and its checker only consumed deployment observations.
            # Reuse those receipts strictly within the original scope.
            trust = self._node(w, ClaimKind.BRIDGE, w.trust.claim.statement, w.trust.claim.artifact_code,
                               w.trust.justifications[0], guard=deepcopy(w.trust.guard), scope=("family_tag",))
            self._bridges[w.scope] = w.trust = trust
        evidence = self._diagonal_abstract_attempts.get(previous)
        if evidence and not scoped:
            self._diagonal_abstract_attempts[self.graph.version_for(w.features)] = [*evidence, *roots, *replays]
            self._install_diagonal(w, {**programs, "template": proposal.get("template")})

    def _reextract(self, w: _Window, predicate: str, cases: list[_Case], *, passive=False,
                   health: ArtifactHealthRegistry | None = None
                   ) -> tuple[list[_Case], list[ExecutionReceipt]] | None:
        """Stage a new schema on committed views, leaving the original cases intact."""
        revised, checks = [], []
        predicate_id = self._reserve_id(ClaimKind.PREDICATE)
        for case in cases:
            view = case.view
            check = self._observe(w, predicate, "predicate", asdict(view), subject_id=predicate_id,
                                  replay=True, health=health)
            if not check or not check.passed:
                return None
            checks.append(check)
            features = self._features(view, check)
            probes = case.probes
            semantics = getattr(case.arena, "semantics", SetArenaSemantics)()
            covered = features.get("complete") is True and semantics.passive_coverage(view, features)
            if passive:
                if not covered:
                    return None
                # This is the exact interface used by _dispatch_passive.
                probes = {}
            elif covered:
                probes = ({k: probes[k] for k in ("control", "bridge_consistent") if k in probes}
                          if "control" in probes and not case.fresh_control else {})
            elif case.fresh_control:
                probes = {k: v for k, v in probes.items() if k not in ("control", "bridge_consistent")}
            revised.append(replace(case, features=features, probes=probes))
        return revised, checks

    def _representation_scope(self, view: EpisodePublicView) -> tuple:
        return representation_scope(self._public_features(view), self.graph.observation_protocol_version)

    def _refinement_key(self, w: _Window) -> tuple:
        return self._representation_scope(w.view), w.method.predicate.scale_map.representation_version

    def _refinement_due(self, w: _Window, law: EpistemicNode) -> bool:
        # The current success is appended only after the publication gate.
        if w.llm_remaining <= 0 or not w.semantics.passive_coverage(w.view, w.features):
            return False
        prior_count = len(self._fitted_cases(w, law))
        if prior_count < 1:
            return False
        key = self._refinement_key(w)
        if key not in self._rep_refine_attempts:
            return True
        retry = self._rep_refine_attempts[key]
        return (retry is not None and prior_count >= retry[1]
                and self.graph.shadow_candidates[retry[0]].status == "rejected")

    def _dispatch_passive(self, w: _Window) -> bool:
        """Try the scoped passive policy before touching any paid or cached control."""
        key = self._negative_bridge_key(w)
        failure = self._bridge_failures.get(key)
        if failure:
            self._reuse_negative_bridge(w, failure)
            return False
        if key in self._pending_bridge_recheck:
            return False
        scope = self._representation_scope(w.view)
        policy = self._passive_methods.get(scope)
        if not policy:
            return False
        method, law = policy
        if self._denied_offer and not self._reuse_allowed(w, "method", method.predicate):
            return False
        if not self._valid(w, method.predicate) or not w.semantics.passive_coverage(w.view, w.features):
            return False
        check = self._observe(w, method.programs["predicate_code"], "predicate", w.public,
                              subject_id=method.predicate.node_id)
        if not check or not check.passed:
            return False
        original = w.features
        w.features = self._features(w.view, check)
        if (not w.passive_complete or law.status_for(w.features) in (
                EvidenceStatus.REFUTED_IN_SCOPE, EvidenceStatus.SUSPENDED)
                or not self._valid(w, law) or not self._reuse_allowed(w, "promoted_passive", law)):
            w.features = original
            return False
        w.method = method
        try:
            solve = self._solve(w, law.claim.artifact_code, source_slot="registered_law",
                                law_id=law.node_id, proof_tier=_GUIDANCE)
        except _Abstain:
            w.method, w.features, w.probes = None, original, {}
            return False
        w.promoted_passive = True
        w.row["feature_digest"] = canonical_sha256(check.output)
        self._freeze(w, solve.output, law.node_id)
        self._produce(w, law, solve)
        return True

    def _candidate(self, w: _Window, law: EpistemicNode, proposal: dict) -> ShadowRepresentationCandidate:
        return ShadowRepresentationCandidate(
            self._reserve_id(ClaimKind.LAW), law.node_id, self._representation_scope(w.view),
            proposal["predicate_code"], proposal["solver_code"], w.view.step_index,
            proposal_meta={k: deepcopy(v) for k, v in proposal.items() if k not in ("predicate_code", "solver_code")},
        )

    def _fitted_cases(self, w: _Window, law: EpistemicNode) -> list[_Case]:
        return self._fit_history.get((law.node_id, self._representation_scope(w.view)), [])

    @staticmethod
    def _prior_solved_cases(history: list[_Case]) -> list[dict]:
        """Project committed successes for synthesis, leaving replay history intact."""
        return [
            {
                "public": {
                    "context": deepcopy(c.view.context),
                    "coarse_features": deepcopy(c.view.coarse_features),
                    "raw_passive_log": deepcopy(c.view.raw_passive_log),
                    "available_actions": list(c.view.available_actions),
                    "action_budget": c.view.action_budget,
                },
                "chosen_actions": list(c.production.output["chosen_actions"]),
                "utility": c.production.utility,
            }
            for c in reversed(history)
            if c.production.kind == "production" and c.production.passed
        ]

    def _refine_representation(self, w: _Window, law: EpistemicNode, case: _Case) -> None:
        """Fit on at least two successes and require prospective confirmation."""
        if not case.production.passed or not self._refinement_due(w, law):
            return
        history = self._fitted_cases(w, law)
        self._inquire(w, "representation_refinement", [law.node_id, case.production.receipt_id])
        proposal = self._propose(
            w, "propose_horizontal_revision", features=case.features, observations=case.probes,
            programs={**w.method.programs, "solver_code": law.claim.artifact_code},
            prior_passed_count=len(history),
            prior_solved_cases=self._prior_solved_cases(history),
            refinement_reason="Active probing was spent despite full public log coverage. "
                              "Check whether the decision can be reproduced from passive evidence.",
        )
        if proposal.get("predicate_code") == w.method.predicate.claim.artifact_code:
            return
        self._stage_passive(w, law, proposal, case)

    def _stage_passive(self, w: _Window, law: EpistemicNode, proposal: dict, case: _Case) -> None:
        """Validate a paid proposal without changing the running method or committed case."""
        predicate, code = proposal.get("predicate_code"), proposal.get("solver_code")
        if not predicate or not code or (predicate == w.method.predicate.claim.artifact_code
                                         and code == law.claim.artifact_code):
            return
        try:
            self.sandbox.validate(predicate, entrypoint="extract_features")
            self.sandbox.validate(code, entrypoint="solve")
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return
        candidate = self._candidate(w, law, proposal)
        if any(c.status == "shadow" and c.scope_key == candidate.scope_key
               and (c.predicate_code, c.solver_code) == (predicate, code)
               for c in self.graph.shadow_candidates.values()):
            return
        self.publish_representation(w, candidate, case)
        tracked = self.graph.shadow_candidates.get(candidate.candidate_id)
        if not tracked:
            return
        if tracked.status == "rejected":
            # An empty action list is a deferral. Failed extraction, execution
            # and incorrect nonempty predictions are real attempts.
            outputs = [r["output"] for r in w.row["receipts"]
                       if r["kind"] == "solve" and r["subject_id"] == candidate.candidate_id]
            if outputs and all(output == [] for output in outputs):
                return
        key = self._refinement_key(w)
        self._rep_refine_attempts[key] = (None if key in self._rep_refine_attempts else
                                          (candidate.candidate_id, len(self._fitted_cases(w, law)) + 3))
        if tracked.status != "shadow":
            return
        if w.attempts and w.attempts[-1][0][0] == "refinement":
            probe_cost = sum(r["cost"] for r in w.row["receipts"] if r["kind"] == "probe")
            self._reuse_credit[candidate.candidate_id] = w.attempts[-1][0], probe_cost

    def _passive_counterexample(self, w: _Window, law: EpistemicNode, history: list[_Case]) -> bool:
        """A failed passive prediction can be rescued by a measured action.

        Only the actual, previously passive specialization can claim this
        repair path. Its unassisted decision must have a paid, strictly
        inferior measurement on the committed witness.
        """
        if (not history or not w.trust or not w.prior_observations
                or not all(h.features.get("complete") is True and not h.probes for h in history)):
            return False
        try:
            trial = self._solve(w, law.claim.artifact_code, source_slot="replay", law_id=law.node_id,
                                replay_inputs=(w.public, w.features, {}), health=ArtifactHealthRegistry())
        except _Abstain:
            return False
        decision = w.semantics.action_key(trial.output)
        return any(w.semantics.action_key(o["actions"]) == decision and
                   o["utility"] + w.view.task_view.tolerance < w.row["utility"] for o in w.prior_observations)

    @staticmethod
    def _shadow_beats(case: _Case, score: ExecutionReceipt, rival) -> bool:
        """Compare actions on the same committed case, with no paid inputs."""
        other = case.arena.evaluate_solver_replay(case.episode_id, lambda *_: list(rival), case.features, {})
        return (other.episode_id == case.episode_id and other.error_kind in ("none", "scientific_mismatch")
                and score_consistent(other.utility, other.max_possible_utility, other.passed,
                                     case.view.task_view.tolerance)
                and other.max_possible_utility == score.output["max_possible_utility"]
                and score.utility > other.utility)

    def _shadow_winners(self, semantics: ArenaSemantics, prior: frozenset, cases: list[_Case],
                        scored: list[tuple[ExecutionReceipt, list[str]]]) -> frozenset:
        """Credit a unique optimum only after checking every legal rival."""
        words, count = (permutations, perm) if semantics.ordered else (combinations, comb)
        optimal = [(case, score, semantics.action_key(actions))
                   for case, (score, actions) in zip(cases, scored, strict=True)
                   if abs(score.utility - score.output["max_possible_utility"]) <= 1e-9]
        winners = set(prior)
        for case, score, chosen in optimal:
            if chosen in winners:
                continue
            if (case.production.utility == score.utility
                    and semantics.action_key(case.production.output["chosen_actions"]) != chosen):
                continue  # A known tie with the incumbent rules out a unique winner.
            public = case.view
            if count(len(public.available_actions), public.action_budget) > 128:
                continue  # A partial search cannot rule out ties.
            rivals = (word for word in words(public.available_actions, public.action_budget)
                      if semantics.action_key(word) != chosen and not semantics.validate(public, word))
            if all(self._shadow_beats(case, score, rival) for rival in rivals):
                winners.add(chosen)
        return frozenset(winners)

    def publish_representation(self, w: _Window, candidate: ShadowRepresentationCandidate,
                               evidence: _Case, *, failure: _Failure | None = None) -> None:
        """The only publication boundary for changed predicates. All facts are host-owned."""
        c = candidate
        prior = self.graph.shadow_candidates.get(c.candidate_id)
        old = self.graph.nodes.get(c.source_law_id)
        fact = self.ledger.get(evidence.production.receipt_id)
        if (not old or not fact or c.status != "shadow" or c.scope_key != self._representation_scope(w.view)
                or fact != evidence.production or fact.kind != "production" or fact.episode_id != w.eid
                or fact.subject_id != evidence.law or w.eid != evidence.episode_id
                or (prior is not None and prior != c)):
            return
        proposal = {**c.proposal_meta, "predicate_code": c.predicate_code, "solver_code": c.solver_code}
        # Predicate and solver failures during fitting belong to the candidate.
        # Reuse one isolated gate across its entire replay batch.
        health = ArtifactHealthRegistry()
        coverage_fit = (prior is None and self.horizontal and not w.flat and w.row.get("conditional_selector")
                        and w.row["decision_loss"]["coverage_loss"] > 0
                        and w.row["bridge_consistent"] is not False
                        and w.semantics.passive_coverage(w.view, evidence.features))
        if prior is None:
            if (evidence.law != old.node_id or c.created_at_step != w.view.step_index or c.evidence_refs
                    or c.fitted_episode_ids or c.prospective_episode_ids or c.distinguishable_count
                    or c.distinct_winners or c.failures or c.candidate_id in self.graph.nodes):
                return
            if not fact.passed and coverage_fit:
                # Undercoverage refutes the experiment, not the selector. Its
                # failed production is only a fit witness, never a lift proof.
                if fact.error_kind != "scientific_mismatch":
                    return
            elif not fact.passed:
                if (not failure or failure[0] is not old or failure[1] != fact
                        or old.status_for(w.features) != EvidenceStatus.SUSPENDED
                        or fact.error_kind != "scientific_mismatch"):
                    return
                history = self._lift_history(failure)
                if any(case.law == old.node_id for case in history):
                    staged = self._reextract(w, c.predicate_code, [evidence, *history], health=health)
                    if not staged:
                        self._diagnose(w, failure, False)
                        return
                    revised, checks = staged
                    self._verify_lift(w, failure, proposal, revised[0], revised[1:], checks,
                                      c.candidate_id, health=health)
                    return
                # With no prior success, the failed witness is a fit sample
                # only. Keep the suspension and require future passive wins.
                self._diagnose(w, failure, False)
        else:
            key = self._negative_bridge_key(w)
            if (w.row["bridge_consistent"] is False or key in self._bridge_failures
                    or key in self._pending_bridge_recheck):
                return
            if (w.view.step_index <= c.created_at_step or not w.semantics.passive_coverage(w.view, evidence.features)
                    or w.eid in c.fitted_episode_ids | c.prospective_episode_ids):
                return

        history = self._fitted_cases(w, old) if prior is None else []
        if coverage_fit:
            scope = canonical_sha256(c.scope_key)
            history = [case for case in self._cases if case.production.passed
                       and self.graph.law_scope(case.production) == scope
                       and w.semantics.passive_coverage(case.view, case.features)]
        cases = [evidence, *history]
        staged = self._reextract(w, c.predicate_code, cases, passive=True, health=health)
        if staged:
            revised, checks = staged
            scored = [self._replay(w, case, c.solver_code, c.candidate_id, health=health) for case in revised]
            refs = tuple(r.receipt_id for check, (result, _) in zip(checks, scored) for r in (check, result))
            c = replace(c, evidence_refs=c.evidence_refs + refs)
        if not staged or not all(r.passed and actions for r, actions in scored):
            self.graph.shadow_candidates[c.candidate_id] = replace(c, status="rejected", failures=c.failures + 1)
            self._last_shadow_decision.pop(c.candidate_id, None)
            w.row["shadow_rejected"] += 1
            return

        # The current witness precedes any older fit cases. Only a validated
        # decision by this candidate can serve as its prior rival.
        decision = w.semantics.action_key(scored[0][1])
        if prior is None:
            c = replace(c, fitted_episode_ids=frozenset(case.episode_id for case in cases))
            w.row["revision"] = {"kind": "representation_refinement", "replayed_prior_count": len(history)}
            # A previously passive policy can encounter a false completeness
            # guard. Extend that guard only if the old passive specialization
            # is separable and retained. A probed incumbent never takes this path.
            if (not coverage_fit and self._passive_counterexample(w, old, history)
                    and _synthesize_limiting_guard([r.features for r in revised[1:]], revised[0].features)):
                limiting_id = self._reserve_id(ClaimKind.LAW)
                kept = [self._replay(w, r, old.claim.artifact_code, limiting_id, health=health)[0]
                        for r in revised[1:]]
                if all(r.passed for r in kept):
                    self._install_lift(w, old, proposal, revised[0], revised[1:], checks,
                                       [r for r, _ in scored], preserved=kept)
                    w.row["revision"]["kind"] = "representation_refinement"
                    return
        else:
            rival = self._last_shadow_decision[c.candidate_id]
            distinguishes = (rival != decision
                             and not w.semantics.validate(w.view, rival)
                             and self._shadow_beats(revised[0], scored[0][0], rival))
            c = replace(c, prospective_episode_ids=c.prospective_episode_ids | {w.eid},
                        distinguishable_count=c.distinguishable_count + int(distinguishes))
        self._last_shadow_decision[c.candidate_id] = decision
        c = replace(c, distinct_winners=self._shadow_winners(w.semantics, c.distinct_winners, revised, scored))
        self.graph.shadow_candidates[c.candidate_id] = c
        if (len(c.fitted_episode_ids | c.prospective_episode_ids) < 3 or not c.prospective_episode_ids
                or (c.distinguishable_count < 1 and len(c.distinct_winners) < 2) or c.failures):
            return
        if old.status_for(w.features) != EvidenceStatus.SUPPORTED_IN_SCOPE:
            # A failed first trial has no incumbent to preserve. A subsequent
            # independently grounded policy must now supply the fallback.
            if not (fact.passed and any(
                case.law == old.node_id and case.episode_id in c.fitted_episode_ids
                and case.production.error_kind == "scientific_mismatch" for case in self._cases
            )):
                return
            old = self.graph.nodes[evidence.law]
            if old.status_for(w.features) != EvidenceStatus.SUPPORTED_IN_SCOPE or not self._valid(w, old):
                return

        # Keep the original method, proof and bridge under their original
        # generation. The scoped passive override never overwrites that cache.
        features = revised[0].features
        self.graph.publish_version(features, scoped=True)
        staged_window = replace(w, features=features, method=None)
        predicate = self._node(staged_window, ClaimKind.PREDICATE, "Prospectively verified representation",
                               c.predicate_code, c.evidence_refs[::2], scope=("family_tag",),
                               origin_event="shadow_promoted")
        method = _Method({"predicate_code": c.predicate_code, "solver_code": c.solver_code}, predicate)
        staged_window.method = method
        law = self._node(staged_window, ClaimKind.LAW, "Prospectively verified passive law", c.solver_code,
                         c.evidence_refs[1::2], scope=("representation", "family_tag", "deploy_mode"),
                         guard=deepcopy(old.guard), node_id=c.candidate_id, origin_event="shadow_promoted")
        self._passive_methods[c.scope_key] = method, law
        self._last_shadow_decision.pop(c.candidate_id)
        self.graph.shadow_candidates[c.candidate_id] = replace(c, status="promoted")
        w.row["shadow_promoted"] += 1

    def _lift_history(self, failure: _Failure) -> list[_Case]:
        old, _, blanket = failure
        return [c for c in self._cases if c.production.passed and (c.law == old.node_id or c.law in blanket.verify)]

    def _lift(self, w: _Window, failure, current: _Case) -> None:
        old, _, _ = failure
        history = self._lift_history(failure)
        proposal = self._revision(w, old, prior_cases=history)
        code = proposal.get("solver_code")
        if not code:
            self._diagnose(w, failure, False)
            return
        predicate = proposal.get("predicate_code")
        if predicate and predicate != w.method.predicate.claim.artifact_code:
            self.publish_representation(w, self._candidate(w, old, proposal), current, failure=failure)
            return
        self._verify_lift(w, failure, proposal, current, history, [], self._reserve_id(ClaimKind.LAW))

    def _verify_lift(self, w: _Window, failure: _Failure, proposal: dict, current: _Case,
                     history: list[_Case], checks: list[ExecutionReceipt], candidate: str, *,
                     health: ArtifactHealthRegistry | None = None) -> None:
        old, code = failure[0], proposal["solver_code"]
        repair, revised_actions = self._replay(w, current, code, candidate, health=health)
        if not repair.passed:
            failed_actions = list(current.production.output["chosen_actions"])
            recent = self._failed_revisions.setdefault(self._repair_scope(w), [])
            self._failed_revisions[w.scope] = recent  # Compatibility view, never read across budgets.
            recent.append(dict(
                episode_id=current.episode_id, failed_actions=failed_actions, revised_actions=revised_actions,
                # Preserve the literal program outputs in revision feedback.
                same_decision_as_failed=revised_actions == failed_actions, utility=repair.utility,
                max_possible_utility=repair.output["max_possible_utility"],
                # Replay reports utility only. The penalty belongs to the committed witness.
                penalty=current.production.output["penalty"], error_kind=repair.error_kind,
            ))
            del recent[:-4]
            self._diagnose(w, failure, False)
            return
        retained = [self._replay(w, c, code, candidate, health=health)[0] for c in history]
        success = all(r.passed for r in retained)
        self._diagnose(w, failure, success)
        if not success:
            return
        if checks and any(c.probes.keys() - {"control", "bridge_consistent"} for c in (current, *history)):
            # A paid replay verifies the incumbent inquiry only. Changed
            # experiments already enter the ordinary metered upgrade queue.
            proposal = {k: v for k, v in proposal.items() if k != "probe_code"}
        self._install_lift(w, old, proposal, current, history, checks, [repair, *retained])
        for prior, replay in zip(history, retained):
            if prior.law == old.node_id:
                self._withdraw(w, failure, prior.production.receipt_id, replay, repair)
                break

    def _install_lift(self, w: _Window, old: EpistemicNode, proposal: dict, current: _Case,
                      history: list[_Case], checks: list[ExecutionReceipt], verified: list[ExecutionReceipt],
                      *, preserved: list[ExecutionReceipt] | None = None) -> None:
        replays = [r.receipt_id for r in verified]
        current_scope = self.graph.law_scope(current.production)
        scoped = bool(old.proven_scopes - {current_scope})
        scope = ("representation", "family_tag", "deploy_mode") if scoped else ("representation",)
        if checks:
            w.features = current.features
            self._upgrade_method(w, proposal, checks, replays, scoped=scoped)
        applicability = deepcopy(old.guard)
        if scoped:
            applicability.clauses.extend(GuardClause(k, "==", w.features[k]) for k in ("action_budget", "probe_budget"))
            if self._cow:
                applicability.clauses.append(GuardClause("public_schema_digest", "==", w.features["public_schema_digest"]))
        lifted = self._node(w, ClaimKind.LAW, "Replay-verified generalization", proposal["solver_code"],
                            replays, scope=scope, guard=applicability,
                            node_id=verified[0].subject_id, origin_event="generalization_lift")
        if checks and history and not scoped:
            old.limiting_case_of = lifted.node_id
        asset = self._asset_id(w, lifted)
        self.credit.assets[asset] = AssetLedgerEntry(asset, w.view.step_index, w.row["llm_cost"])
        w.row["revision"] = {"kind": "generalization_lift", "replayed_prior_count": len(history)}
        if scoped:
            # The original law is still active elsewhere. Only local positive
            # examples can establish a special case inside the repaired scope.
            history = [case for case in history if self.graph.law_scope(case.production) == current_scope]
        if not history:
            return

        # Separability determines only whether the old solver can remain a special case.
        prior = [c.features for c in history]
        try:
            guard = KleeneGuard([GuardClause(**item) for item in proposal.get("limiting_guard", [])])
        except TypeError:
            guard = None
        if guard is None or not _separates(guard, prior, current.features):
            guard = _synthesize_limiting_guard(prior, current.features)
            if guard is None:
                return
        guard.clauses.extend(applicability.clauses)
        guard.exclusions.extend(applicability.exclusions)
        support = [c.production.receipt_id for c in history]
        limiting_id = preserved[0].subject_id if preserved else self._reserve_id(ClaimKind.LAW)
        if checks:
            # Historical production used the old schema. Only retain the
            # specialization if its solver still works with the new one.
            if not preserved:
                health = ArtifactHealthRegistry()
                preserved = [self._replay(w, c, old.claim.artifact_code, limiting_id, health=health)[0]
                             for c in history]
            if not all(r.passed for r in preserved):
                return
            support = [r.receipt_id for r in preserved]
        limiting = self._node(w, ClaimKind.LAW, "Preserved special case", old.claim.artifact_code,
                              support, guard=guard, scope=scope, node_id=limiting_id, origin_event="limiting_case")
        limiting.limiting_case_of = lifted.node_id
        asset = self._asset_id(w, limiting)
        self.credit.assets[asset] = AssetLedgerEntry(asset, w.view.step_index, 0.0)
        w.row["revision"]["kind"] = "conservative_lift"

    def _exclude(self, w: _Window, production: ExecutionReceipt) -> None:
        prior = self._prior_bridge(w)
        history = next((c for c in reversed(self._cases)
                        if c.production.passed and prior
                        and prior.guard.evaluate(c.features) == KleeneValue.TRUE), None)
        self._diagnose(w, w.failure, production.passed)
        if history:
            preserved, _ = self._replay(w, history, self.graph.nodes[history.law].claim.artifact_code, history.law)
            prior_check = next(k for k in prior.justifications[0] if self.ledger.get(k).kind == "bridge_check")
            self._withdraw(w, w.failure, prior_check, preserved, production)
            if w.row["withdrawals"]:
                w.row["revision"] = {"kind": "bridge_exclusion", "replayed_prior_count": 1}
