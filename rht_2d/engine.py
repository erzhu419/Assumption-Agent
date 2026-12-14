"""Receipt-backed online arbitration. Only committed decisions may be replayed."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Any, Iterator
from uuid import uuid4

from .blanket import BayesianDiagnosisEngine, BlanketSets, RevisionBlanket2D
from .contracts import (
    ClaimContract, ClaimKind, CounterexampleRecord, EpisodePublicView, EvidenceStatus,
    ExecutionReceipt, GuardClause, InteractiveArena, KleeneGuard, KleeneValue,
    ObservationMap, PermissionTier, ScaleMap, WithdrawalReceipt, canonical_sha256,
)
from .credit import (
    AssetLedgerEntry, CreditLedger2D, InquiryOptionRecord, classify_horizontal_failure,
    external_window_payoff,
)
from .invention import (
    ArbitrationOption, DistinguishingSuffixCompiler, arbitrate, compute_decision_regret,
)
from .llm import LLMProposer, ScriptedProposer
from .sandbox import ReceiptLedger, SafeCodeSandbox
from .state import EpistemicNode, UnifiedEventGraph
from .wormholes import DiagonalInquiryTemplate, HorizontalBridge, VerticalLens, support_class


MODES = ("flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full")
_GUIDANCE = PermissionTier.LOCAL_SOLVER_GUIDANCE
_TRIAL = PermissionTier.BOUNDED_TRIAL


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
    metadata = {"episode_id", "step_index", "family_tag", "representation"}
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


class _Abstain(Exception):
    """A bounded inquiry could not authorize a decision."""


@dataclass
class _Method:
    programs: dict
    predicate: EpistemicNode
    probe: EpistemicNode | None = None
    suffix: tuple = ()
    probe_error: str = ""
    failed_probe_code: str = ""  # Diagnostic only, never a runnable program.
    optional_calibrations_left: int = 2
    optional_calibration_attempts: int = 4
    transferred: bool = False
    defer_calibration: bool = False

    def can_calibrate(self, view: EpisodePublicView) -> bool:
        calibration = self.predicate.observation_map.calibration_params
        return (self.optional_calibrations_left > 0 and self.optional_calibration_attempts > 0
                and (not self.defer_calibration or self.probe is not None)
                and not bool(calibration.get("ready", False))
                and bool(view.context.get("channel_ids"))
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


@dataclass
class _Window:
    view: EpisodePublicView
    public: dict
    features: dict
    row: dict
    probes: dict = field(default_factory=dict)
    prior_observations: list[dict] = field(default_factory=list)
    observation_receipts: list[str] = field(default_factory=list)
    receipt: ExecutionReceipt | None = None
    trust: EpistemicNode | None = None
    method: _Method | None = None
    failure: _Failure | None = None
    frozen: bool = False

    @property
    def eid(self) -> str:
        return self.view.episode_id

    @property
    def passive_digest(self) -> str:
        return canonical_sha256((self.view.family_tag, self.view.available_actions,
                                 self.view.coarse_features, self.view.raw_passive_log))

    @property
    def scope(self) -> tuple:
        return self.view.family_tag, self.view.context.get("deploy_mode", "")

    @property
    def has_passive_structure(self) -> bool:
        return bool(self.features.get("complete")) or any(
            self.view.raw_passive_log.get(key) for key in ("partial_incidence_events", "events", "dependencies"))

    @property
    def budget(self) -> float:
        return min(self.view.probe_budget, self.view.task_view.probe_budget) - self.row["probe_cost"]

    @property
    def llm_remaining(self) -> int:
        return self.view.task_view.llm_call_budget - self.row["llm_calls"]


class RHT2DEngine:
    """One stream and one append-only ledger. Each proposal attempt costs 0.2
    utility units by default, including failed attempts and CLI retries.
    """

    def __init__(self, arena: InteractiveArena, mode: str = "full",
                 proposer: LLMProposer | None = None, seed: int = 42, *,
                 llm_call_cost: float = 0.2):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if not isfinite(llm_call_cost) or llm_call_cost < 0:
            raise ValueError("Invalid LLM price")
        self.arena = arena
        self.mode = mode
        self.proposer = proposer if proposer is not None else ScriptedProposer()
        self.seed = seed
        self.llm_call_cost = llm_call_cost
        self.vertical = mode in ("vertical_only", "full_no_diag", "full")
        self.horizontal = mode in ("horizontal_only", "full_no_diag", "full")
        self.diagonal = mode == "full"
        self.ledger = ReceiptLedger()
        self.sandbox = SafeCodeSandbox(self.ledger)
        self.credit = CreditLedger2D()
        self._reset_history()

    def _reset_history(self) -> None:
        self.graph = UnifiedEventGraph(self.ledger)
        self._methods: dict[str, _Method] = {}
        self._cases: list[_Case] = []
        self._bridges: dict[tuple, EpistemicNode] = {}
        self._fallbacks: dict[tuple, EpistemicNode] = {}
        self._bridge_failures: dict[tuple, _Failure] = {}
        self._failed_revisions: dict[tuple, list[dict]] = {}
        self._diagonal_abstract_attempts: dict[int, list[str]] = {}
        self._rep_refine_attempts: set[int] = set()

    def run_episode(self, episode_id: str) -> dict:
        if not self.horizontal:
            self._reset_history()
        view = self.arena.observe_public(episode_id)
        features = {**view.coarse_features, **view.context, "family_tag": view.family_tag,
                    "objective": view.task_view.goal_kind + "/" + view.task_view.target_metric}
        features.setdefault("deploy_mode", "")
        row = dict(episode_id=episode_id, step_index=view.step_index, family_tag=view.family_tag,
                   mode=self.mode, utility=0.0, passed=False, optimal=False, abstained=False,
                   actions=[], solver_id=None, limiting_case=False, diagonal_transfer=False,
                   bridge_consistent=None, calls=[], llm_calls=0, llm_cost=0.0, probe_cost=0.0,
                   counterexamples=[], withdrawals=[], diagnoses=[], receipts=[], inquiries=[],
                   suffix=None, revision=None, calibration=None, feature_digest=None,
                   baseline_payoff=0.0, baseline_action=[], regret=None, option_nvoi=None)
        w = _Window(view, asdict(view), features, row)
        try:
            self._decide(w)
        except _Abstain as exc:
            row.update(abstained=True, reason=str(exc))
        if w.failure and not row["passed"]:
            self._diagnose(w, w.failure, False)
        if not w.frozen:
            self._freeze(w)
        cost = row["probe_cost"] + row["llm_cost"]
        # The external utility already incorporates any production penalty.
        payoff = external_window_payoff([row["utility"]], [cost], [0.0])
        settled = self.credit.settle_window(
            episode_id, payoff, action=row["solver_id"] or "Abstain",
            regime=str(features["deploy_mode"]), family=view.family_tag,
        )
        row.update(G_tau=payoff, D_tau=settled.advantage)
        return row

    def _freeze(self, w: _Window, actions=(), law_id=None) -> None:
        """Estimate the cached safe action from earlier decisions. Abstention is worth zero."""
        past = [c.production.utility for c in self._cases if c.law == law_id]
        estimate = sum(past) / len(past) if past else 0.0
        w.row.update(baseline_action=list(actions), baseline_payoff=estimate)
        self.credit.freeze_baseline(w.eid, estimate)
        w.frozen = True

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

    def _propose(self, w: _Window, method: str, **context) -> dict:
        left = w.llm_remaining
        if left <= 0:
            return {}
        bundle = {"public": w.public, "remaining_llm_calls": left, **context}
        if not isinstance(self.proposer, ScriptedProposer):
            bundle = {k: (v if k in ("public", "prior_observations") else self._compact_for_prompt(v))
                      for k, v in bundle.items()}
        before = getattr(self.proposer, "call_count", 0)
        try:
            proposal = getattr(self.proposer, method)(deepcopy(bundle))
        except RuntimeError as exc:
            w.row["proposal_error"] = str(exc)
            return {}
        finally:
            attempts = max(1, getattr(self.proposer, "call_count", 0) - before)
            w.row["calls"].extend([method] * attempts)
            w.row["llm_calls"] += attempts
            w.row["llm_cost"] = w.row["llm_calls"] * self.llm_call_cost
        if not isinstance(proposal, dict) or any(
            key.endswith("_code") and not isinstance(value, str)
            for key, value in proposal.items()
        ):
            w.row["proposal_error"] = "Invalid program bundle"
            return {}
        return proposal

    def _track(self, w: _Window, receipt: ExecutionReceipt) -> ExecutionReceipt:
        self.credit.record_fact(receipt)
        w.row["receipts"].append(asdict(receipt))
        w.row["probe_cost"] += receipt.cost
        return receipt

    def _execute(self, w: _Window, code: str, entry: str, *args, eid=None) -> ExecutionReceipt:
        receipt, _ = self.sandbox.execute(code, entry, *args, episode_id=eid or w.eid)
        return self._track(w, receipt)

    def _external(self, w: _Window, kind: str, inputs: Any, result, *, code="",
                  passed: bool, error="none", cost=0.0, utility=0.0, eid=None) -> ExecutionReceipt:
        receipt = ExecutionReceipt(
            uuid4().hex, kind, eid or w.eid, canonical_sha256(inputs), canonical_sha256(code),
            passed, utility, cost, asdict(result), error,
        )
        self.ledger.append(receipt)
        return self._track(w, receipt)

    def _node(self, w: _Window, kind: ClaimKind, statement: str, code: str,
              roots=(), *, guard=None, scope=(), permission=_GUIDANCE) -> EpistemicNode:
        key = f"{kind.value}:{len(self.graph.nodes)}"
        claim = ClaimContract("claim:" + key, kind, statement, tolerance=w.view.task_view.tolerance,
                              artifact_code=code, artifact_digest=canonical_sha256(code),
                              permission_tier=permission, evidence_status=EvidenceStatus.SUPPORTED_IN_SCOPE)
        node = EpistemicNode(
            key, claim, w.view.task_view, ObservationMap(w.view.family_tag),
            ScaleMap(representation_version=self.graph.representation_version,
                     predicate_ids=(w.method.predicate.node_id,)
                     if w.method and kind != ClaimKind.PREDICATE else ()),
            guard=guard or KleeneGuard(), justifications=[frozenset(roots)] if roots else [],
        )
        # Only the interface consumed by this program belongs in its envelope.
        if roots:
            for key in roots:
                receipt = self.ledger.get(key)
                if receipt and receipt.passed:
                    node.support.record_positive({k: w.features[k] for k in ("objective", *scope)},
                                                 receipt.sha256)
        self.graph.add_node(node)
        return node

    def _valid(self, w: _Window, node: EpistemicNode, tier=_GUIDANCE) -> bool:
        if node.claim.artifact_digest != canonical_sha256(node.claim.artifact_code):
            return False
        return self.graph.proof.is_valid(node.node_id, w.features, tier, w.view.task_view.tolerance)

    def _inquire(self, w: _Window, kind: str, premises=()) -> None:
        q = self.graph.inquiry
        if not q.enqueue({"kind": kind, "episode_id": w.eid}, premises):
            raise _Abstain("No new evidence for this inquiry")
        w.row["inquiries"].append(q.pop().payload["kind"])

    def _transfer(self, w: _Window) -> DiagonalInquiryTemplate | None:
        if self.diagonal:
            for bridge in self.graph.bridges.values():
                if (isinstance(bridge, DiagonalInquiryTemplate) and bridge.is_active(w.features)
                        and self._valid(w, self.graph.nodes[bridge.target_id], _TRIAL)):
                    w.row["diagonal_transfer"] = True
                    self._inquire(w, "diagonal_transfer", [bridge.bridge_id])
                    return bridge
        return None

    @staticmethod
    def _features(view: EpisodePublicView, receipt: ExecutionReceipt) -> dict:
        # A revised predicate must see the same public guard fields as a live one.
        return {**receipt.output, **view.coarse_features, **view.context,
                "family_tag": view.family_tag, "deploy_mode": view.context.get("deploy_mode", ""),
                "objective": view.task_view.goal_kind + "/" + view.task_view.target_metric,
                "representation": receipt.code_digest}

    def _method(self, w: _Window, *, blind=False, probe_error: str = "", probe_only=False) -> _Method:
        method = w.method if blind else self._methods.get(w.view.family_tag)
        transfer = None
        if blind:
            self._inquire(w, "InventProbe/InventPredicate", [method.predicate.node_id])
            failed = method.programs.get("probe_code") or method.failed_probe_code
            update = self._propose(w, "invent_probe_and_predicate", features=w.features,
                                   failed_probe=failed, probe_error=probe_error,
                                   observations=w.probes, prior_observations=w.prior_observations)
            if not update.get("probe_code") or update["probe_code"] == failed:
                raise _Abstain("No distinguishing experiment proposed")
            if probe_only:
                update = {"probe_code": update["probe_code"]}
            programs = {**method.programs, **update}
            if programs["predicate_code"] == method.programs["predicate_code"]:
                # Preserve the predicate's calibration, never the old probe's proof.
                return replace(method, programs=programs, probe=None, suffix=(),
                               probe_error="", failed_probe_code="")
            method = None
        elif method and self._valid(w, method.predicate):
            programs = method.programs
        else:
            self._freeze(w)
            transfer = self._transfer(w)
            if transfer:
                programs = deepcopy(transfer.postcondition_contract["programs"])
            else:
                programs = self._propose(w, "propose_hypotheses_and_inquiries")
                if self.vertical:
                    self._inquire(w, "InventProbe/InventPredicate")
                    programs = self._propose(w, "invent_probe_and_predicate",
                                             hypotheses=programs.get("hypotheses", []),
                                             inquiries=programs.get("inquiries", []))
            if not programs:
                raise _Abstain("No proposal within budget")
            method = None
        predicate_code = programs.get("predicate_code", "")
        receipt = self._execute(w, predicate_code, "extract_features", w.public)
        if not receipt.passed:
            err = self.sandbox.last_error or receipt.error_kind
            w.row.setdefault("predicate_errors", []).append(err)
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
                    receipt = self._execute(w, programs["predicate_code"], "extract_features", w.public)
        if not receipt.passed:
            raise _Abstain("Invalid predicate")
        w.features = self._features(w.view, receipt)
        w.row["feature_digest"] = canonical_sha256(receipt.output)
        if method is None:
            predicate = self._node(w, ClaimKind.PREDICATE, "Passive representation",
                                   programs["predicate_code"], [receipt.receipt_id], scope=("family_tag",))
            method = _Method(programs, predicate, transferred=bool(transfer))
            if transfer:
                # Passive replay can rebind a template before the revised probe
                # has ever worked. Defer incidental spending until a real trial.
                source = self.graph.nodes[transfer.source_id]
                method.defer_calibration = not any(
                    node.observation_map.channel_id == source.observation_map.channel_id
                    and node.claim.artifact_digest == source.claim.artifact_digest
                    for node in self.graph.nodes_of_kind(ClaimKind.PROBE).values())
            if not blind:
                self._methods[w.view.family_tag] = method
        if not self._valid(w, method.predicate):
            raise _Abstain("Predicate has no active proof")
        return method

    def _check_bridge(self, w: _Window) -> None:
        fallback = self._fallbacks.get(w.scope)
        failure = self._bridge_failures.get(w.scope)
        if fallback and failure and self._valid(w, fallback):
            node, fact, _ = failure
            # Only a measured mismatch creates this scoped bridge proposition.
            # The graph checks activity, scope and both protocol versions.
            if frozenset({node.node_id}) in self.graph.proof.active_nogoods(w.features):
                w.failure = failure
                w.probes = {"bridge_consistent": False}
                w.row["bridge_consistent"] = False
                self._trace_counterexample(w, self.graph.counterexamples["ce:" + fact.receipt_id])
                return
        old = self._bridges.get(w.scope)
        if old and self._valid(w, old):
            w.trust = old
            w.row["bridge_consistent"] = True
            return
        if not w.frozen:
            self._freeze(w)
        self._inquire(w, "verify_bridge")
        replica = self.arena.open_replica(w.eid)
        if min(w.budget, replica.remaining_budget) <= 0:
            raise _Abstain("No bridge budget")
        query = {"invariant": "replica_matches_production"}
        canary = self.arena.check_bridge_probe(w.eid, query)
        consistent = canary.payload.get("bridge_consistent")
        measured = canary.ok and not canary.error and isinstance(consistent, bool)
        error = "none" if consistent else "scientific_mismatch"
        fact = self._external(w, "canary", query, canary, passed=measured and consistent,
                              cost=canary.cost, error=error if measured else "execution_error")
        if not measured:
            raise _Abstain("Bridge measurement unavailable")
        code = w.method.programs.get("bridge_code", "")
        check = self._execute(w, code, "check_bridge", replica, canary.payload)
        w.row["bridge_consistent"] = consistent
        guard = KleeneGuard([GuardClause("family_tag", "==", w.scope[0]),
                             GuardClause("deploy_mode", "==", w.scope[1])])
        if consistent:
            if not check.passed or check.output is not True:
                raise _Abstain("Bridge program did not validate the canary")
            node = self._node(w, ClaimKind.BRIDGE, "Replica matches production", code,
                              [fact.receipt_id, check.receipt_id], guard=guard, scope=("family_tag",))
            self._bridges[w.scope] = w.trust = node
            if not self._valid(w, node):
                raise _Abstain("Ungrounded bridge")
            return

        # Only the extrapolation to this deployment failed. The source law
        # and the successful deployment's certificate remain independently usable.
        prior = self._prior_bridge(w)
        target = self._node(w, ClaimKind.BRIDGE, "Replica trust extends to this deployment",
                            code, guard=guard)
        w.failure = self._suspend(w, target, fact, bridge=True, evidence=asdict(canary))
        if prior:
            exclusion = GuardClause("deploy_mode", "==", w.scope[1])
            if exclusion not in prior.guard.exclusions:
                prior.guard.exclusions.append(exclusion)
        w.probes = {"bridge_consistent": False}

    def _prior_bridge(self, w: _Window) -> EpistemicNode | None:
        return next((b for (family, mode), b in self._bridges.items()
                     if family == w.view.family_tag and mode != w.scope[1]), None)

    def _interval_decision(self, w: _Window, budget: float) -> bool:
        """For interval utilities, one world per possible optimistic challenger
        suffices to realize the worst regret of every deterministic action.
        """
        bounds = w.features.get("bounds")
        if not bounds:
            return False
        # Only a best lower bound and the largest other upper bound can
        # determine the minimax decision. Keep the top upper bound as well.
        indices = sorted(range(len(bounds)), key=lambda i: -bounds[i][2])[:2]
        indices.append(max(range(len(bounds)), key=lambda i: bounds[i][1]))
        rivals = {str(i): {str(j): bounds[j][2 if i == j else 1] for j in indices} for i in indices}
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
        w.probes = {"identified": bounds[int(decision.action)][0]}
        return True

    @staticmethod
    def _bounded_evidence(w: _Window, replica) -> dict:
        """Keep measured gains without claiming the search exhausted all alternatives."""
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
               and len(o["actions"]) == w.view.action_budget and positive(o.get("utility"))
               for o in observations):
            return out
        # Some probes omit their winning batch from the summary. Only a paid
        # measurement of that whole action set can substantiate best_actions.
        best = out.get("best_actions")
        if (isinstance(best, list) and len(best) == w.view.action_budget
                and all(a in w.view.available_actions for a in best) and len(set(best)) == len(best)):
            for entry in replica.inspect_state().get("history", []):
                if entry.get("method") != "step_batch" or entry.get("ok") is not True:
                    continue
                payload = entry["payload"]
                if (set(payload.get("selected_actions", ())) == set(best)
                        and positive(payload.get("utility"))):
                    measured = {"actions": best, "utility": payload["utility"]}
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
            if self._methods.get(w.view.family_tag) is w.method:
                self._methods[w.view.family_tag] = repaired
            w.method = repaired
            self._probe(w, retry=False)
        except _Abstain as exc:
            w.row["probe_fallback"] = str(exc)

    @staticmethod
    def _merge_observations(w: _Window, out: dict, replica, receipt: ExecutionReceipt) -> dict:
        """Keep each measured batch once without altering either attempt's receipt."""
        rows = out.get("observations")
        if not rows and not w.prior_observations:
            return out
        measured = {frozenset(entry["payload"]["selected_actions"]): entry["payload"]["utility"]
                    for entry in replica.inspect_state().get("history", [])
                    if entry.get("method") == "step_batch" and entry.get("ok") is True}
        previous = len(w.prior_observations)
        seen = {frozenset(row["actions"]) for row in w.prior_observations}
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict) or "utility" not in row:
                    continue
                actions = row.get("actions")
                if not isinstance(actions, list) or not actions or not all(isinstance(a, str) for a in actions):
                    continue
                batch = frozenset(actions)
                if batch in measured and batch not in seen and len(batch) == len(actions):
                    seen.add(batch)
                    w.prior_observations.append({"actions": list(actions), "utility": measured[batch]})
        if len(w.prior_observations) > previous:
            w.observation_receipts.append(receipt.receipt_id)
        return {**out, "observations": deepcopy(w.prior_observations)}

    def _probe(self, w: _Window, *, rivals=None, retry=True) -> None:
        method = w.method
        code = method.programs.get("probe_code", "")
        channels = list(w.view.context.get("channel_ids") or ())
        calibration = method.predicate.observation_map.calibration_params
        calibration = deepcopy(calibration) if isinstance(calibration, dict) else {}
        pending = w.features.get("calibration_key") is not None and not calibration.get("ready")
        complete = w.features.get("complete", True)
        w.row["calibration"] = deepcopy(calibration) or None
        # A generated predicate need not expose the scripted calibration key.
        # Only channel-capable probes get an optional pass on a visible control.
        optional_calibration = complete and not pending and not rivals
        if optional_calibration and (not w.trust or not method.can_calibrate(w.view)):
            return
        if not w.frozen:
            self._freeze(w)
        replica = self.arena.open_replica(w.eid)
        budget = min(replica.remaining_budget, w.budget)
        if not complete and not rivals and self._interval_decision(w, budget):
            return
        if budget <= 0:
            if complete and not rivals:
                return
            raise _Abstain("Probe budget exhausted")
        if method.probe_error or (method.probe and not self._valid(w, method.probe)):
            if optional_calibration or w.llm_remaining <= 0:
                if complete and not rivals:
                    return
                raise _Abstain("No probe repair budget")
            w.method = self._method(w, blind=True, probe_error=method.probe_error)
            return self._probe(w, rivals=rivals, retry=False)
        kind = "compare_solvers" if rivals else "calibrate" if complete or pending else "distinguish"
        self._inquire(w, kind,
                      [method.predicate.node_id, w.trust.node_id, canonical_sha256(code)])
        template = method.programs.get("template")
        context = {"public": w.public, "features": w.features, "calibration": calibration,
                   "bridge_consistent": bool(w.trust), "channel_ids": channels, "probe_budget": budget,
                   "passive_decision": list(w.row["baseline_action"]),
                   "prior_observations": deepcopy(w.prior_observations),
                   "suffix": list(method.suffix) if method.suffix else [],
                   "rivals": list(rivals) if rivals else [],
                   "template": deepcopy(template) if isinstance(template, dict) else {}}
        rejection = self.sandbox.preflight_probe(code, context, episode_id=w.eid)
        if rejection is not None:
            receipt = self._track(w, rejection)
        else:
            receipt = self._execute(w, code, "run_probe", replica, context)
        remaining = min(replica.remaining_budget, w.budget)
        can_retry = retry and w.llm_remaining > 0 and remaining > 0
        if optional_calibration:
            method.optional_calibration_attempts -= 1
            if receipt.cost > 0:
                method.optional_calibrations_left -= 1
        if not receipt.passed:
            err = self.sandbox.last_error or receipt.error_kind
            w.row.setdefault("probe_errors", []).append(err)
            # Evict the failed source from this window as well as the cache. A
            # temporary retry cannot replace the working passive representation.
            passive = method.programs.copy()
            passive.pop("probe_code", None)
            w.method = replace(method, programs=passive, probe=None, suffix=(),
                               probe_error=err, failed_probe_code=code)
            cached = self._methods.get(w.view.family_tag)
            if cached is method:
                self._methods[w.view.family_tag] = w.method
            elif cached and cached.probe_error:
                self._methods[w.view.family_tag] = replace(cached, probe_error=err, failed_probe_code=code)
            if can_retry and optional_calibration and rejection is not None:
                return self._retry_calibration(w, err)
            if can_retry and not optional_calibration:
                w.method = self._method(w, blind=True, probe_error=err)
                return self._probe(w, rivals=rivals, retry=False)
            if complete and not rivals:
                return
            raise _Abstain("Probe execution failed")
        out = receipt.output
        if "payload" in out and "ok" in out:
            if not out["ok"]:
                if optional_calibration:
                    return
                raise _Abstain("Probe returned no evidence")
            out = out["payload"]
        if not isinstance(out, dict):
            if optional_calibration:
                return
            raise _Abstain("Invalid probe payload")
        merged = self._merge_observations(w, out, replica, receipt)
        if optional_calibration:
            update = out.get("calibration")
            if receipt.cost == 0 and update == {} and can_retry:
                return self._retry_calibration(
                    w, "Optional calibration returned empty calibration without reading channels")
            if not isinstance(update, dict) or not update:
                return
            if receipt.cost == 0:
                method.optional_calibrations_left -= 1
            if out.get("resolved", True) is not True:
                return
        w.probes = merged
        if out.get("resolved", complete and not rivals) is not True:
            if (can_retry and not out.get("budget_exhausted")
                    and not (len(w.prior_observations) >= 4 and remaining < 0.60)):
                features, digest = w.features, w.row["feature_digest"]
                try:
                    w.method = self._method(w, blind=True)
                    return self._probe(w, rivals=rivals, retry=False)
                except _Abstain:
                    if not merged.get("observations"):
                        raise
                    # A rejected replacement cannot erase a paid result or
                    # certify it under the replacement's feature schema.
                    w.method, w.features, w.probes = method, features, merged
                    w.row.update(feature_digest=digest, calibration=calibration or None)
            w.probes = self._bounded_evidence(w, replica)
        w.receipt = receipt
        if not method.probe:
            roots = {method.predicate.node_id, w.trust.node_id, receipt.receipt_id, *w.observation_receipts}
            method.probe = self._node(w, ClaimKind.PROBE, "Distinguish rival actions", code,
                                      roots, scope=("family_tag",))
            self.graph.add_bridge(VerticalLens(
                "lens:" + method.probe.node_id, method.predicate.node_id, method.probe.node_id,
                w.trust.node_id, permission_tier=_GUIDANCE,
            ))
        if not self._valid(w, method.probe):
            raise _Abstain("Probe evidence ungrounded")
        if isinstance(out.get("calibration"), dict):
            method.predicate.observation_map = replace(
                method.predicate.observation_map, calibration_params=deepcopy(out["calibration"]),
            )
            method.probe.justifications[0] |= {receipt.receipt_id}
            w.row["calibration"] = out["calibration"]
        self._compile_suffix(w)
        cached = self._methods.get(w.view.family_tag)
        # A one-window probe repair may need its own features. It cannot
        # replace a transferred representation without a verified lift.
        if not cached or not cached.transferred or cached.predicate is method.predicate:
            self._methods[w.view.family_tag] = method

    def _compile_suffix(self, w: _Window) -> None:
        """Minimize an observed contrast using only already-paid measurements."""
        def measurements(data):
            return {tuple(r["actions"]): r["utility"] for r in data.get("observations", [])
                    if isinstance(r, dict) and "actions" in r and "utility" in r}

        def replay(data, steps):
            if not steps:
                return 0
            if len(steps) == 1:
                return data.get("singletons", {}).get(steps[0])
            return measurements(data).get(steps)

        current = measurements(w.probes)
        for case in reversed(self._cases):
            if case.passive_digest != w.passive_digest:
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
        if not self._valid(w, law):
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
        return self._valid(w, self.graph.nodes[bridge.target_id])

    def _matching_laws(self, w: _Window) -> Iterator[EpistemicNode]:
        """Limit both reuse and safety blocks to the law's recorded interface."""
        for node in self.graph.nodes_of_kind(ClaimKind.LAW).values():
            if (node.scale_map.representation_version != self.graph.representation_version
                    or node in self._fallbacks.values()):
                continue
            categories = node.support.observed_categorical_values
            if any(k in categories and w.features[k] not in categories[k]
                   for k in ("representation", "family_tag")):
                continue
            yield node

    def _laws(self, w: _Window) -> list[EpistemicNode]:
        if w.failure:
            fallback = self._fallbacks.get(w.scope)
            return [fallback] if fallback and self._valid(w, fallback) else []
        eligible = []
        for node in self._matching_laws(w):
            applicability = node.guard.evaluate(w.features)
            if applicability == KleeneValue.FALSE:
                continue
            if node.status != EvidenceStatus.SUPPORTED_IN_SCOPE:
                w.row["blocked"] = node.status.value
                continue
            if self._route(w, node):
                eligible.append(node)
            else:
                w.row["blocked"] = support_class(node.support, w.features)
        if w.method.transferred:
            # Prefer the replayed general law over its source-family specialization.
            supported = {n.node_id for n in eligible}
            eligible = [n for n in eligible if n.limiting_case_of not in supported]
        return sorted(eligible, key=lambda n: n.limiting_case_of is None)

    def _solve(self, w: _Window, code: str) -> ExecutionReceipt:
        solve = self._execute(w, code, "solve", w.public, w.features, w.probes)
        actions = solve.output
        if (not solve.passed or len(actions) != w.view.action_budget
                or len(set(actions)) != len(actions) or not set(actions) <= set(w.view.available_actions)):
            raise _Abstain("Solver did not produce a legal action")
        return solve

    def _recent_counterexample(self, w: _Window) -> dict | None:
        """Match the graph's applicability checks and only share committed decisions."""
        for record in reversed(self.graph.counterexamples.values()):
            if (record.active and record.representation_version == self.graph.representation_version
                    and record.protocol_version == self.graph.observation_protocol_version
                    and record.scope_guard.evaluate(w.features) == KleeneValue.TRUE):
                receipt = self.ledger.get(record.witness.get("receipt_id", ""))
                if receipt and receipt.kind == "production":
                    return record.witness
        return None

    def _choose(self, w: _Window, laws: list[EpistemicNode]) -> tuple[EpistemicNode, ExecutionReceipt]:
        if w.failure and not w.has_passive_structure:
            raise _Abstain("Insufficient passive evidence for untrusted deployment")
        decisions = {}
        surviving_laws = []
        failed_laws = []
        for law in laws:
            try:
                decisions[law.node_id] = self._solve(w, law.claim.artifact_code)
            except _Abstain as exc:
                failed_laws.append(law)
                w.row.setdefault("solver_errors", []).append({
                    "law_id": law.node_id, "error": self.sandbox.last_error or str(exc),
                })
            else:
                surviving_laws.append(law)
        laws = surviving_laws
        if not laws:
            if not w.frozen:
                self._freeze(w)
            feedback = {}
            if w.row.get("blocked") == EvidenceStatus.SUSPENDED.value and w.llm_remaining > 0:
                feedback = dict(recent_counterexample=self._recent_counterexample(w),
                                prior_failed_revisions=self._failed_revisions.get(w.scope, []))
            if failed_laws:
                if w.llm_remaining <= 0:
                    raise _Abstain("Solver did not produce a legal action")
                proposal = self._propose(w, "propose_hypotheses_and_inquiries",
                                         features=w.features, observations=w.probes,
                                         failed_code=failed_laws[0].claim.artifact_code,
                                         solver_errors=w.row["solver_errors"], **feedback)
            elif w.failure:
                if w.llm_remaining <= 0:
                    raise _Abstain("No passive revision budget")
                proposal = self._revision(w, w.failure[0])
            elif w.row.get("blocked"):
                if w.row["blocked"] != EvidenceStatus.SUSPENDED.value or w.llm_remaining <= 0:
                    raise _Abstain("No grounded law in support")
                # The suspended proof stays inactive. Only a fresh bounded trial can proceed.
                proposal = self._propose(w, "propose_hypotheses_and_inquiries",
                                         features=w.features, observations=w.probes, **feedback)
            elif w.method.programs.get("solver_code") and not any(self._matching_laws(w)):
                proposal = w.method.programs
            else:
                proposal = self._propose(w, "propose_hypotheses_and_inquiries", features=w.features)
            code = proposal.get("solver_code", "")
            if not code:
                raise _Abstain("No trial solver within budget")
            solve = self._solve(w, code)
            guard = KleeneGuard()
            if w.failure or not self.vertical:
                # Without active evidence, success on a complete passive log
                # cannot authorize an incomplete one (or a new deployment).
                guard.clauses.append(GuardClause("deploy_mode", "==", w.scope[1]))
                if "complete" in w.features:
                    guard.clauses.append(GuardClause("complete", "==", w.features["complete"]))
            law = self._node(w, ClaimKind.LAW, "Passive hedge" if w.failure else "Proposed law",
                             code, [solve.receipt_id], scope=("representation",),
                             guard=guard, permission=_TRIAL)
            law.status = EvidenceStatus.CANDIDATE
            if not self._valid(w, law, _TRIAL):
                raise _Abstain("Inadmissible trial")
            w.row["regret"] = 0.0
            return law, solve

        # The solver interface reports decisions, not cardinal utilities.
        # Unit disagreement loss tests whether all surviving laws agree.
        rho, _ = compute_decision_regret(
            decisions, decisions, lambda i, j: float(decisions[i].output == decisions[j].output),
        )
        w.row["regret"] = rho
        if rho > w.view.task_view.tolerance:
            if not w.trust:
                raise _Abstain("Solver disagreement with no verified replica")
            w.row["pre_regret"] = rho
            self._probe(w, rivals=[r.output for r in decisions.values()])
            observed = {frozenset(r["actions"]): r["utility"] for r in w.probes.get("observations", [])}
            if not all(frozenset(r.output) in observed for r in decisions.values()):
                raise _Abstain("Solver disagreement remains unresolved")
            winner = max(laws, key=lambda n: observed[frozenset(decisions[n.node_id].output)])
            w.row["regret"] = 0.0
            return winner, decisions[winner.node_id]
        return laws[0], decisions[laws[0].node_id]

    def _decide(self, w: _Window) -> None:
        if self.mode == "flat_base":
            # A single proposal may process the full passive log. There is no
            # graph, active experiment, cross-episode memory or revision here.
            self._freeze(w)
            programs = self._propose(w, "propose_hypotheses_and_inquiries")
            pred = self._execute(w, programs.get("predicate_code", ""), "extract_features", w.public)
            if not pred.passed:
                raise _Abstain("Invalid passive proposal")
            w.features = {**pred.output, **w.features}
            self._produce(w, None, self._solve(w, programs.get("solver_code", "")))
            return

        w.method = self._method(w)
        # A transferred law can act directly on visible structure. Keep
        # explicit channel calibration and fully hidden decisions on the
        # verified replica path, as well as any disagreement between laws.
        laws = []
        if (w.method.transferred and w.scope not in self._bridge_failures
                and w.features.get("calibration_key") is None and w.has_passive_structure):
            laws = self._laws(w)
        probe_first = False
        if len(laws) != 1:
            if self.vertical:
                self._check_bridge(w)
            probe_first = w.frozen or not w.features.get("complete", True)
            if w.trust and probe_first:
                try:
                    self._probe(w)
                except _Abstain as exc:
                    if not w.has_passive_structure:
                        raise
                    w.probes = {}
                    w.row["probe_fallback"] = str(exc)
            laws = self._laws(w)
        elif (self.vertical and not w.trust and w.features.get("complete", True)
              and w.method.can_calibrate(w.view)):
            # A passive transfer does not certify the new family's channels.
            try:
                self._check_bridge(w)
            except _Abstain as exc:
                # Unavailable optional measurements cannot veto a passive proof.
                w.trust = None
                w.row["probe_fallback"] = str(exc)
            if w.failure:
                laws = self._laws(w)
        law, solve = self._choose(w, laws)
        if not w.frozen:
            self._freeze(w, solve.output, law.node_id)
        # Finish a pending calibration on visible controls, after freezing
        # any already identified safe action and before seeing production.
        if w.trust and not probe_first and not w.receipt:
            self._probe(w)
            # Calibration was incidental to this action. Replay must see
            # exactly the solver's original (passive) input.
            w.probes = {}
        self._produce(w, law, solve)

    def _produce(self, w: _Window, law: EpistemicNode | None, solve: ExecutionReceipt) -> None:
        outcome = self.arena.execute_production(w.eid, solve.output)
        production = self._external(
            w, "production", solve.output, outcome, passed=outcome.passed, utility=outcome.utility,
            error="none" if outcome.passed else "scientific_mismatch",
        )
        w.row.update(actions=solve.output, utility=outcome.utility, optimal=outcome.optimal,
                     passed=outcome.passed, max_possible_utility=outcome.max_possible_utility,
                     solver_id=law.node_id if law else "flat", limiting_case=bool(law and law.limiting_case_of))
        if not law:
            return
        case = _Case(w.eid, law.node_id, w.features, w.probes, production, w.passive_digest)
        if not outcome.passed:
            failure = self._suspend(w, law, production, evidence=outcome.counterexample_witness)
            if self.horizontal and not w.failure:
                self._lift(w, failure, case)
            else:
                self._diagnose(w, failure, False)
        else:
            if law.status == EvidenceStatus.CANDIDATE:
                law.justifications = [frozenset([production.receipt_id, solve.receipt_id])]
                law.status = EvidenceStatus.SUPPORTED_IN_SCOPE
                law.claim.permission_tier = _GUIDANCE
            if w.failure:
                self._fallbacks[w.scope] = law
                self._bridge_failures[w.scope] = w.failure
                if w.failure[1].episode_id == w.eid:
                    self._exclude(w, production)
                else:
                    self._diagnose(w, w.failure, True)
            if self.horizontal:
                self._amortize(w, law)
            if w.receipt:
                version = self.graph.representation_version
                events = w.view.raw_passive_log.get("partial_incidence_events", [])
                num_tasks = w.view.coarse_features.get("num_tasks")
                refine = (self.horizontal and w.features.get("complete") is False
                          and version not in self._rep_refine_attempts and w.llm_remaining > 0
                          and isinstance(events, list) and isinstance(num_tasks, int)
                          and num_tasks > 0 and len(events) == num_tasks)
                self._abstract(w, production, reserve_call=refine)
                if refine:
                    self._rep_refine_attempts.add(version)
                    self._refine_representation(w, law, case)
        self._cases.append(case)

    def _amortize(self, w: _Window, law: EpistemicNode) -> None:
        assets = self.credit.assets
        if law.node_id not in assets:
            assets[law.node_id] = AssetLedgerEntry(
                law.node_id, w.view.step_index, w.row["llm_cost"] + w.row["probe_cost"],
            )
        else:
            # Compare to regenerating one solver. Never add this saving to G.
            saving = self.llm_call_cost if not w.row["llm_calls"] else 0.0
            assets[law.node_id].record_use(w.view.step_index, delta_cost=saving)
            law.credit["asset_value"] = self.credit.asset_value(law.node_id)
            w.row["amortized"] = saving

    def _abstract(self, w: _Window, production: ExecutionReceipt, *, reserve_call=False) -> None:
        # The frozen pre-probe action is abstention on ambiguous, incomplete logs.
        # Proposal costs stay in the asset build cost and the external payoff.
        option = InquiryOptionRecord(w.method.probe.node_id, w.row["baseline_payoff"],
                                     production.utility, (w.row["probe_cost"],))
        w.row["option_nvoi"] = option.nvoi
        version = self.graph.representation_version
        available = w.llm_remaining - int(reserve_call)
        if (not self.diagonal or option.nvoi <= 0 or available <= 0
                or version in self._diagonal_abstract_attempts):
            return
        # Retain the positive evidence even if the one proposal fails.
        self._diagonal_abstract_attempts[version] = list(dict.fromkeys(
            [*w.observation_receipts, w.receipt.receipt_id, production.receipt_id]))
        programs = self._propose(w, "abstract_diagonal_template", programs=w.method.programs,
                                 observations=w.probes, nvoi=option.nvoi, remaining_llm_calls=available)
        self._install_diagonal(w, programs)

    def _install_diagonal(self, w: _Window, programs: dict) -> None:
        inquiry_keys = ("probe_code", "predicate_code", "bridge_code")
        if not all(isinstance(programs.get(k), str) and programs[k].strip() for k in inquiry_keys):
            return
        existing = next((b for b in self.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate)), None)
        prior = existing.postcondition_contract["programs"]["template"] if existing else None
        inquiry = {k: programs[k] for k in inquiry_keys}
        inquiry["template"] = deepcopy(programs.get("template") or prior or {
            "source_family": w.view.family_tag, "strategy": "surface_independent_inquiry",
        })
        # The evidence authorizes trying a method, never transferring actions,
        # measured offsets or a proof of a new deployment.
        roots = self._diagonal_abstract_attempts[self.graph.representation_version]
        source = self._node(w, ClaimKind.OPTION, "Effective inquiry", w.method.programs["probe_code"],
                            roots, permission=_TRIAL)
        claim = self._node(w, ClaimKind.BRIDGE, "Re-test structural roles", programs["bridge_code"],
                           roots, permission=_TRIAL)
        target = self._node(w, ClaimKind.OPTION, "Transfer inquiry", programs["probe_code"],
                            permission=_TRIAL)
        guard = KleeneGuard([GuardClause("family_tag", "!=", w.view.family_tag)])
        if existing:
            # Bind the existing transfer to fresh, versioned proofs. Leave
            # the original nodes and their receipts intact for audit.
            existing.source_id = source.node_id
            existing.target_id = target.node_id
            existing.bridge_claim_id = claim.node_id
            existing.guard = guard
            existing.postcondition_contract["programs"] = inquiry
            return
        self.graph.add_bridge(DiagonalInquiryTemplate(
            "diagonal:" + target.node_id, source.node_id, target.node_id, claim.node_id,
            role_mapping={"available_actions": "available_actions", "action_budget": "action_budget"},
            guard=guard, postcondition_contract={"programs": inquiry}, permission_tier=_TRIAL,
        ))

    def _suspend(self, w: _Window, node: EpistemicNode, failed: ExecutionReceipt, *,
                 evidence: dict | None, bridge=False):
        graph = self.graph
        blanket = RevisionBlanket2D(graph)
        before = blanket.snapshot(w.features)
        explanation = classify_horizontal_failure(
            support_class(node.support, w.features), bridge_ok=not bridge,
            kq_collision=not w.features.get("complete", True) and not w.probes,
        )
        record = CounterexampleRecord(
            ce_id="ce:" + failed.receipt_id,
            witness={**(evidence or {}), "episode_id": w.eid, "receipt_id": failed.receipt_id},
            conflict_assumptions=frozenset({node.node_id}), interpretation_note=explanation,
            scope_guard=KleeneGuard([GuardClause("family_tag", "==", w.scope[0]),
                                     GuardClause("deploy_mode", "==", w.scope[1])]),
            representation_version=graph.representation_version,
            protocol_version=graph.observation_protocol_version,
        )
        graph.add_counterexample(record, suspend_node_id=node.node_id)
        self.credit.record_fact(record)
        self._trace_counterexample(w, record)
        for parent in (node, w.trust, w.method.predicate):
            if parent:
                graph.causal.add_link(parent.node_id, failed.receipt_id)
        return node, failed, blanket.compute([node.node_id], before, w.features)

    @staticmethod
    def _trace_counterexample(w: _Window, record: CounterexampleRecord) -> None:
        """Reference the original suspension, including its witness episode on reuse."""
        w.row["counterexamples"].append({**asdict(record), "status": EvidenceStatus.SUSPENDED.value,
                                         "conflict_assumptions": sorted(record.conflict_assumptions)})

    def _diagnose(self, w: _Window, failure, recovered: bool) -> None:
        node, failed, blanket = failure
        parents = self.graph.causal.parents(failed.receipt_id)
        model = BayesianDiagnosisEngine({p: 0.1 for p in sorted(parents)})
        confirmed = {node.node_id: True}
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

    def _revision(self, w: _Window, node: EpistemicNode, *, prior_passed_count: int = 0) -> dict:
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
                             counterexample_summary=summary, prior_passed_count=prior_passed_count,
                             prior_failed_revisions=self._failed_revisions.get(w.scope, []),
                             features=w.features, programs=w.method.programs,
                             failed_code=node.claim.artifact_code, observations=w.probes)

    def _replay(self, w: _Window, case: _Case, code: str) -> tuple[ExecutionReceipt, list[str]]:
        actions = []

        def solve(public, features, probes):
            result = self._execute(w, code, "solve", public, features, probes, eid=case.episode_id)
            if not result.passed:
                raise ValueError(result.error_kind)
            actions.extend(result.output)
            return result.output

        result = self.arena.evaluate_solver_replay(case.episode_id, solve, case.features, case.probes)
        receipt = self._external(w, "replay", [case.episode_id, case.features, case.probes],
                                 result, code=code, passed=result.passed, error=result.error_kind,
                                 utility=result.utility, eid=case.episode_id)
        return receipt, actions

    def _withdraw(self, w: _Window, failure, prior: str,
                  preserved: ExecutionReceipt, new: ExecutionReceipt) -> None:
        node, failed, _ = failure
        ticket = WithdrawalReceipt("withdraw:" + failed.receipt_id, node.node_id, prior,
                                   preserved.receipt_id, failed.receipt_id, new.receipt_id)
        if self.graph.proof.verify_withdrawal(ticket):
            self.graph.proof.apply_withdrawal(ticket)
            w.row["withdrawals"].append(asdict(ticket))

    def _upgrade_method(self, w: _Window, proposal: dict, checks: list[ExecutionReceipt],
                        replays: list[str]) -> None:
        previous = self.graph.representation_version
        self.graph.representation_version += 1
        roots = [r.receipt_id for r in checks]
        predicate = self._node(w, ClaimKind.PREDICATE, "Replay-verified representation",
                               proposal["predicate_code"], roots, scope=("family_tag",))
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
        self._methods[w.view.family_tag] = w.method = method
        if w.trust:
            # The canary and its checker only consumed deployment observations.
            # Reuse those receipts strictly within the original scope.
            trust = self._node(w, ClaimKind.BRIDGE, w.trust.claim.statement, w.trust.claim.artifact_code,
                               w.trust.justifications[0], guard=deepcopy(w.trust.guard), scope=("family_tag",))
            self._bridges[w.scope] = w.trust = trust
        evidence = self._diagonal_abstract_attempts.get(previous)
        if evidence:
            self._diagonal_abstract_attempts[self.graph.representation_version] = [*evidence, *roots, *replays]
            self._install_diagonal(w, {**programs, "template": proposal.get("template")})

    def _reextract(self, w: _Window, predicate: str, cases: list[_Case]
                   ) -> tuple[list[_Case], list[ExecutionReceipt]] | None:
        """Stage a new schema on committed views, leaving the original cases intact."""
        revised, checks = [], []
        for case in cases:
            view = w.view if case.episode_id == w.eid else self.arena.observe_public(case.episode_id)
            check = self._execute(w, predicate, "extract_features", asdict(view), eid=case.episode_id)
            if not check.passed:
                return None
            checks.append(check)
            features = self._features(view, check)
            probes = {} if features.get("complete") else case.probes
            revised.append(replace(case, features=features, probes=probes))
        return revised, checks

    def _refine_representation(self, w: _Window, law: EpistemicNode, case: _Case) -> None:
        """Try to reproduce a paid success passively. A success is never a counterexample."""
        history = [c for c in self._cases if c.law == law.node_id and c.production.passed]
        self._inquire(w, "representation_refinement", [law.node_id, case.production.receipt_id])
        proposal = self._propose(
            w, "propose_horizontal_revision", features=case.features, observations=case.probes,
            programs={**w.method.programs, "solver_code": law.claim.artifact_code},
            prior_passed_count=len(history),
            refinement_reason="Active probing was spent even though partial_incidence_events covered all num_tasks; "
                              "refine predicate_code and solver_code to infer uniform relaxation shift accurately, "
                              "set complete=True when consistent, and solve passively without probing",
        )
        predicate, code = proposal.get("predicate_code"), proposal.get("solver_code")
        if not predicate or predicate == w.method.predicate.claim.artifact_code or not code:
            return
        staged = self._reextract(w, predicate, [case, *history])
        if not staged:
            return
        revised, checks = staged
        if revised[0].features.get("complete") is not True:
            return
        replays = [self._replay(w, c, code)[0] for c in revised]
        if not all(r.passed for r in replays):
            return
        self._install_lift(w, law, proposal, revised[0], revised[1:], checks, replays)
        w.row["revision"] = "representation_refinement"

    def _lift(self, w: _Window, failure, current: _Case) -> None:
        old, _, blanket = failure
        history = [c for c in self._cases if c.law in blanket.verify and c.production.passed]
        proposal = self._revision(w, old, prior_passed_count=len(history))
        code = proposal.get("solver_code")
        if not code:
            self._diagnose(w, failure, False)
            return
        predicate = proposal.get("predicate_code")
        checks = []
        if predicate and predicate != w.method.predicate.claim.artifact_code:
            staged = self._reextract(w, predicate, [current, *history])
            if not staged:
                self._diagnose(w, failure, False)
                return
            revised, checks = staged
            current, *history = revised
        # Replay a single proposed amendment only after committing. The
        # repaired outcome can never retroactively change this window's G.
        repair, revised_actions = self._replay(w, current, code)
        if not repair.passed:
            failed_actions = list(current.production.output["chosen_actions"])
            recent = self._failed_revisions.setdefault(w.scope, [])
            recent.append(dict(
                episode_id=current.episode_id, failed_actions=failed_actions, revised_actions=revised_actions,
                same_decision_as_failed=revised_actions == failed_actions, utility=repair.utility,
                max_possible_utility=repair.output["max_possible_utility"],
                # Replay reports utility only. The penalty belongs to the committed witness.
                penalty=current.production.output["penalty"], error_kind=repair.error_kind,
            ))
            del recent[:-4]
            self._diagnose(w, failure, False)
            return
        retained = [self._replay(w, c, code)[0] for c in history]
        success = all(r.passed for r in retained)
        self._diagnose(w, failure, success)
        if not success:
            return
        self._install_lift(w, old, proposal, current, history, checks, [repair, *retained])
        if history:
            self._withdraw(w, failure, history[0].production.receipt_id, retained[0], repair)

    def _install_lift(self, w: _Window, old: EpistemicNode, proposal: dict, current: _Case,
                      history: list[_Case], checks: list[ExecutionReceipt], verified: list[ExecutionReceipt]) -> None:
        replays = [r.receipt_id for r in verified]
        if checks:
            w.features = current.features
            self._upgrade_method(w, proposal, checks, replays)
        lifted = self._node(w, ClaimKind.LAW, "Replay-verified generalization", proposal["solver_code"],
                            replays, scope=("representation",), guard=deepcopy(old.guard))
        self.credit.assets[lifted.node_id] = AssetLedgerEntry(lifted.node_id, w.view.step_index, w.row["llm_cost"])
        w.row["revision"] = "generalization_lift"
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
        guard.clauses.extend(old.guard.clauses)
        guard.exclusions.extend(old.guard.exclusions)
        support = [c.production.receipt_id for c in history]
        if checks:
            # Historical production used the old schema. Only retain the
            # specialization if its solver still works with the new one.
            preserved = [self._replay(w, c, old.claim.artifact_code)[0] for c in history]
            if not all(r.passed for r in preserved):
                return
            support = [r.receipt_id for r in preserved]
        limiting = self._node(w, ClaimKind.LAW, "Preserved special case", old.claim.artifact_code,
                              support, guard=guard, scope=("representation",))
        limiting.limiting_case_of = lifted.node_id
        self.credit.assets[limiting.node_id] = AssetLedgerEntry(limiting.node_id, w.view.step_index, 0.0)
        w.row["revision"] = "conservative_lift"

    def _exclude(self, w: _Window, production: ExecutionReceipt) -> None:
        prior = self._prior_bridge(w)
        history = next((c for c in reversed(self._cases)
                        if c.production.passed and prior
                        and prior.guard.evaluate(c.features) == KleeneValue.TRUE), None)
        self._diagnose(w, w.failure, production.passed)
        if history:
            preserved, _ = self._replay(w, history, self.graph.nodes[history.law].claim.artifact_code)
            prior_check = next(k for k in prior.justifications[0] if self.ledger.get(k).kind == "bridge_check")
            self._withdraw(w, w.failure, prior_check, preserved, production)
            if w.row["withdrawals"]:
                w.row["revision"] = "bridge_exclusion"
