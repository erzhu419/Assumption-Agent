"""Opt-in hybrid orchestration. The frozen V1 engine owns every legacy step."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from typing import Callable, Mapping, Sequence

from .m11_contracts import M11StepReport, WorldObservation
from .m11_dialectical_engine import DialecticalRevisionEngine
from .m11_theory_state import GlobalTheoryState
from .m13_calibration_graph import BipartiteCalibrationGraph, SensorModelFamily
from .m13_contracts import (
    AssetRetentionStatus, DecoderContract, IndependentTrialLedger, MeasurementReceipt,
    ObservationContract, PolicyContract, TransportPermission,
)
from .m13_credit import EconomicEntry, M13CreditLedger
from .m13_observation_design import (
    AdaptiveChannelReader, AdaptiveRead, Experiment, ExperimentalDecision, ExperimentalOption,
    ProspectiveRisk, VerticalTriggerDecision, evaluate_vertical_trigger,
    screen_passive_misspecification, select_experimental_option, within_explore_budget,
)
from .m13_transport import M13DependencyBlanket, M13TransportRegistry


def _retain_validation_evidence(original: M13TransportRegistry, staged: M13TransportRegistry):
    """Keep the test sequence and its outcomes without installing proposed bindings."""
    original._validations = max(original._validations, staged._validations)
    original._rejected_pairs.update(staged._rejected_pairs)
    original._invalidated_posteriors.update(staged._invalidated_posteriors)
    for key, edge in staged._edges.items():
        # Roll back a speculative version change, but never its test results.
        if edge.status in (AssetRetentionStatus.PROVISIONAL, AssetRetentionStatus.DORMANT):
            if key not in original._edges:
                continue
            edge = original._edges[key]
        else:
            original._sources[key] = staged._sources[key]
            if key in staged._posterior_ids:
                original._posterior_ids[key] = staged._posterior_ids[key]
            else:
                original._posterior_ids.pop(key, None)
        for bounds in (staged._calibration_bounds, staged._rollback_bounds or {}):
            if key in bounds:
                original._calibration_bounds[key] = max(
                    original._calibration_bounds.get(key, 0.), bounds[key])
        if edge.permission == TransportPermission.CERTIFIED:
            if (edge.status != AssetRetentionStatus.ACTIVE or staged._revoked(key)
                    or staged._revoked(original._posterior_ids.get(key))):
                edge = replace(edge, permission=TransportPermission.CANDIDATE)
            elif original._calibration_bounds.get(key, math.inf) > edge.error_budget["eps_calibration"]:
                edge = replace(edge, permission=TransportPermission.EMPIRICALLY_VALIDATED)
        original._edges[key] = edge


class Hegel2DHybridEngine:
    """A structural transaction never owns the clock, physical world or journal."""

    def __init__(self, engine: DialecticalRevisionEngine | None = None,
                 theory: GlobalTheoryState | None = None, *, vertical_enabled: bool = False,
                 explore_budget: float = 0, verification_budget: int | None = None,
                 incremental_calibration: bool = True):
        if not math.isfinite(explore_budget) or explore_budget < 0:
            raise ValueError("Invalid exploration budget")
        self.engine = engine if engine is not None else DialecticalRevisionEngine()
        self.theory = theory if theory is not None else GlobalTheoryState()
        self.vertical_enabled = vertical_enabled
        self.explore_budget = explore_budget
        self.trials = IndependentTrialLedger()
        self.blanket = M13DependencyBlanket()
        self.registry = M13TransportRegistry(self.blanket)
        self.calibration_graph = BipartiteCalibrationGraph(
            blanket=self.blanket, verification_budget=verification_budget,
            incremental=incremental_calibration,
        )
        self.credit = M13CreditLedger()
        self.contracts = {}
        self.elapsed_steps = 0
        self.last_decision: VerticalTriggerDecision | None = None
        self.last_committed: bool | None = None
        self._calibrating_only = False

    def step(self, obs: WorldObservation, *, experiment: Experiment | None = None,
             diagnostics: Mapping | None = None, propose: Callable | None = None,
             validate: Callable | None = None) -> M11StepReport:
        """Run an optional vertical investigation before the normal V1 step.

        Without an experiment there is no autonomous probe. Inactive gates
        neither copy legacy state nor sample an RNG nor invoke a proposal hook.
        """
        if not isinstance(obs, WorldObservation):
            raise TypeError("Only public WorldObservation batches may enter a hybrid step")
        self.elapsed_steps += 1
        self.last_decision = None
        self.last_committed = None
        if self.vertical_enabled and experiment is not None:
            inputs = dict(diagnostics or {})
            if (experiment.option != "calibrate_only" and "passive" not in inputs
                    and len(obs.x_rows) > 1 and obs.feature_names):
                inputs["passive"] = screen_passive_misspecification(
                    obs.x_rows, obs.y_values, tolerance=obs.tolerance,
                    trajectory_ids=inputs.get("trajectory_ids"),
                    noise_variance=inputs.get("noise_variance", (obs.noise_std_hint or 0)**2),
                )
            self.last_decision = evaluate_vertical_trigger(
                experiment, explore_budget=self.explore_budget,
                explore_spent=self.credit.explore_spent, **inputs,
            )
            if self.last_decision.should_trigger:
                if propose is None or validate is None:
                    raise ValueError("An active investigation needs a proposal and validator")
                self._calibrating_only = experiment.option == "calibrate_only"
                try:
                    self.last_committed = self.apply_proposal_transaction(propose, validate)
                finally:
                    self._calibrating_only = False
        return self.engine.hegel_step(self.theory, obs)

    def plan_experiment(self, options: Sequence[ExperimentalOption], *,
                        diagnostics: Mapping) -> ExperimentalDecision:
        """Choose against the live balance. Only execution makes a payment."""
        if not self.vertical_enabled:
            return ExperimentalDecision("abstain", 0., {"abstain": 0.}, "vertical disabled")
        return select_experimental_option(
            options, explore_budget=self.explore_budget, explore_spent=self.credit.explore_spent,
            **diagnostics,
        )

    def _eligible_decoder(self, binding_id):
        if not self.registry.is_eligible(binding_id):
            raise ValueError("Ineligible binding")
        return next(b.decoder for b in self.registry.bindings if b.key() == binding_id)

    def bind_calibration(self, binding_id: str, family_id: str, *,
                         model_family=SensorModelFamily.ADDITIVE_CROSSED):
        """Attach the actual calibration dependencies to a registered decoder."""
        decoder = self._eligible_decoder(binding_id)
        cell = decoder.instrument_id, family_id
        estimate = self.calibration_graph.posterior(*cell, model_family=model_family)
        if not estimate.identifiable or (estimate.negative_transfer_flagged
                                         and estimate.source != "local_only"):
            raise ValueError("No safe calibration available")
        # The posterior also depends on the prediction, so either cut retires the decoder.
        node = estimate.posterior_id
        if not self.blanket.is_eligible(node, {node: True}):
            raise ValueError("Revoked calibration")
        self.blanket.add_dependency(node, decoder.digest())
        return estimate

    def register_contract(self, contract: ObservationContract | DecoderContract | PolicyContract):
        if isinstance(contract, ObservationContract):
            key = contract.lens_id
        elif isinstance(contract, DecoderContract):
            key = contract.decoder_id
        elif isinstance(contract, PolicyContract):
            key = contract.policy_id
        else:
            raise TypeError("Expected a hybrid contract")
        identity = (type(contract), key, contract.version)
        if identity in self.contracts:
            raise ValueError("Revisions require a new version")
        self.contracts[identity] = contract

    def _reserve(self, event: EconomicEntry):
        amount = event.c_probe + event.c_llm
        if not within_explore_budget(self.credit.explore_spent, amount, self.explore_budget):
            raise ValueError("Exploration budget exhausted or unpriced investigation")
        self.credit.record(replace(event, step=max(1, self.elapsed_steps)))

    def charge_llm_call(self, event_id: str, match_id: str, *, cost: float, token_cost: float = 0):
        """Reserve an actual attempt before dispatch. No network access occurs here."""
        self._reserve(EconomicEntry(event_id, match_id, c_llm=cost, c_tok=token_cost,
                                    llm_calls=1, exploratory=True))

    def measure(self, request: MeasurementReceipt,
                acquire: Callable[[], Mapping[str, float]]) -> MeasurementReceipt:
        """Meter an acquisition before invoking its irreversible primitive."""
        if self._calibrating_only:
            raise ValueError("Calibration-only acquisition requires a reference protocol")
        return self._measure(request, acquire)

    def _measure(self, request, acquire):
        if (request.is_exact_replay() or request.raw_telemetry
                or any(r.receipt_id == request.receipt_id for r in self.trials.receipts)):
            raise ValueError("Expected a fresh, empty measurement request")
        self._reserve(EconomicEntry(request.receipt_id, request.trial_id,
                                    c_probe=request.probe_cost, exploratory=True))
        receipt = replace(request, raw_telemetry=acquire())
        self.trials.append(receipt)
        return receipt

    def _metered_primitive(self, request, history, op, primitive, state_changed):
        def invoke(*args):
            history.append(json.dumps([op, *args], separators=(",", ":"), allow_nan=False))
            reading = replace(request, receipt_id=f"{request.receipt_id}/{len(history)}",
                              measurement_id=f"{request.measurement_id}/{len(history)}",
                              intervention_history=tuple(history), state_changed=state_changed)
            paid = self._measure(reading, lambda: {op: primitive(*args)})
            return paid.raw_telemetry[op]
        return invoke

    def run_metered_adaptive_read(
        self, reader: AdaptiveChannelReader, request: MeasurementReceipt,
        read_channel: Callable[[int], float], *, risk: ProspectiveRisk | None = None,
        binding_id: str | None = None,
    ) -> AdaptiveRead:
        """Reserve each scalar read independently, including an attempted failure."""
        if (not self.vertical_enabled or self._calibrating_only
                or (risk is not None and not risk.may_acquire)):
            raise ValueError("Adaptive acquisition disabled or unsafe")
        if (request.probe_cost != reader.read_cost or request.target_value is not None
                or request.state_changed):
            raise ValueError("Invalid adaptive read request or tariff")
        if binding_id is not None:
            decoder = self._eligible_decoder(binding_id)
            if decoder.instrument_id != request.instrument_id:
                raise ValueError("Binding and instrument disagree")
        primitive = self._metered_primitive(
            request, list(request.intervention_history), "read_channel", read_channel, False,
        )
        return reader.read(primitive)

    def execute_protocol(self, lens: ObservationContract, request: MeasurementReceipt,
                         primitives: Mapping[str, Callable]) -> dict[str, float]:
        """Meter each physical primitive, retaining prefixes if a later operation fails.

        The request provides acquisition provenance. A target, if subsequently
        observed, belongs to its own trial record rather than each scalar read.
        """
        if (request.protocol_id != lens.lens_id or request.target_value is not None
                or request.probe_cost != lens.cost_per_call):
            raise ValueError("Measurement request and observation protocol disagree")
        if self._calibrating_only and any(
            ins["op"] not in ("read_reference", "difference", "ratio", "log")
            for ins in lens.protocol_ops
        ):
            raise ValueError("Calibration-only protocols may read only references")
        history = list(request.intervention_history)

        return lens.execute({
            op: self._metered_primitive(request, history, op, fn, lens.side_effect_flag)
            for op, fn in primitives.items()
        })

    def apply_proposal_transaction(self, propose: Callable, validate: Callable) -> bool:
        """Stage editable graphs separately and use V1's own revision transaction.

        Both callbacks receive this engine. A false verdict or an exception
        discards staged structure only. Exceptions propagate after restoration.
        """
        original = self.registry, self.blanket, self.contracts, self.calibration_graph
        self.registry, self.blanket, self.contracts, self.calibration_graph = deepcopy(original)
        # Nested proposals share observed peaks regardless of which edits commit.
        outer_bounds = original[0]._rollback_bounds
        self.registry._rollback_bounds = {} if outer_bounds is None else outer_bounds
        credit_snapshot = self.credit.structural_snapshot()
        committed = False
        try:
            with self.theory.transaction() as transaction:
                propose(self)
                if not validate(self):
                    return False
                transaction.commit()
            committed = True
            return True
        finally:
            if committed:
                self.registry._rollback_bounds = outer_bounds
            else:
                # The original graph still owns all pre-existing dependencies.
                # Restore it in place so external references see every cut.
                registry, blanket, _, calibration = original
                _retain_validation_evidence(registry, self.registry)
                blanket._revoked.update(self.blanket._revoked)
                calibration.verification_ops = self.calibration_graph.verification_ops
                calibration.matrix_rebuilds = self.calibration_graph.matrix_rebuilds
                self.registry, self.blanket, self.contracts, self.calibration_graph = original
                self.credit.restore_structure(credit_snapshot)
