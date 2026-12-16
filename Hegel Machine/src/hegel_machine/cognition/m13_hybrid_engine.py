"""Opt-in hybrid orchestration. The frozen V1 engine owns every legacy step."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from typing import Callable, Mapping

from .m11_contracts import M11StepReport, WorldObservation
from .m11_dialectical_engine import DialecticalRevisionEngine
from .m11_theory_state import GlobalTheoryState
from .m13_contracts import (
    DecoderContract, IndependentTrialLedger, MeasurementReceipt,
    ObservationContract, PolicyContract,
)
from .m13_credit import EconomicEntry, M13CreditLedger
from .m13_observation_design import (
    Experiment, VerticalTriggerDecision, evaluate_vertical_trigger,
    screen_passive_misspecification, within_explore_budget,
)
from .m13_transport import M13DependencyBlanket, M13TransportRegistry


class Hegel2DHybridEngine:
    """A structural transaction never owns the clock, physical world or journal."""

    def __init__(self, engine: DialecticalRevisionEngine | None = None,
                 theory: GlobalTheoryState | None = None, *, vertical_enabled: bool = False,
                 explore_budget: float = 0):
        if not math.isfinite(explore_budget) or explore_budget < 0:
            raise ValueError("Invalid exploration budget")
        self.engine = engine if engine is not None else DialecticalRevisionEngine()
        self.theory = theory if theory is not None else GlobalTheoryState()
        self.vertical_enabled = vertical_enabled
        self.explore_budget = explore_budget
        self.trials = IndependentTrialLedger()
        self.blanket = M13DependencyBlanket()
        self.registry = M13TransportRegistry(self.blanket)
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

        def metered(op, primitive):
            def invoke(*args):
                history.append(json.dumps([op, *args], separators=(",", ":"), allow_nan=False))
                reading = replace(request, receipt_id=f"{request.receipt_id}/{len(history)}",
                                  measurement_id=f"{request.measurement_id}/{len(history)}",
                                  intervention_history=tuple(history),
                                  state_changed=lens.side_effect_flag)
                paid = self._measure(reading, lambda: {op: primitive(*args)})
                return paid.raw_telemetry[op]
            return invoke

        return lens.execute({op: metered(op, fn) for op, fn in primitives.items()})

    def apply_proposal_transaction(self, propose: Callable, validate: Callable) -> bool:
        """Stage editable graphs separately and use V1's own revision transaction.

        Both callbacks receive this engine. A false verdict or an exception
        discards staged structure only. Exceptions propagate after restoration.
        """
        original = self.registry, self.blanket, self.contracts
        self.registry, self.blanket, self.contracts = deepcopy(original)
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
            if not committed:
                self.registry, self.blanket, self.contracts = original
                self.credit.restore_structure(credit_snapshot)
