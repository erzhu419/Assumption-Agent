"""Public inputs, immutable trial lineage and separately priced physical work."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from math import fsum, isfinite

from .m13_contracts import IndependentTrialLedger, MeasurementReceipt
from .m13_credit import EconomicEntry, M13CreditLedger, compute_four_world_attribution
from .m14_admission import Resources
from .m14_contracts import PrivateLeakageError, UnauthorizedReplayError, _canonical_bytes


PUBLIC_ALLOWED_KEYS = frozenset({
    "query_id", "candidate_id", "action_id", "guard_id", "arguments", "public_counterexample",
    "release_time", "deadline_time", "value", "remaining_demand", "lean_ops", "llm_calls",
    "tokens", "wall_seconds", "actions", "reservations", "depth", "target", "hypotheses",
})


def public_bytes(view: Mapping) -> bytes:
    """Serialize only an explicitly public object. Never interpolate exceptions or private data."""
    def checked(value):
        if isinstance(value, Mapping):
            if any(type(k) is not str or k not in PUBLIC_ALLOWED_KEYS for k in value):
                raise PrivateLeakageError("Unlisted public field")
            return {key: checked(v) for key, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [checked(v) for v in value]
        if value is None or type(value) in (str, int, bool) or (type(value) is float and isfinite(value)):
            return value
        raise PrivateLeakageError("Unsupported public value")

    if not isinstance(view, Mapping):
        raise PrivateLeakageError("Expected a public view")
    return json.dumps(checked(view), sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class DecisionEnvelope:
    """Evaluator-side data. Only the serialized public projection crosses the boundary."""

    public: Mapping
    private: Mapping

    def project(self):
        trace = public_bytes(self.public)
        return trace, b"Select one guard\n" + trace


@dataclass(frozen=True)
class Tariff:
    c_llm: float
    c_lean: float
    c_token: float

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in (self.c_llm, self.c_lean, self.c_token)):
            raise ValueError("Invalid tariff")

    def cost(self, work: Resources):
        return self.c_llm * work.llm_calls + self.c_lean * work.lean_ops


class PrivacyLedger:
    def __init__(self, tariff: Tariff):
        self._tariff = tariff
        self._credit = M13CreditLedger()
        self._trials = IndependentTrialLedger()
        self._events = {}

    @property
    def tariff(self):
        return self._tariff

    def append(self, receipt: MeasurementReceipt, work: Resources, *, event_id, content_hash,
               utility=0.0):
        """One ID per acquisition. Exact replays have no new call, measurement or reward."""
        if (not isinstance(receipt, MeasurementReceipt) or event_id != receipt.receipt_id
                or event_id in self._events or content_hash != receipt.digest()):
            raise UnauthorizedReplayError("Duplicate or unauthenticated event")
        projection = public_bytes(receipt.public_view)
        content = _canonical_bytes(receipt.to_dict())
        parent = receipt.replay_ancestry
        seen = {event_id}
        while parent is not None:
            if parent in seen or parent not in self._events:
                raise UnauthorizedReplayError("Cyclic or orphan replay")
            seen.add(parent)
            original, digest, _ = self._events[parent]
            if digest != original.digest():
                raise UnauthorizedReplayError("Changed ancestor")
            expected = original.to_dict()
            expected.update(receipt_id=event_id, replay_ancestry=receipt.replay_ancestry)
            if (projection != public_bytes(original.public_view)
                    or content != _canonical_bytes(expected)
                    or work.llm_calls or work.tokens or utility):
                raise UnauthorizedReplayError("Conflicting or rebilled replay")
            parent = original.replay_ancestry
        if not receipt.is_exact_replay() and any(
                r.measurement_id == receipt.measurement_id for r in self._trials.independent_trials):
            raise UnauthorizedReplayError("Duplicate physical measurement")
        if work.llm_calls > 1 or (work.tokens and not work.llm_calls):
            raise ValueError("Record one event per physical call")
        event = EconomicEntry(event_id, receipt.trial_id, utility,
                              c_probe=self.tariff.c_lean * work.lean_ops,
                              c_llm=self.tariff.c_llm * work.llm_calls,
                              c_tok=self.tariff.c_token * work.tokens, llm_calls=work.llm_calls)
        self._trials.append(receipt)
        self._credit.record(event)
        self._events[event_id] = receipt, content_hash, work

    @property
    def payoff(self):
        return self._credit.payoff()

    @property
    def token_cost(self):
        return self._credit.payoff(token_tariff=True).C

    @property
    def wall_seconds(self):
        return fsum(w.wall_seconds for _, _, w in self._events.values())

    def reconcile(self, physical_calls, independent_units):
        calls = sum(e.llm_calls for e in self._credit.events)
        units = {r.experimental_unit_id for r in self._trials.independent_trials}
        if (calls != physical_calls or len(units) != independent_units
                or any(r.digest() != digest for r, digest, _ in self._events.values())):
            raise UnauthorizedReplayError("Trial accounting mismatch")
        return calls, len(units)

    def matched_prefix(self, other):
        """Stop at the first differing public decision, work record or physical receipt."""
        if self.tariff != other.tariff:
            raise ValueError("Mismatched tariffs")
        length = 0
        for left, right in zip(self._events.values(), other._events.values()):
            if left != right:
                break
            length += 1
        return length

    @staticmethod
    def attribution(x00, x10, x01, x11):
        worlds = x00, x10, x01, x11
        if len({w.tariff for w in worlds}) != 1:
            raise ValueError("Mismatched tariffs")
        return compute_four_world_attribution(*(w.payoff for w in worlds))
