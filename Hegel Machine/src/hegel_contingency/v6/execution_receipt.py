"""Replayable V6 execution evidence. Only the wall clock is non-causal."""

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from .native_preview import ControlCommand, _RESERVED


OPPORTUNITY_STAGES = (
    "observed", "occluder", "conflict", "reachable", "proposed",
    "verified", "selected", "issued", "feedback",
)
STATUSES = ("BASE_PASS", "BASE_HOLD", "SHIELD_MODULATED", "VERIFIED_PULSE",
            "NO_JOINT_FEASIBLE_ACTION")
STATES = ("BASE", "HOLD", "VERIFIED_PULSE", "REASSESS")


def contract_mapping(action_id, candidate_ids, chain):
    """Bind the execution flags to this tick's previewed contract IDs."""
    if (not isinstance(candidate_ids, (tuple, list))
            or any(not isinstance(k, str) or not k.strip() or k in _RESERVED for k in candidate_ids)
            or len(set(candidate_ids)) != len(candidate_ids)):
        raise ValueError("invalid candidate contract IDs")
    selected = action_id in candidate_ids
    if (any(chain[k] is not selected for k in ("selected", "issued", "feedback"))
            or selected and not (chain["verified"] is True and chain["proposed"] is True)):
        raise ValueError("contract selection, verification and execution disagree")
    # Native, pulse and ordinary shield actions have a known mapping to no contract.
    return (action_id if selected else None), selected or action_id in _RESERVED


@dataclass(frozen=True)
class V6TickReceipt:
    decision_ns: int
    observation_digest: str
    u_base: ControlCommand
    u_verified: ControlCommand
    u_issued: ControlCommand
    u_feedback: ControlCommand
    overlay_override: bool
    selected_action_id: str
    shield_status: str
    progress_state: str
    min_visible_clearance_m: float
    min_rear_clearance_m: float
    first_rejection_reason_by_candidate: Mapping[str, str]
    opportunity_chain: Mapping[str, Optional[bool]]
    shield_ms: float
    candidate_contract_ids: Tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.decision_ns) is not int or self.decision_ns < 0:
            raise ValueError("invalid decision timestamp")
        if (not isinstance(self.observation_digest, str) or len(self.observation_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.observation_digest)):
            raise ValueError("invalid observation digest")
        if (not isinstance(self.u_base, ControlCommand)
                or not isinstance(self.u_verified, ControlCommand)
                or not self.u_verified == self.u_issued == self.u_feedback):
            raise ValueError("verified, issued and feedback commands must agree")
        if self.overlay_override is not (self.u_issued != self.u_base):
            raise ValueError("override flag must describe actual command divergence")
        if (self.shield_status not in STATUSES or self.progress_state not in STATES
                or not isinstance(self.selected_action_id, str) or not self.selected_action_id):
            raise ValueError("invalid arbitration result")
        if self.shield_status in ("BASE_PASS", "BASE_HOLD") and self.overlay_override:
            raise ValueError("base pass-through cannot override the native command")
        if (not all(isfinite(x) for x in (self.min_visible_clearance_m,
                                          self.min_rear_clearance_m, self.shield_ms))
                or self.shield_ms < 0):
            raise ValueError("invalid clearance or timing")
        reasons = dict(self.first_rejection_reason_by_candidate)
        if any(type(s) is not str or not s for item in reasons.items() for s in item):
            raise ValueError("expected action and constraint identifiers")
        if (self.selected_action_id in reasons) != (self.shield_status == STATUSES[-1]):
            raise ValueError("only mitigation may issue a rejected command")
        chain = dict(self.opportunity_chain)
        if (set(chain) != set(OPPORTUNITY_STAGES)
                or any(x is not None and type(x) is not bool for x in chain.values())):
            raise ValueError("expected nine boolean or unevaluated stages")
        contract, _ = contract_mapping(self.selected_action_id, self.candidate_contract_ids, chain)
        if contract in reasons:
            raise ValueError("rejected contract cannot be selected")
        object.__setattr__(self, "candidate_contract_ids", tuple(self.candidate_contract_ids))
        object.__setattr__(self, "first_rejection_reason_by_candidate", MappingProxyType(reasons))
        object.__setattr__(self, "opportunity_chain", MappingProxyType(chain))

    def to_dict(self):
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        result["candidate_contract_ids"] = list(self.candidate_contract_ids)
        for key in ("u_base", "u_verified", "u_issued", "u_feedback"):
            result[key] = result[key].to_dict()
        for key in ("first_rejection_reason_by_candidate", "opportunity_chain"):
            result[key] = dict(result[key])
        return result

    @classmethod
    def from_dict(cls, data):
        row = dict(data)
        for key in ("u_base", "u_verified", "u_issued", "u_feedback"):
            row[key] = ControlCommand.from_dict(row[key])
        return cls(**row)

    @property
    def digest(self):
        return receipt_digest(self)


def receipt_digest(receipt: V6TickReceipt) -> str:
    """Bind all deterministic receipt fields, including rejection evidence."""
    row = receipt.to_dict()
    del row["shield_ms"]
    return sha256(json.dumps(row, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")).hexdigest()
