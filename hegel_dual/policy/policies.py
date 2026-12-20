"""The eight fixed action functions. Only the training view hides links."""

from dataclasses import replace
from types import MappingProxyType
from typing import Callable

from ..core.schema import ActionTuple, CheckedLink, VisibleFeatures

MASKED_NEG_LINK = "MASKED_NEG_LINK"


def mask_training_view(features: VisibleFeatures, z: int) -> VisibleFeatures:
    if z not in (0, 1):
        raise ValueError("view must be zero or one")
    # Proposed checks stay visible under both views.
    return features if z else replace(features, checked_neg_link=MASKED_NEG_LINK)


def _choose(x: VisibleFeatures, probe_first: bool, extend_first: bool, late: bool) -> ActionTuple:
    if not x.prior_offered and x.budget >= 1:
        return ActionTuple("OFFER_PRIOR", x.pending_prior or "NULL_PRIOR")

    probe = None
    if x.unprobed_slot is not None and x.budget >= 2:
        probe = ActionTuple("REQUEST_PROBE", probe_slot=x.unprobed_slot)

    active = x.claim_id is not None and not x.resolved
    if active:
        # Negative precedes positive. A masked link cannot enter either branch.
        for link in (x.checked_neg_link, x.checked_pos_link):
            if not isinstance(link, CheckedLink) or not link.live or link.target_claim != x.claim_id:
                continue
            if probe_first and probe:
                return probe
            if x.budget >= (1 if link.cached else 2):
                return ActionTuple("REUSE_WITNESS", x.claim_id, link.witness_id, link.map_receipt)

        proposal = x.unverified_neg_proposal
        if proposal and proposal.target_claim == x.claim_id and x.budget >= 2:
            return ActionTuple("REUSE_WITNESS", x.claim_id, proposal.witness_id, proposal.map_id)

        if x.needs_revision:
            repair = extend = None
            if x.guard_id is not None and x.budget >= 3:
                repair = ActionTuple("RESTRICT_AND_REVERIFY", x.claim_id, guard_id=x.guard_id)
            if x.extension_id is not None and not x.extension_used and x.budget >= 4:
                extend = ActionTuple("EXTEND_ONCE", x.extension_id)
            choice = (extend or repair) if extend_first else (repair or extend)
            if choice:
                return choice

    if not late and (x.risk_flag or (x.budget <= 4 and x.fallback_better)):
        return ActionTuple("ABSTAIN_OR_STOP", "EARLY_DEFER")
    if probe:
        return probe
    if active and x.untried and x.budget >= 2:
        return ActionTuple("ATTEMPT_CANDIDATE", x.claim_id)
    return ActionTuple("ABSTAIN_OR_STOP", "NO_LEGAL_ACTION")


def _policy(index: int) -> Callable[[VisibleFeatures], ActionTuple]:
    def choose(features: VisibleFeatures) -> ActionTuple:
        return _choose(features, bool(index & 4), bool(index & 2), bool(index & 1))

    choose.__name__ = f"P{index:03b}"
    return choose


P000, P001, P010, P011, P100, P101, P110, P111 = map(_policy, range(8))
POLICIES = MappingProxyType({p.__name__: p for p in (P000, P001, P010, P011, P100, P101, P110, P111)})


def select_action(policy_id: str, features: VisibleFeatures) -> ActionTuple:
    return POLICIES[policy_id](features)
