"""Offline sibling audit. Online arm entry points never receive these records."""

from .dqbf import solve_with_pedant


def sibling_audit(inst, commitments, timeout_s=30.0):
    result = solve_with_pedant(inst, commitments, timeout_s=timeout_s, with_policy=True)
    return {"status": result["status"], "wall_s": result["wall_s"], "rc": result["rc"],
            "verified": result.get("policy_verified", False), "trees": result.get("decision_trees")}
