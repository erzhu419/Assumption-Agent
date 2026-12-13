"""Reopen a relation on contradictory public evidence, preserving the old scope."""
from .service_design import Method
from .service_research import induce


def revise(old, returns):
    inherited = induce(returns, old.rules)
    refuted = not inherited["rules"]
    # Reconsider the full language only when all inherited relations fail.
    new = induce(returns) if refuted else inherited
    rules = new["rules"]
    candidate = Method(old.name,rules) if rules else None
    result = dict(parent=old.digest, retained=old.rules,
                  reopen=refuted, parent_counterexamples=inherited["first_refutation"],
                  last_refuted_at=max(inherited["first_refutation"].values()) if refuted else None,
                  **new)
    if candidate is not None:
        result.update(chosen=candidate.name,method=candidate.digest)
    return result
