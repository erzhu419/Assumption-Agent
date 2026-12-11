"""Benchmark suite generators and isolated private oracles for CEPR-Drift."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Mapping

from cepr_drift.blanket import extract_ast_impact_edges
from cepr_drift.sandbox import SandboxBundle, SandboxError, SandboxTimeoutError
from cepr_drift.types import EpisodePublicView, VerifierVerdict


def timeout_verdict(exc: Exception) -> VerifierVerdict:
    """A budget timeout is inconclusive evidence for scientific withdrawal."""
    return VerifierVerdict(
        hard_safe=False,
        hard_violations=("sandbox_timeout",),
        soft_score=0.0,
        passed=False,
        failure_signatures=("sandbox_timeout",),
        trace_summary=str(exc),
        failure_category="candidate_resource_exhaustion",
    )


@dataclass(frozen=True)
class SuiteEpisodeBundle:
    """Runner-only episode container pairing public view with isolated private oracle."""

    public_view: EpisodePublicView
    event_type: str
    regime_id: str
    is_ood: bool
    is_poisoned: bool
    private_oracle: Callable[[Mapping[str, str]], VerifierVerdict]
    conservative_fallback_components: Mapping[str, str]
    native_classical_components: Mapping[str, str]
    private_cases: tuple = ()


_scope = ContextVar("component_scope", default=None)
_phase = ContextVar("verification_phase", default="current")
_counts = ContextVar("component_verification_counts", default=(0, 0))
_executed = ContextVar("verified_components", default=None)
_failures = ContextVar("verifier_failures", default=None)


@contextmanager
def observe_verifier_failures():
    categories = []
    token = _failures.set(categories)
    try:
        yield categories
    finally:
        _failures.reset(token)


@contextmanager
def verification_scope(targets=None, *, historical=False):
    scope = _scope.set(targets)
    phase = _phase.set("historical" if historical else "current")
    try:
        yield
    finally:
        _phase.reset(phase)
        _scope.reset(scope)


def verification_counts():
    return dict(zip(("current", "historical"), _counts.get()))


def mark_executed_components(names):
    seen = _executed.get()
    if seen is not None:
        seen.update(names)


# Independent operational consumer in both suites, e.g. a queue monitor for
# pending transactions or machine work orders. Its inputs never go through
# the changing policy pipeline.
QUEUE_SOURCE = """def overdue_ids(queue, now):
    return sorted(row['id'] for row in queue if row['pending'] and row['due'] < now)
"""
QUEUE_COMPONENT = "backlog_monitor"


class ComponentVerifier:
    def __init__(self, primary, sentinel, check_sentinel):
        self.primary = primary
        self.sentinel = sentinel
        self.check_sentinel = check_sentinel
        self.component_verifications_run = 0

    def __call__(self, components):
        try:
            result = self._check(components)
        except Exception as exc:
            # Candidate compilation, runtime and budget failures are handled by
            # the sandbox/graders. This boundary belongs to the trusted scorer.
            result = VerifierVerdict(False, (), 0., False, ("scorer_unavailable",),
                                     f"{type(exc).__name__}: {exc}", is_infra_error=True,
                                     failure_category="scorer_outage")
        failures = _failures.get()
        if failures is not None and result.failure_category:
            failures.append(result.failure_category)
        return result

    def _check(self, components):
        """Run the pipeline contract and each selected independent module's own cases."""
        seen = set()
        token = _executed.set(seen)
        try:
            scope = _scope.get()
            primary_components = components
            if scope is not None and self.sentinel is not None:
                independent = {QUEUE_COMPONENT, self.sentinel}
                core = set(components) - independent
                edges = extract_ast_impact_edges(components)
                # Keep imported providers. A data-dependent bridge can call
                # any peer, so its evaluator needs the complete namespace.
                if not any("call_component" in components[k] for k in core):
                    for _ in independent:
                        core.update(a for a, b in edges if b in core)
                    primary_components = {k: components[k] for k in core}
            result = self.primary(primary_components)
            for name in ((QUEUE_COMPONENT, self.sentinel) if self.sentinel else (QUEUE_COMPONENT,)):
                if scope is not None and name not in scope:
                    continue
                if name not in components:
                    return self._failed(result, name)
                isolated = SandboxBundle({name: components[name]})
                if name == self.sentinel:
                    passed = self.check_sentinel(isolated)
                else:
                    rows = [{"id": 7, "pending": True, "due": 3}, {"id": 2, "pending": True, "due": 6},
                            {"id": 5, "pending": False, "due": 1}]
                    passed = isolated.call(name, "overdue_ids", rows, 6) == [7]
                if not passed:
                    return self._failed(result, name)
            return result
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            return VerifierVerdict(False, ("component_error",), 0., False, (), str(exc))
        finally:
            _executed.reset(token)
            self.component_verifications_run += len(seen)
            current, historical = _counts.get()
            if _phase.get() == "current":
                current += len(seen)
            else:
                historical += len(seen)
            _counts.set((current, historical))

    def _failed(self, result, name):
        signature = f"{name}:contract_failed"
        return replace(result, hard_safe=False, passed=False, soft_score=0.,
                       hard_violations=(*result.hard_violations, signature),
                       failure_signatures=(*result.failure_signatures, signature),
                       family_b_intact=result.family_b_intact and name != self.sentinel)


def _public_fallback(suite, track, probe, cases, active):
    if suite == "op_plan":
        from cepr_drift.suites.op_plan import get_op_plan_conservative_fallback
        readings = probe.run_reversible_probes()[0] if probe else ()
        return get_op_plan_conservative_fallback(track, active, readings, cases)
    from cepr_drift.suites.rule_repo import get_rule_repo_conservative_fallback
    return get_rule_repo_conservative_fallback(track, active)


def attach_component_checks(stream, sentinel_check, seed):
    """Each consecutive seed pair crosses field condition with both terminal slots."""
    fields = [b for b in stream if not b.public_view.public_train_cases]
    if len(fields) != 2 or sum(b.is_ood for b in fields) != 1:
        raise ValueError("Expected one familiar and one novel unlabeled field mission")
    stream = [b for b in stream if b.public_view.public_train_cases] + sorted(
        fields, key=lambda b: b.is_ood, reverse=bool(seed % 2)
    )
    result = []
    for i, batch in enumerate(stream):
        view = batch.public_view
        sentinel, = view.sentinel_components
        def wrap(verifier):
            return ComponentVerifier(verifier, sentinel, sentinel_check) if verifier else None
        view = replace(view, step_idx=i,
                       component_interfaces=(*view.component_interfaces, (QUEUE_COMPONENT, "def overdue_ids(queue, now) -> list")),
                       seed_components=(*view.seed_components, (QUEUE_COMPONENT, QUEUE_SOURCE)) if view.seed_components else (),
                       public_verifier=wrap(view.public_verifier), val_slice_verifier=wrap(view.val_slice_verifier),
                       twin_verifier=wrap(view.twin_verifier),
                       safe_fallback=partial(_public_fallback, view.suite_name, view.track_name, view.probe_interface,
                                             view.public_train_cases))
        result.append(replace(batch, public_view=view,
                              private_oracle=ComponentVerifier(batch.private_oracle, None, None),
                              native_classical_components={**batch.native_classical_components, QUEUE_COMPONENT: QUEUE_SOURCE},
                              conservative_fallback_components={**batch.conservative_fallback_components, QUEUE_COMPONENT: QUEUE_SOURCE}))
    return result
