"""Stage proof changes independently of the frozen engine's structural transaction."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import monotonic

from .m13_credit import EconomicEntry
from .m13_hybrid_engine import Hegel2DHybridEngine
from .m14_admission import AdmissionController, Resources, ValidationPlan
from .m14_contracts import (
    AttemptStatus, CertifiedArtifact, ClientRoute, JournalConflictError, PublishedManifest, TxState,
)
from .m14_demand_store import DemandStore, route_keys
from .m14_journal import Journal
from .m14_privacy_ledger import Tariff
from .m14_spec_revision import RevisionSession, Verdict


@dataclass
class Stage:
    engine: Hegel2DHybridEngine
    parent_epoch: int
    incumbent: dict | None
    caps: Resources
    used: Resources = Resources(0, 0, 0, 0)

    def charge(self, work: Resources):
        """Debit before each physical primitive, including the last adapter."""
        self.used += work
        if not self.used.fits(self.caps):
            raise ValueError("Reservation exhausted")

    def meter_elapsed(self, started):
        """Keep simulated callback debits, charging at least the public elapsed time."""
        elapsed = monotonic() - started
        if elapsed > self.used.wall_seconds:
            self.charge(Resources(0, 0, 0, elapsed - self.used.wall_seconds))


class _EvaluatorStage(Stage):
    """A private pre-dispatch meter. Refused probes perform no physical work."""

    def __init__(self, stage, caps):
        super().__init__(stage.engine, stage.parent_epoch, stage.incumbent, caps)
        self.started = monotonic()
        self.exhausted = False

    def charge(self, work):
        if (self.exhausted or not (self.used + work).fits(self.caps)
                or monotonic() - self.started >= self.caps.wall_seconds):
            self.exhausted = True
            raise ValueError("Private evaluation reservation exhausted")
        super().charge(work)


class TransactionManager:
    def __init__(self, journal: Journal, engine: Hegel2DHybridEngine, budget: Resources, tariff: Tariff):
        self.journal, self.engine = journal, engine
        self.budget, self.tariff = budget, tariff
        self.admission = AdmissionController(budget)

    def _account(self, event, candidate, used):
        if not any(e.event_id == event for e in self.engine.credit.events):
            self.engine.credit.record(EconomicEntry(
                event, candidate, c_probe=self.tariff.c_lean * used.lean_ops,
                c_llm=self.tariff.c_llm * used.llm_calls, c_tok=self.tariff.c_token * used.tokens,
                llm_calls=used.llm_calls))

    def _restore(self, state):
        # Rebuild budget from irreversible events, never from speculative graph state.
        for event, reservation in state.reservations.items():
            if reservation["tariff"] != asdict(self.tariff):
                raise JournalConflictError("Changed tariff on restart")
            candidate = reservation["candidate_id"]
            existing = self.admission.dispatched(event)
            if existing is None:
                plan = ValidationPlan(**reservation["plan"])
                record = self.admission.reserve(event, candidate, plan, 1)
                if record.status != AttemptStatus.ATTEMPTED:
                    raise JournalConflictError("Historical expenditure exceeds budget")
            if state.states[event] == TxState.UNRESOLVED:
                self.admission.unresolved(event)
                raise JournalConflictError("Explicit reconciliation required")
            info = state.outcomes[event]
            used = Resources(**info["work"])
            if self.tariff.cost(used) != info["realized_cost"]:
                raise JournalConflictError("Inconsistent realized cost")
            if existing is None or existing.status in (AttemptStatus.ATTEMPTED, AttemptStatus.UNRESOLVED):
                self.admission.settle(event, AttemptStatus(info["status"]), used,
                                      info["realized_cost"], info["evidence_digest"])
                if state.states[event] == TxState.COMMITTED:
                    self.admission.install(event)
            self._account(event, candidate, used)
            for node in info["evidence"].get("cuts", ()):
                self.engine.blanket.quarantine(node, {})
            if state.states[event] == TxState.COMMITTED:
                self._apply_supersession(info["evidence"])

    def current_manifest(self):
        """Read the committed snapshot under the writer lock, applying durable incumbent cuts."""
        with self.journal.writer() as state:
            self._restore(state)
            return self._snapshot(state)

    def _snapshot(self, state, replaced=()):
        if state.bundle is None:
            return PublishedManifest(0, None, (), ())
        active = {a.artifact_id: a for a in (
            CertifiedArtifact(**row) for row in state.bundle["artifacts"])}
        cuts = self.engine.blanket._revoked
        changed = {(a.world_id, a.decl_name) for a in replaced}
        # A replaced definition invalidates its entire dependent cut in that world.
        while stale := [key for key, a in active.items() if key in cuts or any(
                n in cuts or (a.world_id, n) in changed for n in (a.decl_name, *a.dependency_roots))]:
            for key in stale:
                a = active.pop(key)
                changed.add((a.world_id, a.decl_name))
        routes = tuple(ClientRoute(**row) for row in state.bundle["routes"]
                       if not cuts.intersection(route_keys(row["route_id"]))
                       and set(row["support_artifact_ids"]) <= active.keys())
        return PublishedManifest(state.epoch, state.bundle["b"], tuple(active.values()), routes)

    def demand_store(self, queries, uses):
        return DemandStore(queries, uses, manager=self)

    def _apply_supersession(self, evidence):
        revoked = self.engine.blanket._revoked
        revoked.difference_update(evidence.get("superseded_cuts", ()))
        revoked.update(evidence.get("superseded_artifacts", ()))

    def _publish_repair(self, state, result, evidence):
        additions = (result.replacement, *result.clients)
        retained = self._snapshot(state, additions)
        revoked = self.engine.blanket._revoked
        # A durable name cut on a previous local version must remain attached to
        # that artifact ID when a fresh certificate takes its place.
        history = {}
        for bundle in state.committed_bundles:
            for row in bundle["artifacts"]:
                if row["decl_name"] in revoked:
                    old = CertifiedArtifact(**row)
                    versions = history.setdefault((old.world_id, old.decl_name), {})
                    versions.setdefault(old.decl_version, set()).add(old.artifact_id)
        superseded = set()
        prior_ids = set()
        for a in additions:
            if a.decl_name in revoked:
                versions = history.get((a.world_id, a.decl_name))
                if not versions or a.decl_version in versions:
                    raise JournalConflictError("Cannot supersede a revoked cut without a fresh version")
                superseded.add(a.decl_name)
                prior_ids.update(*versions.values())
        if any((revoked - superseded).intersection((a.decl_name, a.artifact_id, *a.dependency_roots))
               for a in additions) or any(revoked.intersection(route_keys(r.route_id)) for r in result.routes):
            raise JournalConflictError("Repaired route still depends on a revoked cut")
        evidence["superseded_cuts"] = sorted(superseded)
        evidence["superseded_artifacts"] = sorted(prior_ids)
        return PublishedManifest(state.epoch + 1, None, (*retained.artifacts, *additions),
                                 (*retained.routes, *result.routes))

    def refresh_demand(self, store):
        with self.journal.writer() as state:
            self._restore(state)
            store.restore(state)

    def deliver(self, store, query_id, delivery_time, published):
        with self.journal.writer() as state:
            self._restore(state)
            store.restore(state)
            if published.digest != self._snapshot(state).digest:
                return 0
            return store._deliver(query_id, delivery_time, published, persist=self.journal.delivery)

    def revise(self, task, choice, parent_epoch, remaining_demand):
        """Reserve all L1–L5 checks. Only the evaluator receives a terminal receipt."""
        old = task.original
        identity = (old.world_id, old.candidate_id, old.decl_version)
        event = "revision-" + sha256(repr(identity).encode()).hexdigest()

        def submit(stage):
            session = RevisionSession(task)
            session.submit(choice)
            return session

        def evaluate(stage, session):
            return session.evaluate(charge_check=lambda: stage.charge(Resources(1, 0, 0, 0)))

        return self.execute(event, old.candidate_id, parent_epoch, task.plan, remaining_demand,
                            submit, evaluate, private_evaluator=True)

    def execute(self, event_id, candidate_id, parent_epoch, plan, remaining_demand, propose, validate,
                *, private_evaluator=False):
        """The callbacks are offline only. Return a frozen validated cut or a private verdict."""
        with self.journal.writer() as state:
            self._restore(state)
            if parent_epoch != state.epoch or event_id in state.states:
                raise JournalConflictError("Stale proposal or duplicate event")
            reservation = self.admission.reserve(event_id, candidate_id, plan, remaining_demand)
            if reservation.status != AttemptStatus.ATTEMPTED:
                return reservation
            try:
                self.journal.reserve(event_id, parent_epoch, dict(
                    candidate_id=candidate_id, plan=asdict(plan), tariff=asdict(self.tariff)))
            except BaseException:
                # Still under the writer lock. A partial durable write must retain
                # its hold and block redispatch just like a restarted manager.
                if event_id not in self.journal._recover().reservations:
                    self.admission.rollback_reservation(event_id)
                raise
            stage = Stage(self.engine, parent_epoch, state.bundle, plan.caps)
            original = self.engine.blanket
            incumbent_nodes = (set(original._parents) | set(original._children)
                               | original._obligations | original._revoked)
            if state.bundle:
                for row in state.bundle["artifacts"]:
                    incumbent_nodes.update((row["decl_name"], CertifiedArtifact(**row).artifact_id,
                                            *row["dependency_roots"]))
                for route in state.bundle["routes"]:
                    incumbent_nodes.update(route_keys(route["route_id"]))
            errors = []
            proposed = []
            evidence = {}
            started = None
            private_audit = None

            def prepare(engine):
                nonlocal started
                self.journal.hook("before_dispatch")
                started = monotonic()
                try:
                    proposed.append(propose(stage))
                except Exception as error:
                    errors.append(error)
                if private_evaluator:
                    try:
                        stage.meter_elapsed(started)
                    except ValueError as error:
                        errors.append(error)
                self.journal.hook("after_dispatch")

            def run_validation():
                nonlocal private_audit
                if not private_evaluator:
                    return validate(stage, proposed[0])
                # Public work plus a preregistered fee determines settlement.
                # Physical private work has a separate meter and no refund path.
                remaining = stage.caps - stage.used
                fee = Resources(plan.private_fee_ops, 0, 0, remaining.wall_seconds)
                if not fee.fits(remaining) or not remaining.wall_seconds:
                    # A completed proposal can leave too few operations even
                    # for the fixed fee. Keep the same public wall charge.
                    stage.used = replace(stage.used, wall_seconds=stage.caps.wall_seconds)
                    raise ValueError("Reservation exhausted")
                # Bill the exact wall cap even if elapsed + (cap - elapsed) rounds.
                stage.used = replace(stage.used + fee, wall_seconds=stage.caps.wall_seconds)
                private = _EvaluatorStage(stage, remaining)
                try:
                    result = validate(private, proposed[0])
                finally:
                    elapsed = monotonic() - private.started
                    private_audit = (elapsed, private.used.lean_ops)
                if private.exhausted or elapsed > remaining.wall_seconds:
                    raise ValueError("Private evaluation reservation exhausted")
                return result

            def check(engine):
                manifest = None
                if not errors:
                    try:
                        result = run_validation()
                        if isinstance(result, Verdict):
                            evidence.update(semantic_verdict=asdict(result))
                            if result.installable:
                                manifest = self._publish_repair(state, result, evidence)
                        elif isinstance(result, PublishedManifest):
                            manifest = result
                        elif result is not None:
                            raise TypeError("Expected checked evidence")
                        if manifest and manifest.epoch != parent_epoch + 1:
                            raise JournalConflictError("Stale validation")
                    except Exception as error:
                        errors.append(error)
                        manifest = None
                    finally:
                        # Persist outside the validation handler. A failed write
                        # must leave the reservation open for reconciliation.
                        if private_audit is not None:
                            try:
                                self.journal.private_timing(event_id, *private_audit)
                            except Exception:
                                self.admission.unresolved(event_id)
                                raise
                if not private_evaluator:
                    try:
                        stage.meter_elapsed(started)
                    except ValueError as error:
                        errors.append(error)
                if not stage.used.fits(stage.caps):
                    manifest = None
                    evidence.update(reservation_overrun=True)
                    if not errors:
                        errors.append(ValueError("Reservation exhausted"))
                if errors:
                    error = errors[0]
                    evidence.update(failure=type(error).__name__,
                                    error_digest=sha256(str(error).encode()).hexdigest())
                if manifest:
                    evidence.update(manifest_digest=manifest.digest)
                evidence.update(result="accepted" if manifest else "rejected",
                                cuts=sorted(engine.blanket._revoked & incumbent_nodes))
                info = self.journal.outcome(event_id, manifest is not None, self.tariff.cost(stage.used),
                                            evidence, asdict(stage.used))
                self._account(event_id, candidate_id, stage.used)
                if manifest is not None:
                    self.journal.commit(event_id, manifest.to_dict())
                    self._apply_supersession(evidence)
                self.admission.settle(event_id, info["status"], stage.used, info["realized_cost"],
                                      info["evidence_digest"])
                if manifest is not None:
                    self.admission.install(event_id)
                return manifest is not None

            try:
                self.engine.apply_proposal_transaction(prepare, check)
            finally:
                # M13 keeps observed cuts on rollback. Only cuts of real incumbent
                # versions can survive an abandoned speculative dependency graph.
                if self.engine.blanket is original:
                    original._revoked.intersection_update(incumbent_nodes)
            if errors:
                raise errors[0]
            return self.admission.records[-1]
