"""Versioned formal decisions over the frozen numerical priority queue."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from .m13_calibration_graph import DecisionMarginCertificate, IncrementalRecertificationIndex


class StaleQueueHeadError(RuntimeError):
    pass


@dataclass(frozen=True)
class IndexedCertRecord:
    name: str
    generation: int
    inputs: tuple[tuple[str, str], ...]
    status: str = "NEEDS_RECERTIFICATION"
    priority: float = 1.0

    def __post_init__(self):
        pairs = tuple(sorted((name, identity) for name, identity in self.inputs))
        if len(dict(pairs)) != len(pairs) or not self.name or self.generation < 1:
            raise ValueError("Invalid decision identity")
        object.__setattr__(self, "inputs", pairs)

    def certificate(self):
        ids = dict(self.inputs)
        return DecisionMarginCertificate(
            self.name, self.name, 1.0, tuple(ids), 0.0, dict.fromkeys(ids, 1.0),
            0.0, self.priority, 1.0, ids, status=self.status, version=self.generation,
            guarantee="robust_bounded",
        )


class IndexAdapter:
    """Reconstruct from immutable records. Scalar margin renewal is never used."""

    def __init__(self):
        self._records = {}
        self.tombstones = set()
        self.index = IncrementalRecertificationIndex()
        self.attempts = 0
        self._generation = 0

    @property
    def records(self):
        return MappingProxyType(self._records)

    def refresh(self, inputs, affected=(), *, priorities=None):
        """Inputs include the declaration's own identity and all direct premises."""
        pending = set(affected)
        current = {}
        for key, ids in inputs.items():
            for dep, value in ids.items():
                if current.setdefault(dep, value) != value:
                    raise ValueError("Inconsistent current posterior IDs")
        updated = {}
        generation = self._generation + 1
        for name, ids in sorted(inputs.items()):
            old = self._records.get(name)
            # A new dependent can change a pending job's priority without
            # changing any of that job's input identities.
            if (old is not None and old.status != "NEEDS_RECERTIFICATION"
                    and name not in pending and dict(old.inputs) == ids):
                updated[name] = old
            else:
                updated[name] = IndexedCertRecord(name, generation, tuple(ids.items()),
                                                  priority=(priorities or {}).get(name, 1.0))
        index = IncrementalRecertificationIndex()
        for row in updated.values():
            index.register(row.certificate())
        self.tombstones.update((key, row.generation) for key, row in self._records.items()
                               if updated.get(key) != row)
        self._records, self.index, self._generation = updated, index, generation

    @property
    def head(self):
        pending = (r for r in self._records.values() if r.status == "NEEDS_RECERTIFICATION")
        return min(pending, key=lambda r: (-r.priority, r.name), default=None)

    def drain_one(self, expected: IndexedCertRecord, revalidate):
        if expected is None or self.head != expected:
            raise StaleQueueHeadError("Queue was superseded")
        index = self.index

        def check(cert):
            if (cert.cert_id != expected.name or cert.version != expected.generation
                    or dict(cert.posterior_ids) != dict(expected.inputs)):
                raise StaleQueueHeadError("Stale certificate")
            self.attempts += 1
            accepted = revalidate(expected.name)
            if self.index is not index or self.head != expected:
                raise StaleQueueHeadError("Edit during verification")
            status = "CERTIFIED" if accepted is True else "REVOKED"
            return replace(expected, status=status).certificate()

        index.drain_priority_queue(check, budget_ops=1, current_posterior_ids=dict(expected.inputs))
        verdict = index.certificates[expected.name].status
        self._records[expected.name] = replace(expected, status=verdict)
        return verdict == "CERTIFIED"
