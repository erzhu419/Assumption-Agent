"""Witness regression, validation, and provenance for Stage 1A policy updates."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Generic, Iterable, Mapping, TypeVar

from .contracts import DependencyEdge, EvidenceNode

if TYPE_CHECKING:
    from .contracts import EvalTruthRecord


@dataclass(frozen=True, slots=True)
class PredicateVector:
    task_capability: bool
    contact_free: bool
    drivable_area_ok: bool
    direction_ok: bool
    clearance_tier_1: bool
    clearance_tier_2: bool
    clearance_tier_3: bool
    ttc_tier_1: bool
    ttc_tier_2: bool
    signal_compliant: bool = True

    def __post_init__(self):
        if any(type(getattr(self, f.name)) is not bool for f in fields(self)):
            raise ValueError("witness predicates must be boolean")
        if ((self.clearance_tier_2 and not self.clearance_tier_1) or
                (self.clearance_tier_3 and not self.clearance_tier_2)):
            raise ValueError("clearance tiers must be nested")
        if self.ttc_tier_2 and not self.ttc_tier_1:
            raise ValueError("TTC tiers must be nested")

    def union(self, other: PredicateVector) -> PredicateVector:
        return PredicateVector(*(getattr(self, f.name) or getattr(other, f.name)
                                 for f in fields(self)))


def predicates(record: EvalTruthRecord, *, progress_tier: float = 60.,
               merged: bool = False, legal_stop: bool = False) -> PredicateVector:
    """Evaluator-side only. Compute each outcome even on failed tasks."""
    if record.valid_trial is not True:
        raise ValueError("invalid or blocked trial cannot earn witness predicates")
    clearance, ttc = record.min_clearance_m, record.min_ttc_s
    return PredicateVector(
        task_capability=record.progress_m >= progress_tier or merged or legal_stop,
        contact_free=not record.contact,
        drivable_area_ok=not record.drivable_area_violation,
        direction_ok=not record.wrong_way,
        clearance_tier_1=clearance >= 0.5,
        clearance_tier_2=clearance >= 1.5,
        clearance_tier_3=clearance >= 2.5,
        ttc_tier_1=ttc >= 1.5,
        ttc_tier_2=ttc >= 2.5,
        signal_compliant=not record.red_light_violation,
    )


def p_upper(n: int) -> float:
    """Exact one-sided 95% upper risk limit given zero events in n iid streams."""
    if type(n) is not int or n <= 0:
        raise ValueError("need a positive count of independent streams")
    return -math.expm1(math.log(0.05) / n)


def hoeffding_lcb(deltas: Iterable[float], alpha: float = .05) -> float:
    """One paired utility difference in [-1, 1] per independent stream."""
    data = tuple(deltas)
    if not 0 < alpha < 1 or any(not -1 <= d <= 1 for d in data):
        raise ValueError("invalid alpha or paired utility difference")
    if not data:
        return -math.inf
    n = len(data)
    return math.fsum(data) / n - math.sqrt(2 * math.log(1 / alpha) / n)


_U_GRID = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92, 0.99)


def mixture_martingale_lcb(deltas: Iterable[float], alpha: float = .05, *,
                           inv_alpha: Fraction | None = None) -> float:
    """Invert the fixed uniform mixture on independent paired stream deltas.

    An exact prospective reciprocal overrides the rounded alpha threshold.
    Wealth strictly decreases in m whenever any X > 0. With only -1 deltas
    it is constant below the rejection threshold, giving a bound of -1.
    """
    data = tuple(deltas)
    if (not 0 < alpha < 1 or (inv_alpha is not None and inv_alpha <= 1)
            or any(not -1 <= d <= 1 for d in data)):
        raise ValueError("invalid alpha or paired utility difference")
    if not data:
        return -math.inf
    # Matched policies often have many exactly equal (especially zero) deltas.
    counts = sorted(Counter(data).items())
    samples = [((d + 1.) / 2., n) for d, n in counts]
    if samples[-1][0] == 0.:
        return -1.

    def log_wealth(m):
        logs = [math.fsum(n * math.log(1 - u + u * x / m) for x, n in samples)
                for u in _U_GRID]
        peak = max(logs)
        return peak + math.log(math.fsum(math.exp(v - peak) for v in logs) / len(logs))

    # Work in log space without overflowing the reciprocal at tiny alpha.
    threshold = (-math.log(alpha) if inv_alpha is None else
                 math.log(inv_alpha.numerator) - math.log(inv_alpha.denominator))
    # At m=1 every factor is <= 1, so this endpoint cannot reject.
    lo, hi = min(1e-15, min(x for x, _ in samples if x > 0.) * 1e-6), 1.
    if log_wealth(lo) < threshold:
        lo, hi = 0., lo
    # Keep the rejecting endpoint until no representable midpoint remains.
    while lo < (mid := (lo + hi) / 2) < hi:
        if hi <= math.ulp(.5) / 2:  # no representable bound above -1
            return -1.
        if log_wealth(mid) >= threshold:
            lo = mid
        else:
            hi = mid

    # Verify the endpoint with downward rounding. Form X from the original
    # delta since rounding d + 1 in float can already change a strict decision.
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 60, ROUND_FLOOR
        xs = [((Decimal.from_float(d) + 1) / 2, n) for d, n in counts]
        bets = [Decimal(str(u)) for u in _U_GRID]
        cutoff = (1 / Decimal(str(alpha)) if inv_alpha is None else
                  Decimal(inv_alpha.numerator) / Decimal(inv_alpha.denominator))

        def rejects(m):
            wealth_sum = sum(math.prod((1 - u + u * x / m) ** n for x, n in xs)
                             for u in bets)
            return wealth_sum / len(bets) >= cutoff

        while lo > 0. and not rejects(Decimal.from_float(lo)):
            lo = math.nextafter(lo, 0.)
        bound = 2 * Decimal.from_float(lo) - 1
        result = float(bound)
        return math.nextafter(result, -1.) if Decimal.from_float(result) > bound else result


Witnesses = Mapping[str, PredicateVector]


def admit(baseline: Witnesses, witnesses: Witnesses,
          group_lcbs: Mapping[str, float], target_lcb: float, dependency_valid: bool,
          *, delta: float = .02, eta: float = .01) -> bool:
    """Check the complete fixed witness set and all pre-registered bounds."""
    return bool(
        dependency_valid is True and baseline and group_lcbs
        and baseline.keys() == witnesses.keys()
        and all(prior.union(witnesses[w]) == witnesses[w] for w, prior in baseline.items())
        and all(math.isfinite(bound) and bound >= -delta for bound in group_lcbs.values())
        and math.isfinite(target_lcb) and target_lcb > eta
    )


class _EvidenceLog(tuple):
    """Keep the original tuple interface and carry the tests needed for replay."""

    validations: Mapping[str, ValidationLedger]


@dataclass(frozen=True, slots=True, kw_only=True)
class _ValidatedCertificate(EvidenceNode):
    """The binding travels with the node even in a plain tuple of evidence."""

    validation_digest: str
    accepted: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class _WitnessRoot(EvidenceNode):
    """Distinguish baseline evidence from spent samples, even before the first test."""

    witness_id: str

    def __post_init__(self):
        EvidenceNode.__post_init__(self)
        if (self.kind != "val" or self.status != "active"
                or type(self.witness_id) is not str or not self.witness_id):
            raise ValueError("invalid witness root")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ObservationLaw(EvidenceNode):
    """Preserve payload-only reservations in the log without inventing causal edges."""

    raw_obs_ids: tuple[str, ...]

    def __post_init__(self):
        EvidenceNode.__post_init__(self)
        if (self.kind != "law" or type(self.raw_obs_ids) is not tuple
                or any(type(k) is not str or not k for k in self.raw_obs_ids)):
            raise ValueError("invalid raw observation IDs")


class _EvidenceRoles:
    """An ID keeps its role after withdrawal, rejection or disposal of a proposal."""

    def __init__(self):
        self.witness_ids: set[str] = set()
        self.raw_obs_ids: set[str] = set()

    def reserve_witness(self, *ids: str) -> None:
        if not self.raw_obs_ids.isdisjoint(ids):
            raise ValueError("witness provenance must be disjoint from raw observation IDs")
        self.witness_ids.update(ids)

    def check_observations(self, ids: Iterable[str]) -> None:
        if not self.witness_ids.isdisjoint(ids):
            raise ValueError("raw observation IDs must be disjoint from witness IDs")

    def reserve_observations(self, ids: tuple[str, ...]) -> None:
        self.check_observations(ids)
        self.raw_obs_ids.update(ids)


class DependencyGraph:
    """Parent-first insertion enforces a DAG and a causal evidence clock."""

    def __init__(self):
        self._roles = _EvidenceRoles()
        self._nodes: dict[str, EvidenceNode] = {}
        self._children: dict[str, set[str]] = {}
        self._revoked: set[str] = set()
        self._revocation_log: list[str] = []
        self._validations: dict[str, ValidationLedger] = {}
        self._validation_users: dict[str, set[str]] = {}

    def add(self, node: EvidenceNode) -> None:
        if node.node_id in self._nodes or node.status == "revoked":
            raise ValueError("duplicate or revoked evidence")
        if (node.kind in ("obs", "val")) != (not node.provenance_ids):
            raise ValueError("observations and validation samples must be the only roots")
        for source in node.provenance_ids:
            if not self.valid(source) or self._nodes[source].valid_from_t > node.valid_from_t:
                raise ValueError("missing, revoked, or future dependency")
            if node.status == "active" and self._nodes[source].status != "active":
                raise ValueError("active evidence requires active dependencies")
        if isinstance(node, _WitnessRoot):
            self._roles.reserve_witness(node.witness_id, node.node_id)
        elif isinstance(node, _ObservationLaw):
            self._roles.reserve_observations(node.raw_obs_ids)
        elif node.kind == "obs":
            self._roles.reserve_observations((node.node_id,))
        self._nodes[node.node_id] = node
        self._children[node.node_id] = set()
        for source in node.provenance_ids:
            self._children[source].add(node.node_id)

    def _record_observations(self, support_id: str, ids: set[str]) -> None:
        # Ordinary observation roots already carry their role through replay.
        extra = ids - self._roles.raw_obs_ids
        if extra:
            law = self._nodes[f"law:{support_id}"]
            extra.update(getattr(law, "raw_obs_ids", ()))
            self._nodes[law.node_id] = _ObservationLaw(
                law.node_id, law.kind, law.valid_from_t, law.provenance_ids, law.status,
                raw_obs_ids=tuple(sorted(extra)))
            self._roles.raw_obs_ids.update(extra)

    @property
    def log(self) -> tuple[EvidenceNode, ...]:
        """Evidence in insertion order, before applying withdrawals."""
        log = _EvidenceLog(self._nodes.values())
        log.validations = self.validation_log
        return log

    @property
    def revocation_log(self) -> tuple[str, ...]:
        """Withdrawal roots in the order received, excluding cascaded descendants."""
        return tuple(self._revocation_log)

    @property
    def validation_log(self) -> Mapping[str, ValidationLedger]:
        """Detached original tests for replay, including unsuccessful attempts."""
        return self._validations.copy()

    @property
    def validation_ledgers(self) -> Mapping[str, ValidationLedger]:
        """Current evidence even for certificates that have already been revoked."""
        return MappingProxyType({k: v.surviving(self.valid) for k, v in self._validations.items()})

    def _link_validation(self, ledger: ValidationLedger) -> None:
        self._validations[ledger.cert_id] = ledger
        for source in ledger.val_ids | ledger.evidence_ids:
            self._validation_users.setdefault(source, set()).add(ledger.cert_id)

    def _witness_root(self, witness_id: str, source: str) -> _WitnessRoot:
        node = self._nodes.get(source)
        if not isinstance(node, _WitnessRoot) or node.witness_id != witness_id:
            raise ValueError("invalid witness provenance")
        return node

    def _require_witness(self, w: str) -> int:
        """Declare a dedicated witness, including roots supplied before the gate."""
        if w not in self._nodes:
            self.add(_WitnessRoot(w, "val", 0, witness_id=w))
        if not self.valid(w):
            raise ValueError("baseline requires active witness roots")
        # Only an unspent validation root can be dedicated to a new witness.
        node = self._nodes[w]
        if type(node) is EvidenceNode and node.kind == "val" and w not in self._validation_users:
            root = _WitnessRoot(**asdict(node), witness_id=w)
            self._roles.reserve_witness(w)
            self._nodes[w] = root
        return self._witness_root(w, w).valid_from_t

    def _check_witnesses(self, ledger: ValidationLedger) -> None:
        t = self._nodes[ledger.cert_id].valid_from_t
        for w, source in ledger.witness_sources.items():
            if self._witness_root(w, source).valid_from_t > t:
                raise ValueError("future witness evidence")

    def register_certificate_validation(self, ledger: ValidationLedger) -> bool:
        """Bind the original test once. Only a successful test can activate a cert."""
        cert = ledger.cert_id
        if (not self.valid(cert) or self[cert].kind != "cert" or cert in self._validations):
            raise ValueError("need a live certificate without a prior validation")
        ledger.check_manifest()
        node = self._nodes[cert]
        samples, t = ledger.val_ids, node.valid_from_t
        if samples.intersection(self._nodes):
            raise ValueError("validation streams must be fresh")
        self._check_witnesses(ledger)
        # Evaluate before publishing evidence so malformed deltas cannot leave
        # orphan nodes. Well-formed rejections still spend all their samples.
        accepted = ledger.admits() and all(self.valid(w) for w in ledger.evidence_ids)
        self._nodes[cert] = _ValidatedCertificate(
            **asdict(node), validation_digest=ledger.digest(accepted), accepted=accepted)
        for source in sorted(samples):
            self.add(EvidenceNode(source, "val", t))
        self._link_validation(ledger)
        if not accepted:
            self._revoke(cert)
        return accepted

    @property
    def validation_edges(self) -> tuple[DependencyEdge, ...]:
        return tuple(DependencyEdge(source, cert)
                     for cert, ledger in self._validations.items()
                     for source in sorted(ledger.val_ids | ledger.evidence_ids))

    @property
    def edges(self) -> tuple[DependencyEdge, ...]:
        return tuple(DependencyEdge(parent, node.node_id)
                     for node in self._nodes.values()
                     for parent in node.provenance_ids) + self.validation_edges

    def valid(self, node_id: str) -> bool:
        return node_id in self._nodes and node_id not in self._revoked

    def __getitem__(self, node_id: str) -> EvidenceNode:
        node = self._nodes[node_id]
        # Keep the public evidence view independent of the private log bindings.
        if type(node) is EvidenceNode and node_id not in self._revoked:
            return node
        status = "revoked" if node_id in self._revoked else node.status
        return EvidenceNode(node.node_id, node.kind, node.valid_from_t, node.provenance_ids, status)

    def live(self) -> dict[str, EvidenceNode]:
        return {k: self[k] for k in self._nodes if self.valid(k)}

    def invalidate(self, root_id: str) -> set[str]:
        # Unknown IDs reserve nothing. A repeated notice changes no state either.
        if not self.valid(root_id):
            return set()
        self._revocation_log.append(root_id)
        return self._revoke(root_id)

    def _revoke(self, root_id: str) -> set[str]:
        pending = [root_id]
        removed = set()
        while pending:
            key = pending.pop()
            if self.valid(key):
                self._revoked.add(key)
                removed.add(key)
                pending.extend(self._children[key])
                # Validation edges are conditional. A redundant sample may
                # disappear while the original prospective test still passes.
                for cert in self._validation_users.get(key, ()):
                    if self.valid(cert) and not self._validations[cert].surviving(self.valid).admits():
                        pending.append(cert)
        return removed

    @classmethod
    def replay(cls, log: Iterable[EvidenceNode], removed: Iterable[str] = (), *,
               validations: Mapping[str, ValidationLedger] | None = None) -> DependencyGraph:
        """Reconstruct the original graph, then apply withdrawals in iteration order."""
        if validations is None:
            validations = getattr(log, "validations", None)
        nodes = tuple(log)
        certs = {n.node_id: n for n in nodes if isinstance(n, _ValidatedCertificate)}
        val_ids = {n.node_id for n in nodes if n.kind == "val"}
        if validations is None:
            if certs or val_ids:
                raise ValueError("pass validations=graph.validation_log when replaying "
                                 "converted logs containing validation evidence")
            validations = {}
        if not isinstance(validations, Mapping) or validations.keys() != certs.keys():
            raise ValueError("validation mapping must match exactly the validated certificates")
        if (certs or val_ids) and any(n.kind == "cert" and n.status == "active"
                                     and n.node_id not in certs for n in nodes):
            raise ValueError("unbound active certificate in validation log")

        graph = cls()
        for node in nodes:
            graph.add(node)
        # Samples are published after the candidate. Never silently shrink a
        # malformed original ledger into a potentially more favorable test.
        samples = set()
        witnesses = {n.node_id for n in nodes if isinstance(n, _WitnessRoot)}
        for key, node in certs.items():
            ledger = validations[key]
            if (node.kind != "cert" or type(node.accepted) is not bool
                    or type(ledger) is not ValidationLedger or ledger.cert_id != key):
                raise ValueError("mismatched certificate validation")
            ledger.check_manifest()
            if node.validation_digest != ledger.digest(node.accepted):
                raise ValueError("validation manifest mismatch")
            graph._check_witnesses(ledger)
            witnesses.update(ledger.evidence_ids)
            for source in ledger.val_ids:
                root = graph._nodes.get(source)
                if (source in samples or root is None or root.kind != "val"
                        or root.status != "active" or root.valid_from_t != node.valid_from_t):
                    raise ValueError("missing, invalid or reused validation sample")
                samples.add(source)
            graph._link_validation(ledger)
            if not node.accepted:
                graph._revoke(key)
            elif not ledger.admits():
                raise ValueError("accepted certificate fails its original test")
        if samples & witnesses or val_ids - witnesses != samples:
            raise ValueError("unexpected validation evidence")
        # A later withdrawal can improve the bound, but cannot undo a revocation.
        for item in removed:
            graph.invalidate(item)
        return graph

    @staticmethod
    def _snapshot_sha256(data: dict) -> str:
        snapshot = {k: data[k] for k in ("log", "validations", "revocation_log")}
        wire = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(wire.encode()).hexdigest()

    def to_serialized(self) -> dict:
        """JSON primitives only. Keep original outcomes separate from withdrawals."""
        nodes = []
        for node in self.log:
            row = dict(asdict(node), provenance_ids=list(node.provenance_ids))
            if isinstance(node, _ObservationLaw):
                row["raw_obs_ids"] = list(node.raw_obs_ids)
            nodes.append(row)
        data = dict(log=nodes,
                    validations={k: v.to_serialized() for k, v in self._validations.items()},
                    revocation_log=list(self.revocation_log))
        data["snapshot_sha256"] = self._snapshot_sha256(data)
        return data

    @classmethod
    def from_serialized(cls, data: dict) -> DependencyGraph:
        try:
            checksum = data.get("snapshot_sha256")
            if type(checksum) is not str or checksum != cls._snapshot_sha256(data):
                raise ValueError("missing or invalid snapshot_sha256")
            nodes = []
            for row in data["log"]:
                kind = (_ValidatedCertificate if "validation_digest" in row else
                        _ObservationLaw if "raw_obs_ids" in row else
                        _WitnessRoot if "witness_id" in row else EvidenceNode)
                if kind is _ObservationLaw:
                    row = dict(row, raw_obs_ids=tuple(row["raw_obs_ids"]))
                nodes.append(kind(**dict(row, provenance_ids=tuple(row["provenance_ids"]))))
            tests = {k: ValidationLedger.from_serialized(v)
                     for k, v in data["validations"].items()}
            graph = cls.replay(nodes, data["revocation_log"], validations=tests)
            if graph.to_serialized() != data:
                raise ValueError("inconsistent evidence log or withdrawal history")
            return graph
        except (AttributeError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError("malformed serialized evidence") from exc

    def _activate(self, node_id: str) -> None:
        node = self._nodes[node_id]
        if not self.valid(node_id) or any(self[p].status != "active" for p in node.provenance_ids):
            raise ValueError("inactive provenance")
        self._nodes[node_id] = replace(node, status="active")


P = TypeVar("P")


@dataclass(frozen=True, slots=True)
class Proposal(Generic[P]):
    payload: P
    support_id: str
    status: str
    cert_id: str


@dataclass(frozen=True, slots=True)
class ValidationLedger:
    """Independent samples and the original test to repeat on withdrawal."""

    cert_id: str
    group_deltas: Mapping[str, Mapping[str, float]]
    target_deltas: Mapping[str, float]
    per_bound_alpha: float
    baseline: Witnesses
    witnesses: Witnesses
    dependency_valid: bool
    bound: str
    inv_alpha: Fraction
    witness_sources: Mapping[str, str] | None = None

    def __post_init__(self):
        # A frozen dataclass alone still aliases mutable input dictionaries.
        if self.witness_sources is None:
            object.__setattr__(self, "witness_sources", {w: w for w in self.baseline})
        groups = {g: MappingProxyType(dict(rows)) for g, rows in self.group_deltas.items()}
        object.__setattr__(self, "group_deltas", MappingProxyType(groups))
        for key in ("target_deltas", "baseline", "witnesses", "witness_sources"):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))

    def __deepcopy__(self, memo):
        return self  # immutable down to the predicate vectors and scalar deltas

    def __reduce__(self):
        # The H2 process pool transfers entire libraries. Mapping proxies
        # cannot be pickled directly, so rebuild them from the same JSON data.
        return type(self).from_serialized, (self.to_serialized(),)

    def check_manifest(self) -> None:
        """Validate the original test, never a post-withdrawal subset."""
        if (type(self.bound) is not str or self.bound not in ("mixture_martingale", "hoeffding")
                or type(self.dependency_valid) is not bool
                or type(self.inv_alpha) is not Fraction or self.inv_alpha <= 1
                or type(self.per_bound_alpha) is not float
                or not 0 < self.per_bound_alpha == float(1 / self.inv_alpha) < 1):
            raise ValueError("invalid validation bound or alpha")
        # A candidate can fail by omitting a required witness. Preserve its
        # submitted panel exactly, alongside the complete required panel.
        if (self.witness_ids != self.witness_sources.keys()
                or any(type(s) is not str or not s for s in self.witness_sources.values())
                or len(self.evidence_ids) != len(self.witness_ids)
                or any(type(v) is not PredicateVector for panel in (self.baseline, self.witnesses)
                       for v in panel.values())):
            raise ValueError("incomplete witness manifest")
        if any(type(k) is not str or not k for k in (
                self.cert_id, *self.group_deltas, *self.baseline, *self.witnesses)):
            raise ValueError("invalid validation ID")
        used = self.evidence_ids | self.witness_ids
        for sample in (*self.group_deltas.values(), self.target_deltas):
            if used.intersection(sample) or any(type(k) is not str or not k for k in sample):
                raise ValueError("invalid or reused validation stream")
            if any(type(d) not in (int, float) or not -1 <= d <= 1 for d in sample.values()):
                raise ValueError("invalid paired utility difference")
            used.update(sample)

    def to_serialized(self) -> dict:
        return dict(cert_id=self.cert_id, per_bound_alpha=self.per_bound_alpha,
                    inv_alpha=[self.inv_alpha.numerator, self.inv_alpha.denominator],
                    bound=self.bound, dependency_valid=self.dependency_valid,
                    group_deltas={g: dict(rows) for g, rows in self.group_deltas.items()},
                    target_deltas=dict(self.target_deltas),
                    baseline={k: asdict(v) for k, v in self.baseline.items()},
                    witnesses={k: asdict(v) for k, v in self.witnesses.items()},
                    witness_sources=dict(self.witness_sources))

    @classmethod
    def from_serialized(cls, data: dict) -> ValidationLedger:
        row = data.copy()
        n, d = row["inv_alpha"]
        if type(n) is not int or type(d) is not int or d <= 0 or math.gcd(n, d) != 1:
            raise ValueError("invalid rational reciprocal")
        row["inv_alpha"] = Fraction(n, d)
        for key in ("baseline", "witnesses"):
            row[key] = {w: PredicateVector(**bits) for w, bits in row[key].items()}
        ledger = cls(**row)
        if ledger.to_serialized() != data:
            raise ValueError("incomplete validation record")
        return ledger

    def digest(self, accepted: bool) -> str:
        """Bind the full original test and outcome independently of mapping order."""
        wire = json.dumps([self.to_serialized(), accepted], sort_keys=True, allow_nan=False)
        return sha256(wire.encode()).hexdigest()

    @property
    def val_ids(self) -> set[str]:
        return set(self.target_deltas).union(*self.group_deltas.values())

    @property
    def witness_ids(self) -> set[str]:
        return set(self.baseline)

    @property
    def evidence_ids(self) -> set[str]:
        return set(self.witness_sources.values())

    def uses(self, source: str) -> bool:
        return (source in self.evidence_ids or source in self.target_deltas
                or any(source in sample for sample in self.group_deltas.values()))

    def admits(self) -> bool:
        def lcb(sample):
            if self.bound == "mixture_martingale":
                return mixture_martingale_lcb(sample.values(), self.per_bound_alpha,
                                              inv_alpha=self.inv_alpha)
            return hoeffding_lcb(sample.values(), self.per_bound_alpha)

        bounds = {g: lcb(sample) for g, sample in self.group_deltas.items()}
        target = lcb(self.target_deltas)
        # An empty sample gives -inf, rejected by admit's finiteness check.
        return admit(self.baseline, self.witnesses, bounds, target, self.dependency_valid)

    def surviving(self, valid: Callable[[str], bool]) -> ValidationLedger:
        def keep(sample):
            return {v: d for v, d in sample.items() if valid(v)}

        # Retain the full obligation. Losing a required witness now fails the
        # exact panel match in admit(), even if every numerical bound passes.
        panel = {w: v for w, v in self.witnesses.items() if valid(self.witness_sources.get(w, w))}
        return replace(self, witnesses=panel,
                       group_deltas={g: keep(s) for g, s in self.group_deltas.items()},
                       target_deltas=keep(self.target_deltas))


@dataclass(frozen=True, slots=True)
class _ValidationPlan:
    bound: str
    max_attempts: int | None

    def __post_init__(self):
        if type(self.bound) is not str or self.bound not in ("mixture_martingale", "hoeffding"):
            raise ValueError("unknown validation bound")
        if self.max_attempts is not None and (type(self.max_attempts) is not int
                                              or self.max_attempts <= 0):
            raise ValueError("max_attempts must be a positive integer or None")

    def inv_alpha(self, index: int, n_bounds: int) -> Fraction | None:
        if self.max_attempts is not None and index > self.max_attempts:
            return None
        denom = (self.max_attempts or 2**index) * n_bounds
        return Fraction(20 * denom, 1)


class InheritanceGate(Generic[P]):
    """Keep policy history separate from the irreversible witness high-water marks.

    An absent P0 witness panel enables provisional transfer only. The evaluator
    supplies validation deltas keyed by independent stream, never by frame.
    """

    def __init__(self, baseline: Witnesses | None = None, *,
                 graph: DependencyGraph | None = None, groups: Iterable[str] = ("nominal",),
                 bound: str = "mixture_martingale", max_attempts: int | None = None,
                 allow_rebuild: bool = False):
        self.graph = graph
        self._allow_rebuild = allow_rebuild
        self._plan = _ValidationPlan(bound, max_attempts)
        self._commit_attempts = 0
        self._fallback_witnesses = dict(baseline or {})
        self._baseline = self._fallback_witnesses.copy()
        self._witness_sources = {w: w for w in self._baseline}
        self._witness_times = dict.fromkeys(self._baseline, 0)
        self._groups = frozenset(groups)
        self._used = set(self._baseline)
        self._history: list[Proposal[P]] = []
        self._pending: Proposal[P] | None = None
        self._pending_obs_ids: set[str] = set()
        self._pending_t = 0
        self._flat_validations: dict[str, ValidationLedger] = {}
        self._flat_withdrawn: set[str] = set()
        if graph is not None:
            for w in self._baseline:
                self._witness_times[w] = graph._require_witness(w)
        else:
            self._flat_roles = _EvidenceRoles()
            self._flat_roles.reserve_witness(*self._baseline)

    @property
    def _roles(self) -> _EvidenceRoles:
        return self.graph._roles if self.graph is not None else self._flat_roles

    @property
    def bound(self) -> str:
        return self._plan.bound

    @property
    def max_attempts(self) -> int | None:
        return self._plan.max_attempts

    @property
    def commit_attempts(self) -> int:
        return self._commit_attempts

    @property
    def validation_ledgers(self) -> Mapping[str, ValidationLedger]:
        """Detached audit snapshot. External changes cannot alter revalidation."""
        if self.graph is not None:
            return self.graph.validation_ledgers
        return MappingProxyType({k: v.surviving(self._flat_source_valid)
                                 for k, v in self._flat_validations.items()})

    def _flat_source_valid(self, key: str) -> bool:
        return key not in self._flat_withdrawn

    def knows_source(self, key: str) -> bool:
        if self.graph is not None:
            return self.graph.valid(key)
        return (key in self._witness_sources.values()
                or any(v.uses(key) for v in self._flat_validations.values()))

    @property
    def baseline(self) -> Witnesses:
        return MappingProxyType(self._baseline)

    @property
    def _missing_witnesses(self) -> set[str]:
        # Direct graph withdrawals and replay can bypass gate.invalidate().
        valid = self.graph.valid if self.graph is not None else self._flat_source_valid
        return {w for w, source in self._witness_sources.items() if not valid(source)}

    @property
    def missing_witnesses(self) -> tuple[str, ...]:
        return tuple(sorted(self._missing_witnesses))

    def _check_observation_roles(self, payload: P, raw_obs_ids: Iterable[str]) -> set[str]:
        # Payload IDs need not have corresponding observation nodes.
        ids = set(raw_obs_ids).union(getattr(payload, "raw_obs_ids", ()))
        if any(type(k) is not str or not k for k in ids):
            raise ValueError("invalid raw observation IDs")
        self._roles.check_observations(ids)
        return ids

    def _record_observations(self, support_id: str, ids: set[str]) -> None:
        if self.graph is None:
            self._roles.raw_obs_ids.update(ids)
        else:
            self.graph._record_observations(support_id, ids)

    def install_replacement_witness(self, witness_id: str, predicates_vec: PredicateVector,
                                    t: int) -> str:
        """Record a fresh evaluation of the fallback and return its revocable source ID.

        Stronger predicates become irreversible obligations immediately. Old tests
        keep their original evidence IDs and cannot regain validity through replacement.
        """
        if (witness_id not in self._missing_witnesses
                or type(t) is not int or t < self._witness_times[witness_id]
                or type(predicates_vec) is not PredicateVector
                or self._baseline[witness_id].union(predicates_vec) != predicates_vec):
            raise ValueError("need fresh evidence satisfying a missing witness obligation")
        # Generic payloads may also have changed since they were registered.
        current = {key for proposal in (*self._history, self._pending) if proposal is not None
                   for key in getattr(proposal.payload, "raw_obs_ids", ())}
        index = 1
        source = f"witness:{witness_id}:{index}"
        while (source in self._roles.raw_obs_ids or source in current
               or not self.support_available(source)):
            index += 1
            source = f"witness:{witness_id}:{index}"
        if self.graph is not None:
            self.graph.add(_WitnessRoot(source, "val", t, witness_id=witness_id))
        else:
            self._roles.reserve_witness(source)
        self._used.add(source)
        self._witness_sources[witness_id] = source
        self._witness_times[witness_id] = t
        self._fallback_witnesses[witness_id] = predicates_vec
        # The dominance check above guarantees this retains every required bit.
        self._baseline[witness_id] = predicates_vec
        return source

    @property
    def outstanding_obligations(self) -> dict[str, tuple[str, ...]]:
        current = self.committed
        records = self.graph._validations if self.graph is not None else self._flat_validations
        panel = records[current.cert_id].witnesses if current else self._fallback_witnesses
        missing = {}
        for w, required in self._baseline.items():
            lost = tuple(f.name for f in fields(required)
                         if getattr(required, f.name) and not getattr(panel[w], f.name))
            if lost:
                missing[w] = lost
        return missing

    @property
    def policy_qualification(self) -> str:
        return ("degraded_fallback" if self.missing_witnesses or self.outstanding_obligations
                else "qualified")

    def _valid(self, proposal: Proposal[P]) -> bool:
        return self.graph is None or self.graph.valid(proposal.cert_id)

    @property
    def history(self) -> tuple[Proposal[P], ...]:
        return tuple(p for p in self._history if self._valid(p))

    @property
    def committed(self) -> Proposal[P] | None:
        return next((p for p in reversed(self._history) if self._valid(p)), None)

    @property
    def provisional(self) -> Proposal[P] | None:
        return self._pending if self._pending and self._valid(self._pending) else None

    def discard_provisional(self) -> None:
        """Expire test-only planning rights while retaining evidence for audit."""
        self._pending = None

    def discard_derived(self) -> None:
        """Reset graphless policy state, preserving obligations and validation spending."""
        if self.graph is not None:
            raise ValueError("use causal withdrawal for a graph-backed policy")
        self._pending = None
        self._history.clear()

    def reserve_test(self, stream_id: str) -> None:
        if stream_id in self._used:
            raise ValueError("test stream already used")
        self._used.add(stream_id)

    def support_available(self, support_id: str) -> bool:
        """Generated rebuild names must also respect opaque stream and node IDs."""
        if type(support_id) is not str or not support_id or support_id in self._used:
            return False
        prefixes = ("", "law:", "memo:", "cert:")
        return self.graph is None or all(prefix + support_id not in self.graph._nodes
                                         for prefix in prefixes)

    def freeze(self, payload: P, support_id: str, t: int, *,
               dependencies: tuple[str, ...] = (),
               raw_obs_ids: tuple[str, ...] = ()) -> Proposal[P]:
        """Freeze a new support or rebuild from existing active observation roots."""
        if not self.support_available(support_id):
            raise ValueError("need a fresh support stream")
        observations = self._check_observation_roles(payload, raw_obs_ids)
        cert = f"cert:{support_id}"
        if self.graph is not None:
            law, memo = f"law:{support_id}", f"memo:{support_id}"
            if any(not self.graph.valid(k) or self.graph[k].status != "active"
                   or self.graph[k].valid_from_t > t for k in raw_obs_ids + dependencies):
                raise ValueError("need active causal dependencies")
            if any(self.graph[k].kind != "obs" for k in raw_obs_ids):
                raise ValueError("rebuild requires raw observations")
            if not raw_obs_ids:
                self.graph.add(EvidenceNode(support_id, "obs", t))
                raw_obs_ids = (support_id,)
            self.graph.add(EvidenceNode(law, "law", t, raw_obs_ids + dependencies, "provisional"))
            self.graph.add(EvidenceNode(memo, "memo", t, (law,), "provisional"))
            self.graph.add(EvidenceNode(cert, "cert", t, (memo,), "provisional"))
        elif dependencies or raw_obs_ids:
            raise ValueError("flat model pool has no dependency edges")
        self._record_observations(support_id, observations)
        self._used.add(support_id)
        # This clock belongs to the gate. Equivalent proposals can arise at
        # different stream times when one history includes withdrawn support.
        self._pending_t = t
        self._pending_obs_ids = observations
        self._pending = Proposal(payload, support_id, "provisional", cert)
        return self._pending

    def commit(self, witnesses: Witnesses, group_deltas: Mapping[str, Mapping[str, float]],
               target_deltas: Mapping[str, float], *, dependency_valid: bool = True) -> bool:
        """A single validation attempt consumes a provisional candidate, even on failure."""
        self._commit_attempts += 1
        inv_alpha = self._plan.inv_alpha(self.commit_attempts, len(self._groups) + 1)
        alpha = float(1 / inv_alpha) if inv_alpha is not None else 0.
        pending, self._pending = self.provisional, None
        if pending is None:
            return False
        # Recheck the original roots and any IDs newly supplied by a mutable payload.
        observations = self._check_observation_roles(pending.payload, self._pending_obs_ids)
        self._record_observations(pending.support_id, observations)
        if not alpha or group_deltas.keys() != self._groups:
            return False
        if any(t > self._pending_t for t in self._witness_times.values()):
            raise ValueError("future witness evidence")
        streams = set(target_deltas)
        for sample in group_deltas.values():
            if streams.intersection(sample):
                return False
            streams.update(sample)
        if (self._used.intersection(streams)
                or any(type(v) is not str or not v for v in streams)
                or (self.graph is not None and streams.intersection(self.graph._nodes))):
            return False
        self._used.update(streams)
        cert = pending.cert_id
        ledger = ValidationLedger(cert, group_deltas, target_deltas, alpha, self._baseline,
                                  witnesses, dependency_valid, self.bound, inv_alpha,
                                  self._witness_sources)
        if self.graph is not None:
            if not self.graph.register_certificate_validation(ledger):
                return False
            for prefix in ("law", "memo", "cert"):
                self.graph._activate(f"{prefix}:{pending.support_id}")
        else:
            ledger.check_manifest()
            accepted = ledger.admits() and not self.missing_witnesses
            self._flat_validations[cert] = ledger
            if not accepted:
                return False
        # Keep spent observation names reserved even if a flat rebuild clears history.
        self._used.update(observations)
        self._history.append(replace(pending, status="committed"))
        self._baseline = {w: old.union(ledger.witnesses[w]) for w, old in self.baseline.items()}
        return True

    def invalidate(self, root_id: str) -> set[str]:
        if self.graph is not None:
            return self.graph.invalidate(root_id)
        if not self._allow_rebuild:
            raise ValueError("flat model pool does not support causal withdrawal")
        if root_id in self._flat_withdrawn or not self.knows_source(root_id):
            return set()
        self._flat_withdrawn.add(root_id)
        removed = {root_id}
        # Flat-Rebuild has no dependency graph. If any live commitment
        # loses support, drop the derived pool and rebuild from retained logs.
        for p in self.history:
            ledger = self._flat_validations[p.cert_id]
            if ledger.uses(root_id) and not ledger.surviving(self._flat_source_valid).admits():
                removed.update(q.cert_id for q in self.history)
                if self.provisional:
                    removed.add(self.provisional.cert_id)
                self.discard_derived()
                break
        return removed
