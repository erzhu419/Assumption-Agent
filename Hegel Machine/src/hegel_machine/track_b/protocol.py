"""Public contracts and evaluator-only randomization for Track B P0-Sim."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from math import acos, degrees, isfinite, sqrt
from typing import Any

import numpy as np

PROTOCOL_ID = "HEGEL-TRACKB-PROSPECTIVE-MK2-V2"
ARMS = ("G", "P", "C", "F", "R")
ARM_LABELS = {"G": "G (Hegel-Live)", "P": "P (Joint-Bayes-NoExtra)",
              "C": "C (Cache-Forever)", "F": "F (Periodic-Opt)", "R": "R (Trigger-Only)"}
STATES = ("healthy", "A_plus", "A_minus", "B")
FAULT_PRIOR = (0., .25, .25, .5)
BATCH_SIZES = (1, 2, 4)
SAFE_ACTION = 0.0
PRICES = (.25, .5, 1., 2., 4.)


def matched_offset_deg(alpha_hw: float, k_ext: float) -> float:
    if not 0 <= k_ext < alpha_hw <= 1:
        raise ValueError("Require 0 <= extinction < hardware gain <= 1")
    return degrees(acos(sqrt((alpha_hw - k_ext) / (1 - k_ext))))


def validate_command(p: float, d_max: float) -> float:
    """Check before consulting any fault or measured angle. Never clip."""
    if not 0 <= d_max < 90 or not abs(p) <= 90 - d_max:
        raise ValueError("Outside the common feasible domain")
    return float(p)


@dataclass(frozen=True, slots=True)
class Task:
    k: int
    theta: float = 0.
    target: float = 1.

    def __post_init__(self):
        if type(self.k) is not int or self.k not in BATCH_SIZES:
            raise ValueError("Commit one, two or four deliveries")
        if not abs(self.theta) <= 90 or not 0 < self.target <= 1:
            raise ValueError("Invalid analyzer angle or target")


@dataclass(frozen=True, slots=True)
class CalibratedModel:
    """Public pilot estimates. No session truth, reference or realized timings."""

    k_ext: float
    alpha_hw: float
    d_match: float
    d_max: float
    sigma: float
    sigma_b: float
    motion: float
    one_sided: float
    two_sided: float
    primitive: str
    s0: float
    threshold: float
    service_base_seconds: float | None = None

    @property
    def gamma(self) -> float:
        return 1. / self.s0

    @property
    def probe_seconds(self) -> float:
        return self.one_sided if self.primitive == "one_sided" else self.two_sided


def routine_rate(traces) -> tuple[float, float]:
    """L4 input is exclusively productive seconds from healthy routine traces."""
    x = np.asarray(traces, dtype=float)
    if x.ndim != 2 or x.shape[1] != 16 or len(x) < 3:
        raise ValueError("Need at least three complete healthy 16-delivery traces")
    if not (np.isfinite(x) & (x > 0)).all():
        raise ValueError("Invalid productive duration")
    s0 = float(np.median(x.mean(axis=1)))
    return s0, 1. / s0


def transition_matrix(onset=.45, refresh=.55, recovery=.06) -> np.ndarray:
    """A refresh may re-draw the current fault. Recovery goes to healthy."""
    if not (0 <= onset <= 1 and 0 <= refresh <= 1 and 0 <= recovery <= 1):
        raise ValueError("Invalid per-request probabilities")
    matrix = (1 - refresh) * np.eye(4) + refresh * np.array(FAULT_PRIOR)
    matrix[1:] *= 1 - recovery
    matrix[1:, 0] = recovery
    matrix[0] = (1 - onset, .25 * onset, .25 * onset, .5 * onset)
    return matrix


def fault_schedule(rng, count: int, kernel, prior=FAULT_PRIOR) -> tuple[str, ...]:
    if count < 1:
        raise ValueError("An episode needs at least one request")
    state = rng.choice(4, p=prior)
    result = [STATES[state]]
    for _ in range(count - 1):
        state = rng.choice(4, p=kernel[state])
        result.append(STATES[state])
    return tuple(result)


def check_williams(rows) -> bool:
    """Check period margins, complete blocks and every directed adjacency."""
    x = np.asarray(rows)
    if x.shape != (10, 5) or any(set(row) != set(ARMS) for row in x):
        return False
    indices = np.array([[ARMS.index(a) for a in row] for row in x])
    pairs = np.bincount((5 * indices[:, :-1] + indices[:, 1:]).ravel(), minlength=25)
    return (all(np.all(np.bincount(col, minlength=5) == 2) for col in indices.T)
            and np.array_equal(pairs.reshape(5, 5), 2 * (1 - np.eye(5))))


def williams_cycle(rng: np.random.Generator) -> np.ndarray:
    first = (np.arange(5)[:, None] + [0, 1, -1, 2, -2]) % 5
    rows = rng.permutation(ARMS)[np.vstack((first, first[:, ::-1]))]
    rows = rng.permutation(rows)
    if not check_williams(rows):
        raise RuntimeError("Unbalanced assignment")
    return rows


@dataclass(frozen=True)
class Streams:
    fault: np.random.Generator
    preview: np.random.Generator
    order: np.random.Generator
    controller: np.random.Generator
    analysis: np.random.Generator
    environment: np.random.Generator

    @classmethod
    def from_seed(cls, seed):
        return cls(*(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)))


def _json_value(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported commitment type {type(value)}")


def create_salted_commitment(schedule: Any, salt: bytes) -> str:
    """Commit a versioned JSON manifest, including assignments and ordered reserves."""
    if not isinstance(salt, bytes) or len(salt) < 16:
        raise ValueError("Use at least 128 bits of secret salt")
    body = json.dumps([PROTOCOL_ID, schedule], sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=_json_value).encode()
    return hashlib.sha256(len(salt).to_bytes(8, "big") + salt + body).hexdigest()


def verify_salted_commitment(schedule: Any, salt: bytes, commitment: str) -> bool:
    return hmac.compare_digest(create_salted_commitment(schedule, salt), commitment)


@dataclass(slots=True)
class DiagnosticTime:
    seconds: float = 0.


@dataclass(slots=True)
class OperationalTime:
    seconds: float = 0.


@dataclass(slots=True)
class BilledTime:
    seconds: float = 0.


@dataclass(slots=True)
class Ledgers:
    """Each interval enters once. Diagnostic time is included in operational and billed time."""

    diagnostic: DiagnosticTime = field(default_factory=DiagnosticTime)
    operational: OperationalTime = field(default_factory=OperationalTime)
    billed: BilledTime = field(default_factory=BilledTime)

    def charge(self, *, service=0., diagnostic=0., administrative=0.):
        if not all(isfinite(t) and t >= 0 for t in (service, diagnostic, administrative)):
            raise ValueError("Invalid interval")
        self.diagnostic.seconds += diagnostic
        self.operational.seconds += service + diagnostic
        self.billed.seconds += service + diagnostic + administrative


@dataclass(slots=True)
class FailureAccounting:
    policy_failures: list[str] = field(default_factory=list)
    failed_deliveries: int = 0
    verified_outages: int = 0
    reference_failures: list[str] = field(default_factory=list)

    def fallback(self, reason: str, k: int) -> tuple[float, ...]:
        self.policy_failures.append(reason)
        self.failed_deliveries += k
        return (SAFE_ACTION,) * k

    def outage(self, *, verified: bool):
        if not verified:
            raise ValueError("Only verified infrastructure outages permit replacement")
        self.verified_outages += 1


@dataclass(frozen=True, slots=True)
class SessionPlan:
    """One randomization slot, including ordered replacement chamber seeds."""

    tasks: tuple[Task, ...]
    states: tuple[str, ...]
    allocation: tuple[str, ...]
    session_seed: int
    reserve_queue: tuple[int, ...]
    noise: tuple[int, ...]
    policy_seed: int


def session_plans(streams: Streams, n: int, kernel) -> tuple[SessionPlan, ...]:
    """Cross each arm with the same 16 deliveries, including both H2 strata.

    Each cycle has five early and five late first four-delivery batches.
    Workload randomization uses no state, resource or allocation information.
    """
    if n <= 0 or n % 10:
        raise ValueError("Use complete ten-session cycles")
    plans = []
    for _ in range(n // 10):
        orders = williams_cycle(streams.order)
        early = streams.preview.permutation(10) < 5
        for row, first_long in zip(orders, early, strict=True):
            # One long batch in each half. Its position in the first half
            # and the order of all other batches are randomized independently.
            first = streams.preview.permutation((1, 1, 2)).tolist()
            first.insert(int(streams.preview.integers(2)) + (0 if first_long else 2), 4)
            sizes = first + streams.preview.permutation((1, 1, 2, 4)).tolist()
            theta = streams.preview.permutation((0, 0, 0, 0, -2, 2, -5, 5))
            tasks = tuple(Task(k, float(t)) for k, t in zip(sizes, theta, strict=True))
            session, *backups = streams.environment.integers(2**63, size=7).tolist()
            plans.append(SessionPlan(
                tasks, fault_schedule(streams.fault, len(tasks), kernel), tuple(row.tolist()),
                session, tuple(backups), tuple(streams.environment.integers(2**63, size=7).tolist()),
                int(streams.controller.integers(2**63)),
            ))
    return tuple(plans)

