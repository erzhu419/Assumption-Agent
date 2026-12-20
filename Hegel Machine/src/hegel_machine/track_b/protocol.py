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
LEAN_ARMS = ("G", "P", "R")
ARM_LABELS = {"G": "G (Hegel-Live)", "P": "P (Joint-Bayes-NoExtra)",
              "C": "C (Cache-Forever)", "F": "F (Periodic-Opt)", "R": "R (Trigger-Only)"}
STATES = ("healthy", "A_plus", "A_minus", "B")
FAULT_PRIOR = (0., .25, .25, .5)
BATCH_SIZES = (1, 2, 4)
ALLOWED_BATCH_SIZES = (1, 2, 4, 6, 8, 10, 12, 16)
DEFAULT_BATCH_HALVES = (1, 1, 2, 4)
SAFE_ACTION = 0.0
PRICES = (.25, .5, 1., 2., 4.)


@dataclass(frozen=True, slots=True)
class P1Optics:
    """Turn 17 prospective settings. Historical calibration defaults stay separate."""

    design_version: str = "P1-B255-30p0375-v1"
    illumination: str = "B255"
    nominal_vis: tuple = (1, 3)
    reduced_vis: tuple = (0, 3)
    fixed_ir: tuple = (2, 3)
    frames_per_observation: int = 1
    discard_frames_per_change: int = 0
    extra_settling_wait_ms: int = 0
    requested_probe_angle_deg: float = 30.
    motor_step_deg: float = .1125
    probe_steps: int = 267
    center_deg: float = -1.9125
    continuous_d_match_deg: float = 50.7288395017782
    imposed_deg: float = 50.7375
    command_bound_deg: float = 37.35
    alpha_hw: float = .4006779661016949
    k_ext: float = 1.4392198856970999e-21
    vis_floor: int = 2
    ir_floor: int = 5

    @property
    def probe_angle_deg(self):
        return self.probe_steps * self.motor_step_deg

    @property
    def d_max(self):
        return 90. - self.command_bound_deg

    def quantize(self, p: float) -> float:
        """Reject before rounding, including an out-of-domain sub-step overrun."""
        p = validate_command(p, self.d_max)
        return validate_command(round(p / self.motor_step_deg) * self.motor_step_deg, self.d_max)


P1_B255 = P1Optics()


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
        if type(self.k) is not int or self.k not in ALLOWED_BATCH_SIZES:
            raise ValueError(f"Commit a batch size in {ALLOWED_BATCH_SIZES}")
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
    probe_angle_deg: float = 45.0

    def __post_init__(self):
        if not 0 < self.probe_angle_deg < 90:
            raise ValueError("Diagnostic angle must be in (0, 90) degrees")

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


def check_williams(rows, arms=ARMS) -> bool:
    """Check period margins, complete blocks and every directed adjacency."""
    arms = tuple(arms)
    n = len(arms)
    x = np.asarray(rows)
    if (arms not in (ARMS, LEAN_ARMS) or x.shape != (2 * n, n)
            or any(set(row) != set(arms) for row in x)):
        return False
    indices = np.array([[arms.index(a) for a in row] for row in x])
    pairs = np.bincount((n * indices[:, :-1] + indices[:, 1:]).ravel(), minlength=n * n)
    return (all(np.all(np.bincount(col, minlength=n) == 2) for col in indices.T)
            and np.array_equal(pairs.reshape(n, n), 2 * (1 - np.eye(n))))


def williams_cycle(rng: np.random.Generator, arms=ARMS) -> np.ndarray:
    """Randomize labels and rows of a full or lean odd-order Williams design."""
    arms = tuple(arms)
    if arms not in (ARMS, LEAN_ARMS):
        raise ValueError("Use the five-arm or lean G/P/R design")
    n = len(arms)
    first = (np.arange(n)[:, None] + [0, 1, -1, 2, -2][:n]) % n
    rows = rng.permutation(arms)[np.vstack((first, first[:, ::-1]))]
    rows = rng.permutation(rows)
    if not check_williams(rows, arms):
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


def session_plans(streams: Streams, n: int, kernel, batch_halves=DEFAULT_BATCH_HALVES,
                  *, balance_second_half=None, arms=ARMS) -> tuple[SessionPlan, ...]:
    """Cross each arm with the same two four-request workload halves.

    The first long batch is early in half the sessions per cycle. The redesign also
    balances the second half independently. Legacy callers retain their
    original unrestricted second permutation and exact random stream.
    """
    arms = tuple(arms)
    cycle = 2 * len(arms)
    if arms not in (ARMS, LEAN_ARMS) or n <= 0 or n % cycle:
        raise ValueError("Use complete ten-session five-arm or six-session G/P/R cycles")
    half = tuple(batch_halves)
    if len(half) != 4 or any(type(k) is not int or k not in ALLOWED_BATCH_SIZES for k in half):
        raise ValueError("Each half requires four allowed batch sizes")
    long_k = max(half)
    short = tuple(k for k in half if k != long_k)
    if len(short) != 3:
        raise ValueError("Each half requires a unique long batch")
    if balance_second_half is None:
        balance_second_half = half != DEFAULT_BATCH_HALVES

    def balanced_half(early):
        sizes = streams.preview.permutation(short).tolist()
        sizes.insert(int(streams.preview.integers(2)) + (0 if early else 2), long_k)
        return sizes

    plans = []
    for _ in range(n // cycle):
        orders = williams_cycle(streams.order, arms)
        early = streams.preview.permutation(cycle) < len(arms)
        second_early = streams.preview.permutation(cycle) < len(arms) if balance_second_half else None
        for i, row in enumerate(orders):
            sizes = balanced_half(early[i])
            sizes += (balanced_half(second_early[i]) if balance_second_half
                      else streams.preview.permutation(half).tolist())
            theta = streams.preview.permutation((0, 0, 0, 0, -2, 2, -5, 5))
            tasks = tuple(Task(k, float(t)) for k, t in zip(sizes, theta, strict=True))
            session, *backups = streams.environment.integers(2**63, size=7).tolist()
            plans.append(SessionPlan(
                tasks, fault_schedule(streams.fault, len(tasks), kernel), tuple(row.tolist()),
                session, tuple(backups), tuple(streams.environment.integers(2**63, size=7).tolist()),
                int(streams.controller.integers(2**63)),
            ))
    return tuple(plans)

