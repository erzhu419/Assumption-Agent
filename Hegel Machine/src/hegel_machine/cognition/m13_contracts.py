"""Immutable, canonical contracts for public measurements and executable bindings."""
from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from enum import Enum
from functools import lru_cache
import json
import keyword
import math
import operator
from types import MappingProxyType, UnionType
from typing import Any, get_args, get_origin, get_type_hints

import numpy as np

from .m11_contracts import FORBIDDEN_OBSERVATION_KEYS, canonical_json_hash


class EvidenceVerdict(str, Enum):
    """Only verified observations may enter a trusted evidence pool."""

    VERIFIED = "VERIFIED"
    UNRESOLVED = "UNRESOLVED"
    REJECTED = "REJECTED"


class ContractLifecycle(str, Enum):
    PROPOSED = "proposed"
    CALIBRATED = "calibrated"
    VALIDATED = "validated"
    PROMOTED = "promoted"


class TransportPermission(str, Enum):
    CANDIDATE = "candidate"
    EMPIRICALLY_VALIDATED = "empirically_validated"
    CERTIFIED = "certified"


class AssetRetentionStatus(str, Enum):
    ACTIVE = "active"
    PROVISIONAL = "provisional"
    DORMANT = "dormant"
    QUARANTINED = "quarantined"
    RETIRED = "retired"


_PRIVATE = FORBIDDEN_OBSERVATION_KEYS | {
    "evaluation_probe", "probe_kind", "ground_truth", "true_jacobian",
    "ground_truth_jacobian", "simulator_jacobian", "hidden_parameters", "hidden_split",
    "domain_pair", "pairing_label", "domain_correspondence", "optimal_probe_sequence",
}


def _number(x: Any) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("Expected a finite number")
    try:
        number = float(x)
    except OverflowError as exc:
        raise ValueError("Out-of-range number") from exc
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def _freeze(value: Any, kind: Any = Any) -> Any:
    """Validate types on construction and JSON reload, including nested values."""
    origin = get_origin(kind)
    if origin is UnionType:
        for option in get_args(kind):
            try:
                return _freeze(value, option)
            except ValueError:
                continue
        raise ValueError(f"Expected {kind}")
    if kind is float:
        return _number(value)
    if isinstance(value, Mapping) and (origin is Mapping or kind is Any):
        if not all(type(k) is str and k for k in value) or _PRIVATE.intersection(value):
            raise ValueError("Invalid or private data in contract")
        content_type = get_args(kind)[1] if origin is Mapping else Any
        return MappingProxyType({k: _freeze(v, content_type) for k, v in value.items()})
    if isinstance(value, (list, tuple)) and (origin is tuple or kind is Any):
        item_type = get_args(kind)[0] if origin is tuple else Any
        return tuple(_freeze(v, item_type) for v in value)
    if kind is Any:
        if type(value) is float:
            return _number(value)
        if value is None or type(value) in (str, int, bool):
            return value
    elif isinstance(kind, type) and issubclass(kind, Enum):
        return kind(value)
    elif type(value) is kind:
        return value
    raise ValueError(f"Invalid contract value for {kind}")


def _json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_json(v) for v in value]
    return value.value if isinstance(value, Enum) else value


@lru_cache(None)
def _annotations(cls):
    return get_type_hints(cls)


class _Record:
    def __post_init__(self) -> None:
        for key, kind in _annotations(type(self)).items():
            object.__setattr__(self, key, _freeze(getattr(self, key), kind))
            if key.endswith("_id") and not getattr(self, key):
                raise ValueError("Empty identifier")
        if hasattr(self, "version") and self.version < 1:
            raise ValueError("Versions start at one")

    def __deepcopy__(self, memo):
        return self

    def to_dict(self) -> dict:
        return {f.name: _json(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**data)

    def digest(self) -> str:
        return canonical_json_hash(self.to_dict(), length=64)


@dataclass(frozen=True)
class MeasurementReceipt(_Record):
    receipt_id: str
    protocol_id: str
    instrument_id: str
    instrument_version: int
    calibration_version: int
    trial_id: str
    reset_id: str
    trajectory_id: str
    acquisition_time: float
    replay_ancestry: str | None
    intervention_history: tuple[str, ...]
    public_view: Mapping[str, Any]
    raw_telemetry: Mapping[str, float]
    target_value: float | None
    probe_cost: float
    state_changed: bool
    measurement_id: str | None = None
    experimental_unit_id: str | None = None

    def __post_init__(self):
        if self.measurement_id is None:
            object.__setattr__(self, "measurement_id", self.receipt_id)
        if self.experimental_unit_id is None:
            object.__setattr__(self, "experimental_unit_id", self.trial_id)
        super().__post_init__()
        if self.probe_cost < 0 or min(self.instrument_version, self.calibration_version) < 0:
            raise ValueError("Negative cost or version")

    def is_exact_replay(self) -> bool:
        return self.replay_ancestry is not None


class IndependentTrialLedger:
    """Keep all payment receipts but count each original physical observation once."""

    def __init__(self, receipts=()):
        self._receipts: dict[str, MeasurementReceipt] = {}
        self._measurements: dict[str, MeasurementReceipt] = {}
        for receipt in receipts:
            self.append(receipt)

    def append(self, receipt: MeasurementReceipt) -> None:
        if not isinstance(receipt, MeasurementReceipt) or receipt.receipt_id in self._receipts:
            raise ValueError("Expected a new measurement receipt")
        self._receipts[receipt.receipt_id] = receipt
        if not receipt.is_exact_replay():
            self._measurements.setdefault(receipt.measurement_id, receipt)

    @property
    def receipts(self) -> tuple[MeasurementReceipt, ...]:
        return tuple(self._receipts.values())

    @property
    def independent_trials(self) -> tuple[MeasurementReceipt, ...]:
        return tuple(self._measurements.values())

    @property
    def targets(self) -> tuple[MeasurementReceipt, ...]:
        return tuple(r for r in self.independent_trials if r.target_value is not None)

    @property
    def target_clusters(self) -> dict[str, tuple[float, ...]]:
        groups: dict[str, list[float]] = {}
        for r in self.targets:
            groups.setdefault(r.experimental_unit_id, []).append(r.target_value)
        return {key: tuple(values) for key, values in groups.items()}

    def clustered_variance(self) -> float:
        """Estimate variance of the equally weighted mean of independent unit means."""
        means = [math.fsum(v) / len(v) for v in self.target_clusters.values()]
        n = len(means)
        if n < 2:
            raise ValueError("Need at least two independent experimental units")
        center = math.fsum(means) / n
        return math.fsum((x - center) ** 2 for x in means) / (n * (n - 1))


MAX_EXPRESSION_CHARS = 1024
MAX_EXPRESSION_NODES = 256
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
            ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
_FUNCS = {"log": math.log, "sqrt": math.sqrt, "abs": abs, "exp": math.exp}
_PAIR_FUNCS = {"min": min, "max": max}
_POLICY_NAMESPACES = ("public", "z", "var", "param")


@lru_cache(512)
def _expression(source: str, namespaces: tuple[str, ...]) -> ast.expr:
    """Parse a bounded scalar grammar. Attributes are single-level data keys."""
    if len(source) > MAX_EXPRESSION_CHARS:
        raise ValueError("Expression too long")
    if not source.isascii() or "#" in source:
        raise ValueError("Expected an ASCII expression without comments")
    try:
        node = ast.parse(source, mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid expression") from exc
    if len(list(ast.walk(node))) > MAX_EXPRESSION_NODES:
        raise ValueError("Expression too large")

    def validate(n):
        if isinstance(n, ast.Constant):
            if type(n.value) is not bool:
                _number(n.value)
        elif (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
              and n.value.id in namespaces and not n.attr.startswith("_")):
            return
        elif isinstance(n, ast.BinOp) and type(n.op) in _BINARY:
            validate(n.left)
            validate(n.right)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            validate(n.operand)
        elif isinstance(n, ast.IfExp):
            validate(n.test)
            validate(n.body)
            validate(n.orelse)
        elif isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
            for value in n.values:
                validate(value)
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _COMPARE:
            validate(n.left)
            validate(n.comparators[0])
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords
              and ((n.func.id in _FUNCS and len(n.args) == 1)
                   or (n.func.id in _PAIR_FUNCS and len(n.args) == 2))):
            for arg in n.args:
                validate(arg)
        else:
            raise ValueError("Unsupported expression syntax")

    validate(node)
    return node


def _expression_number(value):
    """Coerce predicate results only in numeric contexts, never in contract data."""
    return float(value) if type(value) is bool else _number(value)


def _evaluate(source: str, **env):
    def numeric(n):
        return _expression_number(visit(n))

    def visit(n):
        if isinstance(n, ast.Constant):
            return n.value if type(n.value) is bool else _number(n.value)
        if isinstance(n, ast.Attribute):
            return _number(env[n.value.id][n.attr])
        if isinstance(n, ast.BinOp):
            return _number(_BINARY[type(n.op)](numeric(n.left), numeric(n.right)))
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                return not visit(n.operand)
            return (-1 if isinstance(n.op, ast.USub) else 1) * numeric(n.operand)
        if isinstance(n, ast.IfExp):
            return visit(n.body if visit(n.test) else n.orelse)
        if isinstance(n, ast.BoolOp):
            # Validate every branch above, but evaluate only reachable operands.
            value = visit(n.values[0])
            for operand in n.values[1:]:
                if bool(value) == isinstance(n.op, ast.Or):
                    break
                value = visit(operand)
            return value
        if isinstance(n, ast.Compare):
            return _COMPARE[type(n.ops[0])](visit(n.left), visit(n.comparators[0]))
        if n.func.id in _PAIR_FUNCS:
            return _PAIR_FUNCS[n.func.id](numeric(n.args[0]), numeric(n.args[1]))
        return _number(_FUNCS[n.func.id](numeric(n.args[0])))

    return visit(_expression(source, tuple(env)))


_PRIMITIVES = {"read_channel": 1, "read_reference": 1, "step_perturb": 2, "wait": 1}
_TRANSFORMS = {"difference": operator.sub, "ratio": operator.truediv, "log": math.log}


@dataclass(frozen=True)
class ObservationContract(_Record):
    """Each protocol instruction names an op, literal or prior-output args and an out."""

    lens_id: str
    version: int
    schema_spec: Mapping[str, Any]
    protocol_ops: tuple[Mapping[str, Any], ...]
    decoder_id: str
    validity_spec: Mapping[str, Any]
    evidence_refs: tuple[str, ...]
    cost_per_call: float
    side_effect_flag: bool
    lifecycle: ContractLifecycle

    def __post_init__(self):
        super().__post_init__()
        if self.cost_per_call < 0 or not 1 <= len(self.protocol_ops) <= 32:
            raise ValueError("Invalid cost or protocol length")
        for name in ("inputs", "outputs"):
            roles = self.schema_spec.get(name)
            if not isinstance(roles, Mapping) or not roles or not all(
                isinstance(unit, str) and unit for unit in roles.values()
            ):
                raise ValueError("Each role requires a unit")
        allowed = self.schema_spec.get("allowed_ops")
        if not isinstance(allowed, tuple) or set(allowed) - _PRIMITIVES.keys() - _TRANSFORMS.keys():
            raise ValueError("Invalid primitive set")
        seen = set()
        for ins in self.protocol_ops:
            op, args, out = ins.get("op"), ins.get("args"), ins.get("out")
            arity = _PRIMITIVES.get(op, 1 if op == "log" else 2)
            if (op not in allowed or not isinstance(args, tuple) or len(args) != arity
                    or not isinstance(out, str) or not out.isidentifier() or out in seen):
                raise ValueError("Invalid protocol instruction")
            if op == "step_perturb" and not self.side_effect_flag:
                raise ValueError("Perturbations must declare their side effects")
            for arg in args:
                if isinstance(arg, str) and arg in seen:
                    continue
                _number(arg)
            seen.add(out)

    def execute(self, primitives: Mapping[str, Callable]) -> dict[str, float]:
        """Use metered primitive callbacks for effects. Arithmetic is local."""
        raw = {}
        for ins in self.protocol_ops:
            op = ins["op"]
            fn = _TRANSFORMS[op] if op in _TRANSFORMS else primitives[op]
            args = [raw[x] if isinstance(x, str) else x for x in ins["args"]]
            raw[ins["out"]] = _number(fn(*args))
        return raw

    def mdl_bits(self) -> int:
        """UTF-8 description with a 32-bit length prefix, excluding economic metadata."""
        body = self.to_dict()
        for key in ("cost_per_call", "evidence_refs", "lifecycle", "version", "lens_id"):
            del body[key]
        return 32 + 8 * len(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode("utf-8"))


@dataclass(frozen=True)
class DecoderContract(_Record):
    """Scalar expressions in public.*, raw.*, cal.*. Bounds include z_hat or z_var."""

    decoder_id: str
    version: int
    instrument_id: str
    calibration_params: Mapping[str, float]
    calibration_cov: tuple[tuple[float, ...], ...] | None
    ast_expr: Mapping[str, str]
    validity_bounds: Mapping[str, tuple[float, ...]]
    lifecycle: ContractLifecycle

    def __post_init__(self):
        super().__post_init__()
        if self.ast_expr.keys() != {"z_hat", "z_var", "valid"}:
            raise ValueError("Incomplete decoder")
        if self.calibration_cov is not None:
            n = len(self.calibration_params)
            if len(self.calibration_cov) != n or any(len(row) != n for row in self.calibration_cov):
                raise ValueError("Covariance dimension mismatch")
            if n:
                cov = np.array(self.calibration_cov)
                if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() < -1e-12:
                    raise ValueError("Calibration covariance must be positive semidefinite")
        for key, bounds in self.validity_bounds.items():
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError("Invalid bounds")
        if self.dependencies("cal") - self.calibration_params.keys():
            raise ValueError("Unbound calibration parameter")

    def dependencies(self, namespace: str) -> set[str]:
        sources = list(self.ast_expr.values())
        sources.extend(k for k in self.validity_bounds if k not in ("z_hat", "z_var"))
        return {n.attr for expr in sources
                for n in ast.walk(_expression(expr, ("public", "raw", "cal")))
                if isinstance(n, ast.Attribute) and n.value.id == namespace}

    def ast_signature(self) -> tuple:
        return tuple((key, ast.dump(_expression(expr, ("public", "raw", "cal"))))
                     for key, expr in sorted(self.ast_expr.items()))

    def decode(self, public_view: Mapping, raw_telemetry: Mapping) -> tuple[float, float, bool]:
        env = dict(public=public_view, raw=raw_telemetry, cal=self.calibration_params)
        try:
            if _evaluate(self.ast_expr["valid"], **env) is not True:
                return 0.0, 0.0, False
            out = {k: _number(_evaluate(self.ast_expr[k], **env)) for k in ("z_hat", "z_var")}
            for key, (lower, upper) in self.validity_bounds.items():
                value = out[key] if key in out else _evaluate(key, **env)
                if not lower <= value <= upper:
                    return 0.0, 0.0, False
            return out["z_hat"], out["z_var"], out["z_var"] >= 0
        except (KeyError, ArithmeticError, ValueError):
            return 0.0, 0.0, False


@dataclass(frozen=True)
class PolicyContract(_Record):
    """Map action names to scalar scores over public.*, z.*, var.* and param.*."""

    policy_id: str
    version: int
    environment_family: str
    required_latent_roles: tuple[str, ...]
    parameters: Mapping[str, float]
    action_evaluator: Mapping[str, str]
    support_envelope: Mapping[str, Any]
    lifecycle: ContractLifecycle

    def __post_init__(self):
        super().__post_init__()
        if not self.action_evaluator:
            raise ValueError("Policy needs actions")
        # Every stored weight must be addressable by the scalar grammar, including
        # fitted summaries that the current proposal does not reference yet.
        if any(not name.isascii() or not name.isidentifier() or name.startswith("_")
               or keyword.iskeyword(name) for name in self.parameters):
            raise ValueError("Invalid policy parameter name")
        for source in self.action_evaluator.values():
            tree = _expression(source, _POLICY_NAMESPACES)
            for n in ast.walk(tree):
                if (isinstance(n, ast.Attribute) and n.value.id == "param"
                        and n.attr not in self.parameters):
                    raise ValueError("Unbound policy parameter")
                if isinstance(n, ast.Attribute) and n.value.id in ("z", "var"):
                    if n.attr not in self.required_latent_roles:
                        raise ValueError("Undeclared latent role")

    def public_dependencies(self) -> set[str]:
        return {n.attr for expr in self.action_evaluator.values()
                for n in ast.walk(_expression(expr, _POLICY_NAMESPACES))
                if isinstance(n, ast.Attribute) and n.value.id == "public"}

    def action_scores(self, public_view: Mapping, z_hat: Mapping, z_var: Mapping) -> dict[str, float]:
        for role in self.required_latent_roles:
            if _number(z_var[role]) < 0:
                raise ValueError("Negative variance")
            _number(z_hat[role])
        return {name: _expression_number(_evaluate(expr, public=public_view, z=z_hat, var=z_var,
                                                   param=self.parameters))
                for name, expr in self.action_evaluator.items()}


@dataclass(frozen=True)
class TransportEdge(_Record):
    edge_id: str
    source_domain: str
    target_domain: str
    source_lens_id: str
    source_decoder_id: str
    source_policy_id: str
    role_map_u: Mapping[str, str]
    op_map_v: Mapping[str, str]
    latent_map_r: Mapping[str, str]
    calibration_dependency_ids: tuple[str, ...]
    permission: TransportPermission
    error_budget: Mapping[str, float]
    status: AssetRetentionStatus

    def __post_init__(self):
        super().__post_init__()
        if self.error_budget.keys() != {
            "eps_law", "L_z", "eps_lens", "eps_calibration", "eps_dynamics"
        } or any(x < 0 for x in self.error_budget.values()):
            raise ValueError("Invalid transport error budget")
        self.total_eps_q()

    def total_eps_q(self) -> float:
        b = self.error_budget
        return _number(b["eps_law"] + b["L_z"] * b["eps_lens"]
                       + b["eps_calibration"] + b["eps_dynamics"])
