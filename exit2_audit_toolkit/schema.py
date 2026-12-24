"""Common decision vocabulary and exact, reproducible JSON encoding."""
import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from fractions import Fraction


def require(condition, message):
    """Checks remain active even in optimized Python."""
    if not condition:
        raise ValueError(message)


def rational(value):
    """Read a work quantity as a written decimal, integer or rational."""
    if type(value) not in (Fraction, int, str, float):
        raise ValueError("expected an exact number")
    try:
        return Fraction(str(value)) if type(value) is float else Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational quantity") from exc


def frac_record(value: Fraction) -> dict:
    x = rational(value)
    exact = f"{x.numerator}/{x.denominator}"
    try:
        rounded = float(x)
    except OverflowError:
        return {"exact": exact, "rounded": None, "rounded_overflow": True}
    return {"exact": exact, "rounded": rounded}


def _encode(obj):
    if isinstance(obj, Fraction):
        return frac_record(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    raise TypeError(f"cannot encode {type(obj).__name__}")


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=True, default=_encode).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CertificateVerdict(str, Enum):
    IMPOSSIBLE = "IMPOSSIBLE"
    AFFORDABLE_DIRECT_SUBSTITUTE = "AFFORDABLE_DIRECT_SUBSTITUTE"
    PASSING_WITNESS = "PASSING_WITNESS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class EvidenceLayer(str, Enum):
    LOGICAL_REPLAY = "LOGICAL_REPLAY"
    MEASURED_PERFORMANCE = "MEASURED_PERFORMANCE"
    SCENARIO_ALGEBRA = "SCENARIO_ALGEBRA"
    THEOREM_CHECKS = "THEOREM_CHECKS"


@dataclass(frozen=True)
class ClaimSpec:
    claim_id: str
    direct_menu: tuple[str, ...]
    oracle_menu: tuple[str, ...]
    legal_transcript_rights: tuple[str, ...]
    work_units: str
    scope: str
    thresholds: dict
    proof_obligations: tuple[str, ...]
    assumptions: tuple[str, ...]


@dataclass(frozen=True)
class AuditCertificate:
    claim_id: str
    gate: str
    verdict: CertificateVerdict
    evidence_layer: EvidenceLayer
    assumptions: tuple[str, ...]
    witness_or_obstruction: dict
    rejection_reasons: tuple[str, ...]
    conditional_verdicts_by_assumption_set: dict[str, CertificateVerdict]


def certificate(claim_id, gate, verdict, layer, assumptions, witness, reasons=(), conditional=None):
    """Additional named assumption sets may refine the declared-scope verdict."""
    verdict = CertificateVerdict(verdict)
    cases = {"declared": verdict}
    for name, result in (conditional or {}).items():
        cases[name] = CertificateVerdict(result)
    require(cases["declared"] == verdict, "inconsistent declared verdict")
    return AuditCertificate(claim_id, gate, verdict, EvidenceLayer(layer), tuple(assumptions),
                            witness, tuple(reasons), cases)
