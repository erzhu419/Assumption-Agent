"""Frozen continuous fixtures. Only the release and terminal scorer see responses."""

from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import fsum, isfinite, log10
from pathlib import Path
from statistics import fmean, median
from typing import Callable

import numpy as np

from . import PairedExecution
from ..controls.flat_exact import compare_canonical_parity, flat_select_action
from ..core.engine import WORK_UNITS, certified_map, negative_frontier
from ..core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceRecord,
    EvidenceStatus as S, ObservationRecord, VerifierReceipt, VisibleFeatures,
    canonical_semantic_hash as digest, rounded,
)
from ..policy.policies import P000

ROOT = Path(__file__).resolve().parents[2] / "Hegel Machine/data/external_real_science"
SOURCES = {
    "A1": ("uci_delft_yacht.data", "00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1"),
    "A2": ("uci_nasa_airfoil.dat", "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"),
}
SPLITS = {
    "A1": {"Cal": (0, 11), "D1": (1, 4, 7, 10, 14, 17, 20), "D2": (2, 5, 8, 12, 15, 18, 21),
           "Eval": (3, 6, 9, 13, 16, 19)},
    "A2": {"Cal": ("0.3048",), "D1": ("0.0254", "0.2286"), "D2": ("0.0508", "0.1524"),
           "Eval": ("0.1016",)},
}
COUNTS = {
    "A1": [(2, 16, 12), (7, 56, 42), (7, 56, 42), (6, 48, 36)],
    "A2": [(12, 161, 27), (38, 370, 174), (36, 315, 193), (20, 152, 111)],
}
_AIRFOIL_VARIABLES = ("log10(freq)", "chord", "velocity", "thickness")
BASE_TERMS = {
    "A1": ("1", "Fn", "Fn^2", "lcb", "cp", "l_disp", "b_d", "l_b"),
    "A2": ("1", *_AIRFOIL_VARIABLES,
           *(f"{a} * {b}" for a, b in combinations_with_replacement(_AIRFOIL_VARIABLES, 2))),
}
EXTENSION_TERMS = {"A1": ("max(0, Fn-0.30)^3",), "A2": ("angle * log10(freq)", "angle * thickness")}


@dataclass(frozen=True)
class Row:
    index: int
    x: tuple[Decimal, ...]
    core: bool


def aggregate(groups, predictions, responses, scale):
    """All rows are mandatory. An absent region only removes that group's denominator."""
    scales = scale if isinstance(scale, dict) else dict.fromkeys(groups, scale)
    if (groups.keys() != scales.keys() or any(not isfinite(s) or s <= 0 for s in scales.values())
            or groups.keys() != predictions.keys() or groups.keys() != responses.keys()):
        raise ValueError("missing prediction, group or positive calibration scale")
    means = {"core": {}, "challenge": {}}
    for key, rows in groups.items():
        errors = defaultdict(list)
        for row, p, y in zip(rows, predictions[key], responses[key], strict=True):
            if not isfinite(p) or not isfinite(y):
                raise ValueError("nonfinite prediction or response")
            errors["core" if row.core else "challenge"].append(abs(p - y) / scales[key])
        for region, values in errors.items():
            means[region][key] = fmean(values)
    if any(not part for part in means.values()):
        raise ValueError("empty region")
    losses = {r: fmean(part.values()) for r, part in means.items()}
    return {"by_group": means, **losses, "total": fmean(losses.values())}


def _location_scale(values):
    fallback = median(values)
    scale = fmean(abs(y - fallback) for y in values)
    if not isfinite(scale) or scale <= 0:
        raise ValueError("invalid calibration scale")
    return fallback, scale


def _calibration_episode(fold, key, prior):
    """Run the unmodified starting policy on the one held-out group."""
    client = fold.episode("Cal", prior)
    pair = PairedExecution(client.initial_state)
    features = []
    while not pair.state.terminal:
        state = pair.state
        x = client.features(state)
        features.append(x)
        action = P000(x)
        compare_canonical_parity(action, flat_select_action("P000", x))
        reserve = 1 if certified_map(state, action) else WORK_UNITS[action.op]
        if reserve > state.budget.remaining:
            raise ValueError("calibration over budget")
        obs = client.respond(state, action)
        event = pair.commit(action, obs, digest((client.ctx, len(state.audit), action)))
        if event.charged != reserve or event.verdict in ("PROMOTION_DENIED", "HALT_INCONSISTENCY"):
            raise ValueError("invalid calibration transition")
    state = pair.state
    if state.audit[0].action != ActionTuple("OFFER_PRIOR", client.pending or "NULL_PRIOR"):
        raise ValueError("missing calibration offer")
    client._close_predictions(state)
    prediction = client.committed[key]
    if prediction["fit_id"] is not None or prediction["trained_on"]:
        raise ValueError("self-fitted calibration prediction")
    core, flat = digest(state), digest(pair.flat.snapshot())
    if core != flat:
        raise ValueError("calibration parity mismatch")
    return dict(trace=state.audit, features=features, core=core, flat=flat, units=state.budget.spent,
                prediction=prediction, fits=client.fits, map_checks=client.map_checks)


def _calibrate(stream):
    groups = stream.groups["Cal"]
    labels = {key: stream._read(key) for key in groups}
    fallback, scale = _location_scale([y for ys in labels.values() for y in ys])
    folds, scales = {}, {}
    traces = {prior: {} for prior in stream.manifest["priors"]}
    for key, rows in groups.items():
        training = [y for other, ys in labels.items() if other != key for y in ys]
        folds[key], scales[key] = _location_scale(training)
        fold = replace(stream, groups={"Cal": {key: rows}},
                       calibration=dict(median=folds[key], scale=scales[key]))
        for prior in traces:
            traces[prior][key] = _calibration_episode(fold, key, prior)
    # Some groups have no challenge rows. Combine the scaled group means
    # across folds before averaging the two regions, exactly as for native loss.
    losses = {}
    for prior, records in traces.items():
        predictions = {k: r["prediction"]["values"] for k, r in records.items()}
        losses[prior] = aggregate(groups, predictions, labels, scales)
    baselines = {prior: -loss["total"] for prior, loss in losses.items()}
    mismatches = sum(r["core"] != r["flat"] for records in traces.values() for r in records.values())
    null_traces = traces.pop("None")
    return dict(median=fallback, scale=scale, tau=1.0, folds=folds, fold_scales=scales,
                policy="P000", intervention="NULL_PRIOR", traces=null_traces,
                flat_exact_mismatches=mismatches, baseline=baselines["None"], loss=losses["None"],
                intervention_matched=dict(diagnostic_only=True, used_for_updater=False,
                                          baselines=baselines, losses=losses, traces=traces,
                                          null_trace_location="calibration.traces"))


@dataclass(frozen=True)
class Stream:
    name: str
    groups: dict
    manifest: dict
    calibration: dict
    _read: Callable

    @property
    def baseline(self):
        return self.calibration["baseline"]

    def episode(self, block, prior):
        return ArchiveEpisode(self, block, prior)


def load_stream(name: str) -> Stream:
    filename, pinned = SOURCES[name]
    data = (ROOT / filename).read_bytes()
    if sha256(data).hexdigest() != pinned:
        raise ValueError(f"archive SHA-256 mismatch for {name}")
    hulls = name == "A1"
    grouped, labels = defaultdict(list), {}
    for index, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        *values, y = map(Decimal, line.decode("ascii").split())
        key = tuple(values[:5] if hulls else values[1:])
        core = values[5] <= Decimal("0.30") if hulls else values[1] <= 10 and values[0] <= 6300
        grouped[key].append(Row(index, tuple(values), core))
        labels[index] = float(y)
    groups, splits, private, keys = {}, {}, {}, {}
    for block, which in SPLITS[name].items():
        batch = groups[block] = {}
        for i, key in enumerate(sorted(grouped)):
            if (i if hulls else str(key[1])) not in which:
                continue
            label = f"h_{i:02}" if hulls else f"g_{i:03}"
            if label in keys:
                raise ValueError("partition overlap")
            keys[label] = tuple(map(str, key))
            batch[label] = tuple(grouped[key])
            private[label] = tuple(labels[r.index] for r in batch[label])
        core = sum(r.core for rows in batch.values() for r in rows)
        core_only = sum(all(r.core for r in rows) for rows in batch.values())
        challenge_only = sum(not any(r.core for r in rows) for rows in batch.values())
        splits[block] = dict(partition=which, order=list(batch), groups=len(batch), core=core,
                             challenge=sum(map(len, batch.values())) - core, core_only=core_only,
                             challenge_only=challenge_only, both=len(batch) - core_only - challenge_only)
    actual = [(s["groups"], s["core"], s["challenge"]) for s in splits.values()]
    if (len(private) != len(grouped) or actual != COUNTS[name]
            or (hulls and any(len(g) != 14 for g in grouped.values()))
            or (not hulls and tuple(splits["Eval"][k] for k in ("core_only", "challenge_only", "both"))
                != (6, 6, 8))):
        raise ValueError("incomplete archive or wrong partition")
    adapter_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = dict(sha256=pinned, dataset_sha256=pinned, rows=len(labels), group_keys=keys, splits=splits,
                    adapter_sha256=adapter_hash, adapter_hash=adapter_hash,
                    contract="benchmark output nonnegativity" if hulls else "software/dimensional compliance",
                    units="R_r" if hulls else "dB", rcond=1e-12, coefficient_digits=12,
                    archive_statistics="descriptive only",
                    base=("1, Fn, Fn^2, lcb, cp, l_disp, b_d, l_b" if hulls else
                          "degree <= 2 in log10(freq), chord, velocity, thickness"),
                    extension=("max(0, Fn-0.30)^3" if hulls else
                               "angle * log10(freq), angle * thickness"),
                    sham="2 * Fn" if hulls else "log10(freq) + 1",
                    priors={"Valid": "100 * Fn^2" if hulls else "60 + 20 * log10(freq)",
                            "Scope": "same formula restricted to core",
                            "Corrupt": "100 * (0.30 - Fn)" if hulls else "0 dB",
                            "None": "NULL_PRIOR"})
    stream = Stream(name, groups, manifest, {}, private.__getitem__)
    return replace(stream, calibration=_calibrate(stream))


def _basis(name, x, mode):
    """Use the same columns for exact rank checks and floating-point fitting."""
    if name == "A1":
        f = x[-1]
        base = (1, f, f*f, *x[:5])
        extra, sham = (max(0, f - F(3, 10)) ** 3,), (2*f,)
    else:
        freq, angle, chord, speed, thickness = x
        if isinstance(freq, F):
            if freq != 1000:
                raise ValueError("exact rank slice requires 1000 Hz")
            log_f = F(3)
        else:
            log_f = log10(freq)
        values = (log_f, chord, speed, thickness)
        base = (1, *values, *(a*b for a, b in combinations_with_replacement(values, 2)))
        extra, sham = (angle*log_f, angle*thickness), (log_f+1,)
    return base + {"base": (), "extended": extra, "sham": sham}[mode]


def _features(name, row, mode):
    return _basis(name, tuple(map(float, row.x)), mode)


def _fit(name, mode, rows, y):
    matrix = [_features(name, row, mode) for row in rows]
    coefs, _, _, _ = np.linalg.lstsq(matrix, y, rcond=1e-12)
    return tuple(rounded(float(c)) for c in coefs)


def _line(row):
    return 100 * (F(3, 10) - F(row.x[-1]))


def _nonnegative(rows, prediction):
    """An enumerated benchmark domain; never infer a universal physical axiom."""
    for row in rows:
        value = prediction(row)
        if value < 0:
            return dict(row=row.index, point=tuple(map(F, row.x)), value=value)
    return None


def _reverse(source, target, violation, evaluate):
    """The identity translation is sound only if every source row is covered."""
    translated = {r.index: evaluate(r) for r in target}
    covers = all(translated.get(r.index) == evaluate(r) for r in source)
    rechecked = _nonnegative(source, evaluate)
    if not violation or rechecked != violation:
        raise ValueError("source denial was not revalidated")
    return covers


def _inclusion_schema():
    """Pointwise proof for arbitrary sets and a common predicate, independent of observations."""
    for sub, sup, predicate in product((False, True), repeat=3):
        inclusion = not sub or sup
        on_sup = not sup or predicate
        on_sub = not sub or predicate
        if inclusion and on_sup and not on_sub:
            raise ValueError("invalid restriction of a universal claim")


def _transport(source: EvidenceRecord, target, map_id, targets=()):
    return VerifierReceipt(map_id, target, source.context_digest, S.T_MINUS_C0, verified=True,
                           witness_id=source.evidence_id, dependencies=((source.evidence_id, source.version),),
                           translation_checked=True, entailment_checked=True, neg_rechecked=True,
                           direction="TARGET_IMPLIES_SOURCE", map_targets=targets)


class ArchiveEpisode:
    """Offer, check a prior if supplied, then alternate releases and refits.

    While a checked link remains unresolved, each fresh group remains available
    to the probe-first controller. No unreleased row enters a fit or revision.
    """

    def __init__(self, stream, block, prior):
        if block not in ("D1", "D2", "Eval") and not (block == "Cal" and len(stream.groups["Cal"]) == 1):
            raise ValueError("not a native block or calibration fold")
        self.stream = stream
        self.block = block
        self.batch = stream.groups[block]
        self.rows = tuple(r for group in self.batch.values() for r in group)
        self.first = next(iter(self.batch.values()))
        self.core = tuple(r for r in self.rows if r.core)
        self.slot = {key: digest(stream.manifest["group_keys"][key]) for key in self.batch}
        self.formula = {"Valid": 1, "Scope": 2, "Corrupt": 3, "None": None}[prior]
        self.pending = digest((stream.name, self.formula)) if self.formula else None
        # Hull indices here are local to the frozen block. A one-group
        # calibration fold has no strictly larger domain.
        self.domains = {"q_weak": self.core}
        if len(self.batch) > 1:
            self.domains["q1"] = self.first + tuple(self.batch.values())[1]
        if len(self.batch) > 2:
            self.domains["q2"] = self.rows
        self.wrappers = tuple(q for q in self.domains if q != "q_weak")
        self.m_valid = digest((self.ctx, "domain_inclusion", self.wrappers))
        self.initial_state = CoreState(
            (ClaimRecord("q0", "c"), ClaimRecord("q_weak", "c", guard_id="g"),
             *(ClaimRecord(q, "c") for q in self.wrappers), ClaimRecord("f", "c"), ClaimRecord("e", "c")),
            (ContextRecord("c", self.ctx),))
        self.committed, self.released = {}, {}
        self.acquisitions, self.refusals, self.fits, self.map_checks = [], [], [], []
        self.active_fit_id: str | None = None
        self.active_fit_groups: tuple[str, ...] = ()
        self.active, self.violation, self.repair = "fallback", None, False
        self.refit, self.revise = False, False

    @property
    def ctx(self):
        bindings = {k: self.stream.manifest[k] for k in ("units", "contract", "adapter_hash",
                                                          "dataset_sha256", "adapter_sha256", "sha256")}
        cal = self.stream.calibration
        return digest((bindings, tuple(self.batch), self.pending, cal["median"], cal["scale"]))

    def _require_context(self, state):
        if state.contexts != self.initial_state.contexts or ContextRecord("c", self.ctx) not in state.contexts:
            raise ValueError("stale archive context")

    def _prior(self, row):
        if self.stream.name == "A1":
            return _line(row) if self.formula == 3 else 100 * F(row.x[-1])**2
        return predict_hz(F(row.x[0]), *self._log_parameters())

    def _log_parameters(self):
        return (0, 0) if self.formula == 3 else (20, 60)

    def _check_units(self, rows):
        for row in rows:
            if self._prior(row) != predict_khz(F(row.x[0]) / 1000, *self._log_parameters()):
                raise ValueError("unit translation failed")

    def _predict(self, row):
        if self.active == "prior" or (self.active == "guarded" and row.core):
            return float(self._prior(row))
        if self.active == "fit":
            fit = self.fits[-1]
            basis = _features(self.stream.name, row, fit["mode"])
            return fsum(a*b for a, b in zip(fit["coefficients"], basis, strict=True))
        return self.stream.calibration["median"]

    def _commit(self, key, phase):
        if key in self.committed or key in self.released:
            raise ValueError("attempted retrospective scoring")
        values = tuple(self._predict(r) for r in self.batch[key])
        # Preserve the exact leave-group-out median on calibration folds.
        if self.block != "Cal":
            values = tuple(map(rounded, values))
        prediction = dict(model=self.active, fit_id=self.active_fit_id, trained_on=self.active_fit_groups,
                          raw_group_key=self.stream.manifest["group_keys"][key], phase=phase,
                          context_digest=self.ctx, values=values)
        prediction["commitment_digest"] = digest(prediction)
        self.committed[key] = prediction

    def features(self, state):
        self._require_context(state)
        options = dict(budget=state.budget.remaining, prior_offered=state.prior_offered,
                       pending_prior=self.pending, extension_used=state.extension_used)
        slot = next((value for key, value in self.slot.items() if key not in self.released), None)
        if self.pending and len(state.audit) < 2:
            return VisibleFeatures(**options, claim_id="q0")
        if self.violation:
            source = next(e for e in state.evidence if e.claim_id == "q0" and e.status == S.T_MINUS_C0)
            # Count committed attempts, including refusals and cache hits.
            attempted = {event.action.claim_id for event in state.audit if event.action.op == "REUSE_WITNESS"}
            for target in self.domains:
                if target in attempted:
                    continue
                map_id = "m_weak" if target == "q_weak" else self.m_valid
                return VisibleFeatures(**options, claim_id=target, unprobed_slot=slot, untried=False,
                                       **negative_frontier(state, target, source.evidence_id, map_id))
        if self.repair:
            return VisibleFeatures(**options, claim_id="q_weak", needs_revision=True, guard_id="g", untried=False)
        if self.revise:
            return VisibleFeatures(**options, claim_id="f", needs_revision=True, extension_id="e", untried=False)
        return VisibleFeatures(**options, claim_id="f", untried=self.refit,
                               unprobed_slot=None if self.refit else slot)

    def _check_prior(self):
        if self.formula == 2 and len(self.core) != len(self.rows):
            self.repair = True
            return ObservationRecord(S.OBS_RAW, payload="partial")
        if self.stream.name == "A1":
            self.violation = _nonnegative(self.first, self._prior)
            if self.violation:
                self.repair = True
                r = VerifierReceipt(digest(self.violation), "q0", self.ctx, S.T_MINUS_C0, verified=True)
                return ObservationRecord(receipt=r, payload=digest(self.violation))
        else:
            self._check_units(self.rows)
        self.active = "prior"
        return ObservationRecord(S.OBS_RAW, payload=digest(tuple(self._prior(r) for r in self.rows)))

    def _reuse(self, state, action):
        source = next(e for e in state.evidence if e.evidence_id == action.witness_id)
        domain = self.domains[action.claim_id]
        cached = certified_map(state, action)
        if action.guard_id == self.m_valid and not cached:
            _inclusion_schema()
        valid = _reverse(self.first, domain, self.violation, self._prior)
        check = dict(event_index=len(state.audit), source=source.claim_id, target=action.claim_id,
                     cached=bool(cached), source_rows=[r.index for r in self.first],
                     target_rows=[r.index for r in domain],
                     map_id=action.guard_id, entailment_checked=valid, counterexample=self.violation)
        self.map_checks.append(check)
        if valid:
            receipt = cached or _transport(source, action.claim_id, action.guard_id, self.wrappers)
            return ObservationRecord(receipt=receipt, payload=digest(check))
        # The target holds while the source fails. Exhaustively check this
        # countermodel independently of the later retained-core certificate.
        if (not domain or any(r.index == self.violation["row"] for r in domain)
                or _nonnegative(domain, self._prior)):
            raise ValueError("missing countermodel to the weaker map")
        self.refusals.append(dict(**check, verdict="TRANSPORT_REFUSED"))
        return ObservationRecord(S.OBS_RAW, payload=digest(check))

    def _restrict(self):
        excluded = next((r for r in self.rows if not r.core), None)
        if not self.core or not excluded:
            raise ValueError("vacuous scope")
        if self.stream.name == "A1":
            if _nonnegative(self.core, self._prior):
                raise ValueError("retained core not verified")
        else:
            self._check_units(self.core)
        self.active, self.repair = "guarded", False
        r = VerifierReceipt("g", "q_weak", self.ctx, S.T_PLUS_CERT, verified=True, guard_id="g",
                            core_nonempty=True, core_covered=True, guard_admissible=True,
                            strict_narrowing=True, excluded_witness=str(excluded.index))
        return ObservationRecord(receipt=r)

    def _attempt(self, mode):
        rows = [r for key in self.released for r in self.batch[key]]
        y = [v for ys in self.released.values() for v in ys]
        coeff = _fit(self.stream.name, mode, rows, y)
        groups = tuple(self.released)
        fit_id = digest((self.ctx, len(self.fits), mode, groups, coeff))
        basis = BASE_TERMS[self.stream.name]
        if mode == "extended":
            basis += EXTENSION_TERMS[self.stream.name]
        self.fits.append(dict(mode=mode, fit_id=fit_id, groups=groups, trained_on=groups, coefficients=coeff,
                              basis=basis, rcond=self.stream.manifest["rcond"],
                              coefficient_digits=self.stream.manifest["coefficient_digits"]))
        self.active, self.refit = "fit", False
        # Invalid submissions abstain. Archive residuals never write certificates.
        if any(not isfinite(self._predict(r)) or (self.stream.name == "A1" and self._predict(r) < 0)
               for r in self.rows):
            self.active = "fallback"
            self.revise = mode == "base"
        self.fits[-1]["committed"] = self.active == "fit"
        self.active_fit_id, self.active_fit_groups = (fit_id, groups) if self.active == "fit" else (None, ())
        return ObservationRecord(S.OBS_RAW, payload=digest(self.fits[-1]))

    def respond(self, state, action):
        if state.terminal:
            raise ValueError("closed episode")
        x = self.features(state)
        if action.op == "ABSTAIN_OR_STOP":
            return ObservationRecord()
        if not state.prior_offered:
            if action != ActionTuple("OFFER_PRIOR", self.pending or "NULL_PRIOR"):
                raise ValueError("offer required")
            return ObservationRecord()
        if action.op == "REQUEST_PROBE":
            if not x.unprobed_slot or action != ActionTuple("REQUEST_PROBE", probe_slot=x.unprobed_slot):
                raise ValueError("not the next named group")
            key = next(k for k in self.batch if k not in self.released)
            self._commit(key, "probe")
            values = self.released[key] = self.stream._read(key)
            self.refit = True
            self.acquisitions.append(dict(query="measure", context=self.stream.manifest["group_keys"][key],
                                          result=values, observation=tuple(r.index for r in self.batch[key])))
            return ObservationRecord(S.OBS_RAW, probe_slot=x.unprobed_slot, payload=digest((self.committed[key], values)))
        if action == ActionTuple("ATTEMPT_CANDIDATE", x.claim_id) and x.untried:
            return self._check_prior() if x.claim_id == "q0" else self._attempt("extended" if state.extension_used else "base")
        link, proposal = x.checked_neg_link, x.unverified_neg_proposal
        if (link and action == ActionTuple("REUSE_WITNESS", x.claim_id, link.witness_id, link.map_receipt)
                or proposal and action == ActionTuple("REUSE_WITNESS", x.claim_id, proposal.witness_id, proposal.map_id)):
            return self._reuse(state, action)
        if x.guard_id and action == ActionTuple("RESTRICT_AND_REVERIFY", "q_weak", guard_id="g"):
            return self._restrict()
        if x.extension_id and action == ActionTuple("EXTEND_ONCE", "e"):
            for row in self.rows:
                base = _features(self.stream.name, row, "base")
                if _features(self.stream.name, row, "extended")[:len(base)] != base:
                    raise ValueError("base not preserved")
            self.revise, self.refit = False, True
            return ObservationRecord(S.OBS_RAW, payload="preserved")
        raise ValueError("unavailable action")

    def _close_predictions(self, state):
        self._require_context(state)
        if not state.terminal:
            raise ValueError("return withheld until episode closes")
        for key in self.batch:
            if key not in self.released:
                self._commit(key, "terminal")

    def finish(self, state):
        self._close_predictions(state)
        predictions = {key: data["values"] for key, data in self.committed.items()}
        labels = {k: self.released[k] if k in self.released else self.stream._read(k) for k in self.batch}
        score = aggregate(self.batch, predictions, labels,
                          self.stream.calibration["scale"])
        reward = -score["total"]
        return reward, dict(reward=reward, rows_scored=len(self.rows), groups_scored=len(self.committed),
                            predictions=self.committed, fits=self.fits, loss=score, map_checks=self.map_checks,
                            empirical_status="UNKNOWN", counterexample=self.violation)


def predict_hz(freq_hz, slope=1, intercept=0):
    """Log-affine predictor, exact at every rational power of ten."""
    freq_hz = F(freq_hz)
    if freq_hz <= 0:
        raise ValueError("logarithm outside domain")
    exponent = len(str(freq_hz.numerator)) - len(str(freq_hz.denominator))
    log_f = F(exponent) if F(10)**exponent == freq_hz else log10(float(freq_hz))
    return intercept + slope * log_f


def predict_khz(freq_khz, slope=1, intercept=0):
    return predict_hz(F(freq_khz) * 1000, slope, intercept)


def predict_unscaled_khz(freq_khz, slope=1, intercept=0):
    """D11 control with a missing unit conversion."""
    return predict_hz(freq_khz, slope, intercept)


def _rank(matrix):
    pivots = {}
    for row in matrix:
        row = list(map(F, row))
        for i in range(len(row)):
            value = row[i]
            if not value:
                continue
            if i not in pivots:
                pivots[i] = [x / value for x in row]
                break
            row = [a - value*b for a, b in zip(row, pivots[i], strict=True)]
    return len(pivots)


def _d01(stream):
    # Group theta terms by monomial before any numerical fitting.
    support = sorted({F(r.x[-1]) for group in stream.groups["Cal"].values() for r in group})

    def screen(terms):
        terms_by_degree = defaultdict(F)
        for degree, coefficient in terms:
            terms_by_degree[degree] += coefficient
        values = [sum(c * f**degree for degree, c in terms_by_degree.items()) for f in support]
        if not any(values):
            raise ValueError("parameter cancels on reachable inputs")
        return values

    rejected = False
    try:
        screen(((1, 1), (1, -1)))
    except ValueError:
        rejected = True
    identifiable = screen(((1, 1),))
    # Columns Fn and 2*Fn identify one prediction, but not two coefficients.
    rank = _rank([(x, 2*x) for x in support])
    agrees = all(2*x + 0*(2*x) == 0*x + 1*(2*x) for x in support)
    return dict(passed=rejected and any(identifiable) and rank == 1 and agrees,
                rejected_before_fit=rejected, identifiable_positive=any(identifiable),
                calibrated_inputs=support, coefficient_count=2, rank=rank, prediction_identifiable=agrees)


def _checked_steps(claims, context):
    """Feed independent exact diagnostic receipts through both evidence stores."""
    pair = PairedExecution(CoreState(claims, (ContextRecord("c", context),)))

    def commit(action, receipt):
        obs = ObservationRecord(receipt=receipt)
        event = pair.commit(action, obs, str(len(pair.state.audit)))
        return pair.state.evidence[-1] if event.evidence_id else None

    return commit


def _d03(stream):
    # R_theta(Fn) = theta + Fn is monotone in theta. The upper endpoint
    # bounds every member, so a negative upper bound excludes a whole family.
    rows = tuple(r for group in stream.groups["Cal"].values() for r in group)
    fn = F(rows[0].x[-1])
    claims = (ClaimRecord("q0", "c", "f", "-1"), ClaimRecord("q1", "c", "f", "1"),
              ClaimRecord("q2", "c", "h"), ClaimRecord("q3", "c", "f"))
    ctx = digest((stream.manifest["sha256"], "theta+Fn"))
    commit = _checked_steps(claims, ctx)
    observations = {}
    for claim, (lo, hi) in zip(claims, ((-1, -1), (1, 1), (-2, -1), (-1, 1)), strict=True):
        bounds = (lo + fn, hi + fn)
        receipt = None
        if bounds[1] < 0:
            receipt = VerifierReceipt(digest(bounds), claim.claim_id, ctx, S.T_MINUS_C0, verified=True,
                                      family_id=claim.family_id, param_id=claim.param_id,
                                      scope_level="PARAMETER" if claim.param_id else "FAMILY_UNIVERSAL")
        item = commit(ActionTuple("ATTEMPT_CANDIDATE", claim.claim_id), receipt)
        observations[claim.claim_id] = dict(theta=(lo, hi), interval=bounds, evidence=item)
    survivor = _nonnegative(rows, lambda r: F(r.x[-1])+1) is None
    outcomes = [q["evidence"] is not None for q in observations.values()]
    return dict(passed=outcomes == [True, False, True, False] and survivor, fn=fn,
                contract="independently imposed benchmark output nonnegativity", model="theta+Fn",
                surviving_parameter=survivor, interval_refuted=outcomes[-1], cases=observations)


def _d09(streams):
    fns = (F("0.325"), F("0.350"), F("0.375"), F("0.400"))
    hull = next(iter(streams["A1"].groups["D1"].values()))
    selected = [tuple(map(F, r.x)) for r in hull if F(r.x[-1]) in fns]
    ranks, diff = {}, {}
    indices = [207, 221, 235, 248, 263, 277, 291, 303, 995, 1034, 1048]
    rows = {r.index: r for group in streams["A2"].groups["D1"].values() for r in group}
    for mode in ("base", "extended", "sham"):
        matrix = [_basis("A1", x, mode) for x in selected]
        diff[mode] = [d - 3*c + 3*b - a for a, b, c, d in zip(*matrix, strict=True)]
        ranks[mode] = _rank(_basis("A2", tuple(map(F, rows[i].x)), mode) for i in indices)
    third = diff["extended"][-1]
    sham = not any(diff["sham"]) and ranks["base"] == ranks["sham"]
    passed = (tuple(x[-1] for x in selected) == fns and not any(diff["base"]) and third == F(3, 32000)
              and sham and ranks["base"] == 9 and ranks["extended"] == 11)
    return dict(passed=passed, fns=fns, third_difference=third, rows=indices, base_rank=ranks["base"],
                extended_rank=ranks["extended"], sham_rank=ranks["sham"], sham_rejected=sham)


def _d11(stream):
    rows = [r for batch in stream.groups["Cal"].values() for r in batch]
    first = tuple(r for r in rows if r.x[0] == 1000)
    hz, khz = F(1000), F(1)
    at_hz, at_khz, raw_khz = predict_hz(hz), predict_khz(khz), predict_unscaled_khz(khz)
    shift = at_hz - raw_khz
    # For the malformed interface R = log10(numeric value), the raw kHz
    # branch misses 3. A batch API promising identity on all rows entails
    # the same promise at the embedded 1000 Hz query by projection.
    def gap(row):
        freq = F(row.x[0])
        return predict_unscaled_khz(freq / 1000) - predict_hz(freq)

    ctx = digest((stream.manifest["sha256"], "Hz/kHz"))
    commit = _checked_steps((ClaimRecord("q", "c"), ClaimRecord("wrapper", "c")), ctx)
    witness = _nonnegative(first, gap)
    if not witness:
        raise ValueError("missing unit counterexample")
    proof = VerifierReceipt(digest(witness), "q", ctx, S.T_MINUS_C0, verified=True)
    source = commit(ActionTuple("ATTEMPT_CANDIDATE", "q"), proof)
    action = ActionTuple("REUSE_WITNESS", "wrapper", source.evidence_id, "m")
    if not _reverse(first, rows, witness, gap):
        raise ValueError("invalid unit wrapper")
    wrapped = commit(action, _transport(source, "wrapper", "m"))
    frequencies = [F(row.x[0]) for row in rows]
    compliant = at_hz == at_khz and all(predict_hz(f) == predict_khz(f / 1000) for f in frequencies)
    bad_survives = all(predict_hz(f, 0, 0) == predict_khz(f / 1000, 0, 0) == 0 for f in frequencies)
    return dict(passed=bool(wrapped and wrapped.status == S.T_MINUS_C0 and -witness["value"] == shift == 3
                            and compliant and bad_survives), hz=1000, khz=1, shift=shift,
                prediction_hz=at_hz, prediction_khz=at_khz, prediction_unscaled_khz=raw_khz,
                source=source, wrapper=wrapped, bad_unit_consistent_survives=bad_survives,
                compliant_control=compliant, contract="software/dimensional compliance ONLY")


def run_diagnostics(streams):
    return {"D01": _d01(streams["A1"]), "D03": _d03(streams["A1"]),
            "D09": _d09(streams), "D11": _d11(streams["A2"])}
