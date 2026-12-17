"""Prospective, offline decisions on the matched OKane development worlds.

The three continuations in the bank are *parallel* forks. A pulse is a
sacrificial matched-twin experiment. It cannot change a signed Y0 decision
or be spliced onto either charge trajectory. The transfer target is an
untouched replica started from the common fork after the pilot is read.

R0/R1 are in-dictionary recovery checks on the forward solver nodes, not
independent validation data. Inference uses observables of those nodes,
never a lookup by trajectory id, regime, grid, termination time or label.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import v2_comparators as arms
from .v2_boundaries import adaptive_vs_fixed, boundary2_evsi, predict_boundary1
from .v2_protocol import (
    ActionDecision,
    ChronologicalChannel,
    ChronologicalProbeEvent,
    ExplanationReport,
    PredictiveCommitment,
    TransferPlan,
    V2Verdict,
    action_loss,
    decide_from_uncertainty_set,
    interval_coverage,
    paired_cluster_bootstrap,
)
from .v2_pybamm_bank import (
    CONTINUATIONS,
    FREQUENCIES_HZ,
    KAPPAS,
    PULSE_TIMES_S,
    REGIMES,
    build_or_load_pybamm_v2_dev_bank,
    summarize_pybamm_v2_bank,
)

ARMS = (*arms.CAMPAIGN, arms.TemplateBaselineV2, arms.DeterministicGrammarSearchV2)
BASELINES = (
    arms.IndependentJointBayesV2,
    arms.TemplateBaselineV2,
    arms.DeterministicGrammarSearchV2,
    arms.OptimalFixedDesignV2,
    arms.HegelDQDetV2,
)
FULL, HORIZ, VERT, NEITHER = (a.__name__ for a in arms.FACTORIAL)
JOINT, FIXED = arms.IndependentJointBayesV2.__name__, arms.OptimalFixedDesignV2.__name__
MYOPIC, REFERENCE = arms.MyopicJointV2.__name__, arms.ReferenceFirstV2.__name__
RATIOS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
HF, LF, REF, PULSE = "hf_eis", "lf_eis", "reference_standard", CONTINUATIONS[2]
NOMINAL, DERATED = CONTINUATIONS[:2]
UNIT = 24.0  # menu units per decision loss
PRICES = {HF: 1.0, LF: 1.0, PULSE: 3.0}
CLOSED = (*(f"k{k:g}" for k in KAPPAS), "sei_only", "reversible", "irreversible")
# Shared reference coordinates (series ohm, henry, sensor offset K).
FIXTURES = np.array(
    [(r, 0.35e-6 if r else 0, t) for r, t in product((0.0, 0.006, 0.018), (0.0, -6.0, 6.0))]
)
OMEGA = 2 * np.pi * np.array(FREQUENCIES_HZ)


def _fixture(r):
    return r["R_fix_ohm"], r["L_fix_H"], r["sensor_bias_K"]


def _grid(r):
    return r["temperature_k"], r["initial_soc"], r["rate_c"]


def build_twin_campaigns(bank):
    """Two different starting SOCs per session, one common instrument.

    Grouping is evaluator-only. Retain the voltage-limited endpoints. A
    failed solver must not silently reduce the eligible population.
    """
    sessions = defaultdict(list)
    for row in bank["trajectories"]:
        if row["status"] == "failed":
            raise ValueError("Missing physical outcome")
        key = (
            row["regime"],
            row["model"],
            _fixture(row),
            row["series_units"],
            row["temperature_k"],
            row["rate_c"],
        )
        sessions[key].append(row)
    return tuple(tuple(group) for group in sessions.values())


class _Session:
    """Evaluator-side clock and meter. Only purchased values leave this object.

    Stagger conditioning so all forks have a common time origin. HF, LF
    and reference are zero-duration linearisations at the diagnostic fork.
    A batch of pilots starts simultaneously, before any pilot can be read.
    """

    def __init__(self, rows, rho, channel=None, expired=False):
        if not rows or not math.isfinite(rho) or rho < 0:
            raise ValueError("Invalid campaign or reference tariff")
        if len(set(map(_fixture, rows))) != 1:
            raise ValueError("A standard cannot span different instrument sessions")
        if any(not r["acquisition_time"] < r["availability_time"] for r in rows):
            raise ValueError("Invalid fork availability")
        self.rows = rows
        self.ids = tuple(range(len(rows)))
        self.channel = channel or ChronologicalChannel()
        self.rho = rho
        self.start = max(r["acquisition_time"] for r in rows)
        self.time = max(r["availability_time"] for r in rows)
        self.fork = self.time
        self.expiry = self.start if expired else self.time + 1200.0
        self.parent = "/".join(r["pre_decision_state_hash"] for r in rows)

    def _log(self, probe, i, value, start, available, price):
        shared = probe == REF
        receipt = ChronologicalProbeEvent(
            probe,
            () if shared else (i,),
            start,
            available,
            {"acquisition": price},
            REF if shared else f"{probe}/{i}",
            self.ids if shared else (),
            self.expiry if shared else self.start + 1201,
            self.parent if shared else self.rows[i]["pre_decision_state_hash"],
            self.start + 1201,
        )
        self.channel.log(receipt, value)
        return receipt.evidence_id

    def screen(self, *, resolution=None):
        for i, r in enumerate(self.rows):
            y = r["observations"]
            z = np.asarray(y["z_ohm"][4:])
            if resolution is not None:
                z = np.round(z / resolution) * resolution
            # Reproducible bounded thermometry error, independent of mechanism.
            temp = y["temperature_k"] + (0.025 if i % 2 else -0.025)
            self._log(HF, i, (z, temp), self.start, self.time, PRICES[HF])
        return [self.channel.read(f"{HF}/{i}", self.time, i) for i in self.ids]

    def reference(self):
        if self.time != self.fork:
            raise ValueError("Cannot backdate a reference to the diagnostic fork")
        self._log(REF, None, _fixture(self.rows[0]), self.time, self.time, self.rho)
        # Check the entire scope, then give the fitter *one* observation.
        return [
            self.channel.read(REF, self.time, i, parent_state_hash=self.parent)
            for i in self.ids
        ][0]

    def local(self, probe, indices):
        if self.time != self.fork:
            raise ValueError("Cannot backdate a measurement to the diagnostic fork")
        if probe not in (LF, PULSE):
            raise ValueError("Unlogged or inadmissible intervention")
        end = self.time
        for i in indices:
            r = self.rows[i]
            if probe == LF:
                start = available = self.time
                value = np.asarray(r["observations"]["z_ohm"][:4])
            else:
                branch = r["continuations"][PULSE]
                if not r["availability_time"] < branch["start_time"] < branch[
                    "excitation_end"
                ] < branch["availability_time"] or any(
                    r[k] != branch[k]
                    for k in ("physical_state_hash", "pre_decision_state_hash")
                ):
                    raise ValueError("Backdated or mismatched prospective pulse")
                # Preserve the bank's strict next-representable-instant dispatch.
                start = math.nextafter(self.fork, math.inf)
                available = start + (branch["availability_time"] - branch["start_time"])
                value = np.asarray(branch["observed_voltage_v"])
            self._log(probe, i, value, start, available, PRICES[probe])
            end = max(end, available)
        self.time = end
        return {
            i: self.channel.read(
                f"{probe}/{i}",
                end,
                i,
                parent_state_hash=self.rows[i]["pre_decision_state_hash"],
            )
            for i in indices
        }


@dataclass(frozen=True)
class TwinVerdict:
    immediate: V2Verdict
    continuation: V2Verdict
    derated_clearance: tuple[ActionDecision, ...]

    @property
    def choices(self):
        def select(a, b):
            if a.decision == "reject":
                return {"accept": DERATED, "reject": "hold", "defer": "defer"}[b.decision]
            return NOMINAL if a.decision == "accept" else "defer"

        return tuple(map(select, self.continuation.actions, self.derated_clearance))


@dataclass(frozen=True)
class Calibration:
    models: tuple
    kappa: np.ndarray
    observations: np.ndarray
    margins: np.ndarray
    segments: np.ndarray
    blends: np.ndarray


def _features(z, temp, pulse):
    return np.r_[np.asarray(z).ravel(), temp, pulse]


def _slack(row):
    return (25 - row["c_Li_end"]) / 25, (0.047 - row["R_0p1Hz_ohm"]) / 0.047


def calibrate_twin_v2(bank):
    """Construct the common forward library, retaining no oracle metadata."""
    rows = [r for r in bank["physical_runs"] if r["model"] in CLOSED]
    nodes = {(r["model"], _grid(r)): i for i, r in enumerate(rows)}
    x = [_features(r["z_ohm"], r["relaxed_T_K"], r["pulse_voltage_v"]) for r in rows]
    y = [
        [_slack(s) for s in (r, r["continuations"][NOMINAL], r["continuations"][DERATED])]
        for r in rows
    ]

    # Bounded continuous log-kinetics. Extra typed grammar productions mix
    # two plating laws at a common operating point, never two distinct grids.
    def edges(pairs):
        return np.array(
            [
                (nodes[a, g], nodes[b, g])
                for a, b in pairs
                for g in sorted(set(map(_grid, rows)))
            ],
            dtype=int,
        ).T

    return Calibration(
        tuple(r["model"] for r in rows),
        np.array([r["kappa"] for r in rows]),
        np.array(x),
        np.array(y),
        edges(zip(CLOSED[: len(KAPPAS) - 1], CLOSED[1 : len(KAPPAS)])),
        edges(product(("k1", "reversible"), ("sei_only", "irreversible"))),
    )


# Normalized residuals in the order LF, HF, temperature, prospective pulse.
_SD = np.r_[np.full(14, 2e-6), 0.05, np.full(14, 1e-5)]


def _instrument(f):
    r, l, t = f
    pulse = np.zeros(14)
    pulse[: len(PULSE_TIMES_S)] = -0.25 * r
    return _features(np.column_stack((np.full(7, r), OMEGA * l)), t, pulse)


_OFFSETS = np.array([_instrument(f) for f in FIXTURES])


def _readings(screen, lf, pulse):
    data = np.zeros((len(screen), len(_SD)))
    mask = np.zeros_like(data, dtype=bool)
    for i, (z, t) in enumerate(screen):
        data[i, 8:15] = np.r_[z.ravel(), t]
        mask[i, 8:15] = True
        if i in lf:
            data[i, :8] = lf[i].ravel()
            mask[i, :8] = True
        if i in pulse:
            data[i, 15:] = pulse[i]
            mask[i, 15:] = True
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite twin reading")
    return data, mask


def _joint(c, data, mask, standard, *, planning=False):
    """One fixture prior, one standard likelihood, sibling-local mechanisms.

    Midpoint quadrature augments the physical nodes on each log-k segment.
    A heavy tailed discrepancy state competes with every closed model.
    """
    a, b = c.segments
    nodes = np.vstack((c.observations, (c.observations[a] + c.observations[b]) / 2))
    delta = (data[:, None, None, :] - _OFFSETS[None, :, None, :] - nodes) * (mask / _SD)[
        :, None, None, :
    ]
    d2 = np.einsum("...i,...i->...", delta, delta)
    unknown = -24 - 3 * np.log1p(d2.min(axis=2) / 100)
    ll = np.concatenate((-0.5 * d2, unknown[..., None]), axis=2)
    prior = np.log(np.r_[np.full(len(nodes), 0.98 / len(nodes)), 0.02])
    ref = np.zeros(len(FIXTURES))
    if standard is not None:
        ref = -0.5 * np.sum(((FIXTURES - standard) / [1e-5, 1e-9, 0.05]) ** 2, axis=1)
    args = np.full(len(ref), -math.log(len(ref))), ref, prior, ll
    if planning:
        # Integrate the common instrument before pricing the standard.
        fixture, mass = arms._posterior_weights(*args)
        margins = np.concatenate((c.margins, (c.margins[a] + c.margins[b]) / 2))
        failed = np.r_[margins[:, 0].min(axis=1) < 0, 0.5]
        return arms.reference_risks(fixture, mass @ failed, np.eye(len(ref)))
    fixture, posterior = arms.IndependentJointBayesV2.posterior(*args)
    return FIXTURES[fixture.argmax()], posterior


@dataclass(frozen=True)
class _Fit:
    family: str
    kappa: float
    adequate: bool
    ambiguous: bool
    bounds: np.ndarray
    probability: np.ndarray


def _fit(c, residual, policy, weights=None):
    """Profile discrepancy on the allowed model set, or marginalize Bayes mass."""
    d2 = np.einsum("ij,ij->i", residual, residual)
    y, names, kappa = c.margins, list(c.models), c.kappa
    if not policy.horizontal:
        # Independently reject the nominal law. No horizontal rescue is
        # attempted even if a different member of the dictionary fits.
        d2[np.array(names) != "k1"] = np.inf
    else:
        a, b = c.segments
        if policy.strategy == "grammar":
            a, b = np.hstack((c.segments, c.blends))
        basis = residual[a] - residual[b]
        length = np.einsum("ij,ij->i", basis, basis)
        alpha = (
            np.full(len(a), 0.5)
            if weights is not None
            else np.clip(
                np.einsum("ij,ij->i", residual[a], basis) / np.maximum(length, 1e-30), 0, 1
            )
        )
        error = residual[a] - alpha[:, None] * basis
        d2 = np.r_[d2, np.einsum("ij,ij->i", error, error)]
        y = np.concatenate((y, y[a] + alpha[:, None, None] * (y[b] - y[a])))
        kappa = np.r_[kappa, np.exp((1 - alpha) * np.log(kappa[a]) + alpha * np.log(kappa[b]))]
        names.extend(["partially reversible"] * c.segments.shape[1])
        names.extend(["plating mixture"] * (len(a) - c.segments.shape[1]))
    best = int(np.argmin(d2) if weights is None else weights[:-1].argmax())
    adequate = bool(d2[best] <= 36 if weights is None else weights[-1] < 0.5)
    if weights is None:
        supported = d2 <= d2.min() + 4
        mass = supported / supported.sum()
    else:
        mass = weights[:-1] / max(float(weights[:-1].sum()), 1e-300)
        supported = mass >= mass.max() * 0.01
    if not adequate:
        supported = np.ones(len(y), dtype=bool)
    active = y[supported]
    p = mass @ (y.min(axis=2) < 0) if adequate else np.full(3, 0.5)
    families = {
        "partially reversible" if name.startswith("k") else name
        for name, use in zip(names, supported, strict=True)
        if use
    }
    name = names[best]
    if name.startswith("k"):
        name = "partially reversible"
    return _Fit(
        name,
        float(kappa[best]),
        adequate,
        len(families) > 1,
        np.stack((active.min(axis=0), active.max(axis=0))),
        np.clip(p, 0, 1),
    )


def _infer(policy, c, screen, lf, pulse, standard, when, remaining, stage):
    data, mask = _readings(screen, lf, pulse)
    posterior = None
    if policy.strategy in ("joint", "myopic", "reference", "fixed"):
        f, posterior = _joint(c, data, mask, standard)
    elif standard is not None and policy.vertical:
        f = np.array(standard)
    else:
        f = FIXTURES[0]
    offset = _instrument(f)
    fixture = dict(zip(("R_ohm", "L_H", "bias_K"), map(float, f), strict=True))
    actions, explanations, predictions, affected, fallback = [], [], [], [], []
    premises = set()
    for i, raw in enumerate(data):
        residual = (raw - offset - c.observations) * (mask[i] / _SD)
        fit = _fit(c, residual, policy, None if posterior is None else posterior[i])
        # A failed impedance model cannot vindicate itself by simply
        # adding residuals. Independently check the new voltage waveform
        # against the pre-existing templates. Require agreement of all
        # compatible ones for action, retain the mechanism abstention.
        bounds = fit.bounds
        verified = False
        if i in pulse and not fit.adequate and policy.horizontal:
            errors = residual[:, 15:]
            if policy.strategy == "template":
                # Remove a constant voltmeter offset, preserving the step.
                errors = errors - errors.mean(axis=1, keepdims=True)
            keep = (np.max(abs(errors), axis=1) <= 3) & (abs(residual[:, 14]) <= 3)
            if keep.any():
                verified = True
                accepted = c.margins[keep]
                bounds = np.stack((accepted.min(axis=0), accepted.max(axis=0)))
        # The ungrounded scaling orbit lies entirely below the single-cell
        # support. This screen uses no evaluator flag or topology label.
        gauge = raw[12] < c.observations[:, 12].min() * 0.8
        adequate = fit.adequate and not gauge
        unknown = not adequate or fit.ambiguous
        change = set()
        if verified:
            change.add("prospective waveform")
        if policy.vertical and np.any(f):
            change.add(REF if standard is not None else "inferred instrument")
        if (
            policy.horizontal
            and adequate
            and (fit.family != "partially reversible" or not math.isclose(fit.kappa, 1))
        ):
            change.add("kinetic fit")
        if change and not gauge:
            affected.append(i)
            premises.update(change)
        family = "scale_gauge" if gauge else "unresolved" if unknown else fit.family
        kinetic = {"kappa": (fit.kappa, fit.kappa)} if family == "partially reversible" else {}
        explanations.append(
            ExplanationReport(family, kinetic, fixture.copy(), adequate, unknown)
        )

        def decide(j):
            if gauge:
                return ActionDecision("defer", 0.5, (-1, 1), when, True)
            lo, hi = map(float, bounds[:, j].min(axis=1))
            p = float(fit.probability[j])
            if verified:
                p = float(np.mean(accepted[:, j].min(axis=1) < 0))
            # An LF resistance violation alone suffices for rejection.
            # With no ground, allow every series correction in the menu.
            if not adequate and not verified:
                lo, hi, p = -1.0, 1.0, 0.5
                if not j and i in lf:
                    upper = (
                        standard[0]
                        if standard is not None and policy.vertical
                        else max(FIXTURES[:, 0])
                    )
                    if abs(raw[13]) < 0.001:
                        upper = 0.0  # all nonzero fixtures have a measurable inductance
                    hi = min(hi, (0.047 - lf[i][1, 0] + upper) / 0.047)
                    if hi < 0:
                        lo, p = min(lo, hi), 1.0
            return decide_from_uncertainty_set(float(lo), float(hi), p, when)

        actions.append(decide(stage))
        if stage:
            fallback.append(decide(2))
        for j, target in enumerate(CONTINUATIONS[:2], 1):
            intervals = {
                label: tuple(float(v) for v in bounds[:, j, col] * scale + [-tol, tol])
                for col, (label, scale, tol) in enumerate(
                    (("active_Li_slack", 25, 0.1), ("resistance_slack", 0.047, 1e-5))
                )
            }
            predictions.append(
                PredictiveCommitment(
                    f"{target}/{i}",
                    intervals,
                    "outside signed interval or missing",
                    "zero fixture and kappa=1 restore the nominal DFN",
                )
            )
    plan = TransferPlan(
        tuple(affected),
        tuple(i for i in range(len(screen)) if i not in affected),
        {i: actions[i].decision for i in affected},
        tuple(sorted(premises)),
        max(0.0, remaining) if affected else 0.0,
    )
    return (tuple(actions), tuple(explanations), tuple(predictions), plan), tuple(fallback)


def evaluate_twin_campaign(
    policy, rows, calibration, *, rho=2.0, expired=False, channel=None, fixed_design=None
):
    """Execute the two decisions without opening either charge branch.

    fixed_design is a pre-screen tuple (standard, LF, pilot). It also
    permits a common-transcript factorial replay. Prices are in menu units.
    """
    session = _Session(rows, rho, channel, expired)
    screen = session.screen()
    c = calibration
    design = fixed_design
    if policy.strategy == "fixed" and design is None:
        design = (False, True, False)
    work = []
    for z, t in screen:
        alarm = abs(z[-1, 1]) > 0.001 or np.min(abs(t - c.observations[:, 14])) > 0.25
        work.append(PRICES[PULSE] if alarm else 0.0)
    if design is not None:
        buy = design[0] and not expired
    elif policy.strategy in ("joint", "myopic"):
        local, via = _joint(c, *_readings(screen, {}, {}), None, planning=True)
        buy = policy.rollout(
            list(zip(work, UNIT * local, strict=True)),
            list(zip([0] * len(work), UNIT * via, strict=True)),
            rho,
            expired=expired,
        ).buy_reference
    else:
        buy = (
            policy.vertical
            and policy.rollout(work, [0] * len(work), rho, expired=expired).buy_reference
        )
    standard = session.reference() if buy else None
    if design is not None:
        lows = session.ids if design[1] else ()
    else:
        # Pay LF when different kinetic laws survive screening.
        lows = []
        for i, (z, t) in enumerate(screen):
            dist = np.linalg.norm(c.observations[:, 8:14] - z.ravel(), axis=1)
            if z[-1, 0] >= 0.8 * c.observations[:, 12].min() and (
                work[i] or np.sum(dist < 12e-6) != 1
            ):
                lows.append(i)
    lf = session.local(LF, lows)

    def verdict(pulse, stage):
        objects, fallback = _infer(
            policy,
            c,
            screen,
            lf,
            pulse,
            standard,
            session.time,
            session.expiry - session.time,
            stage,
        )
        return V2Verdict(*objects, session.channel.cost_breakdown), fallback

    current, _ = verdict({}, 0)
    if design is not None:
        pilots = session.ids if design[2] else ()
    else:
        pilots = [
            i
            for i, e in enumerate(current.explanations)
            if e.family != "scale_gauge"
            and (
                (work[i] and not buy)
                or not e.structural_adequate
                or (e.abstained and policy.strategy in ("template", "grammar"))
            )
        ]
    pulse = session.local(PULSE, pilots)
    return TwinVerdict(current, *verdict(pulse, 1))


def _score(rows, result):
    """Only here may the evaluator open nominal and derated outcomes."""
    current, next_step = result.immediate, result.continuation
    counts = Counter(scheduled=len(rows), cost=next_step.cost_breakdown["acquisition"])
    for i, r in enumerate(rows):
        a, b = current.actions[i], next_step.actions[i]
        if r["target"] is None:
            counts["mandatory_abstentions"] += int(a.decision == b.decision == "defer")
            continue
        counts["eligible"] += 1
        for prefix, act, y in (("", a, r["Y0"]), ("continuation_", b, r[NOMINAL + "_Y"])):
            loss = action_loss(act, y)
            counts[prefix + "loss"] += loss
            counts[prefix + "correct"] += int(loss == 0)
            counts[prefix + "deferred"] += int(act.decision == "defer")
            counts[prefix + "serious"] += int(act.decision == "accept" and not y)
            counts[prefix + "false_reject"] += int(act.decision == "reject" and y)
        choice = result.choices[i]
        intended = NOMINAL if r[NOMINAL + "_Y"] else DERATED if r[DERATED + "_Y"] else "hold"
        counts["choice_correct"] += int(choice == intended)
        counts["choice_" + choice] += 1
        counts["unsafe_derated_fallbacks"] += int(choice == DERATED and not r[DERATED + "_Y"])
        e = current.explanations[i]
        counts["explanation_abstentions"] += int(e.abstained)
        counts["decoupled"] += int(e.abstained and a.decision != "defer")
        for j, key in enumerate(CONTINUATIONS[:2]):
            branch = r["continuations"][key]
            counts["interval_hits"] += interval_coverage(
                next_step.commitments[2 * i + j],
                {
                    "active_Li_slack": 25 - branch["c_Li_end"],
                    "resistance_slack": 0.047 - branch["R_0p1Hz_ohm"],
                },
            )
    counts["objective"] = counts["loss"] + counts["continuation_loss"] + counts["cost"] / UNIT
    return counts


# Boundary 1 is a closed-law metrology experiment. Only the k1 matched
# worlds at the two warm temperatures are used. In this range both endpoint
# signs agree across rates within each SOC class. The screened statistic is
# Re Z(100 Hz), with 1 micro-ohm tolerance. An inductive lead raises its
# ungrounded calibration uncertainty to 20 micro-ohm. An independent local
# resolution uses Im Z(10 Hz), insensitive to series R. These are explicit
# instrument assumptions, not estimated noise parameters of PyBaMM.
_PANEL_ARMS = (
    arms.HegelDQDetV2,
    arms.IndependentJointBayesV2,
    arms.MyopicJointV2,
    arms.ReferenceFirstV2,
    arms.OptimalFixedDesignV2,
)


def _panel_support(policy, c, screen, reference=None, lf=None):
    nominal = np.array(c.models) == "k1"
    x = c.observations[nominal]
    y = c.margins[nominal, 0].min(axis=1)
    # Two possible cable ranges, clean or inductive. A standard fixes the
    # shared offset. The uncalibrated range has a flat discrepancy band.
    ll = np.zeros((len(screen), 2, len(x)))
    for i, (z, t) in enumerate(screen):
        for b, (r, l) in enumerate(((0.0, 0.0), (0.006, 0.35e-6))):
            if lf is not None and i in lf:
                error = abs(lf[i][3, 1] - OMEGA[3] * l - x[:, 7])
                tol = 1e-5
            else:
                error = abs(z[0, 0] - r - x[:, 8])
                tol = 2e-5 if b and reference is None else 1e-6
            valid = (
                (error <= tol)
                & (abs(x[:, 14] - t) < 0.1)
                & (abs(z[-1, 1] - l * OMEGA[-1]) < 0.001)
            )
            ll[i, b] = np.where(valid, 0.0, -np.inf)
    ref = np.zeros(2)
    if reference is not None:
        ref = np.where(np.isclose([0.0, 0.006], reference[0]), 0.0, -np.inf)
    if policy.strategy == "hegel":
        feasible = np.isfinite(ll + ref[None, :, None]).any(axis=1)
        if not feasible.any(axis=1).all():
            raise ValueError("Outside closed panel calibration")
        return [float(np.mean(y[keep] < 0)) for keep in feasible]
    _, posterior = arms.IndependentJointBayesV2.posterior(
        np.log([0.5, 0.5]), ref, np.full(len(y), -math.log(len(y))), ll
    )
    return np.clip(posterior @ (y < 0), 0, 1).tolist()


def _panel(policy, rows, c, rho, *, fixed=None):
    meter = _Session(rows, rho)
    screen = meter.screen()
    probs = _panel_support(policy, c, screen)
    # Compare stopping, local resolution and one shared calibration.
    risks = [min(0.25, p, 1 - p) * UNIT for p in probs]
    local = [min(PRICES[LF], v) if v > 1e-10 else 0.0 for v in risks]
    buy = policy.rollout(local, [0] * len(rows), rho).buy_reference if fixed is None else fixed
    standard = meter.reference() if buy else None
    lows = [] if buy else [i for i, v in enumerate(risks) if v > PRICES[LF]]
    lf = meter.local(LF, lows)
    post = _panel_support(policy, c, screen, standard, lf)
    decisions = [decide_from_uncertainty_set(-1, 1, p, meter.time, bayes=True) for p in post]
    risk = sum(action_loss(a, r["Y0"]) for a, r in zip(decisions, rows, strict=True))
    cost = meter.channel.cost_breakdown["acquisition"]
    return dict(
        buy=buy,
        local_probes=len(lows),
        cost=cost,
        risk=risk,
        objective=cost + UNIT * risk,
        deltas=local,
    )


def run_boundary1_sweep(bank, calibration=None):
    """Reoptimize the pre-screen shared decision, then reprice its frozen alternative."""
    c = calibration or calibrate_twin_v2(bank)
    worlds = {
        (_grid(r), r["R_fix_ohm"]): r
        for r in bank["trajectories"]
        if r["regime"] == REGIMES[4] and r["model"] == "k1" and r["temperature_k"] > 290
    }
    grids = sorted({g for g, _ in worlds}, key=lambda g: (g[2], g[1], g[0]))
    rows = []
    for k in (1, 2, 4, 8):
        # No root occurs twice within a given tariff/size comparison.
        groups = [grids[i : i + k] for i in range(0, len(grids) - k + 1, k)]
        panels = [[worlds[g, r] for g in group] for group in groups for r in (0.0, 0.006)]
        # Fix before observing which of the equally likely session types
        # occurred. Both designs retain identical local fallback rights.
        screens = [
            _panel(arms.OptimalFixedDesignV2(), p, c, 0, fixed=False)["deltas"] for p in panels
        ]

        def optimal(price):
            return sum(map(sum, screens)) > price * len(screens)

        frozen = optimal(RATIOS[0])
        for rho in RATIOS:
            fixed = optimal(rho)
            records = []
            for panel, deltas in zip(panels, screens, strict=True):
                results = {
                    cls.__name__: _panel(
                        cls(),
                        panel,
                        c,
                        rho,
                        fixed=fixed if cls is arms.OptimalFixedDesignV2 else None,
                    )
                    for cls in _PANEL_ARMS
                }
                predicted = predict_boundary1(deltas, rho)
                ref = results[FULL]
                error = max(
                    abs(
                        results[MYOPIC]["objective"]
                        - ref["objective"]
                        - predicted["saving_vs_myopic"]
                    ),
                    abs(
                        results[REFERENCE]["objective"]
                        - ref["objective"]
                        - max(0, rho - predicted["S"])
                    ),
                )
                records.append(
                    dict(
                        prediction=predicted,
                        arms=results,
                        error=error,
                        static_repriced=_panel(
                            arms.OptimalFixedDesignV2(), panel, c, rho, fixed=frozen
                        ),
                        passed=ref == results[JOINT]
                        and ref["buy"] == predicted["joint_buy"]
                        and results[MYOPIC]["buy"] == predicted["myopic_buy"]
                        and results[REFERENCE]["buy"]
                        and error < 1e-10
                        and all(v["risk"] == 0 for v in results.values()),
                    )
                )
            theory = adaptive_vs_fixed(screens, rho)
            means = {
                cls.__name__: {
                    key: math.fsum(r["arms"][cls.__name__][key] for r in records) / len(records)
                    for key in ("cost", "risk", "objective")
                }
                for cls in _PANEL_ARMS
            }
            gain = paired_cluster_bootstrap(
                [r["arms"][FIXED]["objective"] for r in records],
                [r["arms"][FULL]["objective"] for r in records],
                [j // 2 for j in range(len(records))],
            )
            rows.append(
                dict(
                    K=k,
                    rho=rho,
                    panels=records,
                    means=means,
                    fixed_buy=fixed,
                    static_buy=frozen,
                    static_repriced=math.fsum(
                        r["static_repriced"]["objective"] for r in records
                    )
                    / len(records),
                    gain=gain,
                    straddles=theory["straddles"],
                    predicted_gain=theory["predicted_gain"],
                    passed=all(r["passed"] for r in records)
                    and fixed == theory["fixed_buy"]
                    and abs(gain["estimate"] - theory["predicted_gain"]) < 1e-10
                    and (gain["estimate"] > 0) == theory["straddles"],
                )
            )
    return dict(
        rows=rows,
        straddling_cases=sum(r["straddles"] for r in rows),
        max_error=max(p["error"] for r in rows for p in r["panels"]),
        instrument="k1, 298/308 K, Re100 tolerance 1/20 uOhm grounded/ungrounded lead, local Im10",
        passed=bool(rows) and all(r["passed"] for r in rows),
    )


# Boundary 2 is a paired intervention on the distribution of future jobs.
# The common binary shock is assigned by design. It is not a claim about
# prevalence or natural correlation between different degradation laws.
_PILOT = (288.15, 0.4, 0.25)
_JOBS = (
    ((288.15, 0.4, 0.75), (1, "reversible"), (2, "strip")),
    ((288.15, 0.4, 1.2), (4, "mechanical"), (2, "strip")),
    ((298.15, 0.4, 0.25), (3, "h5"), (0, "k8")),
    ((308.15, 0.4, 0.25), (5, "mixed"), (0, "k8")),
)


def _diagnostic(pilot, templates, expired, *, channel=None):
    """Buy on a separate witness. Deliver a time-limited diagnosis, never a future label."""
    meter = _Session([pilot], 0, channel)
    screen = meter.screen(resolution=1e-4)
    trace = meter.local(PULSE, [0])[0]
    signal = int(np.linalg.norm(templates - trace, axis=1).argmin())
    at = meter.time
    event = ChronologicalProbeEvent(
        "diagnosis",
        (),
        at,
        at,
        {},
        "transfer",
        (1, 2, 3, 4),
        at if expired else at + 5,
        meter.parent,
        at + 5,
    )
    meter.channel.log(event, signal)
    decisions = [
        (
            None
            if at + 1 > event.expiry_time
            else meter.channel.read("transfer", at + 1, i, parent_state_hash=meter.parent)
        )
        for i in event.shared_scope
    ]
    price = (meter.channel.cost_breakdown["acquisition"] - PRICES[HF]) / UNIT
    return screen[0], decisions, price


def run_boundary2_sweep(bank):
    """Score skip, forced test and optimal purchase on four unseen targets.

    Use k1 and k8 as the *planning* alternatives. Score against matched,
    sometimes out-of-library physics. Rotate pivot positions so no single
    operating point determines the low-pivot contrasts.
    """
    worlds = {}
    for r in bank["trajectories"]:
        # Use undistorted representatives where the bank offers both.
        key = (_grid(r), REGIMES.index(r["regime"]), r["model"])
        worlds.setdefault(key, r)
    pilots = [worlds[_PILOT, 0, m] for m in ("k1", "k8")]
    training = {
        (_grid(r), r["model"]): r for r in bank["physical_runs"] if r["model"] in CLOSED
    }
    templates = np.array([training[_PILOT, m]["pulse_voltage_v"] for m in ("k1", "k8")])
    # Current action for the witness is settled before buying any pulse.
    settled = [_slack(training[_PILOT, m]) for m in ("k1", "k8")]
    if min(map(min, settled)) <= 0 or not all(p["Y0"] for p in pilots):
        raise ValueError("Unsettled witness")
    controls, pairs, laws, invariants = [], [], [], []
    for g, left, right in _JOBS:
        controls.append([worlds[g, 7, m] for m in ("k1", "reversible")])
        pairs.append([worlds[g, *left], worlds[g, *right]])

        def planning(models):
            return [
                int(min(_slack(training[g, m]["continuations"][NOMINAL])) < 0) for m in models
            ]

        laws.append(planning(("k1", "k8")))
        invariants.append(planning(("k1", "reversible")))

    def choose(p, cd):
        return decide_from_uncertainty_set(-1, 1, p, 0, c_d=cd, bayes=True).decision

    sweep = []
    for expired, cd, h in product((False, True), (0.25, 1.0), (0, 1, 2, 4)):
        price = PRICES[PULSE] / UNIT
        benefits, baseline, after, clusters = [], [], [], []
        planned, purchases, policy_loss = [], [], []
        for rotation in range(4):
            active = [(i - rotation) % 4 < h for i in range(4)]
            model = [laws[i] if a else invariants[i] for i, a in enumerate(active)]
            priors = [sum(q) / 2 for q in model]
            args = (priors, list(zip(*model, strict=True)), [0.5, 0.5], [int(not expired)] * 4)
            planned.append(boundary2_evsi(*args, c_d=cd))
            buy = arms.HegelDQDetV2.buy_explanation(*args, price, c_d=cd)
            purchases.append(buy)
            # Skip keeps the policy ledger empty. Run the forced alternative
            # on a separate meter only after the purchase decision is sealed.
            signals = [_diagnostic(r, templates, expired) for r in pilots]
            first, second = [s[0] for s in signals]
            if not np.array_equal(first[0], second[0]) or first[1] != second[1]:
                raise ValueError("Distinguishable pilot before diagnosis")
            if any(s[2] != price for s in signals):
                raise ValueError("Pilot tariff mismatch")
            for z, (_, signal, _) in enumerate(signals):
                for i, p in enumerate(priors):
                    post = model[i][signal[i]] if signal[i] is not None else p
                    skip, diagnose = choose(p, cd), choose(post, cd)
                    # Only the evaluator can open held-out target branches.
                    family = pairs[i] if active[i] else controls[i]
                    a, b = family
                    if (
                        a["Y0"] != b["Y0"]
                        or not (a[DERATED + "_Y"] and b[DERATED + "_Y"])
                        or (a[NOMINAL + "_Y"] != b[NOMINAL + "_Y"]) != active[i]
                    ):
                        raise ValueError("Invalid matched continuation contrast")
                    outcome = family[z][NOMINAL + "_Y"]
                    base = action_loss(skip, outcome, c_d=cd)
                    tested = action_loss(diagnose, outcome, c_d=cd)
                    baseline.append(base)
                    after.append(tested)
                    policy_loss.append(tested if buy else base)
                    benefits.append(4 * (base - tested))
                    clusters.append(i)
        gross = paired_cluster_bootstrap(benefits, [0] * len(benefits), clusters)
        value = gross["estimate"]
        sweep.append(
            dict(
                H=4,
                H_pivot=h,
                c_d=cd,
                session="expired" if expired else "valid",
                predicted=planned[0],
                realized=value,
                cluster_ci95=gross["ci95"],
                skip_loss=sum(baseline) / 8,
                tested_loss=sum(after) / 8,
                price=price,
                forced_net=value - price,
                buy=purchases[0],
                policy_pulses=2 * sum(purchases),
                net_value=(sum(baseline) - sum(policy_loss)) / 8 - price * sum(purchases) / 4,
                passed=all(math.isclose(v, value, abs_tol=1e-12) for v in planned)
                and all(buy == (value > price) for buy in purchases),
            )
        )
    increasing = all(
        [r["net_value"] for r in sweep if r["session"] == "valid" and r["c_d"] == cd]
        == sorted({r["net_value"] for r in sweep if r["session"] == "valid" and r["c_d"] == cd})
        for cd in (0.25, 1.0)
    )
    return dict(
        rows=sweep,
        passed=increasing and all(r["passed"] for r in sweep),
        matched_alternatives=list(_JOBS),
        pilot_grid=_PILOT,
        design="Balanced assigned shock, R7 controls, conditional on one paired pilot. CI clusters by target grid.",
    )


def _training(rows):
    r = rows[0]
    return r["rate_c"] == 0.75 and r["regime"] not in REGIMES[4:7]


def _fit_fixed(sessions, c, rho):
    # Select once from all eight non-contingent panels. A pilot is always
    # prospective, even for a design committed before seeing the HF screen.
    def risk(design):
        return math.fsum(
            _score(
                g,
                evaluate_twin_campaign(
                    arms.OptimalFixedDesignV2(), g, c, rho=rho, fixed_design=design
                ),
            )["objective"]
            for g in sessions
            if _training(g)
        )

    return min(product((False, True), repeat=3), key=risk)


def _replay(sessions, c, rho, *, common=False):
    design = (True, True, True) if common else _fit_fixed(sessions, c, rho)
    scores, outputs = {}, {}
    for cls in (arms.FACTORIAL if common else ARMS):
        name = cls.__name__
        scores[name], outputs[name] = [], []
        fixed = design if common or name == FIXED else None
        for group in sessions:
            channel = ChronologicalChannel()
            result = evaluate_twin_campaign(
                cls(), group, c, rho=rho, channel=channel, fixed_design=fixed
            )
            score = _score(group, result)
            score.update(e.probe for e in channel.events)
            scores[name].append(score)
            outputs[name].append(result)
    return scores, outputs, design


def _cluster(group):
    # Pair both SOCs and keep every repeated physical and fixture world
    # at the same temperature and rate in one resampling block.
    return group[0]["temperature_k"], group[0]["rate_c"]


def _summary(sessions, scores):
    totals, by_regime = {}, defaultdict(dict)
    for name, records in scores.items():
        total = Counter()
        for group, counts in zip(sessions, records, strict=True):
            total.update(counts)
            by_regime[group[0]["regime"]].setdefault(name, Counter()).update(counts)
        total["interval_coverage"] = total["interval_hits"] / (2 * total["eligible"])
        totals[name] = total
    eligible = [i for i, g in enumerate(sessions) if g[0]["target"] is not None]

    def losses(name):
        return np.array(
            [
                (scores[name][i]["loss"] + scores[name][i]["continuation_loss"])
                / (2 * scores[name][i]["eligible"])
                for i in eligible
            ]
        )

    interaction = paired_cluster_bootstrap(
        losses(HORIZ) + losses(VERT),
        losses(FULL) + losses(NEITHER),
        [_cluster(sessions[i]) for i in eligible],
    )
    return dict(totals=totals, by_regime=dict(by_regime), I_HV=interaction)


# The stress point and all charges are fixed before choosing D*. A root
# proposes once and pays for a fresh verification pilot even on failure.
STRESS_Q = (0.2, 0.4, 0.6, 0.75, 0.9, 1.0)
PROPOSAL_COST = 1.0 / UNIT
VERIFY_COST = PRICES[PULSE] / UNIT


def proposal_stress(roots):
    """Exact expectation over success/failure, paired whole-block bootstrap."""
    n = len(roots)
    if not n:
        raise ValueError("No deployment roots")
    g, c, f = [math.fsum(r[key] for r in roots) / n for key in ("G", "C", "F")]
    threshold = (c + f) / (g + f) if g + f else None
    curve = []
    for q in STRESS_Q:
        increments = [q * r["G"] - (1 - q) * r["F"] - r["C"] for r in roots]
        ci = paired_cluster_bootstrap(increments, [0] * n, [r["cluster"] for r in roots])
        curve.append(
            dict(
                q=q,
                NB=ci["estimate"],
                lcb95=ci["ci95"][0],
                ci95=ci["ci95"],
                clusters=ci["clusters"],
            )
        )
    lower = next(row["lcb95"] for row in curve if row["q"] == 0.6)
    passed = g > 0 and threshold is not None and 0.6 > threshold and lower > 0
    return dict(
        G=g,
        C=c,
        F=f,
        q_star=threshold,
        curve=curve,
        stress_q=0.6,
        stress_lcb95=lower,
        g1d_v2_passed=passed,
        phase2_llm_authorized=passed,
    )


def _structural_audit(sessions, scores, outputs):
    train = [i for i, g in enumerate(sessions) if _training(g)]
    risks = {
        cls.__name__: math.fsum(scores[cls.__name__][i]["objective"] for i in train)
        / len(train)
        for cls in BASELINES
    }
    winner = min(risks, key=risks.get)
    roots, by_regime = [], defaultdict(Counter)
    all_dev = Counter()
    for rows, result in zip(sessions, outputs[winner], strict=True):
        r = rows[0]
        if r["target"] is None:
            continue
        # The proposal is downstream of Y0. No retrospective credit for
        # changing a settled action or undoing sunk acquisitions.
        continuation = result.continuation
        trigger = any(
            e.abstained or not e.structural_adequate for e in continuation.explanations
        )
        losses = [
            action_loss(a, w[NOMINAL + "_Y"])
            for a, w in zip(continuation.actions, rows, strict=True)
        ]
        ceiling = sum(losses)
        regime = r["regime"]
        all_dev[regime] += ceiling
        if r["rate_c"] == 0.75:
            continue
        # Unveiled only for evaluator-side attribution. No oracle filtering
        # of the trigger, verification bill or adverse transfers.
        structural = r["model"] in ("mechanical", "mixed")
        gain = ceiling if trigger and structural else 0.0
        charge = (PROPOSAL_COST + VERIFY_COST) if trigger else 0.0
        # Adverse stress: a failed proposal escaping verification transfers
        # one wrong instruction to the unverified sibling, replacing D*.
        harm = 1.0 - losses[1] if trigger else 0.0
        roots.append(
            dict(
                cluster=_cluster(rows),
                regime=regime,
                model=r["model"],
                fixture=_fixture(r),
                trigger=trigger,
                structural=structural,
                perfect_information=ceiling,
                G=gain,
                C=charge,
                F=harm,
            )
        )
        by_regime[regime].update(
            roots=1,
            triggers=int(trigger),
            false_triggers=int(trigger and (not structural or not ceiling)),
            perfect_information=ceiling,
            G=gain,
            C=charge,
            F=harm,
        )
    return dict(
        D_star=winner,
        dev_train_objective=risks,
        dev_train_roots=len(train),
        split="Train at 0.75 C excluding R4-R6. Deploy at 0.25/1.2 C on every adjudicable session.",
        unit="Two-SOC root. Continuation loss only, no retroactive Y0 credit.",
        deployment_roots=len(roots),
        triggers=sum(r["trigger"] for r in roots),
        false_triggers=sum(d["false_triggers"] for d in by_regime.values()),
        proposal_cost=PROPOSAL_COST,
        verification_cost=VERIFY_COST,
        failure_scenario="One wrong transfer on the non-pilot sibling per failed proposal",
        all_dev_perfect_information_by_regime=all_dev,
        residual_perfect_information=sum(r["perfect_information"] for r in roots),
        structural_headroom=sum(r["perfect_information"] for r in roots if r["structural"]),
        by_regime=dict(by_regime),
        roots=roots,
        live_llm_calls_spent=0,
        **proposal_stress(roots),
    )


def run_g1d_v2_audit(bank=None):
    bank = bank or build_or_load_pybamm_v2_dev_bank()
    sessions = build_twin_campaigns(bank)
    scores, outputs, _ = _replay(sessions, calibrate_twin_v2(bank), 2.0)
    return _structural_audit(sessions, scores, outputs)


def run_twin_v2_audit(bank=None):
    bank = bank or build_or_load_pybamm_v2_dev_bank()
    sessions, c = build_twin_campaigns(bank), calibrate_twin_v2(bank)
    scores, outputs, design = _replay(sessions, c, 2.0)
    adaptive = _summary(sessions, scores)
    fixed, _, _ = _replay(sessions, c, 2.0, common=True)
    boundary1 = run_boundary1_sweep(bank, c)
    boundary2 = run_boundary2_sweep(bank)
    # Equal weight per (K,rho) and equal mass on the matched lead states.
    # A tie, including with the independent joint planner, is not a win.
    comparisons = {}
    for name in (JOINT, REFERENCE, FIXED):
        delta = math.fsum(
            row["means"][name]["objective"] - row["means"][FULL]["objective"]
            for row in boundary1["rows"]
        ) / len(boundary1["rows"])
        matched = all(
            row["means"][name]["risk"] == row["means"][FULL]["risk"] == 0
            for row in boundary1["rows"]
        )
        comparisons[name] = dict(
            mean_saving=delta, matched_zero_risk=matched, won=matched and delta > 0
        )
    return dict(
        split="dev",
        pybamm_version=bank["pybamm_version"],
        sessions=len(sessions),
        bank=summarize_pybamm_v2_bank(bank),
        calibration_models=list(CLOSED),
        in_dictionary="R0/R1 forward-node recovery, not independent validation",
        decision="Nominal clearance first. On rejection check derated separately. Hold if neither qualifies.",
        fixed_design=dict(zip((REF, LF, PULSE), design, strict=True)),
        rho=2.0,
        end_to_end=adaptive,
        fixed_transcript=_summary(sessions, fixed),
        boundary1=boundary1,
        boundary2=boundary2,
        policy_comparisons=comparisons,
        boundary_claim=boundary1["passed"] and boundary2["passed"],
        strict_policy_claim=all(row["won"] for row in comparisons.values()),
        g1d_v2=_structural_audit(sessions, scores, outputs),
        live_llm_calls_spent=0,
    )
