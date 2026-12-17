"""G1b v2. Apply the frozen renewal controllers upstream of two physical solvers.

The initial certificates are shared. Online counts cover revision and demand.
Audit-only solves are charged separately and never populate the controllers.
The DFN result is specific to solvent-diffusion limited SEI growth under the
stated assumptions. No curvature claim for voltage or plating is implied.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter_ns

import numpy as np

from .nonlinear_renewal import (
    BoxSet,
    CoarseFullRebuildController,
    DecisionCertificate,
    LazyOnDemandController,
    LiveDepBlanket,
    MatchedIndexedClone,
    ObligationSpec,
    PremiseRef,
    evaluate_obligation_renewal,
    run_g1b_audit,
)
from .v2_external_seal import assert_dev_only_access


@dataclass
class _Meter:
    calls: int = 0
    ns: int = 0

    def finish(self, start):
        self.ns += perf_counter_ns() - start
        self.calls += 1


@dataclass(frozen=True)
class Margin:
    """A signed physical qualification gap and its envelope in input coordinates."""

    margin: float
    gradient: tuple[float, ...]
    hessian_bound: float
    lipschitz_bound: float
    e_num: float
    e_disc: float
    e_bridge: float = 0.0

    @property
    def action(self):
        return "qualify" if self.margin > 0 else "reject"

    def obligation(self):
        # On a rejection, prove preservation of the opposite signed margin.
        sign = 1 if self.margin > 0 else -1
        return ObligationSpec(
            "qualification",
            abs(self.margin),
            tuple(sign * g for g in self.gradient),
            self.hessian_bound,
            self.lipschitz_bound,
            self.e_num,
            self.e_disc,
            self.e_bridge,
        )


_EIS_ANCHOR = (0.015, 0.025, 0.5, 0.8, 0.003, 1e-5)
_EIS_STEP = (0.0002, 0.001, -0.0001, 0.0001, 0.00005, 1e-6)
_EIS_LO = (0.010, 0.020, 0.4, 0.7, 0.001, 1e-6)
_EIS_HI = (0.020, 0.030, 0.6, 0.9, 0.005, 2e-5)


def nonlinear_eis_margin_solver(theta, current_a=3.0, *, _meter=None, refined=False) -> Margin:
    """Solve for a spectral voltage budget with symmetric Butler-Volmer polarization.

    theta = (Rs, Rct, tau, p, Rfix, Lfix) in ohms, seconds and henries.
    Rct sets both the CPE arc and the zero-current slope of the kinetic
    overpotential. The decision compares the sum of two squared voltage
    drops to (140 mV)^2. The RMS is over a discrete log-frequency grid,
    ending at the reciprocal duration of a 5 A s pulse. The analytic bounds
    hold on the full _EIS_LO to _EIS_HI box, expanded to include theta.
    """
    start = perf_counter_ns()
    # The discrete frequency grid defines the RMS observable. Refine the
    # arithmetic of the reference solve while keeping all 2048 frequencies.
    real = np.longdouble if refined else float
    x = np.asarray(theta, dtype=real)
    i = real(current_a)
    if (
        x.shape != (6,)
        or not np.isfinite(x).all()
        or min(x) < 0
        or min(x[1:4]) == 0
        or x[3] > 1
        or not math.isfinite(i)
        or i <= 0
    ):
        raise ValueError("Need passive Randles-CPE parameters and a positive current")
    rs, rc, tau, p, rf, lf = x
    pi = np.arccos(real(-1))
    w = 2 * pi * np.geomspace(real("0.01"), i / 5, 2048)
    a = np.log(w * tau) + 0.5j * pi
    u = np.exp(p * a)
    h = 1 / (1 + u)
    z = rs + rf + rc * h + 1j * w * lf
    b = 2 * real("8.314462618") * real("298.15") / real("96485.33212")
    eta = b * (np.arcsinh(i * rc / b) if refined else math.asinh(i * rc / b))
    margin = real("0.140") ** 2 - i**2 * np.mean(np.abs(z) ** 2) - eta**2

    # Derivative of h with respect to v = p log(j w tau).
    dh = -u * h**2
    dz = (1, h, rc * dh * p / tau, rc * dh * a, 1, 1j * w)
    conj = z.conj()
    grad = [-2 * i**2 * float(np.mean((conj * d).real)) for d in dz]
    grad[1] -= 2 * eta * i / math.hypot(1, i * rc / b)

    # Re(u) >= 0 gives |h| <= 1, |dh/dv| <= 1/2 and
    # |d²h/dv²| = |dh/dv| |(1-u)/(1+u)| <= 1/2. Bound H_v by its
    # Frobenius norm. The RMS gradient bound uses Cauchy-Schwarz.
    s, r, t, q, f, l = np.maximum(x, _EIS_HI)
    t_min = min(tau, _EIS_LO[2])
    log_max = max(abs(math.log(w.min() * t_min)), abs(math.log(w.max() * t)))
    dv = math.hypot(q / t_min, log_max, math.pi / 2)
    hv = math.hypot(q / t_min**2, math.sqrt(2) / t_min)
    hz = dv + r * (dv**2 + hv) / 2
    dz2 = 3 + (r * dv / 2) ** 2 + np.mean(w**2)
    z_max = s + f + r + w.max() * l
    # |eta| <= i*r, |eta'| <= i, |eta''| <= i²/b. Apply the product
    # rule to |Z|² and eta². Round both envelopes conservatively upward.
    scale = 2 * i**2 * (1 + 1e-10)
    M = scale * (dz2 + z_max * hz + 1 + i * r / b)
    L = scale * (z_max * math.sqrt(dz2) + r)
    result = Margin(float(margin), tuple(grad), float(M), float(L), 1e-12, 0.0)
    if _meter is not None:
        _meter.finish(start)
    return result


_N = 50
_SEI = "X-averaged negative SEI thickness [m]"


class _DFN:
    """Solve 50 distinct charge legs. Certify SEI growth in picometres.

    Fixed specific area, uniform initial SEI and T = T_ref make the
    solvent-diffusion limited SEI equation L dL/dt = Vbar c_sol D / z
    pointwise in the DFN. The SEI current still enters the electrochemistry.
    For d = D/D_nom, L = sqrt(L_init² + B t d). Both |L'| and |L''|
    attain their maximum at the lower endpoint of the entire d interval.
    Only the derivative, error checks and bounds use this closed form.
    The qualification margin always uses the PyBaMM trajectory.
    """

    lo, hi = 0.875, 1.125
    # In pm. Reserve half e_num at each endpoint of a Taylor comparison.
    # Uniform SEI has no spatial gradient. Charge the measured mesh and
    # tolerance discrepancy separately against e_disc at calibration.
    e_num, e_disc = 1e-5, 1e-5

    def __init__(self):
        os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
        import pybamm as pb

        assert_dev_only_access("OKane2022")
        params = pb.ParameterValues("OKane2022")
        params.set_initial_state(0.4)
        temp = params["Reference temperature [K]"]
        if params["Ambient temperature [K]"] != temp or params["Initial temperature [K]"] != temp:
            raise ValueError("The analytic SEI envelope requires T = T_ref")
        D = "SEI solvent diffusivity [m2.s-1]"
        self.initial = 1e12 * params["Initial SEI thickness [m]"]
        self.B = (
            2e24
            * params["SEI partial molar volume [m3.mol-1]"]
            * params["Bulk solvent concentration [mol.m-3]"]
            * params[D]
            / params["Ratio of lithium moles to SEI moles"]
        )
        params.update(
            {
                D: params[D] * pb.InputParameter("d"),
                "Current function [A]": pb.InputParameter("current"),
            }
        )

        def simulation(points, tol):
            options = {
                "SEI": "solvent-diffusion limited",
                "thermal": "isothermal",
                "heat of mixing": "false",
            }
            return pb.Simulation(
                pb.lithium_ion.DFN(options=options),
                parameter_values=params,
                var_pts={k: points for k in ("x_n", "x_s", "x_p", "r_n", "r_p")},
                solver=pb.IDAKLUSolver(rtol=tol, atol=tol / 100, output_variables=[_SEI]),
            )

        self.sim = simulation(4, 1e-4)
        self.refined = simulation(6, 1e-5)
        self.max_error = 0.0

    def solve(self, k, theta, meter, *, refined=False):
        (d,) = theta
        duration = 60 + 2 * k
        t = np.array([0.0, duration])
        sim = self.refined if refined else self.sim
        start = perf_counter_ns()
        sol = sim.solve(t, t_interp=t, inputs={"current": -1.25 - k / 12, "d": d})
        if sol.termination != "final time" or sol.t[-1] != duration:
            raise RuntimeError(f"DFN leg {k} d={d} terminated at {sol.t[-1]} s: {sol.termination}")
        thickness = float(sol[_SEI].entries[-1]) * 1e12
        meter.finish(start)
        c = self.B * duration
        exact = math.sqrt(self.initial**2 + c * d)
        err = abs(thickness - exact)
        if not err <= self.e_num / 2:
            raise RuntimeError(f"DFN SEI solver error {err} pm exceeds the endpoint allowance")
        self.max_error = max(self.max_error, err)
        lower = math.sqrt(self.initial**2 + c * min(self.lo, d))
        return Margin(
            1.4 - (thickness - self.initial),
            (-c / (2 * exact),),
            (1 + 1e-10) * c**2 / (4 * lower**3),
            (1 + 1e-10) * c / (2 * lower),
            self.e_num,
            self.e_disc,
        )

    def verify(self, anchors, meter):
        # Calibration probes are distinct from every online revision.
        mesh_error = gradient_error = 0.0
        h = 1 / 32
        for k, ob in enumerate(anchors):
            center, plus, minus = (
                self.solve(k, (d,), meter, refined=True).margin for d in (1.0, 1 + h, 1 - h)
            )
            mesh_error = max(mesh_error, abs(center - ob.margin))
            gradient_error = max(gradient_error, abs((plus - minus) / (2 * h) - ob.gradient[0]))
        return {
            "max_mesh_discrepancy": mesh_error,
            "max_gradient_error": gradient_error,
            "e_num": self.e_num,
            "e_disc": self.e_disc,
        }


_SOURCE = PremiseRef("channel_evidence", "parameter_calibration", 0)
_CONTROLLERS = {
    "LiveDepBlanket": LiveDepBlanket,
    "MatchedIndexedClone": MatchedIndexedClone,
    "CoarseFullRebuild": CoarseFullRebuildController,
    "LazyOnDemand": LazyOnDemandController,
}


def _displacement(theta, anchor):
    """An exact input difference with no additional uncertainty radius."""
    return BoxSet(
        [Fraction(x) - Fraction(y) for x, y in zip(theta, anchor, strict=True)], [0] * len(anchor)
    )


def _fresh_certificate(old, theta, result):
    # At zero displacement Theorem 2 charges the full error budget. Use
    # ObligationSpec's exact sum so equality cannot round into acceptance.
    ob = result.obligation()
    if ob.L0 <= ob.errors:
        return None
    return replace(old, anchor_theta=theta, action=result.action, obligations=(ob,), eligible=True)


def _initial_slot(k, law, anchor, result, family):
    # Keep dependency routing for an unresolved leg so it can be rebuilt
    # at a later revision. This placeholder can only return the fallback.
    slot = DecisionCertificate(
        str(k),
        law.key,
        "abstain",
        "abstain",
        (law,),
        (),
        anchor,
        (result.obligation(),),
        family,
        eligible=False,
    )
    return _fresh_certificate(slot, anchor, result) or slot


def _episodes(demand, anchor, shift, lo, hi):
    """All four controllers see identical displacements, edits and reads."""
    factors = (1, -1) if demand != "bursty" else (1, -1, 1.5, -0.75)
    anchors = [anchor]
    for revision, factor in enumerate(factors):
        theta = tuple(x + factor * dx for x, dx in zip(anchor, shift, strict=True))
        if not all(a <= x <= b for a, x, b in zip(lo, theta, hi, strict=True)):
            raise ValueError("Revision outside the verified derivative box")
        domains = {a: _displacement(theta, a) for a in anchors}
        if demand == "bursty":
            count = _N if revision == len(factors) - 1 else 0
        else:
            count = int(demand[:-1]) * _N // 100
        reads = tuple(str((17 * j + 7 * revision) % _N) for j in range(count))
        yield theta, domains, reads
        anchors.append(theta)


def _replay(controller, rows, edges, episodes, solve, stress):
    """Time commit and demand only. Check every publication after timing."""
    engine = controller(rows, edges, group_proofs=True)
    online, shadow, rebuilt_shadow, outside = _Meter(), _Meter(), _Meter(), _Meter()
    wall_ns = probes = stale = probe_ns = groups = leaves = hits = 0
    wrong_renewed = wrong_rebuilt = taylor_violations = 0
    stress_flips = stress_accepted = stress_unsound = 0
    answers, history = [], []

    for revision, (theta, domains, reads) in enumerate(episodes):
        source = replace(_SOURCE, version=revision)
        by_group = {p.key: domains for p in edges[_SOURCE]}

        def rebuild(old):
            nonlocal probes, stale, probe_ns
            # The controller must revoke before the physical solver runs.
            start = perf_counter_ns()
            keys = [old.decision_id]
            if controller is not LazyOnDemandController:
                keys.append(str((int(old.decision_id) + 1) % _N))
            for key in keys:
                probes += 1
                stale += int(engine.certificate(key).eligible or engine.read(key) != "abstain")
            probe_ns += perf_counter_ns() - start
            result = solve(int(old.decision_id), theta, online)
            return _fresh_certificate(old, theta, result)

        start = perf_counter_ns()
        rev = engine.commit_revision([source], [], set(), by_group, {}, rebuild)
        answers.extend(engine.read(k) for k in reads)
        wall_ns += perf_counter_ns() - start

        # Lazy callbacks run on demand, after commit_revision returned.
        # Inspect snapshots so checking never triggers additional rebuilds.
        rebuilt = frozenset(reads) if rev.pending else rev.rebuilt
        for k in sorted(rebuilt):
            cert = engine.certificate(k)
            if cert.eligible:
                truth = solve(int(k), theta, rebuilt_shadow, refined=True)
                wrong_rebuilt += int(cert.action != truth.action)

        if controller not in (LiveDepBlanket, MatchedIndexedClone):
            continue
        actions = tuple(engine.read(c.decision_id) for c in rows)
        history.append(
            (
                actions,
                rev.affected,
                rev.renewed,
                rev.rebuilt,
                rev.checked,
                rev.abstained,
                rev.group_hits,
            )
        )
        hits += len(rev.group_hits)
        for k in sorted(rev.renewed):
            cert = engine.certificate(k)
            if cert.group_id in rev.group_hits:
                groups += 1
            elif k in rev.checked:
                leaves += 1
            else:
                raise RuntimeError("Renewal without a leaf or group proof")
            truth = solve(int(k), theta, shadow, refined=True)
            wrong_renewed += int(actions[int(k)] != truth.action)
            # Check the signed Taylor remainder as well as the final action.
            (ob,) = cert.obligations
            delta = theta - cert.anchor_theta
            signed = truth.margin if cert.action == "qualify" else -truth.margin
            residual = signed - float(ob.L0) - ob.grad @ delta
            allowance = float(ob.errors) + float(ob.hessian_bound) * (delta @ delta) / 2
            taylor_violations += int(abs(residual) > allowance)
            if revision == 0:
                for point in stress:
                    # Deliberately apply the old bound outside its verified box.
                    # This counterfactual never publishes into the controller.
                    D = _displacement(point, cert.anchor_theta)
                    accepted = evaluate_obligation_renewal(ob, D, True).renewed
                    flipped = solve(int(k), point, outside, refined=True).action != cert.action
                    stress_flips += int(flipped)
                    stress_accepted += int(accepted)
                    stress_unsound += int(accepted and flipped)

    metrics = {
        "queries": len(answers),
        "wall_clock_ms": (wall_ns - probe_ns) / 1e6,
        "solver_ms": online.ns / 1e6,
        "nonlinear_solves_executed": online.calls,
        "mid_revision_reads": probes,
        "stale_reads": stale,
        "group_hits": hits,
        "group_renewals": groups,
        "leaf_renewals": leaves,
        "forced_shadow_solves": shadow.calls,
        "shadow_solver_ms": shadow.ns / 1e6,
        "rebuilt_shadow_solves": rebuilt_shadow.calls,
        "rebuilt_shadow_solver_ms": rebuilt_shadow.ns / 1e6,
        "rebuild_abstentions": online.calls - rebuilt_shadow.calls,
        "in_envelope_unsound_renewals": wrong_renewed,
        "in_envelope_unsound_rebuilds": wrong_rebuilt,
        "wrong_actions": wrong_renewed + wrong_rebuilt,
        "taylor_violations": taylor_violations,
        "out_of_envelope_trials": outside.calls,
        "out_of_envelope_action_flips": stress_flips,
        "out_of_envelope_renewal_attempts_accepted": stress_accepted,
        "out_of_envelope_unsound_if_attempted": stress_unsound,
    }
    return metrics, answers, history


def _audit(family, solve, anchor, shift, lo, hi, stress, verify=None):
    initial, initial_shadow, calibration = _Meter(), _Meter(), _Meter()
    anchors = [solve(k, anchor, initial) for k in range(_N)]
    checks = verify(anchors, calibration) if verify else {}
    laws = tuple(PremiseRef("law", f"leg_{k}", 0) for k in range(_N // 10))
    rows = [
        _initial_slot(k, laws[k // 10], anchor, result, family) for k, result in enumerate(anchors)
    ]
    wrong_initial = sum(
        cert.action != solve(k, anchor, initial_shadow, refined=True).action
        for k, cert in enumerate(rows)
        if cert.eligible
    )
    workloads = {}
    for demand in ("100%", "50%", "10%", "2%", "bursty"):
        episodes = list(_episodes(demand, anchor, shift, lo, hi))
        metrics, histories = {}, {}
        for name, controller in _CONTROLLERS.items():
            # Stress both directions once, on the first 100%-demand Live revision.
            outside = stress if demand == "100%" and controller is LiveDepBlanket else ()
            metrics[name], _, histories[name] = _replay(
                controller, rows, {_SOURCE: laws}, episodes, solve, outside
            )
        mismatches = 0
        for left, right in zip(
            histories["LiveDepBlanket"], histories["MatchedIndexedClone"], strict=True
        ):
            mismatches += sum(a != b for a, b in zip(left[0], right[0], strict=True))
            mismatches += sum(len(a ^ b) for a, b in zip(left[1:], right[1:], strict=True))
        for m in metrics.values():
            for baseline, label in (("CoarseFullRebuild", "coarse"), ("LazyOnDemand", "lazy")):
                ref = metrics[baseline]
                m[f"nonlinear_solves_avoided_vs_{label}"] = (
                    ref["nonlinear_solves_executed"] - m["nonlinear_solves_executed"]
                )
                m[f"wall_ms_saved_vs_{label}"] = ref["wall_clock_ms"] - m["wall_clock_ms"]
                m[f"solver_ms_saved_vs_{label}"] = ref["solver_ms"] - m["solver_ms"]
        workloads[demand] = {
            "controllers": metrics,
            "revisions": len(episodes),
            "matched_indexed_clone_mismatches": mismatches,
        }

    counts = {
        key: sum(m[key] for w in workloads.values() for m in w["controllers"].values())
        for key in (
            "mid_revision_reads",
            "stale_reads",
            "in_envelope_unsound_renewals",
            "in_envelope_unsound_rebuilds",
            "group_renewals",
            "leaf_renewals",
            "forced_shadow_solves",
            "rebuilt_shadow_solves",
            "rebuild_abstentions",
            "out_of_envelope_action_flips",
            "out_of_envelope_renewal_attempts_accepted",
            "out_of_envelope_unsound_if_attempted",
            "out_of_envelope_trials",
            "taylor_violations",
            "wrong_actions",
        )
    }
    counts["wrong_actions"] += wrong_initial
    counts["matched_indexed_clone_mismatches"] = sum(
        w["matched_indexed_clone_mismatches"] for w in workloads.values()
    )
    M = min(m.hessian_bound for m in anchors)
    grad = min(math.hypot(*m.gradient) for m in anchors)
    high = workloads["100%"]["controllers"]["LiveDepBlanket"]
    passed = (
        M > 0
        and grad > 0
        and counts["group_renewals"] > 0
        and counts["leaf_renewals"] > 0
        and counts["forced_shadow_solves"] == counts["group_renewals"] + counts["leaf_renewals"]
        and counts["mid_revision_reads"] > 0
        and counts["out_of_envelope_trials"] > 0
        and counts["in_envelope_unsound_renewals"] == counts["taylor_violations"] == 0
        and counts["matched_indexed_clone_mismatches"] == counts["stale_reads"] == 0
        and counts["wrong_actions"] == 0
        and high["nonlinear_solves_avoided_vs_coarse"] > 0
        and high["nonlinear_solves_avoided_vs_lazy"] > 0
    )
    return {
        "passed": passed,
        "family": family,
        "workloads": workloads,
        "anchor_solves": initial.calls,
        "anchor_shadow_solves": initial_shadow.calls,
        "anchor_abstentions": initial.calls - initial_shadow.calls,
        "in_envelope_unsound_anchors": wrong_initial,
        "calibration_solves": calibration.calls,
        "min_hessian_bound": M,
        "min_gradient_norm": grad,
        "parameter_box": [lo, hi],
        "nominal": anchor,
        "step": shift,
        "stress_points": stress,
        "out_of_envelope_action_flip_rate": (
            counts["out_of_envelope_action_flips"] / counts["out_of_envelope_trials"]
            if counts["out_of_envelope_trials"]
            else None
        ),
        **counts,
        **checks,
    }


def randles_cpe_upstream_renewal_audit() -> dict:
    """Requalify a range of pulse currents after a joint calibration change."""

    def solve(k, theta, meter, *, refined=False):
        return nonlinear_eis_margin_solver(theta, 1.5 + 0.075 * k, _meter=meter, refined=refined)

    stress = tuple((_EIS_ANCHOR[0], r, *_EIS_ANCHOR[2:]) for r in (0.002, 0.060))
    result = _audit("Randles-CPE", solve, _EIS_ANCHOR, _EIS_STEP, _EIS_LO, _EIS_HI, stress)
    result["audit_reference"] = "Randles-CPE, 2048 fixed grid points, NumPy longdouble"
    return result


def pybamm_dfn_upstream_renewal_audit() -> dict:
    """Perturb SEI solvent diffusivity inside the actual DFN solver."""
    model = _DFN()
    result = _audit(
        "OKane2022 DFN SEI growth (pm)",
        model.solve,
        (1.0,),
        (0.0625,),
        (model.lo,),
        (model.hi,),
        ((0.25,), (2.0,)),
        model.verify,
    )
    result["audit_reference"] = (
        "Refined DFN (6 mesh points per domain, rtol 1e-5), checked against analytic SEI"
    )
    result["max_solver_error"] = model.max_error
    result["passed"] &= (
        result["max_mesh_discrepancy"] <= model.e_disc
        and result["max_gradient_error"] < 1e-5
        and 2 * model.max_error <= model.e_num
    )
    return result


def run_g1b_v2_audit() -> dict:
    """Run v1 and both upstream gates. Counts are deterministic, timings vary."""
    v1 = run_g1b_audit()
    eis = randles_cpe_upstream_renewal_audit()
    dfn = pybamm_dfn_upstream_renewal_audit()
    counts = {
        k: eis[k] + dfn[k]
        for k in (
            "in_envelope_unsound_renewals",
            "in_envelope_unsound_rebuilds",
            "in_envelope_unsound_anchors",
            "wrong_actions",
            "stale_reads",
            "matched_indexed_clone_mismatches",
            "out_of_envelope_trials",
            "out_of_envelope_action_flips",
            "out_of_envelope_renewal_attempts_accepted",
            "out_of_envelope_unsound_if_attempted",
            "forced_shadow_solves",
            "rebuilt_shadow_solves",
            "anchor_shadow_solves",
        )
    }
    return {
        "passed": v1["passed"] and eis["passed"] and dfn["passed"],
        "v1": v1,
        "randles_cpe": eis,
        "pybamm_dfn": dfn,
        **counts,
        "out_of_envelope_action_flip_rate": (
            counts["out_of_envelope_action_flips"] / counts["out_of_envelope_trials"]
            if counts["out_of_envelope_trials"]
            else None
        ),
    }
