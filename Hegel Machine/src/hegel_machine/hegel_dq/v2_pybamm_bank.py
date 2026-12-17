"""Evaluator-owned, offline OKane2022 DFN development bank.

One run per distinct physical protocol. Matched instrument worlds reuse that run,
including its prospective solves. They are not independent physical replicates.
The illustrative v1 endpoint uses active plated Li. Irreversibly plated (dead)
Li is reported separately, in the same units (mol/m³).
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .pybamm_preflight import _eis_sweep, _state_error, sinusoidal_impedance
from .v2_external_seal import assert_dev_only_access

CACHE_DIR = Path("/home/erzhu419/mine_code/Asumption Agent/data/hegel_dq/derived/pybamm_v2_bank")
TEMPERATURES_K = (288.15, 298.15, 308.15)
RATES_C = (0.25, 0.75, 1.2)
INITIAL_SOC = (0.4, 0.65)
KAPPAS = (0.5, 1.0, 2.0, 4.0, 8.0)
FREQUENCIES_HZ = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
MESH = dict(x_n=8, x_s=5, x_p=8, r_n=6, r_p=6)
PULSE_TIMES_S = (0.0, 0.1, 1.0, 5.0, 10.0)
RELAX_TIMES_S = (0.0, 0.1, 1.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0)
REGIMES = (
    "R0_parametric_kinetics",
    "R1_plating_reversibility",
    "R2_transient_strip",
    "R3_thermal_vs_sensor",
    "R4_cracking_lam_vs_fixture",
    "R5_simultaneous_mixed",
    "R6_gauge_indistinguishable",
    "R7_same_action_negative_control",
)
CONTINUATIONS = ("cont_nominal", "cont_derated", "cont_pulse_probe")
_PLATED = "X-averaged negative lithium plating concentration [mol.m-3]"
_TEMP = "Volume-averaged cell temperature [K]"
_SEI = "X-averaged negative SEI thickness [m]"


def _qualifies(lithium, resistance):
    return bool(lithium < 25.0 and resistance <= 0.047)


@dataclass(frozen=True)
class _Physics:
    name: str
    plating: str = "partially reversible"
    kappa: float = 1.0
    h: float | None = None
    mechanics: bool = False
    transient: bool = False

    def options(self):
        options = {
            "heat of mixing": "false",
            "surface form": "differential",
            "SEI": "solvent-diffusion limited",
            "lithium plating": self.plating,
            "thermal": "isothermal" if self.h is None else "lumped",
        }
        if self.mechanics:
            options.update(
                {
                    "particle mechanics": ("swelling and cracking", "swelling only"),
                    "SEI on cracks": "true",
                    "loss of active material": "stress-driven",
                }
            )
        return options


_BASE = "k1"
_MODELS = (
    *(_Physics(f"k{k:g}", kappa=k) for k in KAPPAS),
    _Physics("sei_only", "none"),
    _Physics("reversible", "reversible"),
    _Physics("irreversible", "irreversible"),
    _Physics("strip", "reversible", kappa=8.0, transient=True),
    _Physics("strip_control", transient=True),
    _Physics("h5", h=5.0),
    _Physics("h30", h=30.0),
    _Physics("mechanical", mechanics=True),
    _Physics("mixed", "irreversible", h=5.0, mechanics=True),
)


def _build(pb, physics, temperature, soc):
    assert_dev_only_access("OKane2022")
    params = pb.ParameterValues("OKane2022")
    params.set_initial_state(soc)
    key = "Lithium plating kinetic rate constant [m.s-1]"
    params.update(
        {
            "Ambient temperature [K]": temperature,
            "Initial temperature [K]": temperature,
            key: physics.kappa * params[key],
            "Total heat transfer coefficient [W.m-2.K-1]": physics.h or 10.0,
        }
    )
    dc = params.copy()
    dc.update({"Current function [A]": pb.InputParameter("dc")})
    sim = pb.Simulation(
        pb.lithium_ion.DFN(options=physics.options()),
        parameter_values=dc,
        var_pts=MESH,
        solver=pb.IDAKLUSolver(rtol=1e-9, atol=1e-11),
    )
    eis = pb.EISSimulation(
        pb.lithium_ion.DFN(options=physics.options()),
        parameter_values=params,
        var_pts=MESH,
    )
    sim.build()
    eis.build()
    return params, sim, eis


def _advance(sim, state, current, duration, label, log):
    # Autonomous DC legs restart the local IDA clock, never the cell. Algebraic
    # potentials can jump at a current switch. Check every differential state.
    entry = dict(step=label, current_a=current, requested_s=duration, termination="failed")
    log.append(entry)
    if state is not None:
        sim.built_model.set_initial_conditions_from(state)
    sol = sim.solve([0, duration], inputs={"dc": current})
    entry.update(elapsed_s=float(sol.t[-1]), termination=sol.termination)
    if state is not None:
        entry["handoff_error"] = _state_error(sol.all_ys[0][:, 0], state, sim.built_model.len_rhs)
    if sol.termination not in ("final time", "event: Maximum voltage [V]"):
        raise RuntimeError(f"Unexpected termination in {label}: {sol.termination}")
    return sol


def _spectrum(eis, state, frequencies, label, log):
    entry = dict(step=label, termination="failed")
    log.append(entry)
    z, _, error = _eis_sweep(eis, state, frequencies)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite impedance")
    entry.update(termination="converged", handoff_error=error)
    return z


def _last(sol, variable):
    return float(sol[variable].entries.ravel()[-1])


def _pairs(z):
    return np.column_stack((z.real, z.imag)).tolist()


def _trajectory(pb, row, physics, params, sim, eis, initial):
    log = row["solver_log"]
    capacity = float(params["Nominal cell capacity [A.h]"])
    rate = row["rate_c"]
    legs = [_advance(sim, initial, -capacity * rate, 270.0 / rate, "charge", log)]
    if physics.transient:
        # Same crossed conditioning, then a common deposition challenge.
        recovery = _advance(sim, legs[-1].last_state, 0.0, 600.0, "inter_leg_rest", log)
        burst = _advance(sim, recovery.last_state, -1.2 * capacity, 75.0, "high_rate", log)
        legs.extend((recovery, burst))
    rest = _advance(
        sim,
        legs[-1].last_state,
        0.0,
        1200.0 if physics.transient else 600.0,
        "diagnostic_rest",
        log,
    )
    fork = rest.last_state
    z = _spectrum(eis, fork, FREQUENCIES_HZ, "diagnostic_eis", log)
    # Availability and dispatch are successive logical instants at this
    # zero-duration linearisation. No unmodelled physical hold is inserted.
    acquired = sum(step.get("elapsed_s", 0.0) for step in log)
    available = float(np.nextafter(acquired, np.inf))
    start = float(np.nextafter(available, np.inf))
    state = np.asarray(fork.all_ys[-1], dtype="<f8")
    if not np.isfinite(state).all():
        raise ValueError("Non-finite decision state")
    digest = hashlib.sha256(state.tobytes()).hexdigest()
    row.update(
        physical_state_hash=digest,
        acquisition_time=acquired,
        availability_time=available,
        c_Li_peak=max(float(np.max(leg[_PLATED].entries)) for leg in (*legs, rest)),
        c_Li_end=_last(legs[-1], _PLATED),
        c_Li_post_rest=_last(rest, _PLATED),
        irreversible_loss=_last(rest, "X-averaged negative dead lithium concentration [mol.m-3]"),
        max_T_K=max(float(np.max(leg[_TEMP].entries)) for leg in (*legs, rest)),
        relaxed_T_K=_last(rest, _TEMP),
        R_0p1Hz_ohm=float(z[1].real),
        sei_thickness_m=_last(rest, _SEI),
        z_ohm=_pairs(z),
        continuations={},
    )
    if physics.transient:
        row["stripped_during_rest"] = row["c_Li_end"] - row["c_Li_post_rest"]
    if (
        physics.name in (_BASE, "h5", "h30")
        and rate == 1.2
        and row["temperature_k"] == 298.15
        and row["initial_soc"] == 0.4
    ):
        # Also validate actual bank forks, where thermal drift can matter
        # over the 800 s needed for eight periods at the lowest frequency.
        row["operating_handoff"] = _verify_td(
            pb, physics, params, fork, z, log.copy(), row["max_T_K"]
        )
    if physics.mechanics:
        row.update(
            crack_length_m=_last(rest, "X-averaged negative particle crack length [m]"),
            lam_percent=_last(rest, "Loss of active material in negative electrode [%]"),
            sei_on_cracks_mol=_last(rest, "Loss of lithium to negative SEI on cracks [mol]"),
        )
    # Equal nominal charge increment (2.5% capacity) for both policies.
    # The pulse is a new small discharge and its own relaxation.
    nominal = max(0.75, rate)
    for name, c_rate, seconds in zip(
        CONTINUATIONS, (nominal, 0.25, -0.05), (90.0 / nominal, 360.0, 10.0), strict=True
    ):
        leg = _advance(sim, fork, -capacity * c_rate, seconds, name, log)
        tail = _advance(sim, leg.last_state, 0.0, 600.0, name + "_rest", log)
        resistance = _spectrum(eis, tail.last_state, (0.1,), name + "_eis", log)[0].real
        branch = dict(
            physical_state_hash=digest,
            start_time=start,
            rate_c=c_rate,
            current_a=-capacity * c_rate,
            excitation_end=start + float(leg.t[-1]),
            availability_time=start + float(leg.t[-1]) + float(tail.t[-1]),
            c_Li_end=_last(leg, _PLATED),
            c_Li_post_rest=_last(tail, _PLATED),
            R_0p1Hz_ohm=float(resistance),
            termination=leg.termination,
        )
        row["continuations"][name] = branch
        if name == "cont_pulse_probe":
            row["pulse_voltage_v"] = np.concatenate(
                (
                    leg["Voltage [V]"](np.asarray(PULSE_TIMES_S)),
                    tail["Voltage [V]"](np.asarray(RELAX_TIMES_S)),
                )
            ).tolist()
    row["status"] = (
        "early_termination"
        if any(s["termination"].startswith("event:") for s in log)
        else "converged"
    )


def _run_grid_point(pb, physics, temperature, soc):
    # Reuse only compilation and the initial rest across independent C rates.
    common = []
    try:
        params, sim, eis = _build(pb, physics, temperature, soc)
        initial = _advance(sim, None, 0.0, 600.0, "initial_rest", common).last_state
        failure = None
    except (pb.SolverError, RuntimeError, ValueError) as exc:
        failure = str(exc)
    rows = []
    for rate in RATES_C:
        row = dict(
            model=physics.name,
            options=physics.options(),
            kappa=physics.kappa,
            h=physics.h,
            temperature_k=temperature,
            rate_c=rate,
            initial_soc=soc,
            solver_log=common.copy(),
            status="failed",
        )
        if failure is not None:
            row["error"] = failure
        else:
            try:
                result = row.copy()
                _trajectory(pb, result, physics, params, sim, eis, initial)
                json.dumps(result, allow_nan=False)
                row = result
            except (pb.SolverError, RuntimeError, ValueError) as exc:
                row.update(status="failed", error=str(exc))
        rows.append(row)
    return rows


def _validate_handoff(pb, thermal):
    """Central ± sinusoidal drives, including the thermal differential state."""
    physics = _Physics("validation", h=10.0 if thermal == "lumped" else None)
    params, sim, eis = _build(pb, physics, 298.15, 0.40)
    log = []
    charge = _advance(sim, None, -6.0, 600.0, "aging", log)
    rest = _advance(sim, charge.last_state, 0.0, 7200.0, "equilibration", log)
    aged = rest.last_state
    if _last(aged, _SEI) <= charge[_SEI].entries.ravel()[0]:
        raise RuntimeError("Validation state has not aged")
    z = _spectrum(eis, aged, FREQUENCIES_HZ, "aged_eis", log)
    return _verify_td(pb, physics, params, aged, z, log, float(max(charge[_TEMP].entries)))


def _verify_td(pb, physics, params, aged, z, log, max_temperature):
    thermal = physics.options()["thermal"]
    params = params.copy()

    def drive(t):
        return pb.InputParameter("amp") * pb.sin(2 * np.pi * pb.InputParameter("hz") * t)

    params.update({"Current function [A]": drive})
    ac = pb.Simulation(
        pb.lithium_ion.DFN(options=physics.options()),
        parameter_values=params,
        var_pts=MESH,
        solver=pb.IDAKLUSolver(rtol=1e-9, atol=1e-11),
    )
    ac.build()
    ac.built_model.set_initial_conditions_from(aged)
    periods, samples = 8, 64
    td = []
    for hz in FREQUENCIES_HZ:
        times = np.linspace(0.0, periods / hz, periods * samples + 1)
        signals = []
        for amplitude in (0.01, -0.01):
            sol = ac.solve(
                t_eval=times[:: samples // 4], t_interp=times, inputs={"hz": hz, "amp": amplitude}
            )
            if sol.termination != "final time" or sol.t[-1] < times[-1]:
                raise RuntimeError(f"Interrupted sinusoidal drive at {hz} Hz")
            error = _state_error(sol.all_ys[0][:, 0], aged, atol=1e-10)
            log.append(
                dict(
                    step="sinusoid",
                    hz=hz,
                    amplitude_a=amplitude,
                    termination=sol.termination,
                    handoff_error=error,
                )
            )
            signals.append(np.array([sol["Current [A]"](times), sol["Voltage [V]"](times)]))
        current, voltage = (signals[0] - signals[1]) / 2
        tail = slice(len(times) // 2, None)
        td.append(sinusoidal_impedance(times[tail], current[tail], voltage[tail], hz))
    relative = np.abs(z - td) / np.abs(td)
    return dict(
        thermal=thermal,
        frequencies_hz=list(FREQUENCIES_HZ),
        solver_log=log,
        aged_eis=_pairs(z),
        aged_td=_pairs(np.array(td)),
        relative_complex_error=relative.tolist(),
        max_relative_complex_error=float(max(relative)),
        max_abs_scaled_state_error=max(s.get("handoff_error", 0.0) for s in log),
        aged_sei_thickness_m=_last(aged, _SEI),
        max_T_K=max_temperature,
        h=physics.h,
    )


def _worker(job):
    os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
    # pytest's warning filters do not propagate through spawn.
    warnings.simplefilter("error")
    import pybamm as pb
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if isinstance(job, str):
            return _validate_handoff(pb, job)
        return _run_grid_point(pb, *job)


def _worlds():
    """Regime, model, masked sensor offset, fixture, series and parallel count."""
    for k in KAPPAS:
        yield 0, f"k{k:g}", 0.0, 0.0, 1, 1
    for model in ("sei_only", "reversible", _BASE, "irreversible"):
        yield 1, model, 0.0, 0.0, 1, 1
    yield 2, "strip", 0.0, 0.0, 1, 1
    for model, bias in product((_BASE, "h5", "h30"), (0.0, 6.0, -6.0)):
        yield 3, model, bias, 0.0, 1, 1
    for model, resistance in product((_BASE, "mechanical"), (0.0, 0.006)):
        yield 4, model, 0.0, resistance, 1, 1
    yield 5, "mixed", -6.0, 0.018, 1, 1
    # Same pack current (two parallel strings) and reciprocal voltage
    # gain make 1S2P and 5S2P indistinguishable on every available probe.
    for series in (1, 5):
        yield 6, "sei_only", 0.0, 0.0, series, 2
    for model in (_BASE, "reversible"):
        yield 7, model, 0.0, 0.0, 1, 1


def _actions(run, scale=1.0):
    return [
        _qualifies(s["c_Li_end"], scale * s["R_0p1Hz_ohm"])
        for s in (run, *(run["continuations"][name] for name in CONTINUATIONS))
    ]


def _project(runs):
    """Materialize matched observation worlds. 'observations' excludes all future data."""
    lookup = {(r["model"], r["temperature_k"], r["initial_soc"], r["rate_c"]): r for r in runs}
    trajectories = []
    omega = 2 * np.pi * np.array(FREQUENCIES_HZ)
    for world in _worlds():
        index, model, bias, resistance, series, parallel = world
        inductance = 0.35e-6 if resistance else 0.0
        for grid in product(TEMPERATURES_K, INITIAL_SOC, RATES_C):
            raw = lookup[(model, *grid)]
            base = lookup[("strip_control" if index == 2 else _BASE, *grid)]
            row = dict(
                raw,
                regime=REGIMES[index],
                structural_novel=index != 0 and model != _BASE,
                is_parametric_shift=index == 0,
                sensor_bias_K=bias,
                R_fix_ohm=resistance,
                L_fix_H=inductance,
                series_units=series,
                parallel_strings=parallel,
                voltage_gain=1.0 / series,
                mandatory_abstention=index == 6,
            )
            trajectories.append(row)
            if raw["status"] == "failed":
                continue
            # Bind the full cell state to its experimental world. The separate
            # raw state digest exposes all reuse across regimes and fixtures.
            identity = json.dumps([raw["physical_state_hash"], world, grid])
            digest = hashlib.sha256(identity.encode()).hexdigest()
            scale = series / parallel
            cell_z = np.array(raw["z_ohm"])
            true_z = scale * cell_z
            # Simplify gain * series exactly to avoid a floating-point
            # fingerprint revealing the masked series count.
            observed = cell_z / parallel
            observed[:, 0] += resistance
            observed[:, 1] += omega * inductance
            row.update(
                pre_decision_state_hash=digest,
                z_ohm=true_z.tolist(),
                R_0p1Hz_ohm=float(true_z[1, 0]),
                observations=dict(z_ohm=observed.tolist(), temperature_k=raw["relaxed_T_K"] + bias),
                continuations={},
                actions=_actions(raw, scale),
            )
            row["Y0"] = row["actions"][0]
            for name, decision in zip(CONTINUATIONS, row["actions"][1:], strict=True):
                branch = raw["continuations"][name]
                row["continuations"][name] = dict(
                    branch,
                    pre_decision_state_hash=digest,
                    R_0p1Hz_ohm=scale * branch["R_0p1Hz_ohm"],
                    Y=decision,
                )
                row[name + "_Y"] = decision
            # Voltage samples are taken off the switching edge (no L di/dt).
            pulse = np.array(raw["pulse_voltage_v"])
            pulse[: len(PULSE_TIMES_S)] -= (
                raw["continuations"]["cont_pulse_probe"]["current_a"] * resistance
            )
            row["continuations"]["cont_pulse_probe"]["observed_voltage_v"] = pulse.tolist()
            if index == 6 or base["status"] == "failed":
                row["incumbent_actions"] = None
            else:
                row["incumbent_actions"] = _actions(base)
                row["incumbent_status"] = base["status"]
            row["target"] = None if index == 6 else row["Y0"]
            if index == 5 and row["incumbent_actions"] is not None:
                # Counterfactual ablations: only correct the fixture (still
                # using incumbent physics), or only update the physical model.
                row["fixture_only_Y0"] = _qualifies(base["c_Li_end"], row["R_0p1Hz_ohm"])
                row["physics_only_Y0"] = _qualifies(row["c_Li_end"], observed[1, 0])
                row["two_axis_necessary"] = bool(
                    row["Y0"] != row["fixture_only_Y0"] and row["Y0"] != row["physics_only_Y0"]
                )
    return trajectories


def _yield(rows):
    counts = Counter(r["status"] for r in rows)
    return dict(
        attempted=len(rows),
        converged=counts["converged"],
        early_termination=counts["early_termination"],
        failed=counts["failed"],
        feasible_yield=counts["converged"] / len(rows) if rows else 0.0,
    )


def _reversals(pairs):
    counts = Counter(pairs)
    return dict(
        incumbent_false_safe=counts[True, False],
        incumbent_false_reject=counts[False, True],
        agree_safe=counts[True, True],
        agree_reject=counts[False, False],
    )


def summarize_pybamm_v2_bank(bank):
    """Count realized endpoints (including voltage-limited legs) and full runs separately."""
    rows = bank["trajectories"]
    outcomes = [r for r in rows if r["status"] != "failed"]
    comparable = [r for r in outcomes if r["incumbent_actions"] is not None]
    controls = defaultdict(list)
    for row in outcomes:
        if row["regime"] == REGIMES[7]:
            controls[row["temperature_k"], row["initial_soc"], row["rate_c"]].append(row)
    same = sum(
        len(pair) == 2
        and pair[0]["model"] != pair[1]["model"]
        and pair[0]["actions"] == pair[1]["actions"]
        for pair in controls.values()
    )
    return {
        "solver_yield": _yield(bank["physical_runs"]),
        "regime_counts": dict(Counter(r["regime"] for r in outcomes)),
        "regime_yields": {key: _yield([r for r in rows if r["regime"] == key]) for key in REGIMES},
        "reversals": _reversals((r["incumbent_actions"][0], r["Y0"]) for r in comparable),
        "full_duration_reversals": _reversals(
            (r["incumbent_actions"][0], r["Y0"])
            for r in comparable
            if r["status"] == r["incumbent_status"] == "converged"
        ),
        "continuation_reversals": {
            name: _reversals((r["incumbent_actions"][i], r[name + "_Y"]) for r in comparable)
            for i, name in enumerate(CONTINUATIONS, 1)
        },
        "present_vs_future": {
            name: _reversals((r["Y0"], r[name + "_Y"]) for r in comparable)
            for name in CONTINUATIONS
        },
        "all_agree": sum(r["actions"] == r["incumbent_actions"] for r in comparable),
        "same_action_negative_control_pairs": same,
        "two_axis_necessary": sum(r.get("two_axis_necessary", False) for r in outcomes),
        "mandatory_abstentions": sum(r["mandatory_abstention"] for r in outcomes),
        "eis_handoff": bank["eis_handoff"],
        "operating_handoff": {
            r["model"]: r["operating_handoff"]
            for r in bank["physical_runs"]
            if "operating_handoff" in r
        },
    }


def _assemble(runs, validation, pb_version):
    return {
        "pybamm_version": pb_version,
        "parameter_set": "OKane2022",
        "mesh": MESH.copy(),
        "frequencies_hz": list(FREQUENCIES_HZ),
        "pulse_times_s": list(PULSE_TIMES_S),
        "relaxation_times_s": list(RELAX_TIMES_S),
        "physical_runs": runs,
        "trajectories": _project(runs),
        "eis_handoff": validation,
    }


def _write_cache(bank, fingerprint):
    # Numeric spectra and voltage traces are keyed by row position. Keep the
    # heterogeneous solver/event records as UTF-8, without Python pickles.
    runs = bank["physical_runs"]
    z = np.zeros((len(runs), len(FREQUENCIES_HZ), 2))
    pulse = np.zeros((len(runs), len(PULSE_TIMES_S) + len(RELAX_TIMES_S)))
    records = []
    for i, run in enumerate(runs):
        record = run.copy()
        if run["status"] != "failed":
            z[i] = record.pop("z_ohm")
            pulse[i] = record.pop("pulse_voltage_v")
        records.append(record)
    data = json.dumps(records, sort_keys=True, allow_nan=False).encode()
    manifest = {
        "fingerprint": fingerprint,
        "pybamm_version": bank["pybamm_version"],
        "parameter_set": bank["parameter_set"],
        "mesh": MESH,
        "frequencies_hz": FREQUENCIES_HZ,
        "pulse_times_s": PULSE_TIMES_S,
        "relaxation_times_s": RELAX_TIMES_S,
        "qualification": "Active plated Li < 25 mol/m3 and relaxed Re Z(0.1 Hz) <= 0.047 ohm",
        "incumbent": "Isothermal partially reversible kappa=1 on matched current protocol",
        "failures": [r for r in records if r["status"] == "failed"],
        "summary": summarize_pybamm_v2_bank(bank),
    }
    # Publish complete files only. The digest rejects torn and mixed pairs.
    with NamedTemporaryFile(dir=CACHE_DIR, delete=False) as f:
        np.savez_compressed(f, z_ohm=z, pulse_voltage_v=pulse, records=np.frombuffer(data, "u1"))
        tmp = Path(f.name)
    manifest["npz_sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(CACHE_DIR / "dev_v2_bank.npz")
    with NamedTemporaryFile("w", dir=CACHE_DIR, delete=False, encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        tmp = Path(f.name)
    tmp.replace(CACHE_DIR / "dev_v2_manifest.json")


def _read_cache(fingerprint):
    meta = CACHE_DIR / "dev_v2_manifest.json"
    path = CACHE_DIR / "dev_v2_bank.npz"
    if not (path.is_file() and meta.is_file()):
        return None
    manifest = json.loads(meta.read_text(encoding="utf-8"))
    if manifest["fingerprint"] != fingerprint:
        return None
    with path.open("rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != manifest["npz_sha256"]:
            raise ValueError("DFN cache integrity error, use force_rebuild=True")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            runs = json.loads(archive["records"].tobytes())
            spectra, pulses = archive["z_ohm"], archive["pulse_voltage_v"]
            for run, z, pulse in zip(runs, spectra, pulses, strict=True):
                if run["status"] != "failed":
                    run.update(z_ohm=z.tolist(), pulse_voltage_v=pulse.tolist())
    return _assemble(runs, manifest["summary"]["eis_handoff"], manifest["pybamm_version"])


def build_or_load_pybamm_v2_dev_bank(force_rebuild=False):
    """Build on first use. Every physical attempt, including failures, is retained."""
    assert_dev_only_access("pybamm_v2_dev")
    pb_version = version("pybamm")
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + pb_version.encode()).hexdigest()
    if not force_rebuild:
        cached = _read_cache(fingerprint)
        if cached is not None:
            return cached
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    # Start expensive thermal and mechanics jobs first. map preserves order
    # regardless of scheduling. Spawn avoids forking a multithreaded solver.
    from multiprocessing import get_context

    jobs = product(reversed(_MODELS), TEMPERATURES_K, INITIAL_SOC)
    with ProcessPoolExecutor(
        max_workers=min(8, os.cpu_count() or 4), mp_context=get_context("spawn")
    ) as pool:
        iso, lumped, *groups = pool.map(_worker, ["isothermal", "lumped", *jobs])
    runs = [r for group in groups for r in group]
    # Tuples in PyBaMM options become JSON arrays on both paths.
    runs = json.loads(json.dumps(runs, allow_nan=False))
    bank = _assemble(runs, {"isothermal": iso, "lumped": lumped}, pb_version)
    _write_cache(bank, fingerprint)
    return bank
