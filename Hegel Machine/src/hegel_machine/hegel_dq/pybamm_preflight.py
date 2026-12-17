"""Offline, isothermal DFN preflight for an LG M50 at rest.

Run with `python -m hegel_machine.hegel_dq.pybamm_preflight --single-thread
--out report.json`. Select OKane2022 to time coupled SEI growth and plating.
PyBaMM is optional until a benchmark starts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np

FREQUENCIES = (0.1, 1.0, 10.0, 100.0)
PARAMETER_SETS = ("Chen2020", "OKane2022")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
TD_PERIODS = 8
SAMPLES_PER_PERIOD = 64


def complex_relative_error(z_eis, z_td) -> float:
    """Worst pointwise relative complex error, including phase disagreement."""
    eis, td = np.asarray(z_eis, complex), np.asarray(z_td, complex)
    if (
        eis.shape != td.shape
        or not td.size
        or np.any(td == 0)
        or not np.isfinite(eis).all()
        or not np.isfinite(td).all()
    ):
        raise ValueError("Require equal finite spectra and nonzero TD impedance")
    return float(np.max(np.abs(eis - td) / np.abs(td)))


def sinusoidal_impedance(time, current, voltage, frequency: float) -> complex:
    """Fit the fundamental with a DC offset and linear relaxation trend.

    PyBaMM counts discharge current positive. Use -V/I in the exp(+iωt)
    convention for the cell impedance.
    """
    t = np.asarray(time, float)
    signals = np.column_stack((current, voltage))
    if (
        not math.isfinite(frequency)
        or frequency <= 0
        or t.ndim != 1
        or t.size < 4
        or signals.shape != (t.size, 2)
        or not np.isfinite(t).all()
        or not np.isfinite(signals).all()
    ):
        raise ValueError("Expected finite paired samples and a positive frequency")
    phase = 2 * np.pi * frequency * (t - t[0])
    design = np.column_stack((np.ones_like(t), phase, np.cos(phase), np.sin(phase)))
    coef, _, rank, _ = np.linalg.lstsq(design, signals, rcond=None)
    i, v = coef[2] - 1j * coef[3]
    if rank != 4 or abs(i) <= np.finfo(float).eps * max(1, np.max(abs(signals[:, 0]))):
        raise ValueError("Unresolved sinusoidal current")
    return complex(-v / i)


def _state_error(actual, state, count=None, *, atol=1e-12) -> float:
    """Compare scaled DFN states, optionally just the differential block."""
    expected = np.asarray(state.all_ys[-1]).ravel()[:count]
    actual = np.asarray(actual).ravel()[:count]
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.allclose(actual, expected, rtol=1e-10, atol=atol)
    ):
        raise RuntimeError("State handoff mismatch. Refusing to compare different states.")
    return float(np.max(np.abs(actual - expected)))


def _eis_sweep(simulation, state, frequencies):
    """Set the Jacobian operating point and check that solve retained it."""
    model = simulation.built_model
    model.set_initial_conditions_from(state)
    start = perf_counter()
    impedance = simulation.solve(frequencies).impedance
    seconds = perf_counter() - start
    # EIS adds an algebraic current variable to the time-domain DFN. This
    # must be at zero, and the rest of the state must match in full.
    model = simulation.built_model
    y0 = np.asarray(model.concatenated_initial_conditions.evaluate(0)).ravel()
    current = [s[0] for var, s in model.y_slices.items() if var.name == "Current variable [A]"]
    if len(current) != 1 or np.any(y0[current[0]] != 0):
        raise RuntimeError("Cannot verify EIS zero-current operating point")
    error = _state_error(np.delete(y0, current[0]), state)
    return np.asarray(impedance, complex), seconds, error


def _snapshot(state) -> dict:
    def value(name):
        return float(np.asarray(state[name].entries).item())

    return {
        "negative_stoichiometry": value("Average negative particle stoichiometry"),
        "positive_stoichiometry": value("Average positive particle stoichiometry"),
        "sei_thickness_m": value("X-averaged negative SEI thickness [m]"),
        "plated_lithium_mol_m3": value(
            "X-averaged negative lithium plating concentration [mol.m-3]"
        ),
        "voltage_v": value("Voltage [V]"),
        "current_a": value("Current [A]"),
    }


def _time_domain(pb, options, params, state, frequencies, amplitude):
    """Restart both signs of each drive from the same relaxed aged state."""

    def perturbation(t):
        omega = 2 * np.pi * pb.InputParameter("Hz")
        return pb.InputParameter("amplitude") * pb.sin(omega * t)

    ac = params.copy()
    ac.update({"Current function [A]": perturbation})
    sim = pb.Simulation(
        pb.lithium_ion.DFN(options=options),
        parameter_values=ac,
        solver=pb.IDAKLUSolver(rtol=1e-9, atol=1e-11),
    )
    sim.build()
    sim.built_model.set_initial_conditions_from(state)
    y0 = sim.built_model.concatenated_initial_conditions.evaluate(0)
    errors = [_state_error(y0, state)]
    impedances, drifts = [], []
    for frequency in frequencies:
        # Force solver stops at quarter periods to prevent aliasing.
        t = np.linspace(0, TD_PERIODS / frequency, TD_PERIODS * SAMPLES_PER_PERIOD + 1)
        currents, voltages = [], []
        for drive in (amplitude, -amplitude):
            sol = sim.solve(
                t_eval=t[:: SAMPLES_PER_PERIOD // 4],
                t_interp=t,
                inputs={"amplitude": drive, "Hz": frequency},
            )
            # IDA recomputes consistent algebraic values at t=0. Allow
            # ten times the TD solver absolute tolerance for this correction.
            errors.append(_state_error(sol.all_ys[0][:, 0], state, atol=1e-10))
            if sol.t[-1] < t[-1]:
                raise RuntimeError("Time-domain drive terminated prematurely")
            currents.append(sol["Current [A]"](t))
            voltages.append(sol["Voltage [V]"](t))
        # Central differences cancel baseline relaxation and even nonlinearities.
        current = (currents[0] - currents[1]) / 2
        voltage = (voltages[0] - voltages[1]) / 2
        tail = slice(t.size // 2, None)
        impedances.append(sinusoidal_impedance(t[tail], current[tail], voltage[tail], frequency))
        drifts.append(float(np.ptp((voltages[0] + voltages[1]) / 2)))
    return np.asarray(impedances), drifts, max(errors)


def _profile(pb, parameter_set, frequencies, amplitude, cycles):
    start = perf_counter()
    coupled = parameter_set == "OKane2022"
    options = {"surface form": "differential", "SEI": "solvent-diffusion limited"}
    if coupled:
        options["lithium plating"] = "partially reversible"
    params = pb.ParameterValues(parameter_set)
    params.set_initial_state(0.7)
    capacity = float(params["Nominal cell capacity [A.h]"])
    dc = params.copy()
    dc.update({"Current function [A]": pb.InputParameter("dc")})
    sim = pb.Simulation(
        pb.lithium_ion.DFN(options=options),
        parameter_values=dc,
        solver=pb.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    sim.build()
    timings = {"cold_build_s": perf_counter() - start}
    sim.solve([0, 600], inputs={"dc": 0.0})  # Compile once before timing.
    start = perf_counter()
    fresh = sim.solve([0, 600], inputs={"dc": 0.0}).last_state
    timings["warm_solve_s"] = perf_counter() - start

    # Balanced partial cycles keep nominal charge matched across the two EIS runs.
    protocol = ((capacity / 2, 1200), (-capacity / 2, 1200), (0.0, 3600))
    aged = fresh
    durations = []
    max_cycle_error = 0.0
    for _ in range(cycles):
        start = perf_counter()
        for current, seconds in protocol:
            # The DC model is autonomous. Reset only its clock at abrupt
            # current changes so IDA can resolve very short initial steps.
            sim.built_model.set_initial_conditions_from(aged)
            step = sim.solve([0, seconds], inputs={"dc": current})
            if step.termination != "final time":
                raise RuntimeError(f"Cycle terminated early ({step.termination})")
            # Algebraic variables may jump with the imposed current.
            error = _state_error(step.all_ys[0][:, 0], aged, sim.built_model.len_rhs)
            max_cycle_error = max(max_cycle_error, error)
            aged = step.last_state
        durations.append(perf_counter() - start)
    timings["cycle_s"] = durations[0]
    timings["coupled_sei_plating_cycle_s"] = durations[0] if coupled else None
    timings["all_cycles_s"] = sum(durations)
    before, after = _snapshot(fresh), _snapshot(aged)
    if after["sei_thickness_m"] <= before["sei_thickness_m"]:
        raise RuntimeError("SEI did not grow during cycling")

    eis = pb.EISSimulation(pb.lithium_ion.DFN(options=options), parameter_values=params)
    eis.build()
    z0, timings["fresh_eis_sweep_s"], err0 = _eis_sweep(eis, fresh, frequencies)
    z1, timings["aged_eis_sweep_s"], err1 = _eis_sweep(eis, aged, frequencies)
    if np.array_equal(z0, z1):
        raise RuntimeError("EIS returned identical fresh and aged spectra")
    start = perf_counter()
    td, drifts, err_td = _time_domain(pb, options, params, aged, frequencies, amplitude)
    timings["time_domain_s"] = perf_counter() - start
    max_error = complex_relative_error(z1, td)

    def pair(z):
        return [float(z.real), float(z.imag)]

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "pybamm_version": pb.__version__,
        "parameter_set": parameter_set,
        "chemistry": "lithium_ion",
        "cell": "LG M50, graphite / NMC, isothermal DFN",
        "options": options,
        "mesh_points": {k: sim.var_pts[k] for k in ("x_n", "x_s", "x_p", "r_n", "r_p")},
        "temperature_k": float(params["Ambient temperature [K]"]),
        "nominal_capacity_ah": capacity,
        "disclaimer": (
            "The parameter set uses illustrative SEI fits and makes no claim of true "
            "cell parameter values. This rested simulation cannot establish real "
            "plating, degradation rates or impedance under charging."
        ),
        "protocol": {
            "initial_soc": 0.7,
            "initial_rest_s": 600,
            "cycles": cycles,
            "cycle_current_a_duration_s": protocol,
            "td_amplitude_a": amplitude,
            "td_periods_per_sign": TD_PERIODS,
            "td_physical_s": sum(2 * TD_PERIODS / f for f in frequencies),
        },
        "handoff": {
            "fresh": before,
            "aged": after,
            "max_abs_scaled_state_error": {
                "cycle_differential": max_cycle_error,
                "fresh_eis": err0,
                "aged_eis": err1,
                "aged_td": err_td,
            },
        },
        "impedance_format": "[real, imaginary] in ohms",
        "spectra": [
            {
                "frequency_hz": f,
                "fresh_eis": pair(a),
                "aged_eis": pair(b),
                "aged_td": pair(c),
                "relative_complex_error": float(abs(b - c) / abs(c)),
                "baseline_drift_v": drift,
            }
            for f, a, b, c, drift in zip(frequencies, z0, z1, td, drifts, strict=True)
        ],
        "max_relative_complex_error": max_error,
        "timings": timings,
        "peak_rss_mb": peak_rss * (1 if sys.platform == "darwin" else 1024) / 1e6,
        "thread_env": {name: os.getenv(name) for name in THREAD_VARS},
    }


def run_preflight(
    parameter_set: str = "Chen2020",
    frequencies: Sequence[float] = FREQUENCIES,
    *,
    amplitude: float = 0.01,
    cycles: int = 1,
    single_thread: bool = False,
) -> dict:
    """Run locally with telemetry disabled. Single-thread mode sets process env."""
    frequencies = tuple(float(f) for f in frequencies)
    if parameter_set not in PARAMETER_SETS:
        raise ValueError("Unknown parameter set")
    if not frequencies or any(not math.isfinite(f) or f <= 0 for f in frequencies):
        raise ValueError("Frequencies must be finite and positive")
    if not math.isfinite(amplitude) or amplitude <= 0 or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("Use a positive amplitude and at least one cycle")
    os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
    if single_thread:
        os.environ.update(dict.fromkeys(THREAD_VARS, "1"))
    try:
        import pybamm as pb
    except ImportError as exc:
        raise RuntimeError(f"PyBaMM and its dependencies are required ({exc})") from exc
    if metadata.version("pybamm") != pb.__version__ or not hasattr(pb, "EISSimulation"):
        raise RuntimeError("Verify the installed PyBaMM version and EISSimulation support")

    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1) if single_thread else nullcontext():
        try:
            return _profile(pb, parameter_set, frequencies, amplitude, cycles)
        except pb.SolverError as exc:
            raise RuntimeError(f"PyBaMM solve failed for {parameter_set} ({exc})") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="JSON report path")
    parser.add_argument("--parameter-set", choices=PARAMETER_SETS, default="Chen2020")
    parser.add_argument("--frequencies", type=float, nargs="+", default=FREQUENCIES, metavar="HZ")
    parser.add_argument("--amplitude", type=float, default=0.01, help="Peak AC current in A")
    parser.add_argument("--cycles", type=int, default=1, help="Number of partial aging cycles")
    parser.add_argument(
        "--single-thread",
        action="store_true",
        help="Limit BLAS and OpenMP to one thread",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    path = args.pop("out")
    try:
        report = run_preflight(**args)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
