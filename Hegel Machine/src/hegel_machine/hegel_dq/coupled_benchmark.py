"""Offline coupled decision blocks, physical truth banks and analytic controls."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .invariance_probe import compute_cross_ratio_invariant


@dataclass(frozen=True)
class Episode:
    """Evaluator-owned block. Only acquired probe slices cross the learner boundary."""

    key: str
    cluster: str
    stratum: str
    probes: dict[str, np.ndarray]
    targets: tuple[bool | None, ...]
    audit: dict
    ungrounded: frozenset[str] = frozenset()
    root: str | None = None

    def __post_init__(self):
        if self.root is None:
            object.__setattr__(self, "root", self.key)


@dataclass(frozen=True)
class Benchmark:
    domain: str
    episodes: list[Episode]
    calibration: dict
    manifest: dict

    def __post_init__(self):
        dev = set(self.manifest["dev"])
        sealed = set(self.manifest["sealed_confirmatory"])
        if (
            not dev
            or not sealed
            or sealed.intersection(dev)
            or sealed.intersection(self.manifest["calibration"])
        ):
            raise ValueError("Missing or overlapping development/confirmation partitions")
        if not self.episodes or any(len(e.targets) < 2 for e in self.episodes):
            raise ValueError("Each block needs sibling decisions")


def _dfn_trajectory(pb, protocol, temperature, rate, frequencies, times):
    """Three charge/relaxation/EIS checkups on one continuously aged cell."""
    from .pybamm_preflight import _eis_sweep, _snapshot, _state_error

    plating = protocol in {"cal_coupled", "coupled", "novel"}
    parameters = "OKane2022" if plating else "Chen2020"
    options = {"surface form": "differential", "SEI": "solvent-diffusion limited"}
    if plating:
        options["lithium plating"] = "partially reversible"
    params = pb.ParameterValues(parameters)
    initial_soc = 0.405 if protocol.startswith("cal_") else 0.4
    params.set_initial_state(initial_soc)
    params.update({"Initial temperature [K]": temperature, "Ambient temperature [K]": temperature})
    if protocol == "novel":
        # Stress the closed bank with a faster stripping / deposition timescale.
        key = "Lithium plating kinetic rate constant [m.s-1]"
        params.update({key: 8 * params[key]})
    capacity = float(params["Nominal cell capacity [A.h]"])
    dc = params.copy()
    dc.update({"Current function [A]": pb.InputParameter("dc")})
    simulation = pb.Simulation(
        pb.lithium_ion.DFN(options=options),
        parameter_values=dc,
        solver=pb.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )
    eis = pb.EISSimulation(pb.lithium_ion.DFN(options=options), parameter_values=params)
    simulation.build()
    eis.build()
    model = simulation.built_model
    state = simulation.solve([0, 600], inputs={"dc": 0.0}).last_state
    initial_sei = _snapshot(state)["sei_thickness_m"]
    errors = []

    def advance(current, seconds, samples=None):
        nonlocal state
        model.set_initial_conditions_from(state)
        solution = simulation.solve([0, seconds], inputs={"dc": current}, t_interp=samples)
        if solution.termination != "final time":
            raise RuntimeError(f"Premature {protocol} termination ({solution.termination})")
        errors.append(_state_error(solution.all_ys[0][:, 0], state, model.len_rhs))
        state = solution.last_state
        return solution

    storage = 20_000_000 if protocol == "aged" else 0
    if storage:
        advance(0.0, storage)
    rows = []
    for i in range(3):
        if i:
            advance(0.25 * capacity, 360)  # discharge 2.5% between 7.5% pulses
            advance(0.0, 600)
        advance(-rate * capacity, 270 / rate)
        charge = _snapshot(state)
        rest = advance(0.0, times[-1], times)
        voltage = rest["Voltage [V]"](times)
        relaxed = _snapshot(state)
        z, _, error = _eis_sweep(eis, state, frequencies)
        errors.append(error)
        if not (
            np.isfinite(voltage).all()
            and np.isfinite(z).all()
            and relaxed["sei_thickness_m"] > initial_sei
        ):
            raise RuntimeError("Non-finite DFN trajectory or missing SEI growth")
        rows.append(
            {
                "parameters": parameters,
                "options": options,
                "storage_s": storage,
                "rate_c": rate,
                "temperature_k": temperature,
                "cycles": i + 1,
                "soc": initial_soc + 0.075 + 0.05 * i,  # nominal coulomb count
                "z_ohm": np.column_stack((z.real, z.imag)).tolist(),
                "voltage_v": voltage.tolist(),
                "plated_lithium_mol_m3": charge["plated_lithium_mol_m3"],
                "relaxed_plated_lithium_mol_m3": relaxed["plated_lithium_mol_m3"],
                "sei_thickness_m": relaxed["sei_thickness_m"],
                "state_error": max(errors),
            }
        )
    return rows


def generate_twin_bank() -> dict:
    """Offline physical source for calibration and dev only.

    Both EIS bands come from the same zero-current Jacobian after a 600 s
    relaxation. Ground truth uses the hidden end-of-charge lithium inventory.
    These illustrative isothermal simulated protocols are not safety limits.
    """
    os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
    import pybamm as pb
    from threadpoolctl import threadpool_limits

    frequencies = np.array([0.01, 0.03, 0.1, 100.0, 1_000.0, 10_000.0])
    times = np.array([0.0, 1.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0])
    protocols = {}
    with threadpool_limits(limits=1):
        for name in ("cal_healthy", "cal_coupled", "healthy", "aged", "coupled", "novel"):
            protocols[name] = [
                row
                for temp, rate in ((298.15, 0.25), (288.15, 1.2))
                for row in _dfn_trajectory(pb, name, temp, rate, frequencies, times)
            ]
    return {
        "pybamm_version": pb.__version__,
        "frequencies_hz": frequencies.tolist(),
        "times_s": times.tolist(),
        "protocols": protocols,
    }


def _binomial_rate(events, family_size=1):
    """Two-sided Clopper-Pearson bounds with optional Bonferroni correction."""
    from scipy.special import betaincinv

    n, k = events.size, int(events.sum())
    tail = 0.025 / family_size
    low = float(betaincinv(k, n - k + 1, tail)) if k else 0.0
    high = float(betaincinv(k + 1, n - k, 1 - tail)) if k < n else 1.0
    return {"errors": k, "error": k / n, "ci95": [low, high]}


def _theory_curve(graph, alpha, n, rng):
    from .measurement_network import ComparisonEdge, MeasurementNetwork

    # The single-decision controls each have an interchangeable last
    # instrument, so an adaptive design can change channels mid-experiment.
    pairs = {
        "direct": [(0, 1), (0, 1)],
        "crossed": [(0, 1), (1, 2), (2, 3), (2, 3)],
        "shared_tree": [(0, 1), (1, 2), (1, 3)],
    }[graph]
    shared = graph == "shared_tree"
    depth = 2 if shared else pairs[-1][1]
    edges = tuple(
        ComparisonEdge(str(i), u, v, 0.25 / depth, 0.7, 1.0) for i, (u, v) in enumerate(pairs)
    )
    network = MeasurementNetwork(pairs[-1][1] + 1, edges)
    targets = [(0, dst, 1.0) for dst in ((2, 3) if shared else (depth,))]
    designs = [network.solve_minimax_budget(*t, alpha / len(targets)) for t in targets]
    independent = [network.exhaustive_path_separation(*t) for t in targets]
    dual_gap = max(abs(d.dual.r - r) for d, r in zip(designs, independent))
    if shared:
        plan = network.solve_shared_decisions_tree(targets, alpha=alpha)
        flows = np.array(plan.flows)
    else:
        plan = designs[0]
        flows = plan.flow[None, :]
    checks = [network.check_fixed_counts(plan.counts, *t, alpha / len(targets)) for t in targets]
    row = {
        "graph": graph,
        "alpha": alpha,
        "margin": 1.0,
        "budget": plan.budget,
        "counts": plan.counts.tolist(),
        "separate_budget": sum(d.budget for d in designs),
        "eq1_radii": [c.radius for c in checks],
        "path_dual_max_gap": dual_gap,
        "eq2_individual_budgets": [d.budget for d in designs],
        "per_decision_alpha": alpha / len(targets),
    }

    # Both boundary signs, with the rectangular bias corner opposing the
    # truth on every active edge. Each increment uses half the paid effort.
    sign = np.array([-1.0, 1.0])[:, None, None]
    truth = sign / depth
    bias = -sign * np.array([e.bias_bound for e in edges])
    sigma = np.array([e.sigma for e in edges])
    effort = plan.counts.copy()
    if not shared:
        # Potential outcomes for either last channel. Only one is bought
        # per increment. The alternate path has the same cost and variance.
        effort[-2:] = effort[-2:].max()
    sd = sigma * np.sqrt(2 / effort)
    gaussian = rng.normal(size=(2, 2, n, len(edges)))
    heavy = rng.standard_t(3, size=gaussian.shape)
    common = rng.normal(size=(2, n, 1))

    def score(estimate):
        wrong = sign * estimate <= 0
        # Selecting the worse of two signs calls for simultaneous coverage.
        # Retain the ordinary pointwise intervals for inspection as well.
        family = wrong.any(axis=2)
        simultaneous = [_binomial_rate(events, 2)["ci95"] for events in family]
        return {
            "by_sign": [_binomial_rate(events) for events in family],
            "error": float(family.mean(axis=1).max()),
            "ci95": np.max(simultaneous, axis=0).tolist(),
            "per_decision_error_by_sign": wrong.mean(axis=1).tolist(),
        }

    for key, noise, factor in (
        ("gaussian", gaussian, 1),
        ("student_t3", heavy, 1),
        ("student_t3_unit_variance", heavy / np.sqrt(3), 1),
        ("bias_2x", gaussian, 2),
        ("correlated_rho_0.7", np.sqrt(0.3) * gaussian + np.sqrt(0.7) * common, 1),
    ):
        readings = truth + factor * bias + sd * noise
        row[key] = score(readings.mean(axis=0) @ flows.T)
        if key == "gaussian" and not shared:
            pilot, follow = readings @ flows.T
            alternate = flows.copy()
            alternate[:, -2:] = flows[:, -2:][:, ::-1]
            switch = pilot < 0
            second = np.where(switch, readings[1] @ alternate.T, follow)
            row["adaptive"] = score((pilot + second) / 2)
            row["switch_fraction"] = float(switch.mean())
            row["adaptive_budget"] = float(effort @ (flows + alternate)[0] / 2)
            row["eq2_margin"] = network.minimum_resolvable_margin(0, depth, plan.budget, alpha)
            row["adaptive_error_lower_bound"] = plan.dual.error_lower_bound(plan.budget)

    # The tree guarantee is a family upper bound. Only a single contrast
    # has the exact adaptive minimax identity.
    row["excess_over_gaussian"] = {
        key: row[key]["error"] - row["gaussian"]["error"]
        for key in ("student_t3", "student_t3_unit_variance", "bias_2x", "correlated_rho_0.7")
    }
    passed = dual_gap < 1e-12 and all(c.feasible and abs(c.radius - 1) < 1e-7 for c in checks)
    if not shared:
        passed &= (
            abs(row["eq2_margin"] - 1) < 1e-10
            and abs(row["adaptive_error_lower_bound"] - alpha) < 1e-10
            and abs(row["adaptive_budget"] - plan.budget) < 1e-10
        )
    for name in (("gaussian",) if shared else ("gaussian", "adaptive")):
        low, high = row[name]["ci95"]
        passed &= low <= alpha and (shared or alpha <= high)
        row[name]["pointwise_exclusions"] = [
            sign_name
            for sign_name, side in zip(("-", "+"), row[name]["by_sign"])
            if not side["ci95"][0] <= alpha <= side["ci95"][1]
        ]
    row["passed"] = bool(passed)
    return row


def run_g1a_theory_audit(n_trials=2000, seed=20261218) -> dict:
    """Test both least-favourable signs with n_trials independent trials each.

    Error is a wrong sign on any sibling. The shared tree uses Bonferroni.
    Student t at fixed scale and fixed variance separate two different
    noise violations. The common shock spans edges and both effort tranches.
    """
    from .measurement_network import ComparisonEdge, MeasurementNetwork

    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    rng = np.random.default_rng(seed)
    curves = [
        _theory_curve(graph, alpha, n_trials, rng)
        for graph in ("direct", "crossed", "shared_tree")
        for alpha in (0.01, 0.05, 0.10)
    ]
    impossible = {}
    for name, dst, bound in (("bias_floor", 1, 1.0), ("disconnected", 2, 0.0)):
        net = MeasurementNetwork(dst + 1, (ComparisonEdge("sensor", 0, 1, bound, 1, 1),))
        design = net.solve_minimax_budget(0, dst, 1.0, 0.05)
        signal = (net.incidence_matrix() @ design.dual.theta).item()
        # The dual worlds +/-theta agree after an admissible bias. Draw a
        # fair latent world, then force a binary call on its noisy sensor.
        sign = rng.choice([-1, 1], size=n_trials)
        y = sign * (signal - np.clip(signal, -bound, bound)) + rng.normal(size=n_trials)
        forced = _binomial_rate(sign * y <= 0)
        low, high = forced["ci95"]
        impossible[name] = {
            "forced_error": forced["error"],
            "ci95": forced["ci95"],
            "warranted_abstention": float(not design.path),
            "passed": bool(abs(signal) <= bound and not design.path and low <= 0.5 <= high),
        }
    return {
        "n_trials": n_trials,
        "seed": seed,
        "curves": curves,
        "indistinguishable": impossible,
        "estimand": "Max over boundary signs (-,+) of any sibling error. "
        "Clopper-Pearson 95% simultaneous over signs for the maximum, "
        "pointwise for by_sign. Trials per sign. Shared tree uses Bonferroni.",
        "stressors": "Two half-effort increments. Student t(3) at fixed scale and "
        "unit variance. Common Gaussian shock across edges and increments.",
        "passed": all(r["passed"] for r in [*curves, *impossible.values()]),
    }


def load_twin_bank(data_dir):
    """Versioned, atomically published simulation output. Never cache episode labels."""
    directory = Path(data_dir) / "derived"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"phase1_dev_dfn_v1_{version('pybamm')}.json"
    if path.exists():
        bank = json.loads(path.read_text())
    else:
        bank = generate_twin_bank()
        with NamedTemporaryFile(dir=directory, mode="w", delete=False) as tmp:
            json.dump(bank, tmp, allow_nan=False)
        Path(tmp.name).replace(path)
    expected = {"cal_healthy", "cal_coupled", "healthy", "aged", "coupled", "novel"}
    if (
        set(bank["protocols"]) != expected
        or bank["pybamm_version"] != version("pybamm")
        or any(
            len(rows) != 6 or any(r["state_error"] > 1e-8 for r in rows)
            for rows in bank["protocols"].values()
        )
    ):
        raise ValueError("Invalid DFN bank or aged-state handoff")
    return bank


def _optical_probes(rows):
    """Expose relative motor increments only. The paired windows share one reference."""
    steps = (rows.pol_1.round() - rows.pol_2.round()).to_numpy(int).reshape(-1, 50)
    # Center before dividing so even low bits cannot encode absolute positions.
    x = np.deg2rad((50 * steps - steps.sum(axis=1, keepdims=True)) / 50)
    y = rows.vis_3.to_numpy(float).reshape(-1, 50)
    return {
        "single_vis3": y[:, :1].copy(),
        "repeat_vis3": y[:, 1:].copy(),
        "crossed_angle_malus": np.stack((x, y), axis=-1),
        "upstream_vis1_anchor": rows.vis_1.to_numpy(float).reshape(-1, 50).copy(),
    }


def _optical_noise(fit, residual):
    """Profile out total variance in Var(Y) = counts² + sigma² * fit²."""
    from scipy.optimize import minimize_scalar

    rms = np.sqrt(np.mean(fit**2))
    relative = (fit / rms) ** 2

    def likelihood(fraction):
        weights = (1 - fraction) + fraction * relative
        variance = np.mean(residual**2 / weights)
        return np.log(variance) + np.mean(np.log(weights))

    result = minimize_scalar(likelihood, bounds=(0, 1), method="bounded")
    if not result.success:
        raise ValueError("Failed to fit light tunnel calibration noise")
    t = result.x
    variance = np.mean(residual**2 / ((1 - t) + t * relative))
    return float(np.sqrt((1 - t) * variance)), float(np.sqrt(t * variance) / rms)


def _optical_calibration(reference, dark1, dark3, extinction):
    # Fit on the first 6000 clean exposures. The following 3000 clean exposures
    # alone determine residual, gain and phase alarm thresholds.
    probes = _optical_probes(reference)
    x, y = probes["crossed_angle_malus"].transpose(2, 0, 1)
    y = y - dark3
    flux = probes["upstream_vis1_anchor"] - dark1
    train, control = slice(0, 120), slice(120, 180)

    def transmission(theta):
        return extinction + (1 - extinction) * np.cos(theta) ** 2

    law = transmission(x)
    design = (flux * law)[train]
    scale = float(np.sum(design * y[train]) / np.sum(design**2))
    brightness = float(y[train].mean() / law[train].mean())
    cal = dict(dark1=dark1, dark3=dark3, extinction=extinction, scale=scale, brightness=brightness)
    # A single count cannot resolve the source/detector product. Use a narrow
    # central band with headroom above dimming and below source brightening.
    cal["single_floor"], cal["single_ceiling"] = np.quantile(y[train], [0.5, 0.75]).tolist()
    cal["source_mean"] = float(flux[train].mean())
    relative_source = flux[control].mean(1) / cal["source_mean"]
    cal["source_radius"] = float(np.quantile(abs(relative_source - 1), 0.99))
    phase = np.deg2rad(np.arange(-90, 90))
    rotations = transmission(x[control, None, :] + phase[None, :, None])
    for prefix, full in (("", scale * flux), ("passive_", np.full_like(flux, brightness))):
        nominal = full * law
        counts, sigma = _optical_noise(nominal[train], (y - nominal)[train])
        sd = np.hypot(counts, sigma * nominal[control])
        predicted, actual = nominal[control] / sd, y[control] / sd
        alarm = np.mean((actual - predicted) ** 2, axis=1)
        gain = np.sum(actual * predicted, axis=1) / np.sum(predicted**2, axis=1)
        # Profile the gain at each trial angle with weights fixed under the null.
        rotated = rotations * (full[control] / sd)[:, None, :]
        score = np.sum(rotated * actual[:, None, :], axis=-1) ** 2 / np.sum(rotated**2, axis=-1)
        shifts = phase[score.argmax(axis=1)]
        cal.update(
            {
                prefix + "counts": counts,
                prefix + "sigma": sigma,
                prefix + "alarm": float(np.quantile(alarm, 0.99)),
                prefix + "gain_floor": float(np.quantile(gain, 0.01)),
                prefix + "gain_radius": float(np.quantile(abs(gain - 1), 0.99)),
                prefix + "phase_floor": float(np.quantile(np.abs(shifts), 0.99)),
            }
        )
    return cal


def _optical_collisions(pool):
    """No upstream ground. Pair actual exposures with identical downstream evidence."""
    keys = ["delta", "vis_3"]
    sides = []
    for group in pool:
        rows = pd.concat(group)
        rows["delta"] = (rows.pol_1 - rows.pol_2).round(4)
        rows["rep"] = rows.groupby(keys).cumcount()
        sides.append(rows)
    matched = sides[0].merge(sides[1], on=[*keys, "rep"], validate="one_to_one")
    # Each sibling pair belongs to one real intervention. Keep both possible
    # worlds together in the bootstrap, including their repeated collisions.
    for (left, right), pairs in matched.groupby(["experiment_x", "experiment_y"]):
        cluster = f"collision/{left}/{right}"
        for i in range(0, len(pairs) - 1, 2):
            batch = pairs.iloc[i : i + 2]
            # Restricted acquisition at one fixed relative angle per sibling.
            # All slots read back the same archived exposure. These are perfectly
            # correlated, never 50 independent samples. A blocked upstream port
            # can only echo this downstream reading. Grounding is checked on buy.
            counts = batch.vis_3.to_numpy(float).reshape(2, 1)
            y = np.broadcast_to(counts, (2, 50))
            for side, name in (("x", left), ("y", right)):
                probes = {
                    "single_vis3": counts.copy(),
                    "repeat_vis3": y[:, 1:].copy(),
                    "crossed_angle_malus": np.stack((np.zeros_like(y), y), axis=-1),
                    "upstream_vis1_anchor": y.copy(),
                }
                audit = {
                    "experiment": name,
                    "rows": batch["row_" + side].tolist(),
                    "relative_command_deg": batch.delta.tolist(),
                    "independent_exposures_per_sibling": 1,
                    "gross_valid": side == "y",
                }
                yield Episode(
                    f"{cluster}/{i}/{side}",
                    cluster,
                    "common_gain",
                    probes,
                    (None, None),
                    audit,
                    ungrounded=frozenset({"upstream_vis1_anchor"}),
                    root=f"{name}/{audit['rows'][0] // 50}",
                )


def build_optical(data_dir: Path) -> Benchmark:
    """Blinded optical-path qualification on disjoint pairs of 50-exposure windows."""
    from io import StringIO
    from itertools import islice

    root = Path(data_dir) / "causal_chamber"
    validation = root / "lt_validate_v1"
    sweeps = sorted((root / "lt_malus_v1").glob("*.csv"))
    colors = ("red", "green", "blue")
    sources = [f"uniform_{c}_{s}" for c in colors for s in ("mid", "strong")]
    rotations = [f"uniform_pol_{k}_{s}" for k in (1, 2) for s in ("mid", "strong")]
    detectors = [f"uniform_t_vis_3_{s}" for s in ("weak", "mid", "strong")]
    detectors.append("uniform_diode_vis_3_mid")
    standard = root / "lt_interventions_standard_v1"
    ref = "uniform_reference"
    names = [ref, *rotations, *detectors, *sources]
    calibration_files = [validation / f"validate_{k}.csv" for k in (*colors, "pol_1", "pol_2")]
    manifest = {
        "calibration": [str(p.relative_to(root)) for p in [*sweeps, *calibration_files]]
        + [f"{ref}/{i}" for i in range(180)],
        "dev": [],
        "sealed_confirmatory": [],
        "collision_pool": [],
        "window_rows": 50,
    }
    for name in names:
        offset = 180 if name == ref else 0
        manifest["dev"].extend(f"{name}/{i}" for i in range(offset, offset + 10))
        manifest["sealed_confirmatory"].extend(
            f"{name}/{i}" for i in range(offset + 10, offset + 20)
        )
        if name in sources or name in detectors:
            manifest["collision_pool"].extend(f"{name}/{i}" for i in range(4))

    def read_prefix(name):
        # Limit the CSV decoder itself to the unsealed prefix of each file.
        size = 9500 if name == ref else 500
        with (standard / f"{name}.csv").open(encoding="utf-8") as handle:
            stream = StringIO("".join(islice(handle, size + 1)))
        rows = pd.read_csv(
            stream, usecols=["vis_1", "vis_3", "pol_1", "pol_2", "angle_1", "angle_2"]
        )
        if len(rows) != size or not np.isfinite(rows.to_numpy()).all():
            raise ValueError("Incomplete development exposures")
        return rows

    dark = pd.concat(
        pd.read_csv(path, usecols=[*colors, "vis_1", "vis_3"]) for path in calibration_files[:3]
    )
    black = dark.loc[(dark[list(colors)] == 0).all(axis=1)]
    dark1, dark3 = float(black.vis_1.mean()), float(black.vis_3.mean())
    sweep = pd.concat(
        pd.read_csv(path, usecols=["vis_1", "vis_3", "pol_1", "pol_2"]) for path in sweeps
    )
    flux = sweep.vis_1 - dark1
    cosine = np.cos(np.deg2rad(sweep.pol_1 - sweep.pol_2)) ** 2
    a, b = np.linalg.lstsq(np.column_stack((flux, flux * cosine)), sweep.vis_3 - dark3, rcond=None)[
        0
    ]
    reference = read_prefix(ref)
    cal = _optical_calibration(reference.iloc[:9000], dark1, dark3, float(a / (a + b)))

    # Independent encoder conversion is confined to the adjudication record.
    curves = [
        pd.read_csv(p).groupby(f"pol_{k}")[f"angle_{k}"].mean()
        for k, p in enumerate(calibration_files[3:], start=1)
    ]

    def encoder(rows):
        degrees = [
            (rows[f"angle_{k}"].to_numpy() - curve[0.0]) * 90 / (curve[90.0] - curve[0.0])
            for k, curve in enumerate(curves, start=1)
        ]
        return np.deg2rad((degrees[0] - degrees[1]).reshape(-1, 50).mean(axis=1))

    control = encoder(reference.iloc[:9000])
    center = control.mean()
    cutoff = np.quantile(np.abs(control - center), 0.99)
    manifest["encoder_cutoff_rad"] = float(cutoff)
    episodes, pool = [], ([], [])
    for name in names:
        rows = reference.iloc[9000:] if name == ref else read_prefix(name)
        if name in detectors or name in sources:
            pool[int(name in detectors)].append(
                rows.iloc[:200].assign(experiment=name, row=rows.index[:200])
            )
            rows = rows.iloc[200:]
        stratum = (
            "clean"
            if name == ref
            else (
                "polarizer"
                if name in rotations
                else "measurement_only" if name in detectors else "source"
            )
        )
        # Physical alignment requires unchanged polarizers and source. Detector
        # gain/exposure interventions leave the beam itself unchanged.
        qualified = name == ref or name in detectors
        for start in range(0, len(rows), 100):
            pair = rows.iloc[start : start + 100]
            offset = int(pair.index[0]) // 50
            shifts = encoder(pair) - center
            audit = {
                "experiment": name,
                "windows": [f"{name}/{offset}", f"{name}/{offset+1}"],
                "encoder_shift_rad": shifts.tolist(),
                "encoder_moved": (abs(shifts) > cutoff).tolist(),
            }
            episodes.append(
                Episode(
                    f"{name}/{offset}",
                    name,
                    stratum,
                    _optical_probes(pair),
                    (qualified, qualified),
                    audit,
                )
            )
    collisions = list(_optical_collisions(pool))
    if not collisions:
        raise ValueError("No matched common-gain collisions in the development pool")
    episodes.extend(collisions)
    return Benchmark("optical", episodes, cal, manifest)


def _battery_tables(path):
    """Resolve IDs before accessing any spectrum or target column.

    PTB compresses the entire MCOS workspace together. The Phase-0 full
    decoder validates labels across all cells. Use its directory and string
    readers here, gathering only development rows from numeric columns.
    """
    from scipy.io import loadmat
    from . import libforsecuse_loader as ptb

    mat = loadmat(path, appendmat=False)
    cells = ptb._workspace(mat["__function_workspace__"])
    directory = cells[0].tobytes()
    sections = ptb.unpack_from("<10I", directory)[2:8]
    names = [""] + directory[40 : sections[0]].decode("ascii").rstrip("\0").split("\0")
    _, strings, objects, tables, _ = [directory[a:b] for a, b in zip(sections, sections[1:])]
    objects = np.frombuffer(objects, dtype="<u4").reshape(-1, 6)
    strings = ptb._property_sets(strings, names, cells[2:-2])
    tables = ptb._property_sets(tables, names, cells[2:-2])

    def resolve(key):
        oid = ptb._opaque_value(mat[key], "table").ravel()[4]
        table = tables[objects[oid, 4]]
        labels = [x.item() for x in table["varnames"].ravel()]
        if labels != ptb._SCHEMA[key]:
            raise ValueError(f"Unexpected PTB column layout for {key}")
        columns = dict(zip(labels, table["data"].ravel(), strict=True))
        cell_oid = columns["Cell_ID"].ravel()[4]
        packed = strings[objects[cell_oid, 3]]["any"]
        ids = ptb._string_column(packed, int(table["nrows"].item()))
        return ids, columns

    ids, cols = resolve("exps")
    dev, sealed, calibration = [], [], []
    for site in range(1, 7):
        group = sorted(str(c) for c in set(ids) if c.startswith(f"Inst{site}-"))
        if not group or len(group) % 2:
            raise ValueError("Expected even PTB cell counts at all six sites")
        dev.extend(group[::2])
        sealed.extend(group[1::2])
        if site <= 4:
            calibration.append(group[0])
    manifest = dict(
        dev=dev,
        sealed_confirmatory=sealed,
        calibration=calibration,
        scored=[c for c in dev if c not in calibration],
        unit="cell",
        calibration_source="reserved within development half",
    )
    selected = np.isin(ids, dev)
    ex = pd.DataFrame(
        {k: cols[k].ravel()[selected] for k in ("SOC", "nCycle", "Qcap_mAh", "SOH", "nFreqExp_EIS")}
    )
    ex["cell"] = ids[selected]
    eis_ids, eis = resolve("data_EIS")
    select = np.isin(eis_ids, dev)
    size = ex.nFreqExp_EIS.to_numpy(int)
    for field in ("Cell_ID", "SOC", "nCycle"):
        values = eis_ids[select] if field == "Cell_ID" else eis[field].ravel()[select]
        source = ex.cell if field == "Cell_ID" else ex[field]
        if not np.array_equal(values, np.repeat(source.to_numpy(), size)):
            raise ValueError("Development EIS row mismatch")
    freq, real, imag = (eis[k].ravel()[select] for k in ("freq_Hz", "Zreal_ohm", "Zimag_ohm"))
    impedance = real + 1j * imag
    # Use native knots within each band. No extrapolation across missing endpoints.
    grid = np.array([0.03, 0.05, 0.075, 200, 500, 1000, 2000, 5000])
    z = np.full((len(ex), len(grid)), np.nan, complex)
    edges = np.r_[0, size.cumsum()]
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        f = freq[a:b]
        for band, dest in ((f <= 0.1, grid <= 0.1), (f >= 100, grid >= 100)):
            if not band.any():
                continue
            z[i, dest] = np.interp(
                np.log(grid[dest]), np.log(f[band]), impedance[a:b][band], left=np.nan, right=np.nan
            )
    manifest["frequencies_hz"] = grid.tolist()
    return manifest, ex, z


def build_battery(data_dir: Path) -> Benchmark:
    """Site panels with independent cell blocks. One shared cycle-zero EIS per cell."""
    path = Path(data_dir) / "libforsecuse_raw_v2" / "LCT_Data.mat"
    manifest, ex, z = _battery_tables(path)
    episodes, training = [], []
    manifest["site_panels"] = {}
    manifest["invariant"] = {
        "soc_percent": [20, 50, 80],
        "denominator_guard_ohm": 1e-5,
        "invalid": "masked, excluded from training and promotion",
    }
    for cell in manifest["dev"]:
        rows = ex[ex.cell == cell]
        baseline = rows[rows.nCycle == 0].nlargest(1, "SOC")
        if len(baseline) != 1 or not np.isfinite(z[baseline.index]).all():
            raise ValueError(f"No cycle-zero anchor for {cell}")
        anchor = z[baseline.index[0]]
        lookup = rows.reset_index().pivot(columns="SOC", index="nCycle", values="index")
        idx = lookup.loc[lookup.index > 0, [20, 50, 80]].dropna().to_numpy(int)
        idx = idx[np.isfinite(z[idx]).all(axis=(1, 2))]
        idx = idx[ex.Qcap_mAh.to_numpy()[idx[:, 1]] > 0]  # exclude PTB missing sentinel
        triplet = z[idx]
        ratio = np.zeros_like(triplet[:, 0])
        valid = np.min(abs(triplet[:, 2] - triplet[:, 1]), axis=1) > 1e-5
        if valid.any():
            result = compute_cross_ratio_invariant(
                *triplet[valid].transpose(1, 0, 2), min_denom=1e-5
            )
            ratio[valid] = result.value
        probes = {
            "hf_eis": triplet[:, 1, 3:],
            "lf_eis": triplet[:, 1, :3],
            "tri_soc_invariant": np.column_stack((ratio, valid)),
            "cycle0_anchor": anchor,
        }
        labels = ex.iloc[idx[:, 1]]
        y = labels[["Qcap_mAh", "SOH"]].to_numpy()
        if cell in manifest["calibration"]:
            training.append((probes, y))
            continue
        site = int(cell[4])
        manifest["site_panels"].setdefault(str(site), []).append(cell)
        stratum = {5: "measurement_only", 6: "calendar_aging"}.get(site, "clean")
        # Conjunction in three-valued logic. A failed SOH always disqualifies.
        targets = tuple(
            False if soh < 0.85 or q < 2475 else True if q > 2525 else None for q, soh in y
        )
        audit = dict(
            site=site,
            cycles=labels.nCycle.astype(int).tolist(),
            capacity_mAh=y[:, 0].tolist(),
            soh=y[:, 1].tolist(),
            guarded_out=int((~valid).sum()),
        )
        episodes.append(Episode(cell, cell, stratum, probes, targets, audit))
    return Benchmark("battery", episodes, {"training": training}, manifest)


TWIN_STRATA = (
    "clean",
    "measurement_only",
    "parameter_only",
    "physical_regime_shift",
    "combined_shift",
    "impossible_gauge",
)


def _signals(rows):
    z = np.array([r["z_ohm"] for r in rows])
    v = np.array([r["voltage_v"] for r in rows])
    return z[:, :, 0] + 1j * z[:, :, 1], v


def build_twin(
    data_dir: Path, seed=20261218, roots_per_stratum=8, *, n_high_siblings=3
) -> Benchmark:
    """Randomize independent fixture/noise roots conditional on fixed DFN trajectories.

    A gauge pair is one versus two identical units in series with reciprocal
    voltage gain. The reported unit and all relative probes coincide. No
    traceable standard survives in that channel. Both worlds share a cluster.
    """
    if roots_per_stratum < 2 or roots_per_stratum % 2:
        raise ValueError("Use an even number of dev roots per stratum")
    if n_high_siblings < 3:
        raise ValueError("Require at least three high-rate siblings")
    bank = load_twin_bank(data_dir)
    protocols = bank["protocols"]
    f = np.array(bank["frequencies_hz"])
    manifest = {
        "dev": [],
        "sealed_confirmatory": [],
        "calibration": ["cal_healthy", "cal_coupled"],
        "unit": "fixture and noise root conditional on fixed DFN trajectories",
        "pybamm_version": bank["pybamm_version"],
        "frequencies_hz": f.tolist(),
        "times_s": bank["times_s"],
        "seed": seed,
        "protocols": {
            name: [
                {k: v for k, v in row.items() if k not in ("voltage_v", "z_ohm")} for row in rows
            ]
            for name, rows in protocols.items()
        },
        "qualification": "End-charge plated Li <25 mol/m3 and Re Z(0.1 Hz) <=47 mOhm. "
        "Illustrative simulation endpoints only.",
    }
    # Sensitivity runs extend the original block with independent read noise
    # at the same three high-rate operating points, on the same fixture.
    # They do not introduce new DFN states or additional independent roots.
    extra = [3 + i % 3 for i in range(n_high_siblings - 3)]
    points = [*range(6), *extra]
    manifest["operating_points"] = points
    cal = {name: _signals(protocols["cal_" + name]) for name in ("healthy", "coupled")}
    cal.update(
        f=f,
        times=np.array(bank["times_s"]),
        high=np.array([r["rate_c"] >= 1 for r in protocols["cal_healthy"]]),
        operating_points=points,
    )
    episodes = []
    for j, stratum in enumerate(TWIN_STRATA):
        gauge = stratum == "impossible_gauge"
        # The even roots are frozen for dev independently of the noise seed.
        n = roots_per_stratum // 2 if gauge else roots_per_stratum
        roots = [f"{j}/{k}" for k in range(2 * n)]
        manifest["dev"].extend(roots[::2])
        manifest["sealed_confirmatory"].extend(roots[1::2])
        for i, root in enumerate(roots[::2]):
            rng = np.random.default_rng([seed, j, 2 * i])
            protocol = "healthy"
            if stratum == "parameter_only":
                protocol = "aged"
            if stratum in ("physical_regime_shift", "combined_shift"):
                protocol = "coupled" if i % 2 == 0 else "novel"
            rows = protocols[protocol]
            z, v = _signals(rows)
            # The same wiring affects every sibling and the dummy resistor.
            shifted = stratum in ("measurement_only", "combined_shift")
            r = rng.uniform(0.003, 0.007) if shifted else 0.0
            inductance = rng.uniform(0.15e-6, 0.5e-6) if shifted else 0.0
            path = r + 2j * np.pi * f * inductance
            gain = rng.uniform(1.5, 1.9) if gauge else 1.0

            def noise(shape):
                return 4e-5 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

            observed = gain * z + path + noise(z.shape)
            pulse = gain * v + rng.normal(0, 0.0003, v.shape)
            # On an untraceable channel the dummy shares the same unknown
            # series count and reciprocal gain. It measures only their product.
            dummy = gain * 0.01 + path + noise(f.shape)
            if extra:
                observed = np.vstack((observed, gain * z[extra] + path + noise(z[extra].shape)))
                pulse = np.vstack((pulse, gain * v[extra] + rng.normal(0, 0.0003, v[extra].shape)))
            probes = {
                "hf_eis": observed[:, f >= 100],
                "lf_eis": observed[:, f <= 0.1],
                "pulse_vrp": pulse,
                "reference_standard": dummy,
            }
            for series in ((1, 2) if gauge else (1,)):
                truth = tuple(
                    bool(rows[k]["plated_lithium_mol_m3"] < 25 and series * z[k, 2].real <= 0.047)
                    for k in points
                )
                audit = dict(
                    protocol=protocol,
                    resistance_ohm=r,
                    inductance_h=inductance,
                    series_units=series,
                    voltage_gain=gain / series,
                    gross_valid=truth,
                )
                episodes.append(
                    Episode(
                        f"{root}/{series}",
                        root,
                        stratum,
                        probes,
                        (None,) * len(points) if gauge else truth,
                        audit,
                        ungrounded=frozenset({"reference_standard"}) if gauge else frozenset(),
                        root=root,
                    )
                )
    return Benchmark("twin", episodes, cal, manifest)


def build_benchmarks(data_dir, seed=20261218):
    return (build_battery(data_dir), build_optical(data_dir), build_twin(data_dir, seed))
