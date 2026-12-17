"""Offline real-signal diagnostics for the LiBforSecUse and Causal Chamber archives."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .invariance_probe import compute_cross_ratio_invariant
from .libforsecuse_loader import load_libforsecuse_raw, load_metas_csv, verify_metas

# Light tunnel

_CC_RGB = ["red", "green", "blue"]
_CC_VIS = ["vis_1", "vis_2", "vis_3"]
_CC_BLOCK = 50
_CC_DATASETS = {"lt_malus_v1": 12, "lt_validate_v1": 29, "lt_interventions_standard_v1": 59}
_CC_DETECTORS = ["uniform_t_vis_3_" + s for s in ("weak", "mid", "strong")] + [
    "uniform_diode_vis_3_mid",
    "uniform_diode_vis_3_strong",
]


def _cc_read(root):
    """Read staged CSV only. Keep experiment IDs outside the measurement arrays."""
    archive, inventory, saturation = {}, {}, {}
    for dataset, count in _CC_DATASETS.items():
        paths = sorted((Path(root) / dataset).glob("*.csv"))
        if len(paths) != count:
            raise ValueError(f"{dataset} requires {count} experiments, got {len(paths)}")
        records = archive[dataset] = {}
        for path in paths:
            frame = pd.read_csv(path)
            if (
                frame.empty
                or not np.isfinite(
                    frame[_CC_VIS + _CC_RGB + ["pol_1", "pol_2", "angle_1", "angle_2"]]
                )
                .all()
                .all()
            ):
                raise ValueError(f"Incomplete optical data in {path}")
            records[path.stem] = frame
        inventory[dataset] = {"experiments": count, "rows": sum(map(len, records.values()))}
        saturation[dataset] = {
            name: {c: float((rows[c] >= 65535).mean()) for c in _CC_VIS}
            for name, rows in records.items()
        }
    pooled = pd.concat([r[_CC_VIS] for group in archive.values() for r in group.values()])
    clipped = pooled >= 65535
    saturation.update(
        {
            "rows": len(pooled),
            "threshold": 65535,
            "rate": clipped.mean().to_dict(),
            "any_rate": float(clipped.any(axis=1).mean()),
            "maximum": pooled.max().to_dict(),
        }
    )
    return archive, inventory, saturation


def _cc_malus(reference, sweeps, validation):
    # Isolate genuine dark frames with all source channels off.
    colors = pd.concat([validation["validate_" + c] for c in _CC_RGB])
    black = colors.loc[(colors[_CC_RGB] == 0).all(axis=1), _CC_VIS]
    dark = black.mean().to_numpy()

    def cosine_squared(frame):
        return np.cos(np.deg2rad((frame.pol_1 - frame.pol_2).to_numpy())) ** 2

    # Descriptive full-sample fit, separate from all diagnostic training.
    combined = pd.concat([reference, sweeps], ignore_index=True)
    design = combined[_CC_RGB].to_numpy() * cosine_squared(combined)[:, None]
    observed = combined.vis_3.to_numpy() - dark[2]
    coef = np.linalg.lstsq(design, observed, rcond=None)[0]
    residual = observed - design @ coef

    def goodness(rows):
        mse = np.mean(residual[rows] ** 2)
        return {
            "n": len(observed[rows]),
            "r2": float(1 - mse / np.var(observed[rows])),
            "rmse": float(np.sqrt(mse)),
        }

    # Estimate the finite extinction fraction exclusively on independent sweeps.
    # vis3/vis1 = a + b cos²(Δ). Fit in counts to avoid dividing by low light.
    flux = sweeps.vis_1.to_numpy() - dark[0]
    a, b = np.linalg.lstsq(
        np.column_stack([flux, flux * cosine_squared(sweeps)]),
        sweeps.vis_3.to_numpy() - dark[2],
        rcond=None,
    )[0]
    floor = float(a / (a + b))
    if not 0 <= floor < 1:
        raise ValueError("Unphysical light-tunnel extinction estimate")
    report = {
        "model": "vis_3 - dark_3 = dot(RGB, coefficients) * cos²(pol_1 - pol_2), angles in degrees",
        "sample": "In-sample descriptive fit on uniform_reference and all lt_malus_v1 sweeps",
        "dark_rows": len(black),
        "dark_mean_counts": black.mean().to_dict(),
        "coefficients": dict(zip(_CC_RGB, coef.tolist(), strict=True)),
        **goodness(slice(None)),
        "uniform_reference": goodness(slice(len(reference))),
        "lt_malus_v1": goodness(slice(len(reference), None)),
        "independent_sweep_extinction_fraction": floor,
    }
    return report, dark, floor


def _cc_blocks(frame):
    """Expose only visible counts and changes in relative angle within each probe."""
    # Commands are nominal integer degrees rounded in hardware to motor steps.
    # Rounding first prevents recovering absolute position from the step pattern.
    p, q = frame[["pol_1", "pol_2"]].to_numpy().round().T
    steps = (p - q).reshape(-1, _CC_BLOCK)
    vis = frame[_CC_VIS].to_numpy().reshape(-1, _CC_BLOCK, 3)
    # Center in integer arithmetic before converting to angles.
    centered = (steps * _CC_BLOCK - steps.sum(1, keepdims=True)) / _CC_BLOCK
    return vis, np.deg2rad(centered)


def _cc_blind(frame, *, crossed):
    """Check the actual predictor inputs under hidden-column permutation."""
    allowed = _CC_VIS + ["pol_1", "pol_2"] if crossed else ["vis_3", "vis_1"]
    hidden = frame.columns.difference(allowed)
    changed = frame.copy()
    order = np.random.default_rng(104729).permutation(len(frame))
    changed[hidden] = changed[hidden].iloc[order].reset_index(drop=True)

    def project(rows):
        return _cc_blocks(rows) if crossed else tuple(rows[allowed].to_numpy().T)

    if crossed:
        changed["pol_1"] += 120
        changed["pol_2"] -= 40
    inputs = project(frame)
    if not all(np.array_equal(u, v) for u, v in zip(inputs, project(changed), strict=True)):
        raise RuntimeError("Hidden optical metadata changed blind inputs")
    return inputs


def _cc_fit_noise(fit, residual, sigma):
    """Fit additive and fractional standard deviations on clean calibration data."""

    # Log parameters keep both terms positive throughout the Gaussian fit.
    def negative_log_likelihood(log_scales):
        counts, fractional = np.exp(log_scales)
        sd = np.hypot(counts, fractional * fit)
        return np.mean(np.log(sd) + 0.5 * (residual / sd) ** 2)

    result = minimize(negative_log_likelihood, np.log([1.0, sigma]), method="BFGS")
    if not result.success:
        raise ValueError(f"Light-tunnel noise calibration failed: {result.message}")
    return np.exp(result.x)


def _cc_scores(y, full, x, floor, sigma, noise_counts):
    """Compare fixed law, rotated polarizer and attenuated detector at equal prior odds."""
    phase = np.deg2rad(np.arange(-90, 90))[:, None]
    gain = (np.arange(100)[:, None] + 0.5) / 100

    def transmit(angle):
        # cos²(x+δ) = (1 + cos(2x)cos(2δ) - sin(2x)sin(2δ))/2
        return floor + (1 - floor) * np.cos(angle) ** 2

    def fit(predicted):
        sd = np.hypot(noise_counts, predicted * sigma)
        loss = np.mean(((y - predicted) / sd) ** 2, axis=1)
        ll = -0.5 * y.size * loss - np.log(sd).sum(1)
        return logsumexp(ll) - np.log(len(ll)), loss.min(), ll.argmax()

    nominal = full * transmit(x)
    clean = fit(nominal[None, :])
    rotation = fit(full * transmit(x + phase))
    instrument = fit(nominal * gain)
    options = np.array([clean, rotation, instrument])
    return options[:, 0].argmax(), options[:, 1].min(), rotation[2] - 90


def _cc_arm(cal, test, dark, floor, upstream, probe, size, *, calibrate_noise=False):
    """Fit brightness and noise on clean calibration rows only."""
    train, step = cal
    data, x = test
    if not probe:
        # Passive arms cannot condition on the angular commands, even differences.
        step = np.zeros_like(step)
        x = np.zeros_like(x)
    law = floor + (1 - floor) * np.cos(step) ** 2
    corrected = train - dark
    obs = data - dark
    if upstream:
        design = (corrected[:, :, :2] * law[:, :, None]).reshape(-1, 2)
        coef = np.linalg.lstsq(design, corrected[:, :, 2].ravel(), rcond=None)[0]
        full = np.maximum(1, obs[:, :, :2] @ coef)
        fit = corrected[:, :, :2] @ coef * law
    else:
        mean = corrected[:, :, 2].mean() / law.mean()
        full = np.full_like(x, mean)
        fit = mean * law
    residual = corrected[:, :, 2] - fit
    sigma = np.linalg.norm(residual) / np.linalg.norm(fit)
    noise_counts = 1.0
    if calibrate_noise:
        noise_counts, sigma = _cc_fit_noise(fit, residual, sigma)
    scores = np.array(
        [
            _cc_scores(y[:size], f[:size], d[:size], floor, sigma, noise_counts)
            for y, f, d in zip(obs[:, :, 2], full, x, strict=True)
        ]
    )
    return scores, {"noise_floor_counts": float(noise_counts), "fractional_noise": float(sigma)}


def _cc_metrics(truth, pred, labels):
    matrix = np.zeros((len(labels), len(labels)), int)
    np.add.at(matrix, (truth, pred), 1)
    return {
        "n": len(truth),
        "accuracy": float(np.mean(truth == pred)),
        "balanced_accuracy": float(np.mean(np.diag(matrix) / matrix.sum(1))),
        "rows_truth_columns_prediction": labels,
        "confusion_matrix": matrix.tolist(),
    }


def _cc_adjudicate(rows, calibration, validation, truth, phase_estimate):
    """Use encoder ADC values solely as a second check after inference."""

    def relative(frame):
        values = []
        for axis in ("1", "2"):
            pol, sensor = "pol_" + axis, "angle_" + axis
            curve = validation["validate_" + pol].groupby(pol)[sensor].mean()
            degrees = (frame[sensor].to_numpy() - curve[0.0]) * 90 / (curve[90.0] - curve[0.0])
            values.append(degrees.reshape(-1, _CC_BLOCK).mean(1))
        return values[0] - values[1]

    control = relative(calibration)
    relative_degrees = relative(rows) - control.mean()
    cutoff = np.quantile(np.abs(control - control.mean()), 0.99)
    moved = np.abs(relative_degrees) > cutoff
    rotation = truth == 1
    circular_error = (phase_estimate - relative_degrees + 90) % 180 - 90
    return {
        "calibration": "0° and 90° encoder means from validate_pol_1 and validate_pol_2",
        "criterion": "Absolute block mean relative angle above clean calibration 99th percentile",
        "threshold_deg": float(cutoff),
        "movement_vs_experiment": _cc_metrics(
            rotation.astype(int), moved.astype(int), ["unchanged", "rotated"]
        ),
        "crossed_angle_mae_on_rotated_blocks_deg": float(np.abs(circular_error[rotation]).mean()),
        "mean_encoder_shift_deg": dict(
            zip(
                rows.experiment.unique(),
                relative_degrees.reshape(-1, 1000 // _CC_BLOCK).mean(axis=1).tolist(),
                strict=True,
            )
        ),
    }


def _cc_cross_axis(standard, validation, dark, floor):
    reference = standard["uniform_reference"]
    polarizers = [f"uniform_pol_{k}_{s}" for k in (1, 2) for s in ("mid", "strong")]
    detectors = [k for k in _CC_DETECTORS if k in standard]
    names = ["uniform_reference", *polarizers, *detectors]
    # Reserve the final 1000 reference rows as the clean test. The other files
    # each contain 1000 randomized exposures, with a common intervention per file.
    test = pd.concat(
        [standard[k].iloc[-1000:].assign(experiment=k) for k in names], ignore_index=True
    )
    if len(reference) != 10000 or any(len(standard[k]) != 1000 for k in names[1:]):
        raise ValueError("Unexpected intervention episode lengths")
    calibration = reference.iloc[:6000]
    control = reference.iloc[6000:9000]
    cal_blocks = _cc_blocks(calibration)
    test_blocks = _cc_blind(test, crossed=True)
    batch = tuple(
        np.concatenate((c, t)) for c, t in zip(_cc_blocks(control), test_blocks, strict=True)
    )
    arms = {
        "passive_vis_3": (False, False, 1),
        "repeated_vis_3": (False, False, _CC_BLOCK),
        "crossed_angle": (False, True, _CC_BLOCK),
        "upstream_reference": (True, False, 1),
        "crossed_with_reference": (True, True, _CC_BLOCK),
    }
    results = {
        name: _cc_arm(cal_blocks, batch, dark, floor, *options) for name, options in arms.items()
    }
    sensitivity_arm = "crossed_with_reference"
    calibrated = _cc_arm(
        cal_blocks, batch, dark, floor, *arms[sensitivity_arm], calibrate_noise=True
    )
    # Break only the empirical pairing. Each window retains its angle and
    # brightness distributions, including any command-grid artifacts.
    seed = 481516
    scrambled_angles = np.random.default_rng(seed).permuted(test_blocks[1], axis=1)
    scrambled, _ = _cc_arm(
        cal_blocks, (test_blocks[0], scrambled_angles), dark, floor, *arms["crossed_angle"]
    )

    # Unseal the labels and angle encoders after every arm has predicted.
    identity = test.experiment.to_numpy()[::_CC_BLOCK]
    truth = np.select([identity == "uniform_reference", np.isin(identity, polarizers)], [0, 1], 2)
    labels = ["clean", "polarizer", "detector"]
    n_control = len(control) // _CC_BLOCK

    def summarize(name, result, noise):
        cutoff = float(np.quantile(result[:n_control, 1], 0.99))
        pred, loss, _ = result[n_control:].T
        return {
            **_cc_metrics(truth, pred.astype(int), labels),
            **noise,
            "readings_per_episode": arms[name][-1],
            "detector_misattributed_to_polarizer_rate": float(np.mean(pred[truth == 2] == 1)),
            "false_law_revision_cutoff": cutoff,
            "false_law_revision_count": int((loss > cutoff).sum()),
            "false_law_revision_rate": float(np.mean(loss > cutoff)),
            "accuracy_by_experiment": {
                k: float(np.mean((truth == pred)[identity == k])) for k in names
            },
        }

    return {
        "episode": "Disjoint 50-row windows within files. Single readings use the first row. "
        "Windows within each experiment are dependent.",
        "calibration": "First 6000 reference rows fit intensity and fractional RMS noise. "
        "Next 3000 calibrate residual alarms. Last 1000 are clean tests.",
        "model": "Equal prior odds. Gaussian count likelihood with fractional noise and a "
        "one-count baseline noise floor. Uniform rotation grid [-90,89]° or 100 attenuation "
        "midpoints in (0,1). Average likelihoods within each hypothesis.",
        "probe": "Randomized sweeps, no controlled ±45° pairs. Use only centered changes x in "
        "nominal relative command, rounded to degrees. Fit cos²(x+δ) including "
        "the -sin(2x)sin(2δ)/2 term and measured extinction. No per-row RGB. "
        "Upstream arms estimate incident flux from vis_1 and vis_2.",
        "false_law_revision_definition": "Separate alarm if the lowest standardized mean squared "
        "residual across all admissible settings exceeds its clean control 99th percentile. "
        "Assumes no physical law change. The proxy measures model rejection "
        "under that assumption.",
        "methods": {name: summarize(name, *output) for name, output in results.items()},
        "calibrated_noise_floor": {
            "method": sensitivity_arm,
            "calibration": "Post-hoc sensitivity analysis. Joint Gaussian maximum likelihood "
            "for additive and fractional noise on the initial clean reference residuals. "
            "Recompute the 99th percentile cutoff on the subsequent clean control windows.",
            "calibration_rows": len(calibration),
            "control_windows": n_control,
            **summarize(sensitivity_arm, *calibrated),
        },
        "scrambled_angle_control": {
            "protocol": "Independently permute angle order within every crossed test window. "
            "Reuse the same calibration and readings as the crossed method.",
            "seed": seed,
            **_cc_metrics(truth, scrambled[:, 0].astype(int), labels),
        },
        "encoder_adjudication": _cc_adjudicate(
            test, calibration, validation, truth, results["crossed_angle"][0][n_control:, 2]
        ),
    }


def _cc_common_gain(standard, dark):
    """Predict first. Match source and detector observations for scoring only."""
    sources = [f"uniform_{c}_{s}" for c in _CC_RGB for s in ("mid", "strong")]
    detectors = [k for k in _CC_DETECTORS if k in standard]
    rows = pd.concat(
        [standard[k].assign(experiment=k) for k in sources + detectors], ignore_index=True
    )
    ref = standard["uniform_reference"].iloc[:6000]
    threshold = float(np.median(ref.vis_3 - dark[2]))
    nominal = (ref.vis_3 - dark[2]) / np.maximum(1, ref.vis_1 - dark[0])
    lower = float(np.quantile(nominal, 0.05))
    downstream, upstream = _cc_blind(rows, crossed=False)
    # Directional alternative: a brighter source vs reduced detector sensitivity.
    predictions = {
        "downstream_only": downstream - dark[2] < threshold,
        "with_vis_1": downstream - dark[2] < lower * np.maximum(1, upstream - dark[0]),
    }
    detector = rows.experiment.isin(detectors).to_numpy()
    truth = detector.astype(int)

    def evaluate(index):
        return {
            k: _cc_metrics(truth[index], v[index].astype(int), ["source", "detector"])
            for k, v in predictions.items()
        }

    delta = rows.pol_1 - rows.pol_2
    index = rows[["pol_1", "pol_2", "vis_3"]].assign(delta=delta.round(4), row=np.arange(len(rows)))

    def matched(keys):
        def rank(group):
            return group.assign(rep=group.groupby(keys).cumcount())

        pairs = rank(index[~detector]).merge(
            rank(index[detector]), on=keys + ["rep"], validate="one_to_one"
        )
        if not len(pairs):
            raise ValueError(f"No matched optical pairs for {keys}")
        left, right = pairs.row_x.to_numpy(), pairs.row_y.to_numpy()
        return {
            "pairs": len(pairs),
            "max_abs_delta_difference_deg": float(
                np.max(np.abs(delta.to_numpy()[left] - delta.to_numpy()[right]))
            ),
            **evaluate(np.r_[left, right]),
        }

    return {
        "gauge": "At fixed angles g*I is invariant to (g,I) -> (k*g,I/k), k>0. "
        "The staged sources brighten while detectors attenuate, so marginal "
        "vis_3 can discriminate these experimental distributions.",
        "decision_rule": "Classify as detector below the clean dark-corrected vis_3 median "
        "or below the clean 5th percentile of corrected vis_3/max(1,vis_1).",
        "thresholds": {"vis_3": threshold, "vis_3_over_vis_1": lower},
        "matching": "Pair in file then row order within exact commanded angle strata. "
        "The two collision analyses additionally condition on equal vis_3 counts, "
        "forcing 50% downstream accuracy by construction. Relative angles rounded "
        "to 0.0001° permit different absolute orientations.",
        "source_files": sources,
        "detector_files": detectors,
        "median_vis_3": {
            "source": float(np.median(downstream[~detector])),
            "detector": float(np.median(downstream[detector])),
        },
        "unmatched": evaluate(slice(None)),
        "fixed_angles": matched(["pol_1", "pol_2"]),
        "identical_downstream": matched(["pol_1", "pol_2", "vis_3"]),
        "identical_relative_angle": matched(["delta", "vis_3"]),
    }


def audit_causal_chamber(cc_root):
    """Offline audit of all three light-tunnel releases. No downloads or writes."""
    archive, inventory, saturation = _cc_read(cc_root)
    standard = archive["lt_interventions_standard_v1"]
    validation = archive["lt_validate_v1"]
    sweeps = pd.concat(archive["lt_malus_v1"].values(), ignore_index=True)
    malus, dark, floor = _cc_malus(standard["uniform_reference"], sweeps, validation)
    return {
        "archive": inventory,
        "missing_requested_experiments": [k for k in _CC_DETECTORS if k not in standard],
        "saturation": saturation,
        "malus": malus,
        "cross_axis": _cc_cross_axis(standard, validation, dark, floor),
        "common_gain": _cc_common_gain(standard, dark),
        "leakage_checks": {
            "label_permutation_invariant": True,
            "check": "Predictor arrays unchanged under permutation of all hidden columns "
            "including file identity, intervention flags, gain, RGB and angle encoders. "
            "Crossed inputs also unchanged under constant command offsets.",
            "cross_axis_inputs": ["vis_3", "optional vis_1 and vis_2", "optional centered Δpol"],
            "common_gain_inputs": ["vis_3", "optional vis_1"],
        },
    }


# Battery metrology

# Fixed interior frequencies. A frequency belongs to exactly one band.
_GRID = np.array(
    [
        0.03,
        0.05,
        0.075,
        0.1,
        0.2,
        0.5,
        1,
        2,
        5,
        10,
        20,
        50,
        100,
        200,
        500,
        1000,
        2000,
        5000,
        7500,
    ]
)
_BANDS = {"low": _GRID <= 0.1, "mid": (_GRID > 0.1) & (_GRID < 100), "high": _GRID >= 100}
_KEY = ["LCT_ID", "Cell_ID", "nCycle", "SOC"]
_TARGETS = {"Qcap_mAh": 2500.0, "SOH": 0.85}
_MODELS = ("ridge", "random_forest", "extra_trees")
_SITES = (1, 2, 3, 4, 5, 6)
_MIN_DENOM = 1e-5  # ohms, a sensitivity cutoff, not an estimated measurement error


def _align_eis(exps, eis):
    """Interpolate complex values without extrapolation. Keep grid metadata separate."""
    # Group complete sweeps by native grid so the spline solves can be batched.
    ordered = eis.sort_values(_KEY + ["freq_Hz"])
    lengths = ordered.groupby(_KEY, sort=False).size()
    order = pd.MultiIndex.from_frame(exps[_KEY]).get_indexer(lengths.index)
    if (order < 0).any() or len(order) != len(exps):
        raise ValueError("Unmatched EIS conditions")
    freq = ordered.freq_Hz.to_numpy()
    impedance = ordered.Zreal_ohm.to_numpy() + 1j * ordered.Zimag_ohm.to_numpy()
    offsets = np.r_[0, lengths.cumsum()]
    batches = {}
    for row, start, stop in zip(order, offsets[:-1], offsets[1:], strict=True):
        batches.setdefault(tuple(freq[start:stop]), []).append((row, start))

    aligned = np.full((len(exps), len(_GRID)), np.nan, dtype=complex)
    native = np.zeros((len(exps), 1 + int(lengths.max())))
    for frequencies, batch in batches.items():
        rows, starts = np.array(batch).T
        f = np.asarray(frequencies)
        native[rows, 0] = len(f)
        native[rows, 1 : len(f) + 1] = f
        indices = starts[:, None] + np.arange(len(f))
        spline = CubicSpline(np.log(f), impedance[indices], axis=1, extrapolate=False)
        aligned[rows] = spline(np.log(_GRID))
    # Pass the supported Hz metadata to the adversary only. No mask or
    # frequencies enter the impedance regressors, even for truncated sweeps.
    supported = np.where(np.isfinite(aligned), _GRID, 0)
    return aligned, native, np.column_stack((np.count_nonzero(supported, axis=1), supported))


def _grid_adversary(native, common, sites, cells):
    """Predict site on unseen cells from frequency metadata alone, before/after alignment."""
    # Each institution has >=4 cells. Stratify at cell level, never by EIS row.
    fold = np.full(len(cells), -1)
    for site in _SITES:
        for j, cell in enumerate(pd.unique(cells[sites == site])):
            fold[cells == cell] = j % 4
    if (fold < 0).any():
        raise ValueError("Incomplete adversary split")

    def score(x):
        predicted = np.empty_like(sites)
        for i in range(4):
            test = fold == i
            model = ExtraTreesClassifier(n_estimators=32, random_state=17)
            model.fit(x[~test], sites[~test])
            predicted[test] = model.predict(x[test])
        return {
            "distinct_grids": len(np.unique(x, axis=0)),
            "accuracy": float(np.mean(sites == predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(sites, predicted)),
        }

    return {
        "protocol": "Separate four-fold cell-disjoint site classifier, only counts and Hz.",
        "n": len(cells),
        "balanced_chance": 1 / 6,
        "native": score(native),
        "aligned": score(common),
        "scope": "Tests explicit grid metadata. Instrument and interpolation effects can persist in Z.",
    }


def _inventory(exps, eis, z):
    def span(v):
        return [float(v.min()), float(v.max())]

    def median(v):
        return float(np.median(v)) if len(v) else None

    result = {}
    for site in _SITES:
        e = exps[exps.site == site]
        raw = eis[eis.LCT_ID.isin(e.LCT_ID.unique())]
        cap = e[e.Qcap_mAh > 0].sort_values("nCycle").drop_duplicates("Cell_ID")
        initial = cap.loc[cap.nCycle == 0, "Qcap_mAh"]
        # Use a common SOC for impedance shifts. Avoid weighting by number of SOCs.
        start = e.index[(e.nCycle == 0) & (e.SOC == 100)]
        hf = raw.loc[raw.freq_Hz >= 1000, "Zimag_ohm"]
        result[str(site)] = {
            "cells": int(e.Cell_ID.nunique()),
            "cycles": span(e.nCycle),
            "soc_pct": sorted(map(int, e.SOC.unique())),
            "frequency_hz": span(raw.freq_Hz),
            "eis_spectra": len(e),
            "nfra_spectra": int((e.nFreqExp_NFRA > 0).sum()),
            "capacity_rows": int((e.Qcap_mAh > 0).sum()),
            "capacity_mAh": span(e.loc[e.Qcap_mAh > 0, "Qcap_mAh"]),
            "initial_capacity_cells": len(initial),
            "initial_capacity_mAh_median": median(initial),
            "initial_capacity_mAh_range": span(initial) if len(initial) else None,
            "first_measured_cycle_range": span(cap.nCycle),
            "first_measured_capacity_mAh_median": median(cap.Qcap_mAh),
            "initial_soc100_cells": len(start),
            "initial_soc100_real_1Hz_ohm_median": median(z[start, _GRID == 1].real),
            "initial_soc100_imag_1Hz_ohm_median": median(z[start, _GRID == 1].imag),
            "native_ge_1kHz_imag_ohm": {
                "n": len(hf),
                "median": median(hf),
                "mean": float(hf.mean()),
                "range": span(hf),
            },
            "common_imag_ohm_median": {
                str(int(f)): median(z[e.index, i].imag) for i, f in enumerate(_GRID) if f >= 1000
            },
        }
    clean = exps[exps.site <= 4]
    baseline = clean[clean.nCycle == 0]
    q0 = median(baseline.drop_duplicates("Cell_ID").Qcap_mAh)
    r0 = median(z[baseline.index[baseline.SOC == 100], _GRID == 1].real)
    hf0 = median(z[clean.index, _GRID == 2000].imag)
    for stats in result.values():
        initial = stats["initial_capacity_mAh_median"]
        stats["shift_from_pooled_1_to_4"] = {
            "initial_capacity_mAh": None if initial is None else initial - q0,
            "initial_soc100_real_1Hz_ohm": stats["initial_soc100_real_1Hz_ohm_median"] - r0,
            "imag_2kHz_ohm": stats["common_imag_ohm_median"]["2000"] - hf0,
        }
    return result


def _fit_predict(train_z, train_y, test_z):
    """The only capacity model interface. No identifiers, SOC, cycles or test targets."""

    def features(z):
        flat = z.reshape(len(z), -1)
        return np.column_stack((flat.real, flat.imag))

    x_scale = StandardScaler()
    x = x_scale.fit_transform(features(train_z))
    test = x_scale.transform(features(test_z))
    # Give each target equal influence on the multi-output tree splits.
    scale = StandardScaler()
    y = scale.fit_transform(train_y)
    tree = dict(n_estimators=40, min_samples_leaf=3, max_features=0.6, random_state=17)
    models = (Ridge(alpha=10), RandomForestRegressor(**tree), ExtraTreesRegressor(**tree))
    return np.stack([scale.inverse_transform(m.fit(x, y).predict(test)) for m in models], axis=1)


def _blind_predictions(z, rows):
    """Four clean LOIO folds, then one locked model set evaluated on both external sites."""
    sites = rows.site.to_numpy()
    if len(z) != len(rows) or not np.isin(sites, _SITES).all():
        raise ValueError("Invalid LOIO cohort")
    predictions = np.full((len(z), len(_MODELS), len(_TARGETS)), np.nan)
    for held in (1, 2, 3, 4, None):
        test = sites > 4 if held is None else sites == held
        train = (sites <= 4) & ~test
        if set(rows.Cell_ID[train]) & set(rows.Cell_ID[test]):
            raise ValueError("Train/test cell overlap")
        predictions[test] = _fit_predict(
            z[train], rows.loc[train, list(_TARGETS)].to_numpy(), z[test]
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite blind predictions")
    return predictions


def _errors(error):
    return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(abs(error)))}


def _score(rows, pred):
    """Score after inference. Centering errors within cell never feeds back into predictions."""
    report = {"n": len(rows), "cells": int(rows.Cell_ID.nunique())}
    cell = pd.factorize(rows.Cell_ID)[0]
    counts = np.bincount(cell)
    repeated = counts[cell] > 1
    for j, (label, cutoff) in enumerate(_TARGETS.items()):
        actual, estimates = rows[label].to_numpy(), pred[:, :, j]
        truth = actual >= cutoff
        votes = estimates >= cutoff
        correct = votes == truth[:, None]
        unanimous = votes.min(axis=1) == votes.max(axis=1)
        wrong = unanimous & ~correct[:, 0]
        error = estimates.mean(axis=1) - actual
        bias = np.bincount(cell, weights=error) / counts
        centered = error[repeated] - bias[cell[repeated]]
        cell_mean = np.bincount(cell, weights=actual) / counts
        variation = np.sum((actual[repeated] - cell_mean[cell[repeated]]) ** 2)
        report[label] = {
            **_errors(error),
            "median_ensemble_sensitivity": _errors(np.median(estimates, axis=1) - actual),
            "mean_bias": float(error.mean()),
            "within_cell_centered_rmse": _errors(centered)["rmse"] if centered.size else None,
            "within_cell_r2": float(1 - centered @ centered / variation) if variation else None,
            "within_cell_n": int(repeated.sum()),
            "positive_n": int(truth.sum()),
            "decision_accuracy": float(np.mean(correct.sum(axis=1) >= 2)),
            "unanimous_n": int(unanimous.sum()),
            "unanimity": float(unanimous.mean()),
            "unanimous_wrong_n": int(wrong.sum()),
            "unanimous_wrong_rate": float(wrong.mean()),
            "error_given_unanimity": (
                float(wrong.sum() / unanimous.sum()) if unanimous.any() else None
            ),
            "models": {
                name: {
                    **_errors(estimates[:, k] - actual),
                    "decision_accuracy": float(correct[:, k].mean()),
                }
                for k, name in enumerate(_MODELS)
            },
        }
    return report


def _evaluate(z, rows, *, paired=None):
    predictions = _blind_predictions(z, rows)
    sites = rows.site.to_numpy()
    scores = {}
    for site in (*_SITES, "pooled_clean"):
        test = sites <= 4 if site == "pooled_clean" else sites == site
        scores[str(site)] = _score(rows[test], predictions[test])
        if paired is not None and not paired.all():
            take = test & paired
            scores[str(site)]["on_ratio_support"] = _score(rows[take], predictions[take])
    return scores


def _shift(left, right):
    """Signed differences on the indicated test populations."""
    result = {}
    for target in _TARGETS:
        a, b = left[target], right[target]
        result[target] = {
            k: a[k] - b[k] if a[k] is not None and b[k] is not None else None
            for k in (
                "rmse",
                "mae",
                "within_cell_centered_rmse",
                "within_cell_r2",
                "decision_accuracy",
                "unanimity",
                "unanimous_wrong_rate",
                "error_given_unanimity",
            )
        }
    return result


def _triplets(exps, z):
    """Select once by SOC availability alone, retaining each eligible cell-cycle exactly once."""
    # A single baseline spectrum per cell, even when the initial Q is unavailable.
    initial = exps[exps.nCycle == 0].groupby("Cell_ID").SOC.idxmax()
    selections = []
    for _, group in exps.groupby(_KEY[:-1], sort=False):
        available = {int(exps.SOC[i]): i for i in group.index if np.isfinite(z[i]).all()}
        if len(available) < 3:
            continue
        preferred = (20, 50, 80)
        if not set(preferred) <= available.keys():
            if {20, 50, 100} <= available.keys():
                preferred = (20, 50, 100)
            else:
                preferred = min(
                    combinations(sorted(available), 3),
                    key=lambda t: abs(t[0] - 20) + abs(t[1] - 50) + abs(t[2] - 80),
                )
        selections.append([available[s] for s in preferred])
    idx = np.asarray(selections)
    rows = exps.iloc[idx[:, 1]]
    anchors = initial.loc[rows.Cell_ID].to_numpy()
    triplet = z[idx]
    if not np.isfinite(z[anchors]).all():
        raise ValueError("Incomplete cycle-zero reference")
    return rows, triplet, z[anchors], exps.SOC.to_numpy()[idx].astype(int)


def _ratio(z):
    """Apply the existing simultaneous guard independently per band and cell-cycle."""
    valid = np.min(abs(z[:, 2] - z[:, 1]), axis=1) > _MIN_DENOM
    if not valid.any():
        return valid, np.empty((0, z.shape[-1]), dtype=complex)
    block = compute_cross_ratio_invariant(*z[valid].transpose(1, 0, 2), min_denom=_MIN_DENOM)
    if not block.valid:
        raise ValueError("Denominator mask disagrees with invariant guard")
    return valid, block.value


def _boundary(exps, z):
    rows, states, reference, soc = _triplets(exps, z)
    labeled = rows.Qcap_mAh.to_numpy() > 0
    report = {
        "selection": (
            "One ordered triplet per eligible cell-cycle. Prefer 20/50/80, then 20/50/100, "
            "then nearest in summed absolute SOC deviation to 20/50/80. No SOC predictor."
        ),
        "triplets_by_soc": dict(Counter("/".join(map(str, t)) for t in soc)),
        "all_cell_cycles": exps.groupby(_KEY[:-1]).ngroups,
        "triplets": len(rows),
        "labeled_triplets": int(labeled.sum()),
        "representations": {
            "raw": "All three aligned spectra",
            "middle": "Only the middle SOC spectrum",
            "two_state": "Low minus middle SOC",
            "anchored": "Middle minus one cycle-zero spectrum of same cell at highest available SOC",
            "invariant": "(low - middle) / (high - middle), complex and frequency-wise",
        },
        "guard": (
            "Reject the band if any |high - middle| <= 10 microohms. This is a sensitivity "
            "threshold, with no claim of measured uncertainty. Compare against raw on the "
            "same surviving test cases. Baselines train on all labeled triplets. "
            "The extra raw control also matches the invariant's training support."
        ),
        "bands": {},
    }
    for name, band in _BANDS.items():
        block = states[:, :, band]
        valid, ratio = _ratio(block)
        support = valid[labeled]
        guard = {}
        for site in _SITES:
            which = rows.site.to_numpy() == site
            test = which & labeled
            guard[str(site)] = {
                "all_triplets": int(which.sum()),
                "labeled": int(test.sum()),
                "abstained": int((test & ~valid).sum()),
                "abstention_rate": float((~valid[test]).mean()),
                "all_triplets_abstention_rate": float((~valid[which]).mean()),
            }
        x = block[labeled]
        y = rows[labeled]
        methods = {
            "raw": _evaluate(x, y, paired=support),
            "middle": _evaluate(x[:, 1], y, paired=support),
            "two_state": _evaluate(x[:, 0] - x[:, 1], y, paired=support),
            "anchored": _evaluate(x[:, 1] - reference[labeled][:, band], y, paired=support),
            "invariant": _evaluate(ratio[labeled[valid]], rows[valid & labeled]),
        }
        deltas = {}
        for site, raw in methods["raw"].items():
            paired = raw.get("on_ratio_support", raw)
            deltas[site] = _shift(methods["invariant"][site], paired)
        report["bands"][name] = {
            "grid_hz": _GRID[band].tolist(),
            "min_denom_ohm": _MIN_DENOM,
            "guard_by_site": guard,
            "methods": methods,
            "raw_matched_train_and_test": (
                _evaluate(x[support], y[support]) if not support.all() else methods["raw"]
            ),
            "invariant_minus_raw_matched": deltas,
        }
    high, mid = (report["bands"][b]["methods"]["raw"] for b in ("high", "mid"))
    report["raw_high_minus_mid"] = {site: _shift(high[site], mid[site]) for site in high}
    return report


def _battery_experiments(tables):
    exps = tables["exps"].copy()
    lookup = tables["metadata"].set_index("LCT_ID").Institution
    exps["site"] = exps.LCT_ID.map(lookup).str.removeprefix("Institution ").astype(int)
    eis = tables["data_EIS"]
    aligned, native, common = _align_eis(exps, eis)
    complete = np.isfinite(aligned).all(axis=1)
    included = complete & (exps.Qcap_mAh.to_numpy() > 0)
    rows = exps[included]
    adversary = _grid_adversary(
        native[included], common[included], rows.site.to_numpy(), rows.Cell_ID.to_numpy()
    )
    if adversary["aligned"]["distinct_grids"] != 1:
        raise ValueError("Aligned frequency metadata varies between cases")
    raw = _evaluate(aligned[included], rows)
    return {
        "inventory": _inventory(exps, eis, aligned),
        "protocol": {
            "grid_hz": _GRID.tolist(),
            "interpolation": "Cubic spline in log Hz, no extrapolation or imputation",
            "excluded_incomplete_spectra": exps.loc[~complete, _KEY].to_dict("records"),
            "excluded_missing_targets": int((exps.Qcap_mAh <= 0).sum()),
            "training_sites": {str(s): [i for i in _SITES[:4] if i != s] for s in _SITES},
            "models": list(_MODELS),
            "thresholds_greater_equal": _TARGETS,
            "estimation": (
                "Standardize X and both reported targets on training cells only. "
                "Multi-output Ridge (alpha 10), random forest and extra trees "
                "(40 trees, minimum leaf 3, feature fraction 0.6, seed 17)."
            ),
            "scoring": (
                "Regression uses the mean, decisions use majority vote. Unanimous wrong rate "
                "divides by all scored cases. Error given unanimity divides by unanimous cases. "
                "Within-cell RMSE centers errors within repeated cells after prediction. "
                "Within-cell R² divides centered squared errors by within-cell target variation "
                "and subtracts this ratio from one. The sensitivity check uses the median "
                "of the three estimates to reduce the influence of extrapolation. "
                "Pooled clean scores use held-out predictions weighted by case count."
            ),
            "limitations": (
                "Descriptive shifts across six labs with different protocols and repeated cells. "
                "No causal isolation of hardware or prior aging. Site 5 has no cycle-zero Q. "
                "SOH is the archive label, including the Site 2 discrepancies."
            ),
        },
        "leakage_checks": {
            "predictors": ["real(Z)", "imag(Z)"],
            "disjoint_cells_checked": True,
            "common_grid_verified": True,
            "external_sites_never_fit_capacity_models": True,
        },
        "grid_adversary": adversary,
        "raw_loio": raw,
        "raw_shifts": {
            "5_minus_pooled_clean": _shift(raw["5"], raw["pooled_clean"]),
            "6_minus_pooled_clean": _shift(raw["6"], raw["pooled_clean"]),
            "5_minus_6": _shift(raw["5"], raw["6"]),
        },
        "boundary": _boundary(exps, aligned),
    }


def audit_libforsecuse(raw_mat_path, metas_path) -> dict:
    """Validate the archives, then evaluate impedance-only transfer on the raw measurement data."""
    tables = load_libforsecuse_raw(raw_mat_path)
    checks = verify_metas(tables, load_metas_csv(metas_path))
    with threadpool_limits(limits=1):
        return {"verification": checks, **_battery_experiments(tables)}


def _g0_summary(battery, optical, preflight):
    """Summarize measured contrasts without imposing an unregistered acceptance threshold."""

    def subset(stats, *keys):
        return {k: stats[k] for k in keys}

    checks = battery["verification"]
    raw = battery["raw_loio"]
    boundary = battery["boundary"]
    cross = optical["cross_axis"]
    gain = optical["common_gain"]
    sites = {}
    for site, data in raw.items():
        sites[site] = {
            **subset(data, "n", "cells"),
            **{
                target: subset(
                    data[target],
                    "rmse",
                    "mae",
                    "unanimity",
                    "error_given_unanimity",
                    "median_ensemble_sensitivity",
                )
                for target in _TARGETS
            },
        }
    comparisons = {}
    for band, stats in boundary["bands"].items():
        methods = stats["methods"]
        comparisons[band] = {}
        for site in ("5", "6"):
            base = methods["raw"][site]
            surviving = base.get("on_ratio_support", base)
            anchor = methods["anchored"][site]
            ratio = methods["invariant"][site]
            selected = {
                "raw": surviving,
                "raw_matched_train_and_test": stats["raw_matched_train_and_test"][site],
                "anchored": anchor.get("on_ratio_support", anchor),
                "invariant": ratio,
            }
            comparisons[band][site] = {
                "guard": stats["guard_by_site"][site],
                "n_scored": ratio["n"],
                **{
                    target: {
                        name: subset(metrics[target], "rmse", "mae", "within_cell_r2")
                        for name, metrics in selected.items()
                    }
                    for target in _TARGETS
                },
            }
    simulation = None
    if preflight is not None:
        if preflight["parameter_set"] != "OKane2022":
            raise ValueError("Unexpected parameter set in OKane2022 report")
        simulation = {
            **subset(preflight, "pybamm_version", "parameter_set", "max_relative_complex_error"),
            "frequencies_hz": [s["frequency_hz"] for s in preflight["spectra"]],
            "max_abs_scaled_state_error": max(
                preflight["handoff"]["max_abs_scaled_state_error"].values()
            ),
            "coupled_cycle_s": preflight["timings"]["coupled_sei_plating_cycle_s"],
        }
    return {
        "gate": "G0",
        "scope": "Descriptive offline Phase 0B audit. No pass threshold specified.",
        "live_llm_calls": 0,
        "libforsecuse": {
            "verification": subset(
                checks,
                "raw_checks",
                "matched_rows",
                "matched_cells",
                "max_abs_Qcap_mAh_diff",
                "max_abs_SOH_diff",
                "exact_frequency_pairs",
                "max_exact_complex_diff_ohm",
                "median_abs_Zreal_ohm_diff",
                "median_abs_Zimag_ohm_diff",
            ),
            "grid_adversary": battery["grid_adversary"],
            "raw_loio": sites,
            "raw_shifts": battery["raw_shifts"],
            "site_5_full_spectrum_capacity_by_model": raw["5"]["Qcap_mAh"]["models"],
            "external_site_shifts_from_clean": {
                site: battery["inventory"][site]["shift_from_pooled_1_to_4"] for site in ("5", "6")
            },
            "triplets_by_soc": boundary["triplets_by_soc"],
            "matched_test_triplets": comparisons,
            "limitations": battery["protocol"]["limitations"],
        },
        "causal_chamber": {
            "archive": optical["archive"],
            "missing_requested_experiments": optical["missing_requested_experiments"],
            "malus_in_sample": subset(optical["malus"], "n", "r2", "rmse"),
            "saturation_rate": optical["saturation"]["rate"],
            "episode": cross["episode"],
            "scrambled_angle_control": cross["scrambled_angle_control"],
            "cross_axis": {
                name: subset(
                    stats,
                    "n",
                    "accuracy",
                    "noise_floor_counts",
                    "fractional_noise",
                    "false_law_revision_cutoff",
                    "false_law_revision_count",
                    "false_law_revision_rate",
                    "readings_per_episode",
                )
                for name, stats in cross["methods"].items()
            },
            "calibrated_noise_floor": cross["calibrated_noise_floor"],
            "false_law_revision_definition": cross["false_law_revision_definition"],
            "encoder_motion": cross["encoder_adjudication"]["movement_vs_experiment"],
            "common_gain": {
                group: {
                    key: gain[group][key]["accuracy"] for key in ("downstream_only", "with_vis_1")
                }
                | {"pairs": gain[group]["pairs"]}
                for group in ("fixed_angles", "identical_downstream", "identical_relative_angle")
            },
            "interpretation": gain["gauge"],
            "matching": gain["matching"],
        },
        "pybamm_preflight": simulation,
    }


def _provenance(data):
    """Record the input releases and library versions for independent reruns."""
    files = [
        data / "libforsecuse_raw_v2/LCT_Data.mat",
        data / "metas_processed/frequency-space_spline-interp_v1-3.txt",
    ]
    optical = sha256()
    root = data / "causal_chamber"
    for dataset in sorted(_CC_DATASETS):
        for path in sorted((root / dataset).glob("*.csv")):
            optical.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            optical.update(sha256(path.read_bytes()).digest())
    return {
        "versions": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "scikit-learn")},
        "battery_sha256": {f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        "optical_sha256": optical.hexdigest(),
        "optical_hash_order": "Sorted relative UTF-8 CSV paths, each followed by NUL and binary SHA256.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    data, out = args.data_dir, args.out_dir
    battery = audit_libforsecuse(
        data / "libforsecuse_raw_v2/LCT_Data.mat",
        data / "metas_processed/frequency-space_spline-interp_v1-3.txt",
    )
    optical = audit_causal_chamber(data / "causal_chamber")
    profile = out / "pybamm_preflight_okane2022.json"
    preflight = json.loads(profile.read_text(encoding="utf-8")) if profile.is_file() else None
    reports = {
        "libforsecuse_signal_audit.json": battery,
        "causal_chamber_signal_audit.json": optical,
        "phase0_g0_summary.json": _g0_summary(battery, optical, preflight),
    }
    reports["phase0_g0_summary.json"]["provenance"] = _provenance(data)
    serialized = {
        k: json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
        for k, v in reports.items()
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, content in serialized.items():
        (out / name).write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
