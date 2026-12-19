"""Fixed L0-DC-v1 sampling plan and offline analysis of validated replies."""

import math
from statistics import median

import numpy as np


DC_RECIPES = {
    "dark": (0, 0, 0), "G255": (0, 255, 0), "B224": (0, 0, 224),
    "B254": (0, 0, 254), "B255": (0, 0, 255), "C255": (0, 255, 255),
}
_NOMINAL, _REDUCED = (1, 3), (0, 3)
_ORDER = ("G255", "B224", "B254", "B255", "C255")
_CANDIDATES = ("G255", "B255", "C255")
_AVERAGES = (1, 4, 6, 9)
DC_PLAN = {
    "dc_nominal_forward": (("dark", _NOMINAL, 6), *((r, _NOMINAL, 8) for r in _ORDER)),
    "dc_gain_and_reversed": (
        *((r, _REDUCED, 6) for r in ("dark", "C255", "B255", "G255")),
        *((r, _NOMINAL, 8) for r in reversed(_ORDER)), ("dark", _NOMINAL, 6)),
}


def dc_cells(label):
    """Use the same planned half-open windows for dispatch, readback and analysis."""
    offset = 0
    for recipe, mode, count in DC_PLAN[label]:
        yield dict(recipe=recipe, rgb=DC_RECIPES[recipe], mode=mode, offset=offset, count=count,
                   settled_start=offset + 2, settled_stop=offset + count)
        offset += count


def _ratio(value, denominator):
    if value is None or denominator is None or denominator <= 0:
        return None
    ratio = value / denominator
    return ratio if math.isfinite(ratio) else None


def _channel(samples):
    settled = samples[2:]
    mean, sd = float(settled.mean()), float(settled.std(ddof=1))
    # Constant segments have undefined correlation, common in dark cells.
    x, y = settled[:-1], settled[1:]
    lag = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None
    first = dict(row0=float(samples[0]), row1=float(samples[1]),
                 row0_deficit_frac=_ratio(mean - float(samples[0]), mean),
                 row1_deficit_frac=_ratio(mean - float(samples[1]), mean))
    return dict(settled_mean=mean, sd=sd, cv=_ratio(sd, mean),
                sem_over_mean=_ratio(sd / math.sqrt(len(settled)), mean),
                raw_max=float(samples.max()), lag1_autocorr=lag, first_two_frames=first)


def _replicate(forward, reverse):
    a, b = forward["settled_mean"], reverse["settled_mean"]
    mean = (a + b) / 2
    # Both replicate tails have six frames, hence equal residual degrees of freedom.
    pooled_sd = math.hypot(forward["sd"], reverse["sd"]) / math.sqrt(2)
    lags = [v["lag1_autocorr"] for v in (forward, reverse) if v["lag1_autocorr"] is not None]
    return dict(forward_mean=a, forward_cv=forward["cv"], reversed_mean=b, reversed_cv=reverse["cv"],
                settled_mean=mean, relative_delta=_ratio(abs(b - a), mean),
                cv_pooled=_ratio(pooled_sd, mean),
                mean_within_cell_lag1_autocorr=sum(lags) / len(lags) if lags else None)


def _contrast(replicates, channel):
    lo, mid, hi = (replicates[r][channel] for r in ("B224", "B254", "B255"))
    return dict(mean_B255_over_B254=_ratio(hi["settled_mean"], mid["settled_mean"]),
                mean_B254_over_B224=_ratio(mid["settled_mean"], lo["settled_mean"]),
                cv_B255_over_B254=_ratio(hi["cv_pooled"], mid["cv_pooled"]),
                cv_B255_over_B224=_ratio(hi["cv_pooled"], lo["cv_pooled"]))


def _gain(replicates, reduced, nominal_dark):
    def ratios(channel):
        return {r: _ratio(reduced[r][channel]["dark_corrected"],
                          replicates[r][channel]["settled_mean"] - nominal_dark[channel])
                for r in _CANDIDATES}

    alpha, ir = ratios("vis_3"), ratios("ir_3")
    values = list(alpha.values())
    spread = max(values) - min(values) if None not in values else None
    return dict(alpha_by_recipe=alpha, alpha_median=median(values) if spread is not None else None,
                alpha_spread=spread, spread_lt_0_05=spread is not None and spread < .05,
                spread_lt_0_02=spread is not None and spread < .02, ir_3_by_recipe=ir,
                ir_3_invariant=all(v is not None and .97 <= v <= 1.03 for v in ir.values()))


def _usable_signal(cells, gain):
    # Check both nominal replicates separately and the reduced cell for each
    # candidate. A pooled mean can mask a reading at the dark baseline.
    for cell in cells:
        if cell["recipe"] in _CANDIDATES:
            visible = cell["channels"]["vis_3"]
            cv = visible["dark_corrected_cv"]
            if visible["dark_corrected"] <= 0 or cv is None or not math.isfinite(cv):
                return False
    return all(v is not None and math.isfinite(v) for v in gain["alpha_by_recipe"].values())


def _operating_mode(replicates, recipes, *, usable_signal):
    stats = [s for recipe in recipes for s in replicates[recipe].values()]
    agree = all(s["relative_delta"] is not None and s["relative_delta"] <= .03 for s in stats)
    cvs = [s["cv_pooled"] for s in stats]
    worst = max(cvs) if None not in cvs else None
    decision = "reconsider_recipe"
    if usable_signal and worst is not None:
        if worst <= .015:
            if agree:
                decision = "single_frame_m1"
        elif worst <= .03:
            decision = "single_frame_stronger_L2"
        elif worst <= .05:
            decision = "evaluate_m4_m6"
        elif worst <= .08:
            decision = "evaluate_m6_m9"
    return dict(max_settled_cv=worst, replicates_agree=agree, recommendation=decision)


def analyze_dc(frames, channels):
    """Use fixed, zero-based, half-open offsets within each complete submission."""
    cells = []
    nominal, reduced = {}, {}
    for label in DC_PLAN:
        if label not in frames:
            continue
        for cell in dc_cells(label):
            rows = frames[label].iloc[cell["offset"]:cell["settled_stop"]]
            stats = {ch: _channel(rows[ch].to_numpy(dtype=float)) for ch in channels}
            cells.append(dict(submission=label, **cell, channels=stats))
            recipe = cell["recipe"]
            if cell["mode"] == _NOMINAL:
                nominal.setdefault(recipe, []).append(stats)
            else:
                reduced[recipe] = stats

    out = dict(cells=cells, replicates_agree=False, usable_signal=False,
               validated_frames={label: len(data) for label, data in frames.items()})
    if not cells:
        return out
    darks = [{ch: stats[ch]["settled_mean"] for ch in channels} for stats in nominal["dark"]]
    dark = out["dark_baselines"] = dict(
        nominal_opening=darks[0], nominal={ch: sum(d[ch] for d in darks) / len(darks) for ch in channels})
    if reduced:
        dark.update(nominal_closing=darks[1],
                    reduced={ch: reduced["dark"][ch]["settled_mean"] for ch in channels})
    for cell in cells:
        baseline = dark["nominal" if cell["mode"] == _NOMINAL else "reduced"]
        for ch, stats in cell["channels"].items():
            net = stats["settled_mean"] - baseline[ch]
            stats.update(dark_corrected=net, dark_corrected_cv=_ratio(stats["sd"], net))
    if not reduced:
        return out

    replicates = {r: {ch: _replicate(nominal[r][0][ch], nominal[r][1][ch]) for ch in channels}
                  for r in _ORDER}
    contrasts = {ch: _contrast(replicates, ch) for ch in ("vis_3", "ir_3", "vis_1", "ir_1")}
    gain = _gain(replicates, reduced, dark["nominal"])
    usable = _usable_signal(cells, gain)
    modes = {name: _operating_mode(replicates, recipes, usable_signal=usable)
             for name, recipes in (("all", _CANDIDATES), ("B255", ("B255",)))}
    averaging = {}
    for r in _ORDER:
        worst = _operating_mode(replicates, (r,), usable_signal=usable)["max_settled_cv"]
        averaging[r] = {str(m): _ratio(worst, math.sqrt(m)) for m in _AVERAGES}
    out.update(nominal_replicates=replicates, switching_contrast=contrasts,
               detector_gain=gain, usable_signal=usable,
               replicates_agree=_operating_mode(replicates, _ORDER, usable_signal=usable)["replicates_agree"],
               operating_mode=modes, prospective_averaging_table=averaging)
    return out


def _format(value):
    if value is None:
        return "—"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def _table(headers, rows):
    titles = headers.split("|")
    lines = ["", "| " + " | ".join(titles) + " |", "|" + "---|" * len(titles)]
    lines.extend("| " + " | ".join(map(_format, row)) + " |" for row in rows)
    return lines


def dc_report(dc):
    """Render the same diagnostics for completed and retained partial acquisitions."""
    lines = ["", "## Full-scale RGB noise and detector gain", "",
             f"Acquisition **{dc['acquisition_status']}**. Screen qualified = {dc['screen_qualified']}. "
             "L1 and all downstream blocks remain on hold."]
    if dc.get("reason"):
        lines.append(dc["reason"])
    if admission := dc.get("complete_plan_admission"):
        lines += _table("Remaining s|A s|B s|Total s|Fits both|Fits A",
                        [[admission[k] for k in ("remaining_s", "est_a", "est_b", "est_total",
                                                 "fits_both", "fits_a")]])
    if check := dc.get("submission_b_admission"):
        lines += ["", f"After A, {_format(check['remaining_s'])} s remained. "
                  f"B required an estimated {_format(check['est_b'])} s plus cleanup. "
                  f"Fits B = {check['fits_b']}."]
    counts = dc["validated_frames"]
    lines += ["", f"Validated frames in A and B = {counts.get('dc_nominal_forward', 0)} "
              f"and {counts.get('dc_gain_and_reversed', 0)}. "
              f"Headroom violations on returned rows = {len(dc['headroom_violations'])}."]
    if dc.get("headroom_violations"):
        lines += _table("Clipped submission|Row|Recipe|Channel|Value",
                        ([v[k] for k in ("submission", "row", "recipe", "channel", "value")]
                         for v in dc["headroom_violations"]))
    if not dc.get("cells"):
        return lines
    if dc.get("nominal_replicates"):
        lines += _dc_summary(dc)
    dark = dc["dark_baselines"]
    lines += ["", "### Settled dark means"]
    lines += _table("Channel|Nominal opening|Nominal closing|Nominal baseline|Reduced baseline",
                    ((ch, *(dark.get(k, {}).get(ch) for k in
                            ("nominal_opening", "nominal_closing", "nominal", "reduced")))
                     for ch in dark["nominal"]))
    lines += ["", "### Settled cells and first two frames", "",
              "A is forward. B includes the reduced and reversed cells. Row ranges are zero-based "
              "and exclude the upper endpoint. CVs, deficits and relative differences are fractions. "
              "A dash indicates an unavailable or undefined quantity."]
    rows, warmup = [], []
    for cell in dc["cells"]:
        label = "A" if cell["submission"] == "dc_nominal_forward" else "B"
        span = f"[{cell['settled_start']}, {cell['settled_stop']})"
        for ch, stats in cell["channels"].items():
            first = stats["first_two_frames"]
            key = (label, cell["recipe"], tuple(cell["mode"]), span, ch)
            rows.append((*key, stats["settled_mean"],
                         stats["dark_corrected"], stats["sd"], stats["cv"], stats["dark_corrected_cv"],
                         stats["sem_over_mean"], stats["raw_max"], stats["lag1_autocorr"]))
            warmup.append((*key, first["row0"], first["row1"],
                           first["row0_deficit_frac"], first["row1_deficit_frac"]))
    headers = "Batch|Recipe|Mode|Tail|Channel|"
    lines += ["", "<details><summary>Settled measurements by cell and channel</summary>"]
    lines += _table(headers + "Mean|Net|SD|CV|Net CV|SEM/mean|Raw max|Lag 1", rows)
    lines += ["", "</details>", "", "<details><summary>First two frames relative to the tail</summary>"]
    lines += _table(headers + "Row 0|Row 1|Deficit 0|Deficit 1", warmup)
    lines += ["", "</details>"]
    if not dc.get("nominal_replicates"):
        return lines
    lines += ["", "### Nominal replication", "",
              f"All five recipes agree within 3% on all six channels = {dc['replicates_agree']}."]
    lines += _table("Recipe|Channel|Forward mean|Forward CV|Reversed mean|Reversed CV|Relative Δ|"
                    "Pooled CV|Mean lag 1",
                    ((r, ch, s["forward_mean"], s["forward_cv"], s["reversed_mean"], s["reversed_cv"],
                      s["relative_delta"], s["cv_pooled"], s["mean_within_cell_lag1_autocorr"])
                     for r, channels in dc["nominal_replicates"].items() for ch, s in channels.items()))
    return lines


def _dc_summary(dc):
    lines = ["", "### Blue switching contrast"]
    lines += _table("Channel|Mean 255/254|Mean 254/224|CV 255/254|CV 255/224",
                    ((ch, s["mean_B255_over_B254"], s["mean_B254_over_B224"],
                      s["cv_B255_over_B254"], s["cv_B255_over_B224"])
                     for ch, s in dc["switching_contrast"].items()))
    gain = dc["detector_gain"]
    lines += ["", "### Reduced to nominal gain after dark correction"]
    lines += _table("Recipe|vis_3 α|ir_3 ratio",
                    ((r, gain["alpha_by_recipe"][r], gain["ir_3_by_recipe"][r]) for r in _CANDIDATES))
    lines += ["", f"Median α = {_format(gain['alpha_median'])}. Spread = {_format(gain['alpha_spread'])}. "
              f"Spread < 0.05 = {gain['spread_lt_0_05']}. Spread < 0.02 = {gain['spread_lt_0_02']}. "
              f"All ir_3 ratios within 3% of unity = {gain['ir_3_invariant']}.",
              "", "### Prospective measurement unit", "",
              f"Usable signal = {dc['usable_signal']}. G255, B255 and C255 must each have positive "
              "dark-corrected vis_3 with finite CV in every nominal and reduced cell and a finite gain ratio.",
              "",
              "The maximum uses pooled within-cell CV over all six channels and the listed recipes. "
              "CVs are fractions. Averaging projections assume independent frames."]
    lines += _table("Recipes|Maximum CV|Replicates agree|Recommendation",
                    (("G255, B255, C255" if k == "all" else k, s["max_settled_cv"],
                      s["replicates_agree"], s["recommendation"]) for k, s in dc["operating_mode"].items()))
    lines += _table("Recipe|m = 1|m = 4|m = 6|m = 9",
                    ((r, *(values[str(m)] for m in _AVERAGES))
                     for r, values in dc["prospective_averaging_table"].items()))
    return lines
