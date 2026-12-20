"""Frozen-cohort accounting and English reports for Fast Gate 3 Part A."""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from math import fsum
from pathlib import Path

from .e6_bilibili import DEV, TEST, extract, header, load_bundle, split_clips
from .e6_tabs import SLICES, confirm, digest, freeze

SUMMARY = "fast_gate3_e6_summary.json"
REPORT = "fast_gate3_e6_report.md"
LEDGER = "e6_clip_ledger.jsonl"
SEAL = "e6_dev_freeze.json"
TIMING = "e6_cpu.json"


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=True)


def _counts(rows, field, labels):
    counts = Counter(r[field] for r in rows)
    if set(counts).difference(labels):
        raise ValueError(f"Unexpected {field}")
    return {label: counts[label] for label in labels}


def funnel(rows):
    return dict(n=len(rows), pre_peak=sum(r["t_fork"] is not None for r in rows),
                ego_profiles=sum("speed_source" in r["prospective"] for r in rows),
                tracks=sum("surface_xy_m" in r["prospective"] for r in rows),
                prospective_banks=sum(bool(r["theta_pre"]) for r in rows),
                retrospective_banks=sum(bool(r["theta_retro"]) for r in rows),
                retrospective_only=sum(r["retrospective"]["resolved"] and not r["resolved"]
                                       for r in rows),
                mandatory_cells=sum(r["mandatory_cells"] for r in rows),
                horizon_censored=sum(r["horizon_censored"] for r in rows),
                b2_h_cells=sum(r["b2_h_cells"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in
                   ("prefix_checks", "b_obs", "b_do", "b_exec", "resolved")},
                **{k: _counts(rows, k, labels) for k, labels in SLICES.items()},
                **{k: dict(Counter(r[k] for r in rows)) for k in
                   ("effect_direction", "safety_veto", "release_decision", "burden_status")})


def _rate(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator,
                rate=numerator / denominator if denominator else None)


def accounting(rows, source):
    """No ratio is conditional on a successful reconstruction or intervention."""
    if (len(rows) != source["n_r2_clips"] or len({r["record_id"] for r in rows}) != len(rows)
            or sum(r["ht_weight"] > 0 for r in rows) != source["n_r2_in_rep500"]):
        raise ValueError("Incomplete R2 denominator")
    resolved = [r for r in rows if r["resolved"]]
    denominator = source["rep500_total_weight_sum"]
    total = fsum(r["ht_weight"] for r in rows)
    weighted = _rate(fsum(r["ht_weight"] for r in resolved), denominator)
    strata = Counter(r["scene_mechanism"] for r in rows)
    passes = Counter(r["scene_mechanism"] for r in resolved)

    def flips(key):
        tested = [r[key] for r in rows if r[key] is not None]
        return dict(_rate(sum(tested), len(tested)), unknown=len(rows)-len(tested))

    return dict(representative_500=weighted, r2_mass=_rate(total, denominator),
                r2=_rate(len(resolved), len(rows)),
                by_mechanism={str(k): _rate(passes[k], n) for k, n in sorted(strata.items())},
                prior_flip=flips("prior_sensitive"), intent_b1_flip=flips("intent_b1_flip"),
                threshold=.10, status="BELOW_10_PERCENT" if weighted["rate"] < .10 else "MET")


def _format(value):
    return "NA" if value is None else str(value)


def _ratio(r):
    return f"{r['numerator']} / {r['denominator']} ({_format(r['rate'])})"


def _table(lines, models):
    lines.extend(["", "| Model | N | Modeled | Censored | Rescue | Harm | Net risk | Coop | Robust safe | "
                  "L1 new severe | L2 pass | L3 net risk | L4 progress CVaR | L5 new failures |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, r in models.items():
        levels = [None] * 5
        if r["L1"]:
            levels = [r["L1"]["new_severe_violations"]["pi_0"], r["L2"]["pi_0"]["passed"],
                      r["L3"]["pi_0"]["net_delta_R"], r["L4"]["current"]["CVaR_0.95"]["progress_loss"],
                      r["L5"]["pi_0"]["new_failures"]]
        cells = [name, r["denominator"], r["n_evaluated"], r["n_censored"], r["R_rescue"],
                 r["R_harm"], r["net_delta_R"], r["R_coop"], r["R_robust_safe"], *levels]
        lines.append("| " + " | ".join(map(_format, cells)) + " |")


def render(summary, timing):
    study = summary["ablation"]
    lines = ["# Fast Gate 3 Part A · Frozen Bilibili R2 V2", "",
             f"Mode {summary['mode']}. Seed {summary['seed']}. {summary['status']}.",
             f"Bundle SHA-256 `{summary['source']['sha256']}`.",
             f"Dev freeze SHA-256 `{summary['freeze_sha256']}`.", "",
             "## Observation and intervention scope", "",
             "The fifth camera tick triggers the fork. A peak at or before that tick precludes analysis. "
             "The fork surface is held out. Two-axis fits use earlier world-frame returns. "
             "The retrospective fit also needs later measurements of that same track.",
             "Clock bounds come from the frozen audit. Fit-frame plane errors and corroborated HUD to VO "
             "speed ratios bound a conditional depth model. Dimensions are nominal. The surface is a "
             "near-face proxy. Missing contact or scale certification limits identification.",
             "Visibility uses the frozen coasting reference, a one-tick delay and a 6 m/s² stop test. "
             "These are model tiers because measured visibility clocks are absent. "
             "Rule deviation tests the 0.8 s following or merge headway only. "
             "Unknown or disagreeing worlds remain UNKNOWN.",
             "C1 holds prefix motion open loop. C2 uses intent. C3 and C4 use 0.4 and 1.2 s delays. "
             "C5 uses eligible hesitation or a 0.8 s response. The bridge requests the A1 brake "
             "against frozen A0 and requires all three bridges. Front video leaves rear coverage unknown. "
             "The shield limits braking to 2 m/s² with an unknown rear. The requested 6 m/s² "
             "brake cannot pass execution in that setting. Censoring cannot certify safety.",
             "", "## Frozen denominator", ""]
    for label, f in summary["funnels"].items():
        lines += [f"### {label}", "",
                  f"{f['n']} clips, {f['pre_peak']} pre-peak forks, {f['ego_profiles']} ego profiles, "
                  f"{f['tracks']} held tracks, {f['prospective_banks']} prospective banks, "
                  f"{f['retrospective_banks']} retrospective banks, "
                  f"{f['retrospective_only']} retrospective-only passes and {f['resolved']} resolved.",
                  f"{f['horizon_censored']} of {f['mandatory_cells']} mandatory pairs censored. "
                  f"{f['b2_h_cells']} eligible B2-H cells.", ""]
        for field in SLICES:
            lines += [f"- {', '.join(f'{k} {n}' for k, n in f[field].items())}"]
        lines.append("")
    if summary["kill_3b"]:
        k = summary["kill_3b"]
        lines += ["## Kill-3b", "",
                  f"**{k['status']}**. Weighted resolved R2 contribution on representative_500 "
                  f"{_ratio(k['representative_500'])}. Maximum R2 mass {_ratio(k['r2_mass'])}.",
                  f"Frozen R2 resolution {_ratio(k['r2'])}. The remaining raw population is outside "
                  "this queue. Its counterfactuals were not measured.",
                  "Open-web video remains a mechanism and topology source and a conditional R2 donor "
                  "source. Keep the bridge thresholds unchanged.", "",
                  "| Mechanism | Resolved / R2 (rate) |", "|---|---|"]
        lines.extend(f"| {m} | {_ratio(v)} |" for m, v in k["by_mechanism"].items())
        for label, key in (("Prior", "prior_flip"), ("B0-Intent versus B1", "intent_b1_flip")):
            lines.extend(["", f"{label} sign flips {_ratio(k[key])}, {k[key]['unknown']} unknown."])
    lines += ["", "## Dev-E6 controlled ablation", "",
              "A perturbs upstream station and speed. B and C target the same first-contact tube. "
              "Each donor chart has the same proposal quota and simulation cap. "
              "CPU seconds cover search and verification. NA indicates an empty denominator.",
              "", "| Arm | Donors | Shots | Accepted | Simulations / cap | Unique conflicts | "
              "CPU s | Yield / CPU s | Yield / simulation | M_11 net safety | Strong Flat net safety |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in study["arms"].items():
        cost = timing["Cross-Episode"][arm]
        cells = [arm, r["donors"], r["proposals"], r["accepted"],
                 f"{r['simulation_evaluations']} / {r['simulation_budget']}",
                 r["unique_verified_recoverable_conflicts"], cost["C_CPU_seconds"], cost["Y_alias"],
                 r["Y_alias_per_simulation"], r["dev"]["M_11"]["net_safety"],
                 r["dev"]["Strong Flat"]["net_safety"]]
        lines.append("| " + " | ".join(map(_format, cells)) + " |")
    lines.extend(["", f"**{study['decision']}**. Evidence status **{study['status']}**. "
                  f"Delta_TABS {_format(study['Delta_TABS'])}. The criterion is episode-cross-fitted "
                  "A1 M_11 rescue minus harm. Ties prefer A then B."])
    if not study["n_real"]:
        lines += ["", "No donor passed the prospective bridge. The controllers abstain to base without "
                  "examples. A tie-break conveys no empirical preference for a discovery method."]
    if summary["confirmation"]:
        lines += ["", "## One-shot Test-Real and generalization", "",
                  "Both regimes share the Gate 2 shield and A0 reference. "
                  "Rates give documented contributions over all clips in each row. Net risk is harm "
                  "minus rescue. Censored trajectories fail to establish safety. Missing banks contribute "
                  "no measured outcome. See JSON for identification bounds and complete L1–L5 statistics.",
                  "L1 checks every paired cell. L2–L5 use worst-case clip envelopes on modeled clips. "
                  "Both anchors start at A0. Partial banks are conditional diagnostics only."]
        for fold, result in summary["confirmation"].items():
            lines += ["", f"### {fold}", "", f"{result['n_train']} Dev clips and "
                      f"{result['n_test']} Test clips. {result['selection']} ({result['status']})."]
            for regime, report in result["regimes"].items():
                lines.extend(["", f"#### {regime}"])
                _table(lines, report["all"])
                for field, slices in report.get("slices", {}).items():
                    for label, models in slices.items():
                        lines += ["", f"**{field} · {label}**"]
                        _table(lines, models)
    return "\n".join(lines) + "\n"


def _extract(clips, split, workers):
    if workers == 1:
        return tuple(extract(c, split) for c in clips)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return tuple(pool.map(extract, clips, repeat(split)))


def run(*, bundle, mode, workers, seed, out_dir, shard_idx=0, num_shards=1):
    if mode not in {"smoke", "full"} or workers < 1 or not 0 <= shard_idx < num_shards:
        raise ValueError("Invalid mode, worker count or shard")
    clips, source = load_bundle(bundle)
    dev, test = split_clips(clips, seed)
    ids = {c["record_id"] for c in clips[shard_idx::num_shards]}
    if not ids:
        raise ValueError("Empty shard")
    out = Path(out_dir)
    if num_shards > 1:
        out = out / f"shard-{shard_idx}-of-{num_shards}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / SEAL).exists() and json.loads((out / SEAL).read_text())["mode"] == "full":
        raise ValueError("This output directory already contains a one-shot freeze")
    dev_events = _extract(dev, DEV, workers)
    test_headers = [header(c, TEST) for c in test]
    studies, folds = freeze(dev_events, test_headers, seed=seed,
                            quota=8 if mode == "full" else 1, auxiliary=mode == "full")
    seal = dict(mode=mode, seed=seed, source=source, folds=folds,
                dev_ledger_sha256=digest([e.row for e in dev_events]))
    freeze_hash = digest(seal)
    (out / SEAL).write_text(_json(seal) + "\n")
    rows = [e.row for e in dev_events if e.row["record_id"] in ids]
    funnels = {DEV: funnel(rows)}
    confirmation = {}
    kill = None
    if mode == "full":
        # First access to Test motion, outcomes and all retrospective evidence.
        sealed_test = [c for c in test if c["record_id"] in ids]
        events = _extract(sealed_test, TEST, workers)
        confirmation = confirm(events, studies, folds, shard_ids=ids)
        if digest(seal) != freeze_hash:
            raise ValueError("Frozen study changed during confirmation")
        funnels[TEST] = funnel([e.row for e in events])
        rows.extend(e.row for e in events)
        if num_shards == 1:
            kill = accounting(rows, source)
            funnels["R2"] = funnel(rows)
        status = "ONE_SHOT_COMPLETE" if num_shards == 1 else "PARTIAL_SHARD"
    else:
        status = "TEST_REAL_SEALED"
        rows.extend(dict(r, terminal_state=None, visibility_tier=None, obs_state=None,
                         effect_direction=None, safety_veto=None, release_decision=None,
                         prior_sensitive=None, support="SEALED")
                    for r in test_headers if r["record_id"] in ids)
    if len(rows) != len(ids) or {r["record_id"] for r in rows} != ids:
        raise ValueError("Frozen ledger lost or duplicated records")
    rows.sort(key=lambda r: r["record_id"])
    summary = dict(source=source, mode=mode, seed=seed, shard_idx=shard_idx, num_shards=num_shards,
                   status=status, freeze_sha256=freeze_hash, ledger_sha256=digest(rows),
                   splits={label: dict(clips=len(group), episodes=len({c["episode"] for c in group}))
                           for label, group in ((DEV, dev), (TEST, test))},
                   funnels=funnels, kill_3b=kill, ablation=studies["Cross-Episode"].report,
                   confirmation=confirmation, cpu_ledger=TIMING)
    timing = {k: v.timing for k, v in studies.items()}
    (out / TIMING).write_text(_json(timing) + "\n")
    (out / LEDGER).write_text("".join(_json(r) + "\n" for r in rows))
    (out / SUMMARY).write_text(_json(summary) + "\n")
    (out / REPORT).write_text(render(summary, timing))
    return summary
