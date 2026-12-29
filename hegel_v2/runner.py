"""Phase-1 screening CLI. Eval is an explicit, separately configured operation."""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import resource
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from . import eval_metrics as metrics
from . import real_replays as real
from . import theorems
from .consolidation import Dispatch
from .contracts import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, DEV_BUNDLES, EVAL_BUNDLES,
                        SIGMA_OBS, TAU_Z, certified_actions)
from .controllers import (ARMS, REAL, make_controller, score_frozen_v1_fixture,
                          signed_fifo_kernel_step)
from .env import (Environment, FIT_PAIRS, RECOMB_PAIRS, SILENT_CAPS, WITHHELD_PAIRS,
                  response)
from .imm_a3 import clean_dev_pool

MAIN = ("R0", "R1", "R2", "R3", "R4", "R5")
HEADLINES = (*MAIN, *(f"{s} d20" for s in metrics.MAIN), "recomb_4x4", "delay_alt10",
             "delay_alt10_placebo", "R4_silent", *REAL)
VERSION = "hegel-2d-v2/tierL-1"
PAYLOAD_FIELDS = ("thresholds", "dev_pool", "grid", "Q_train", "real_scales",
                  "flask_lag", "retro_adj", "alpha", "beta", "tariff")


def _payload_sha256(config):
    """Hash the same canonical JSON before and after freeze serialization."""
    try:
        payload = {key: config[key] for key in PAYLOAD_FIELDS}
    except KeyError as exc:
        raise ValueError(f"missing freeze field {exc.args[0]}") from exc
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _safe(value):
    """Strict, portable JSON. Infinity is an explicit observation, never null."""
    if isinstance(value, dict):
        return {str(k): _safe(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [_safe(x) for x in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN is not a measurement")
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _save(path, value):
    path.write_text(json.dumps(_safe(value), allow_nan=False, sort_keys=True, indent=2)+"\n")


def _raw(log, targets, result, stream, **extra):
    """One issue per line. Evaluator labels are added only after commitment."""
    tags = {k: result[k] for k in ("arm","bundle","scenario","delay","policy","cluster",
            "task","landmark","variant","pair","cap","reference_noise","null","onset",
            "second_onset","injected","scale","expected","forgetting","failed_reactivations")
            if k in result}
    for event,z in zip(log, targets, strict=True):
        item = asdict(event)
        # Parallel wall clocks are not timing measurements.
        for key in ("cpu_time_s","wall_time_s"):
            del item["report"][key]
        item.update(tags, target=z)
        for key, values in extra.items():
            item[key] = values[event.view.tick-1]
        stream.write(json.dumps(_safe(item), separators=(",",":"), allow_nan=False)+"\n")


def _fixed(phase):
    trace = {t:(f"std_{i%2}",) for i,t in enumerate(range(phase,385,8))}
    for t in range(12,385,24):
        trace[t] = trace.get(t,()) + ("boundary_1",)
    return trace


def _fit_grid(bundle):
    """Estimate tied H slopes and V reset means on the 12 connected cells.

    No cell identities, intervention times, truth calls or held-out pairs
    enter the regression. The last 128 training ticks are a stable block by
    design. Inputs are delivered clean audits and scheduled standards.
    """
    slopes, sensors = defaultdict(list), defaultdict(list)
    for pair in FIT_PAIRS:
        env = Environment(bundle,"recomb_4x4",pair=pair)
        p = make_controller("A1", scenario="recomb_4x4",probe_phase=env.probe_phase,
                            dev_pool=(),fixed_trace=_fixed(env.probe_phase))
        env.run(p)
        xx = xr = 0.
        readings = [[],[]]
        for event in env.log[256:]:
            for a in event.audits:
                x = env.log[a.tick-1].view.x_t
                dx = max(0.,x-.5)
                xx += dx*dx
                xr += dx*(a.z_clean-response(x))
            for probe in event.probes:
                if probe.probe_id != "boundary_1":
                    readings[int(probe.level_or_mode)].append(probe.value)
        theta = xr/xx
        slopes[min((0.,1.2,-1.2,.8),key=lambda k:abs(k-theta))].append(theta)
        b, high = map(np.mean,readings)
        g = high-b
        label = min(((0.,1.),(.4,1.),(0.,.5),(0.,-1.)),
                    key=lambda v:(b-v[0])**2+(g-v[1])**2)
        sensors[label].append((b,g))
    return dict(slopes=dict(slopes), sensors=dict(sensors))


def _null_maxima(job):
    bundle, cutoffs = job
    results = {}
    for arm, cutoff in cutoffs.items():
        for delay in (2,20):
            e = Environment(bundle,"R0",delay=delay)
            p = make_controller(arm,scenario="main",probe_phase=e.probe_phase,alarm_threshold=cutoff)
            maximum = 0.
            read = e.reader()
            for tick in range(1,e.onset+20):
                e.commit(p(e.start_tick(),read))
                if tick >= e.onset:
                    maximum = max(maximum,p.odds)
            results[arm,delay] = maximum
    return results


def _calibrate(pool):
    # A cutoff can change the acquisition policy itself. Replay each update
    # on R0, including UNKNOWN and the slower observation clock. A6/A7/A8
    # have identical inference and guards in this unrestricted cell.
    cutoffs = dict.fromkeys(("A3","A4","A5","A8"), math.inf)
    maxima = {}
    pending = cutoffs.copy()
    while pending:
        runs = list(pool.map(_null_maxima, [(b,pending) for b in DEV_BUNDLES]))
        updated = {}
        for a, cutoff in pending.items():
            values = [max(m[a,2],m[a,20]) for m in runs]
            maxima[a] = values
            proposed = math.ceil(100*sorted(values)[math.ceil(.95*len(values))-1])/100
            if not math.isfinite(cutoff) or proposed > cutoff:
                updated[a] = proposed
        cutoffs.update(updated)
        pending = updated
    runs = list(pool.map(_fit_grid, DEV_BUNDLES))
    slopes = [round(float(np.mean([v for g in runs for v in g["slopes"].get(k,())])),12)
              for k in (0.,1.2,-1.2,.8)]
    sensors = [np.mean([v for g in runs for v in g["sensors"].get(k,())],axis=0).tolist()
               for k in ((.4,1.),(0.,.5),(0.,-1.))]
    config = dict(version=VERSION, bundles=list(DEV_BUNDLES), thresholds={
        a:cutoffs.get(a,cutoffs["A8"]) for a in ARMS}, matched_null_odds=maxima,
        dev_pool=clean_dev_pool(), grid=[slopes,*sensors], fit_pairs=FIT_PAIRS,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        imm="matrix-free", Q_train=real.train_quantiles(), tariff=.02, alpha=.10, beta=2., scope_period=128,
        retro_adj=dict(ridge=.0001, step=.01, aci_projection=[.001,.49],
                       label_clock="revealed audit prefix", wrapper="OneSidedGroupLedger",
                       warm_start="real only, clean train leave-one-cluster-out residuals",
                       prefixes=real.train_retro_prefixes()),
        real_scales=real.SCALES, flask_lag=real.NOAA_FLASK_LAG)
    config["payload_sha256"] = _payload_sha256(config)
    return config


def _controller(arm,e,config,*,fixed=None,grid=False):
    # Map hidden twins onto the same public design at the policy boundary.
    scenario = e.scenario
    design = ("main" if scenario.startswith(("R0","R1","R2","R3","R4","R5"))
              and scenario != "R4_silent" else "recomb_4x4" if scenario.startswith("recomb_")
              else "R6" if scenario.startswith("R6") else scenario)
    return make_controller(arm,scenario=design,probe_phase=e.probe_phase,
                           reference_noise=e.reference_noise, records=e.logical_records,
                           split_grid=grid, fixed_trace=fixed,
                           dev_pool=config["dev_pool"], alarm_threshold=config["thresholds"][arm],
                           fitted_grid=config["grid"] if scenario.startswith("recomb_") else None)


def _episode(arm, bundle, scenario, config, *, stream=None, policy="active", **opts):
    e = Environment(bundle,scenario,**opts)
    fixed = _fixed(e.probe_phase) if policy=="fixed" else None
    p = _controller(arm,e,config,fixed=fixed,grid=policy=="grid")
    memory, subtypes = {}, {}
    def issue(view,buy):
        report = p.step(view,buy)
        if view.tick in (128,256):
            memory[view.tick] = p.xi_A
        subtypes[view.tick] = p.subtype
        return report
    e.run(issue)
    targets = [e.truth(i+1).z_clean for i in range(e.horizon)]
    forgetting = (metrics.a_law_forgetting(memory[128],memory[256],e.xi_A)
                  if scenario=="R5" else None)
    second = max(e.h_onset,e.v_onset) if scenario=="R4" else None
    expected = None
    if scenario == "R4_silent" and opts.get("null"):
        expected = "NONE"
    if scenario.startswith("recomb_"):
        expected = ("NONE","H","V","BOTH")[int(bool(e.h_onset))+2*int(bool(e.v_onset))]
    row = metrics.score_episode(e.log,targets,onset=e.onset,scenario=scenario,
                                second_onset=second,expected=expected,forgetting=forgetting,
                                ledger=p.ledger,subtype=subtypes.get(e.onset+19),
                                probe_cap=e.probe_cap)
    row.update(arm=arm,bundle=bundle,scenario=scenario,delay=e.delay,policy=policy,
               cap=e.probe_cap,reference_noise=e.reference_noise,variant=e.stratum,
               onset=e.onset,second_onset=second,scale=TAU_Z,
               expected=expected or metrics.EXPECTED.get(scenario))
    if scenario == "R4_silent":
        row["null"] = opts.get("null",False)
    if scenario == "R5":
        row["failed_reactivations"] = int(abs(memory[256]-e.xi_A)>1.e-9)
    if scenario.startswith("recomb_"):
        row.update(pair=e.pair,withheld=e.withheld)
    extra = {}
    if arm == "A1":
        extra["blend75"] = p.sensitivity
        row["rmse75"] = float(np.sqrt(np.mean((np.array(targets)-extra["blend75"])**2)))
    if hasattr(p,"dispatch"):
        stats = p.dispatch.stats()
        if stats["failed_proofs"]:
            raise ValueError("uncertified compilation proposal")
        row.update(dispatch=stats,scope_commits=p.scope.commits,
                   dependency_count=len(p.scope.dependencies),repairs=len(p.engine.repairs))
        if p.scope.dependencies:
            row["dependency_example"] = p.scope.dependencies[0]
        extra["dependency"] = [None]*e.horizon
        for d in p.scope.dependencies:
            extra["dependency"][d["tick"]-1] = d
        extra["repair"] = [None]*e.horizon
        for r in p.engine.repairs:
            extra["repair"][r["tick"]-1] = r
    if stream is not None:
        extra["subtype"] = list(subtypes.values())
        extra["truth"] = [asdict(e.truth(t)) for t in range(1,e.horizon+1)]
        _raw(e.log,targets,row,stream,**extra)
    trace = {event.view.tick:tuple(p.probe_id for p in event.probes)
             for event in e.log if event.probes}
    if fixed is not None and fixed != trace:
        raise ValueError("incomplete common sensing schedule")
    signature = None
    if arm in ("A6","A8"):
        signature = hashlib.sha256(repr([(event.probes,replace(event.report,
            cpu_time_s=0.,wall_time_s=0.)) for event in e.log]).encode()).hexdigest()
    return row,trace,signature


def _cells(sealed):
    for delay in (2,20):
        for scenario in MAIN if sealed or delay==2 else ("R0",*metrics.MAIN):
            yield scenario,dict(delay=delay)
    for scenario in ("R0","R3","R3_split"):
        yield scenario,dict(grid=True)
    for pair in RECOMB_PAIRS:
        yield "recomb_4x4",dict(pair=pair)
        if sealed:
            yield "recomb_4x4_nonfactorable",dict(pair=pair)
    yield "delay_alt10",dict(sensor_offset=.12)
    yield "delay_alt10_placebo",dict(sensor_offset=.12)
    if sealed:
        for name in ("R1_rw","R3_excursion","R5_a_only_twin"):
            yield name,{}
        for stratum in ("exact_cancel","partial_cancel","nonfactorable"):
            yield "R4",dict(stratum=stratum)
    for cap in (SILENT_CAPS if sealed else (80,)):
        for sigma in ((.08,.60) if sealed else (.08,)):
            for null in (False,True):
                yield "R4_silent",dict(probe_cap=cap,reference_noise=sigma,null=null)


def _bundle(job):
    bundle,config,log_dir = job
    sealed = log_dir is not None
    if bundle not in (EVAL_BUNDLES if sealed else DEV_BUNDLES):
        raise ValueError("cross-split bundle")
    rows = []
    def run(stream):
        for scenario,options in _cells(sealed):
            grid = options.pop("grid",False)
            main = scenario in MAIN and "stratum" not in options and not grid
            paths = {}
            for arm in ARMS:
                def execute(policy, **extra):
                    row,trace,signature = _episode(arm,bundle,scenario,config,
                        stream=stream,policy=policy,**options,**extra)
                    if arm=="A6":
                        paths[policy] = signature
                    if arm=="A8" and paths[policy] != signature:
                        raise ValueError("consolidation changed protected behavior")
                    rows.append(row)
                    return trace
                if sealed and (main or scenario.startswith("recomb_")):
                    execute("fixed")
                trace = execute("grid" if grid else "challenge" if "stratum" in options else "active")
                if sealed and main:
                    execute("masked",masked_probe_replay=trace)
    if sealed:
        with gzip.open(log_dir/f"bundle_{bundle}.jsonl.gz","wt",encoding="utf-8") as stream:
            run(stream)
    else:
        run(None)
    return rows


def _real_run(episode, config, stream=None, *, check=False, cohorts=None):
    rows = []
    q = real.training_quantile(config["Q_train"],episode)
    prefix = real.training_value(config["retro_adj"]["prefixes"], episode)
    local_primary = episode.family in ("NOAA", "Airfoil")
    for arm in ARMS:
        def factory():
            return make_controller(arm, scenario=episode.family, scale=episode.scale,
                                   train_quantile=q if arm != "A2" else None,
                                   alarm_threshold=config["thresholds"][arm],
                                   **({"retro_prefix": prefix} if arm == "A2" else {}))
        p = factory()
        issued = []
        def issue(view,buy):
            if stream is not None:
                issued.append(dict(clock=view.clock,request_id=view.request_id,
                                   coordinates=view.coordinates))
            return p.step(view,buy)
        # No other station or spectrum can seed the guard on a matched twin.
        # Only disjoint short-task clusters in one independent sweep continue.
        cohort = (real.ReplayCohort() if local_primary or cohorts is None
                  else cohorts[arm, episode.family, episode.landmark])
        wrapped = episode.run(issue,cohort=cohort)
        if check and not real.rekey_invariance_check(episode, factory, original=episode.log):
            raise ValueError("real policy used opaque key")
        kwargs = dict(onset=episode.onset,scenario=episode.family,scale=episode.scale,
                      probe_cap=episode.probe_cap,expected="V" if episode.injected else "NONE")
        local = metrics.score_episode(episode.log,episode.targets,ledger=p.ledger,**kwargs)
        guarded = metrics.score_episode(wrapped,episode.targets,**kwargs)
        if local_primary and (not cohort.ledger.verify_invariant() or
                              any(a.report != b.report for a, b in zip(episode.log, wrapped, strict=True))):
            raise ValueError("episode-local guard mismatch")
        raw = metrics.score_episode(metrics.raw_replay(episode.log,episode.targets),
                                    episode.targets,**kwargs)
        result = dict(local if local_primary else guarded, raw=raw, local_wrapped=local,
                      cohort_wrapped=guarded, primary_ledger="local" if local_primary else "cohort",
                      cohort_start=len(cohort.ledger.history)-episode.horizon+1)
        result.update(scenario=episode.family,cluster=episode.cluster,arm=arm,task=episode.task,
                      landmark=episode.landmark,variant=episode.variant,onset=episode.onset,
                      policy="rolling" if episode.landmark not in (None,80) else "active",
                      scale=episode.scale, injected=episode.injected,
                      delay=2,bundle=episode.cluster,cap=episode.probe_cap)
        extra = {}
        if arm=="A1":
            extra["blend75"] = p.sensitivity
            result["rmse75"] = float(np.sqrt(np.mean((np.array(episode.targets)-extra["blend75"])**2)))
        if arm=="A2":
            result["retro_train_rows"] = len(prefix)
        rows.append(result)
        if stream is not None:
            _raw(episode.log if local_primary else wrapped,episode.targets,result,stream,request=issued,
                 local_band=[(f.report.band_low,f.report.band_high) for f in episode.log], **extra)
    return rows


def _real_suite(split,config,stream=None):
    rows = []
    # A short-task sweep contains one outcome per cluster. Never reuse the
    # stream for a second intervention or a new landmark.
    sweeps = defaultdict(list)
    for episode in real.real_episodes(split):
        if episode.family in ("NOAA", "Airfoil"):
            rows.extend(_real_run(episode,config,stream,check=True))
        else:
            sweeps[episode.family, episode.landmark, episode.variant].append(episode)
    for episode in real.fd003_episodes(split,real.FD003_LANDMARKS[1:]):
        sweeps[episode.family, episode.landmark, episode.variant].append(episode)
    for sweep in sweeps.values():
        cohorts = defaultdict(real.ReplayCohort)
        if len({e.cluster for e in sweep}) != len(sweep):
            raise ValueError("repeated cluster in replay sweep")
        for episode in sweep:
            rows.extend(_real_run(episode,config,stream,check=True,cohorts=cohorts))
        if not all(c.ledger.verify_invariant() for c in cohorts.values()):
            raise ValueError("cross-cluster ledger breach")
    if {r["scenario"] for r in rows} != set(REAL):
        raise ValueError("missing lineage")
    return rows


def _passive_features(episode):
    """Capture the actual replay wire before purchases, excluding delayed labels."""
    policy = make_controller("A1", scenario=episode.family, scale=episode.scale, scheduled=False)
    features = []
    def capture(view, buy):
        features.append((view.x_t, view.clock, view.request_id, *view.coordinates))
        return policy(view, buy)
    episode.run(capture)
    return features


def _twin_checks(split="dev"):
    pairs = {"R0/R4": [], "NOAA": [], "Airfoil": []}
    for b in DEV_BUNDLES:
        # Synthetic policies see the demand, issue tick and schedule phase.
        # There is no synthetic request identifier on the wire.
        twins = [Environment(b, name) for name in ("R0", "R4")]
        for t in range(1, 129):
            pairs["R0/R4"].append(tuple((e.x_at(t), t, None, e.probe_phase) for e in twins))
    for loader, control, variants in (
            (real.noaa_episodes, "null/+0", ("offset/", "ramp/")),
            (real.airfoil_episodes, "high/+0", ("shape_ambiguity/",))):
        controls = {}
        for episode in loader(split):
            if episode.variant == control:
                controls[episode.cluster] = _passive_features(episode)
            elif episode.variant.startswith(variants):
                # Select pairs by design, never by equality of the IDs or
                # features under test. Airfoil shares its full passive support.
                stop = episode.onset - 1 if episode.family == "NOAA" else episode.horizon
                ref = controls[episode.cluster][:stop]
                twin = _passive_features(episode)[:stop]
                pairs[episode.family].extend(zip(ref, twin, strict=True))
    results = {}
    for family, matched in pairs.items():
        features = [row for pair in matched for row in pair]
        auc = real.twin_id_classifier_auc(features, [0, 1] * len(matched))
        if auc != .5 or any(a != b for a, b in matched):
            raise ValueError(f"{family} twin covariate or identifier leakage")
        results[family] = dict(auc=auc, pairs=len(matched))
    return results


def _checks(split="dev"):
    if not __debug__:
        raise RuntimeError("integrity assertions must be enabled")
    examples = theorems.verify_suffix_and_dp_ledger()
    twins = _twin_checks(split)
    return dict(theorem_a=theorems.verify_theorem_a(),prop_b=theorems.verify_proposition_b(),
                theorem_c=theorems.verify_theorem_c(),deletion=theorems.verify_distinguishing_probe_deletion_guard(),
                routing=theorems.verify_routing_counterexample(),pulse=examples,
                twin_id_auc=twins["R0/R4"]["auc"], twin_id_checks=twins)


def _summarize(rows):
    groups = defaultdict(lambda:defaultdict(list))
    panels = defaultdict(lambda:defaultdict(list))
    for r in rows:
        scenario,arm = r["scenario"],r["arm"]
        if (r["policy"]=="active" and not r.get("null") and
                (scenario not in MAIN or r["delay"]==2)):
            groups[scenario][arm].append(r)
        elif r["policy"]=="active" and scenario in MAIN and r["delay"]==20:
            groups[scenario+" d20"][arm].append(r)
        key = f"{r['policy']}/{scenario}/d{r['delay']}"
        if scenario.startswith("recomb_"):
            key += "/" + ("withheld" if r["withheld"] else "seen")
            panels[key][arm].append(r)
            key += "/%s-%s"%tuple(r["pair"])
        elif scenario=="R4_silent":
            key += f"/{r['cap']}/{r['reference_noise']}/{r['null']}"
        elif scenario in REAL:
            key += f"/{r['task']}/{r['landmark']}/{r['variant']}"
        elif scenario=="R4":
            key += "/"+r["variant"]
        panels[key][arm].append(r)
    def summarize(group):
        return {s:{a:metrics.aggregate(b) for a,b in arms.items()} for s,arms in group.items()}
    return summarize(groups),summarize(panels)


def _markdown(data,mode):
    rows, gates = data["headline"],data["gates"]
    lines = [f"# Phase 1 {mode} screen", "",
             "Mean utility per issue, including holds and paid probes. Higher is better.",
             "Main cells use delay 2 unless marked d20. Recombination weights all 16 pairs equally.",
             "Silent rows show changed twins. Null controls are separate. FD003 uses cycle 80.",
             "", "| Cell | "+" | ".join(ARMS)+" |", "|---|"+"---:|"*8]
    for name in HEADLINES:
        lines.append("| "+name+" | "+" | ".join(f"{rows[name][a]['utility']:.5f}"
                                                 for a in ARMS)+" |")
    lines.extend(["", "## Gate checks", ""])
    for key in ("Integrity","G1","G2","G3","Added Mechanism"):
        lines.append(f"- {key} {'open' if gates[key] is None else 'pass' if gates[key] else 'fail'}")
    if "points" in gates:
        for panel, lag in (("main",2), ("slow",20)):
            lines += ["", f"## R1–R4, delay={lag}", "",
                      "| Arm | Utility | R20 | Service | Coverage | Full | Tail | Accuracy | R4 BOTH | R0 calls |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for a in ARMS:
                p = gates["points"][panel][a]
                null = rows["R0" if lag==2 else "R0 d20"][a]["null_call"]
                lines.append("| "+a+" | "+" | ".join(f"{p[k]:.5f}" for k in
                    ("utility","r20","service","coverage","full_cover","cvar90","accuracy","both_recall"))
                    +f" | {null:.5f} |")
        lines += ["", "## Replay coverage and service", "",
                  "NOAA and Airfoil use episode-local guards. Yacht and FD003 use separate "
                  "single-variant cohort sweeps. Raw rows use the base proposals.",
                  "Audits arrive on the first request at or after clock + 2. "
                  "The cohort guard flushes pending labels at cluster close.",
                  "NOAA exposes a relative calendar and releases one probe credit per "
                  "six observed requests, starting at the first request.",
                  "", "| Family | "+" | ".join(ARMS)+" |", "|---|"+"---:|"*8]
        for family in REAL:
            for label, key in (("raw","raw_coverage"),("guarded","coverage"),("service","service")):
                lines.append(f"| {family} {label} | "+" | ".join(
                    f"{rows[family][a][key]:.2%}" for a in ARMS)+" |")
        lines += ["", "A2 RetroAdj uses a frozen warm start from clean training residuals "
                  "with each cluster held out of its fit. Only revealed audits update ACI.",
                  "", "| Family | Training rows per task | Finite raw intervals |",
                  "|---|---:|---:|"]
        for family in REAL:
            cases = [r for r in data["episodes"] if r["arm"] == "A2" and
                     r["scenario"] == family and r["policy"] == "active"]
            finite = sum(r["raw"]["finite_ticks"] for r in cases)
            lines.append(f"| {family} | {cases[0]['retro_train_rows']} | "
                         f"{finite}/{rows[family]['A2']['ticks']} |")
        checks = data["checks"]
        lines += ["", f"Rekey checks passed for {checks['rekey_primary']} primary and "
                  f"{checks['rekey_rolling']} rolling episode/arm pairs.", ""]
        for family, test in checks["twin_id_checks"].items():
            lines.append(f"- {family} twin AUC {test['auc']:.3f} on {test['pairs']} matched pairs")
        lines += [
                  "", "## Delay mechanism", "",
                  "The common streams count singleton issues during the first 20 ticks.",
                  "Endogenous service counts all certified threshold decisions.", "",
                  "| Cell | Stream | A7 | A8 |","|---|---|---:|---:|"]
        for cell, streams in data["common_delay"].items():
            for name, counts in streams.items():
                lines.append(f"| {cell} | {name} | {counts['A7']['singletons']}/20 | {counts['A8']['singletons']}/20 |")
            for name,key in (("Endogenous first 20","service_first20"),("Endogenous all","service")):
                lines.append(f"| {cell} | {name} | {rows[cell]['A7'][key]:.5f} | {rows[cell]['A8'][key]:.5f} |")
        lines.extend(["","## Mechanism checks",""])
        for key in ("utility_gain","recovery_gain"):
            b = gates["bootstrap"]["A3"][key]
            lines.append(f"- A8 vs A3 {key} {b['point']:.6f}, lower one-sided 95% bound {b['lower95']:.6f}")
        for arm in ("A3","A4","A5","A8"):
            r = rows["R5"][arm]
            lines.append(f"- {arm} R5 return R20 {r['return_r20']:.5f}, A-law MSE increase {r['forgetting']:.6g}")
        for arm in ("A3","A8"):
            p = data["panels"]["active/recomb_4x4/d2/withheld"][arm]
            lines.append(f"- {arm} withheld combinations utility {p['utility']:.5f}, R20 {p['r20']:.5f}")
    lines.extend(["", "The safety adaptation is reported separately from raw A1 and RetroAdj bands.",
                  "Infinite all-request scores and widths are retained as Infinity in JSON.",
                  "Replays use illustrative training quartiles and native units. FD003 landmarks are singleton forecasts.",
                  "The static v1 comparison replays the matched estimation and routing rules on a controlled transcript.",
                  "A timing smoke run cannot close G3."])
    if mode=="dev":
        lines += ["", "Development only, 16 bundles. Silent cap 80 and reference noise 0.08.",
                  "NOAA uses 1998–2010 for fitting and 2011–2015 for scoring.",
                  "The development halves were split by key into train and dev cohorts.",
                  "Airfoil uses 5 and 5 groups, Yacht 5 and 6 hulls, and FD003 25 and 25 engines."]
    return "\n".join(lines)+"\n"


def _load_config(path):
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict) or cfg.get("payload_sha256") != _payload_sha256(cfg):
        raise ValueError("frozen payload SHA-256 mismatch")
    if (cfg["version"] != VERSION or cfg["bundles"] != list(DEV_BUNDLES)
            or cfg["fit_pairs"] != list(map(list,FIT_PAIRS))
            or cfg["bootstrap_seed"] != BOOTSTRAP_SEED or cfg["bootstrap_draws"] != BOOTSTRAP_DRAWS
            or cfg["real_scales"] != real.SCALES or cfg["flask_lag"] != real.NOAA_FLASK_LAG
            or cfg["tariff"] != .02
            or cfg["alpha"] != .10 or cfg["beta"] != 2.):
        raise ValueError("unexpected freeze")
    return cfg


def _screen(mode, config_path, out, workers):
    dev = mode == "dev"
    if not dev:
        config = _load_config(config_path)
    bundles = DEV_BUNDLES if dev else EVAL_BUNDLES
    checks = _checks(mode)
    logs = None if dev else out/"raw"
    if logs:
        logs.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if dev:
            config = _calibrate(pool)
            _save(out/"frozen_dev_config.json",config)
            print("Development calibration",config["thresholds"],flush=True)
        jobs = pool.map(_bundle,[(b,config,logs) for b in bundles])
        if dev:
            rows = _real_suite(mode,config)
        else:
            with gzip.open(logs/"real.jsonl.gz","wt",encoding="utf-8") as stream:
                rows = _real_suite(mode,config,stream)
        print("Scored real replays",len(rows),flush=True)
        checks["rekey_primary"] = sum(r["policy"] == "active" for r in rows)
        checks["rekey_rolling"] = sum(r["policy"] == "rolling" for r in rows)
        for i, group in enumerate(jobs,1):
            rows.extend(group)
            print(f"Completed {i}/{len(bundles)} bundles",flush=True)
    summary,panels = _summarize(rows)
    if dev and any(r["null_call"] > .05 for s in ("R0","R0 d20") for r in summary[s].values()):
        raise ValueError("null threshold failed after replay")
    pulse = checks["pulse"]
    gates = metrics.evaluate_gates(rows,expected_bundles=bundles,
        pulse=(pulse["feasible_served"],pulse["reserve_served"],pulse["model_escape"])==(10,1,True))
    data = dict(mode=mode,config=config,headline=summary,panels=panels,gates=gates,checks=checks,
                common_delay={c:metrics.common_delay_streams(c.endswith("placebo"))
                              for c in ("delay_alt10","delay_alt10_placebo")},
                frozen_v1=score_frozen_v1_fixture(),noaa_counts=real.noaa_counts(mode),
                fd003_censoring=real.fd003_censoring(mode),episodes=rows)
    prefix = "dev" if dev else "phase1_eval"
    _save(out/f"{prefix}_metrics.json",data)
    (out/f"{prefix}_summary.md").write_text(_markdown(data,mode))
    if not gates["Integrity"]:
        raise ValueError("integrity review required")
    print(_markdown(data,mode))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("dev","eval","r6-timing"),required=True)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int)
    parser.add_argument("--workloads",type=int,default=12)
    parser.add_argument("--reps",type=int,default=10)
    args = parser.parse_args(argv)
    if args.mode != "dev" and not args.config:
        parser.error("eval and timing require a frozen dev config")
    if args.workers is not None and args.workers < 1:
        parser.error("workers must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=="r6-timing":
        if args.workers not in (None,1):
            parser.error("timing requires a single process")
        _timing(_load_config(args.config),args.out,args.workloads,args.reps)
    else:
        _screen(args.mode,args.config,args.out,args.workers or min(16,os.cpu_count() or 1))


def _profile(cpu,latency,startup=0.):
    us = np.array(latency)*1.e6
    return dict(cpu_s=cpu,wall_s=sum(latency)+startup,init_s=startup,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                p50_us=float(np.percentile(us,50)),p95_us=float(np.percentile(us,95)),
                p99_us=float(np.percentile(us,99)),max_us=float(us.max()),
                sleep_us=us[127::128].tolist())


def _timed_arm(arm,bundle,scenario,config):
    # Do not charge an earlier arm's unreachable objects to the next arm.
    # Leave automatic collection enabled throughout startup and the episode.
    gc.collect()
    e = Environment(bundle,scenario)
    start,clock = process_time(),perf_counter()
    p = _controller(arm,e,config)
    cpu,startup = process_time()-start,perf_counter()-clock
    trace,latency = [],[]
    def step(view,buy):
        nonlocal cpu
        r = p.step(view,buy)
        cpu += r.cpu_time_s
        latency.append(r.wall_time_s)
        if arm in ("A6","A8"):
            trace.append(p.engine.operation)
        return r
    e.run(step)
    stats = _profile(cpu,latency,startup)
    if arm in ("A6","A8"):
        stats.update(p.dispatch.stats())
        if stats["failed_proofs"]:
            raise AssertionError("timed compilation failed")
    if not p.ledger.verify_invariant({i:e.truth(i).z_clean for i in range(1,e.horizon+1)}):
        raise AssertionError("R6 ledger breach")
    stats.update(utility=-math.fsum(f.loss.total for f in e.log)/e.horizon,
                 paid=e.probes_spent, scheduled_work_owed=len(getattr(
                     getattr(p,"engine",None),"_schedule",{})))
    transcript = [(f.probes,replace(f.report,cpu_time_s=0.,wall_time_s=0.)) for f in e.log]
    stats["digest"] = hashlib.sha256(repr(transcript).encode()).hexdigest()
    return stats, trace, e


def _dispatch_run(records,trace,mode):
    start,clock = process_time(),perf_counter()
    bank = Dispatch(records,consolidate=mode!="resident",object_mode=mode=="objects")
    startup = perf_counter()-clock
    latency,values = [],[]
    # The cold microbenchmark is explicitly separate from natural arrivals.
    cold = mode=="cold"
    for t,x,audit,debt,requested in trace:
        ids = ((t//129 % len(records)),) if cold else requested
        tick = perf_counter()
        values.append(bank.step(t,x,audit,debt=debt,requested=ids))
        latency.append(perf_counter()-tick)
    result = _profile(process_time()-start,latency,startup)
    result.update(bank.stats())
    if result["failed_proofs"]:
        raise AssertionError("failed protected dispatch")
    return result,np.asarray(values)


def _kernel_run(e):
    # Replay the signed decision operations from the A1 transcript. Forecast
    # fitting, sensing and label updates belong only to the end-to-end result.
    from .controllers import _SignedCache
    cache = _SignedCache()
    trace = [(f.report.z_hat,(f.report.band_low,f.report.band_high),f.view.thresholds)
             for f in e.log]
    actions,latency = [],[]
    start = process_time()
    for args in trace:
        tick = perf_counter()
        actions.append(cache.actions(*args))
        latency.append(perf_counter()-tick)
    result = _profile(process_time()-start,latency)
    if actions != [f.report.actions for f in e.log]:
        raise ValueError("signed replay changed actions")
    return result


def _paired_run(bundle,scenario,rep,config):
    arms = ["A1","A3","A6","A8"]
    modes = ["objects","vector","resident","cold"]
    if (bundle+rep)%2:
        arms.reverse()
        modes.reverse()
    samples,ops = {},{}
    for a in arms:
        samples[a],operations,e = _timed_arm(a,bundle,scenario,config)
        if a=="A1":
            baseline = e
        else:
            ops[a] = operations
    if samples["A6"]["digest"] != samples["A8"]["digest"] or ops["A6"] != ops["A8"]:
        raise ValueError("consolidation changed protected R6 behavior")
    samples["signed_kernel"] = _kernel_run(baseline)
    arrays = {}
    for mode in modes:
        samples[mode],arrays[mode] = _dispatch_run(e.logical_records,ops["A8"],mode)
    if any(not np.array_equal(arrays["vector"],arrays[key]) for key in ("objects","resident")):
        raise ValueError("fixed trace dispatch changed results")
    indices = np.arange(1,e.horizon+1)//129 % len(e.logical_records)
    reference = arrays["resident"]
    if reference.shape[1] != len(e.logical_records):
        # Natural sweeps read only the requested anchors. Validate the
        # separate cold trace against *all* resident logical forecasts.
        full = Dispatch(e.logical_records,consolidate=False)
        reference = np.asarray([full.step(t,x,pair,debt=debt)
                                for t,x,pair,debt,_ in ops["A8"]])
    if not np.array_equal(arrays["cold"][:,0],reference[np.arange(e.horizon),indices]):
        raise ValueError("cold misses changed results")
    return dict(bundle=bundle,scenario=scenario,rep=rep,order=arms,modes=modes,
                samples=samples,equivalent=True)


def _timing(config,out,workloads,reps):
    if not 1 <= workloads <= 12 or reps < 1:
        raise ValueError("expected 1..12 workloads and positive repetitions")
    if any(os.getenv(name) != "1" for name in
           ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise RuntimeError("set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity)!=1 or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise RuntimeError("pin one CPU and use one thread for R6")
    results = dict(workloads=workloads,reps=reps,warmups=3,cpu=affinity[0],
                   rss_scope="process high-water mark, KiB",strata={},runs=[])
    for scenario in ("R6","R6_equiv16","R6_dist64"):
        for b in DEV_BUNDLES[:workloads]:
            for rep in range(-3,reps):
                group = _paired_run(b,scenario,rep,config)
                if rep>=0:
                    results["runs"].append(group)
            print(f"{scenario} workload {b+1}/{workloads}",flush=True)
        blocks = [r["samples"] for r in results["runs"] if r["scenario"]==scenario]
        summary = dict(utility8=float(np.mean([r["A8"]["utility"] for r in blocks])),
                       utility1=float(np.mean([r["A1"]["utility"] for r in blocks])),
                       equivalent=True,bootstrap={})
        for label,a,b in (("a8_a1","A8","A1"),("a8_a6","A8","A6"),
                          ("a8_a3","A8","A3"), ("object_vector","objects","vector"),
                          ("vector_resident","vector","resident")):
            ratios = np.array([r[a]["wall_s"]/r[b]["wall_s"] for r in blocks])
            summary[label] = float(np.median(ratios))
            summary["bootstrap"][label] = metrics.timing_bootstrap(ratios.reshape(workloads,reps))
        for name in blocks[0]:
            summary[name] = {k:median(r[name][k] for r in blocks) for k,v in blocks[0][name].items()
                             if isinstance(v,(int,float))}
        results["strata"][scenario] = summary
        print(scenario,{k:summary[k] for k in ("a8_a1","a8_a6","a8_a3","object_vector")},flush=True)
    results.update({k:results["strata"]["R6"][k] for k in
                    ("a8_a1","a8_a6","a8_a3","utility8","utility1","equivalent","object_vector")})
    results["G3"] = metrics._speed(results)
    for name, panel in results["strata"].items():
        panel["point_checks"] = dict(utility=panel["utility8"] >= panel["utility1"],
                                     a8_a1=panel["a8_a1"] <= 1.30,
                                     a8_a6=panel["a8_a6"] < 1., equivalent=panel["equivalent"])
        print(name,"A8 hot states",panel["A8"]["hot_dynamic_states"],panel["point_checks"],flush=True)
    _save(out/("r6_timing.json" if (workloads,reps)==(12,10) else "r6_smoke.json"),results)


if __name__=="__main__":
    main()
