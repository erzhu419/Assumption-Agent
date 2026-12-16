"""Run a resumable four- or eight-stream Stage 1 pilot. Live dispatch is opt-in."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import tempfile

from scipy.stats import t

from hegel_machine.cognition.m11_contracts import WorldObservation, canonical_json_hash
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from m13_llm_bridge import Bridge, MODEL, EFFORT, INPUT_CAP, OUTPUT_CAP
from m13_pilot_arms import ARMS, CALL_COST, METRICS, PARTS, READ_COST, STREAMS, WORK, run_arm, stream_result

# The bridge's absolute dispatch ceiling still applies to the expanded design.
ROUNDS_PER_STREAM = len(ARMS) * sum(map(len, PARTS.values())) + 1


def call_cap(streams):
    return min(232, ROUNDS_PER_STREAM * streams)


PARITY_TEST = "tests/test_m13_stage0_falsification.py::test_01_invariant_1a_exact_conditional_v1_parity"


def legacy_parity():
    """Compare an offline passive trace to direct V1, excluding wall-clock time."""
    legacy = Hegel2DHybridEngine()
    wrapped = Hegel2DHybridEngine(vertical_enabled=False)
    for i in range(2):
        xs = tuple((j / 10,) for j in range(1, 9))
        obs = WorldObservation(f"passive-{i}", i, "linear", ("x",), xs,
                               tuple(2 * x for x, in xs), 0.01)
        direct = legacy.engine.hegel_step(legacy.theory, obs)
        candidate = wrapped.step(obs)
        if (replace(direct, elapsed_ms=0) != replace(candidate, elapsed_ms=0)
                or legacy.theory.full_checkpoint_digest() != wrapped.theory.full_checkpoint_digest()
                or legacy.theory.predict_observation_detailed(obs).to_dict()
                != wrapped.theory.predict_observation_detailed(obs).to_dict()):
            return False
    return not wrapped.credit.events and not wrapped.trials.receipts


def atomic_write(path, contents):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_text(contents, encoding="utf-8")
        staged.replace(path)


def encode(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def all_rounds(streams):
    for stream in streams:
        for arm in ARMS:
            yield from stream["arms"][arm]["rounds"].values()
        yield stream["arms"]["G_11"]["transport"]["without_edge"]


def audit(streams, bridge, parity):
    rounds = list(all_rounds(streams))
    attempts = bridge.attempts
    requested = [r for r in rounds if r["N_LLM"]]
    count = len(attempts)
    cap = call_cap(len(streams))
    match = (len(requested) == count and {r["id"] for r in requested} == attempts.keys()
             and all(r["prompt_sha256"] == attempts[r["id"]].prompt_sha256 and
                     r["C_tok"] == attempts[r["id"]].C_tok for r in requested))
    billed = bridge.billed_calls
    physical = bridge.physical_calls
    matched = physical == billed == (0 if bridge.mock else count)
    budget = (int(count > cap or physical > cap) +
              sum(r["N_LLM"] not in (0, 1) or r.get("prompt_bytes", 0) > INPUT_CAP
                  or any(ep["N_read"] > 4 for ep in r["episodes"]) for r in rounds) +
              sum((a.input_tokens or 0) > INPUT_CAP or (a.output_tokens or 0) > OUTPUT_CAP
                  for a in attempts.values()))
    missing = sum(a.input_tokens is None or a.incomplete_usage for a in attempts.values())
    leakage = sum(r["status"] == "leakage" for r in rounds) + sum(
        a.tool_activity for a in attempts.values())
    # Only candidate trials are authorized. Any certificate would be unsupported.
    invalid = sum(r["certificates"] for r in rounds)
    tariff = all(math.isclose(r["C"], CALL_COST * r["N_LLM"] + float(READ_COST) * r["N_read"])
                 and math.isclose(r["G"], r["U"] - r["C"]) for r in rounds)
    complete = (len(rounds) == len({r["id"] for r in rounds}) == ROUNDS_PER_STREAM * len(streams)
                and all(len(r["episodes"]) == 3 and all(type(r.get(k)) is int and r[k] >= 0
                                                        for k in WORK) for r in rounds))
    return dict(physical_calls=physical, billed_calls=billed, calls_match=matched,
                simulated_calls=count if bridge.mock else 0, call_cap=cap,
                arm_rounds=len(rounds) - len(streams), deletion_rounds=len(streams),
                episodes=sum(len(r["episodes"]) for r in rounds), complete=complete,
                prompts_audited=len(requested), leakage=leakage, invalid_certificates=invalid,
                budget_violations=budget, missing_usage=missing, tariff_matches=tariff,
                journal_matches=match, G1=parity, G1_reference=PARITY_TEST,
                G0=matched and match and tariff and complete and not (missing or leakage or invalid or budget))


def _means(rows, keys=METRICS):
    return {m: fmean(row[m] for row in rows) for m in keys}


def _delta(a, b):
    return {m: a[m] - b[m] for m in METRICS}


def _diagnose(integrity, paired, means, attribution, transport, controls, mechanical_losses):
    stable = sum(t["target"] == "Q" and t["bound_zero_call"] and t["utility_valid"]
                 and t["deletion_valid"] and t["delta_G_transport"] > 0 for t in transport)
    delta = paired["mean"]
    passive = max(means[a]["G"] for a in ("F_00_bundle", "F_00_scan", "H_10"))
    reduction = -delta["C"] / means["F_01_scan"]["C"] if means["F_01_scan"]["C"] else 0
    gates = dict(six_wins=paired["wins"] >= 6, utility_gain=delta["U"] > 0,
                 cost_reduction=delta["C"] < 0 and reduction >= 0.15,
                 positive_interaction=attribution["G"]["I_HV"] > 0,
                 beats_passive=means["G_11"]["G"] > passive,
                 causal_transport=stable >= 2, negative_transfer=min(c["G"] for c in controls.values()) >= 0)
    if not (integrity["G0"] and integrity["G1"]):
        verdict = "HARD_STOP"
    elif len(transport) < 8:
        verdict = "CHECKPOINT"
    elif all(gates.values()):
        verdict = "GO"
    elif 4 <= paired["wins"] <= 5 and stable and mechanical_losses:
        verdict = "TUNE"
    else:
        # Without all GO gates or a diagnosed tuning case, do not advance.
        verdict = "PIVOT"
    return dict(verdict=verdict, gates=gates, mechanical_losses=mechanical_losses,
                cost_reduction_fraction=reduction,
                positive_stable_queue_targets=stable)


def summarize(streams, bridge, parity):
    integrity = audit(streams, bridge, parity)
    scores = {s["stream_id"]: {a: s["arms"][a]["score"] for a in ARMS} for s in streams}
    means = {a: _means([row[a] for row in scores.values()]) for a in ARMS}
    breakdown = {a: {part: _means([s["arms"][a]["breakdown"][part] for s in streams])
                     for part in PARTS} for a in ARMS}
    diff = {k: _delta(row["G_11"], row["F_01_scan"]) for k, row in scores.items()}
    xs = [d["G"] for d in diff.values()]
    n = len(xs)
    half = float(t.ppf(0.975, n - 1)) * stdev(xs) / math.sqrt(n)
    paired = dict(wins=sum(x > 0 for x in xs), ties=xs.count(0), losses=sum(x < 0 for x in xs),
                  mean=_means(list(diff.values())), deltas=diff,
                  ci95_G=[fmean(xs) - half, fmean(xs) + half],
                  loso_G={s: fmean(d["G"] for k, d in diff.items() if k != s) for s in diff},
                  directional={target: _means([diff[s["stream_id"]] for s in streams
                                               if s["target"] == target])
                               for target in sorted({s["target"] for s in streams})})
    attributes = {m: _means([s["attribution"][m] for s in streams], ("phi_H", "phi_V", "I_HV"))
                  for m in ("U", "C", "G")}
    transport = []
    for s in streams:
        factual = s["arms"]["G_11"]["rounds"]["4v"]
        tr = s["arms"]["G_11"]["transport"].copy()
        deleted = tr.pop("without_edge")
        transport.append(dict(stream_id=s["stream_id"], target=s["target"],
                              G_with=factual["G"], G_without=deleted["G"],
                              calls_without=deleted["N_LLM"], **tr))
    controls = {k: _delta(breakdown["G_11"][k], breakdown["F_01_scan"][k])
                for k in ("broken_target", "valid_return", "broken_return")}
    failures = Counter(r["status"] for r in all_rounds(streams) if r["status"] != "ok")
    mechanical_losses = {}
    for stream in streams:
        if diff[stream["stream_id"]]["G"] > 0:
            continue
        for label, row in stream["arms"]["G_11"]["rounds"].items():
            flat = stream["arms"]["F_01_scan"]["rounds"][label]
            if (row["status"] in ("malformed", "invalid_proposal", "invalid_decoder", "invalid_policy")
                    and flat["utility_valid"] and row["G"] < flat["G"]):
                mechanical_losses[row["id"]] = row["status"]
    diagnostics = _diagnose(integrity, paired, means, attributes, transport, controls, mechanical_losses)
    tokens = {k: sum(getattr(a, k) or 0 for a in bridge.attempts.values())
              for k in ("input_tokens", "cached_input_tokens", "output_tokens")}
    tokens["uncached_input_tokens"] = tokens["input_tokens"] - tokens["cached_input_tokens"]
    tokens["C_tok"] = math.fsum(a.C_tok for a in bridge.attempts.values())
    reads = sum(r["N_read"] for r in all_rounds(streams))
    executed = dict(N_LLM=len(bridge.attempts), N_read=reads,
                    C=(20 * len(bridge.attempts) + 3 * reads) / 100, **tokens,
                    **{k: sum(r[k] for r in all_rounds(streams)) for k in WORK})
    return dict(mode="mock" if bridge.mock else "live", streams=n, model=MODEL, effort=EFFORT,
                integrity=integrity, executed=executed, errors=dict(failures), scores=scores,
                arm_means=means, breakdown=breakdown, paired=paired, attribution=attributes,
                transport=transport, negative_transfer=controls, **diagnostics)


def report(summary):
    a, p = summary["integrity"], summary["paired"]
    lines = ["# Stage 1 crossed-recombination pilot", ""]
    if summary["mode"] == "mock":
        lines += ["**Offline mock only.** Proposal tariffs are simulated. These results provide no "
                  "live efficacy evidence.", ""]
    else:
        lines += [f"Live proposer {MODEL} at {EFFORT} reasoning effort.", ""]

    def section(name):
        lines.extend(["", f"## {name}", ""])

    def table(columns, rows):
        lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
        for row in rows:
            lines.append("| " + " | ".join(f"{v:.6f}" if isinstance(v, float) else str(v)
                                            for v in row) + " |")

    def metrics(label, rows):
        table([label, *METRICS], [[k, *(v[m] for m in METRICS)] for k, v in rows.items()])

    section("G0 integrity and G1 legacy parity")
    table(["Audit", "Result"], [[k, v] for k, v in a.items() if k != "G1_reference"])
    lines += ["", f"Parity control `{a['G1_reference']}`.", "",
              "Each transport is a monitored candidate trial. No certificates are issued.",
              "Missing usage makes token totals incomplete and triggers a hard stop.", ""]
    table(["All executed rounds including deletion", "Total"], summary["executed"].items())
    if summary["errors"]:
        table(["Failure", "Count"], summary["errors"].items())
    section("Paired arm scores")
    lines += ["Stream means weight sources once and each continuation by one half. "
              "The deletion fork is excluded. C charges 0.20 per proposal and 0.03 per read. "
              "C_tok counts uncached input plus 0.1 times cached input plus 4 times output.", ""]
    lines += ["The primary flat controls use scan-based reuse. Bundle arms preserve the original scope. "
              "Work counts archive entries visited during retrieval and pooling, binding visits, "
              "obligations rechecked and eligibility queries. Scores use the same branch weights.", ""]
    metrics("Arm", summary["arm_means"])
    lines.append("")
    table(["Stream", *ARMS, "ΔG"], [[k, *(v[a]["G"] for a in ARMS), p["deltas"][k]["G"]]
                                    for k, v in summary["scores"].items()])
    section("Source, target and return means")
    metrics("Arm and part", {f"{arm} {part}": summary["breakdown"][arm][part]
                             for arm in ARMS for part in PARTS})
    section("Paired G_11 minus F_01_scan")
    lo, hi = p["ci95_G"]
    lines += [f"{p['wins']} wins, {p['ties']} ties, {p['losses']} losses. "
              f"Paired 95% t interval for mean ΔG [{lo:.6f}, {hi:.6f}].", ""]
    metrics("Target", {"All": p["mean"], **p["directional"]})
    lines.append("")
    table(["Omitted stream", "Remaining mean ΔG"], p["loso_G"].items())
    section("Four-world Shapley attribution and interaction")
    table(["Metric", "φ_H", "φ_V", "I_HV"],
          [[k, v["phi_H"], v["phi_V"], v["I_HV"]] for k, v in summary["attribution"].items()])
    section("Causal transport-edge deletion on valid targets")
    keys = ["stream_id", "target", "G_with", "G_without", "delta_G_transport", "bound_zero_call",
            "utility_valid", "deletion_valid", "calls_without"]
    table(keys, [[row[k] for k in keys] for row in summary["transport"]])
    section("Negative transfer on broken targets and returns")
    metrics("G_11 minus F_01_scan", summary["negative_transfer"])
    section("Neon diagnostic verdict")
    lines += [f"**{summary['verdict']}** over {summary['streams']} streams. "
              f"Cost reduction {summary['cost_reduction_fraction']:.2%}. "
              f"Positive verified Q targets {summary['positive_stable_queue_targets']}/4.", ""]
    table(["GO condition", "Met"], summary["gates"].items())
    if summary["mechanical_losses"]:
        lines.append("")
        table(["Losing G_11 round", "Failure"], sorted(summary["mechanical_losses"].items()))
    return "\n".join(lines) + "\n"


def run_batch(names, directory, workers, bridge, config):
    completed, partial, jobs = {}, {}, {}
    for name in names:
        path = directory / f"stream_{name}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            digest = record.pop("digest")
            if (record["config"] != config or record["stream_id"] != name
                    or digest != canonical_json_hash(record, length=64)):
                raise ValueError(f"Incompatible or damaged checkpoint {name}")
            completed[name] = record
        else:
            partial[name] = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in partial:
            for arm in ARMS:
                jobs[pool.submit(run_arm, name, arm, bridge)] = name, arm
        for job in as_completed(jobs):
            name, arm = jobs[job]
            partial[name][arm] = job.result()
            if len(partial[name]) == len(ARMS):
                record = stream_result(name, {a: partial[name][a] for a in ARMS})
                record["config"] = config
                record["digest"] = canonical_json_hash(record, length=64)
                atomic_write(directory / f"stream_{name}.json", encode(record))
                completed[name] = record
    return [completed[n] for n in names]


def run(directory, *, mock, streams, workers):
    if streams not in (4, 8) or workers < 1:
        raise ValueError("Expected 4 or 8 streams and positive worker count")
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scripts = Path(__file__).resolve().parent
        sources = sorted(scripts.glob("m13_*.py")) + [Path(__file__)]
        sources += sorted((scripts.parent / "src/hegel_machine/cognition").glob("m13_*.py"))
        config = dict(mode="mock" if mock else "live", model=MODEL, effort=EFFORT,
                      code=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest())
        manifest = directory / "run.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != config:
                raise ValueError("Output directory belongs to a different mode or harness version")
        else:
            atomic_write(manifest, encode(config))
        bridge = Bridge(mock=mock, limit=call_cap(streams), journal=directory / "attempts")
        parity = legacy_parity()
        if not parity:
            summary = dict(mode=config["mode"], streams=0, verdict="HARD_STOP",
                           integrity=dict(G0=None, G1=False, G1_reference=PARITY_TEST,
                                          physical_calls=bridge.physical_calls, billed_calls=bridge.billed_calls),
                           executed=dict(N_LLM=len(bridge.attempts),
                                         C_tok=math.fsum(a.C_tok for a in bridge.attempts.values())))
            atomic_write(directory / "summary.json", encode(summary))
            atomic_write(directory / "stage1_pilot_report.md",
                         f"# Stage 1 HARD_STOP\n\nG1 passive parity failed before dispatch. See `{PARITY_TEST}`.\n")
            return summary
        results = []
        for start in range(0, streams, 4):
            results.extend(run_batch(STREAMS[start:start+4], directory, workers, bridge, config))
            # An interrupted expansion may already have second-batch attempts in the journal.
            if len(results) < streams and any(k.startswith(STREAMS[4:]) for k in bridge.attempts):
                continue
            summary = summarize(results, bridge, parity)
            atomic_write(directory / "summary.json", encode(summary))
            atomic_write(directory / "stage1_pilot_report.md", report(summary))
            if summary["verdict"] == "HARD_STOP":
                break
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Simulate proposals with no subprocesses")
    mode.add_argument("--live", action="store_true", help="Dispatch paid, isolated Codex attempts")
    parser.add_argument("--streams", type=int, choices=(4, 8), default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    summary = run(args.out_dir, mock=args.mock, streams=args.streams, workers=args.workers)
    keys = ("mode", "streams", "verdict", "integrity", "executed", "arm_means")
    print(encode({k: summary[k] for k in keys if k in summary}))
    return int(summary["verdict"] == "HARD_STOP")


if __name__ == "__main__":
    raise SystemExit(main())
