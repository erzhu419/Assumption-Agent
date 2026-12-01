#!/usr/bin/env python3
"""Frozen M11.3B prospective confirmation, with an offline evaluator and durable call journals."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegel_machine.cognition import cost_policy
from hegel_machine.cognition.checkpoint_storage import (
    read_json_checkpoint,
    write_chunks_incrementally,
    write_json_checkpoint,
    write_text_incrementally,
)
from hegel_machine.cognition.experiment_runtime import (
    ExecutionTiming,
    checkpoint_execution,
    run_process_trials,
)
from hegel_machine.cognition.m11_benchmark_worlds import (
    REGIME_II_PROSPECTIVE_CONFIRMATION,
    HiddenWorldEpisode,
    _make_observation,
    _make_probe,
    assert_world_zero_leakage,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import (
    EXTRAPOLATED_UNVERIFIED,
    VALID_IN_SCOPE,
    M11StepReport,
    SymbolicMechanism,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_live_llm_bridge import (
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
    ProposerCallReceipt,
    _matches_output_schema,
    _normalize_raw_patch_dict,
    build_patch_output_json_schema,
    resolve_m11_3_arm_spec,
)
from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, build_feature_env, evaluate_basis_term

if __package__:
    from .run_m11_3a_live_gpt_dev import make_zero_leakage_mock_response_fn
    from .run_m11_zero_token_ablation import _average_ranks
else:
    from run_m11_3a_live_gpt_dev import make_zero_leakage_mock_response_fn
    from run_m11_zero_token_ablation import _average_ranks


BASE_SEED = 20261211
STRATA = ("sparse_transfer", "shared_premise_revision", "retroactive_resolution", "negative_control")
FULL = "Live_FullHegel"
COMPARATOR = "Live_Strong_WormholeDAG"
ARMS = (FULL, COMPARATOR, "Live_IndependentSymbolic", "ZeroToken_FullHegel")
MAX_LOGICAL_CALLS = 12
V2_CAP = 200_000
MAX_PATCHES = 4
MAX_RETRIES = 1
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_RESAMPLES = 10_000
SUMMARY_NAME = "m11_3b_frozen_confirmation_summary.json"
REPORT_NAME = "m11_3b_frozen_confirmation_report.md"
RECEIPTS_NAME = "m11_3b_call_receipts.jsonl"
GATES = (
    "N_unauthorized_commit", "N_retention_violation", "N_unaccounted_dispatch",
    "N_hidden_evaluator_exposure",
)

# These evaluator-side expressions also specify the zero-noise feasibility checks.
FORMULAS = {
    "damped_cosine": ("a * exp(-k*u) * cos(w*u + p) + b*v + c", ("a", "b", "c"),
                      {"k": (0.05, 0.65), "w": (0.8, 3.8), "p": (-0.9, 0.9)}),
    "log_rational": ("a * log1p(k*u) / (1 + d*u) + b*u + c", ("a", "b", "c"),
                     {"k": (0.4, 2.8), "d": (0.05, 0.8)}),
    "tanh": ("a * tanh(k*u) + c", ("a", "c"), {"k": (0.35, 1.9)}),
    "exponential_drift": ("a * exp(-k*u) + b*u + c", ("a", "b", "c"), {"k": (0.35, 2.1)}),
    "damped_sine": ("a * exp(-k*u) * sin(w*u + p) + b*v + c", ("a", "b", "c"),
                    {"k": (0.05, 0.65), "w": (0.8, 3.8), "p": (-0.9, 0.9)}),
    "bateman": ("a * (exp(-k*u) - exp(-d*u)) + b*v + c", ("a", "b", "c"),
                {"k": (0.15, 0.75), "d": (1.05, 3.5)}),
    "affine": ("a*u + b*v + c", ("a", "b", "c"), {}),
    "cubic": ("a*u**3 + b*v + c", ("a", "b", "c"), {}),
    "quadratic": ("a*u**2 + b*v + c", ("a", "b", "c"), {}),
}


def _mechanism(family, **values):
    expression, linear, bounds = FORMULAS[family]
    return SymbolicMechanism(expression, linear, tuple(bounds), bounds, values)


class _WorldBuilder:
    def __init__(self, index, seed, stratum):
        self.world_id = f"c3b_w{index:02d}"
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.observations = []
        self.probes = []
        self.metadata = {
            "stratum": stratum,
            "evidence_regime": REGIME_II_PROSPECTIVE_CONFIRMATION,
            "ground_truth_formulas": [],
            "fit_cases": [],
        }

    def _data(self, domain, law, driver, *, permute=False, noise=0.0, fixed_auxiliary=None):
        driver = np.asarray(driver, dtype=float)
        two_features = "v" in law.expression or self.metadata["stratum"] == STRATA[0]
        names = ("x0", "x1") if two_features else ("x0",)
        if permute:
            names = ("x2", "x3")
        roles = {"u": names[int(permute)]}
        columns = [driver]
        if two_features:
            roles["v"] = names[1 - int(permute)]
            columns.append(self.rng.uniform(-1.0, 1.0, driver.size) if fixed_auxiliary is None
                           else np.full(driver.size, fixed_auxiliary))
        rows = np.column_stack(columns[::-1] if permute else columns)
        y = evaluate_basis_term(law.expression, {**build_feature_env(names, rows, roles), **law.parameter_values})
        if noise:
            y = y + self.rng.normal(0, noise, driver.size)
        return f"{self.world_id}_d{domain}", names, rows, y, roles

    def observe(self, domain, law, driver, epsilon, *, permute=False, noise=0.0,
                fixed_auxiliary=None, fit_case=False):
        domain_id, names, rows, y, roles = self._data(
            domain, law, driver, permute=permute, noise=noise, fixed_auxiliary=fixed_auxiliary,
        )
        step = len(self.observations)
        obs = _make_observation(
            world_id=self.world_id, step_index=step, domain=domain_id, feature_names=names,
            x_arr=rows, y_arr=y, tolerance=epsilon,
        )
        self.observations.append(obs)
        if fit_case:
            self.metadata["fit_cases"].append({
                "step": step, "mechanism": law.to_dict(), "roles": roles,
            })
        if law.expression not in self.metadata["ground_truth_formulas"]:
            self.metadata["ground_truth_formulas"].append(law.expression)

    def probe(self, domain, law, driver, epsilon, *, permute=False, activation=None):
        domain_id, names, rows, y, _ = self._data(domain, law, driver, permute=permute)
        probe = _make_probe(
            probe_id=f"{self.world_id}_p{len(self.probes):02d}",
            probe_kind="cross_domain_transfer" if permute else "transition_ood",
            domain=domain_id, feature_names=names, x_arr=rows, y_arr=y, tolerance=epsilon,
            active_after_step=len(self.observations) - 1 if activation is None else activation,
        )
        self.probes.append(probe)
        return probe.probe_id

    def grid(self, start, stop, n):
        """Independent jitter within ordered ranges, including independent unseen probe inputs."""
        edges = np.linspace(start, stop, n + 1)
        return self.rng.uniform(edges[:-1], edges[1:])

    def finish(self):
        world = HiddenWorldEpisode(
            self.world_id, self.seed, "Frozen prospective episode",
            self.observations, self.probes, None, self.metadata,
        )
        assert_world_zero_leakage(world)
        return world


def _wave(w, family):
    return _mechanism(
        family, a=w.rng.uniform(1.9, 2.7), k=w.rng.uniform(0.15, 0.35),
        w=w.rng.uniform(1.8, 2.65), p=w.rng.uniform(-0.5, 0.5),
        b=w.rng.uniform(0.25, 0.55), c=w.rng.uniform(-0.4, 0.4),
    )


def _shift_linear(w, law):
    values = dict(law.parameter_values)
    values["a"] *= w.rng.uniform(0.6, 0.8)
    values["b"] += w.rng.uniform(0.2, 0.45)
    values["c"] -= w.rng.uniform(0.4, 0.7)
    return replace(law, parameter_values=values)


def _sparse_transfer(w, index):
    if index < 4:
        donor = _wave(w, "damped_cosine")
    else:
        donor = _mechanism(
            "log_rational", a=w.rng.uniform(5., 7.), k=w.rng.uniform(0.9, 1.8),
            d=w.rng.uniform(0.2, 0.42), b=w.rng.uniform(0.08, 0.22), c=w.rng.uniform(-0.4, 0.4),
        )
    target = _shift_linear(w, donor)
    # The second log-rational feature is an observed distractor so the driver still changes columns.
    w.observe(0, donor, w.grid(0.04, 6.4, 48), 0.035, fit_case=True)
    w.observe(1, target, w.grid(0.12, 1.45, 4), 0.035, permute=True)
    w.probe(0, donor, w.grid(6.65, 8.3, 24), 0.055)
    w.probe(1, target, w.grid(1.7, 7.9, 24), 0.055, permute=True)


def _shared_premise(w, index):
    a, k, c = w.rng.uniform(2.5, 3.1), w.rng.uniform(0.8, 1.0), w.rng.uniform(-0.4, 0.4)
    biased_k = k * 0.988
    center = 0.45
    if index < 4:
        law = _mechanism("tanh", a=a, k=k, c=c)
        biased_a = a * k / biased_k * (np.cosh(biased_k * center) / np.cosh(k * center))**2
        biased = _mechanism(
            "tanh", a=biased_a, k=biased_k,
            c=c + a * np.tanh(k * center) - biased_a * np.tanh(biased_k * center),
        )
        narrow_epsilon, wide_start = 0.0025, -1.2
    else:
        b = w.rng.uniform(0.13, 0.3)
        curvature = a * np.exp(-k * center)
        biased_at_center = curvature * (k / biased_k)**2
        biased_a = biased_at_center * np.exp(biased_k * center)
        biased_b = b - k * curvature + biased_k * biased_at_center
        law = _mechanism("exponential_drift", a=a, b=b, k=k, c=c)
        biased = _mechanism(
            "exponential_drift", a=biased_a, b=biased_b, k=biased_k,
            c=c + (b - biased_b) * center + curvature - biased_at_center,
        )
        narrow_epsilon, wide_start = 0.0012, -2.4
    # A common narrow-range calibration bias changes k while preserving the leading
    # local derivatives. The wider assay resolves it without invalidating the prefix.
    w.observe(0, biased, w.grid(0.021, 0.054, 24), narrow_epsilon)
    w.observe(0, biased, w.grid(0.10, 1.08, 36), narrow_epsilon, fit_case=True)
    for domain in (1, 2, 3):
        w.observe(domain, biased, w.grid(0.075, 1.08, 16), narrow_epsilon)
    pre = len(w.observations) - 1
    w.observe(2, law, w.grid(wide_start, 5.2, 48), 0.0018, fit_case=True)
    for domain in range(4):
        pid = w.probe(domain, law, w.grid(2.2, 6.0, 24), 0.005)
        if domain == 3:
            w.metadata.update(propagation_probe_id=pid, pre_counterexample_step=pre)


def _retroactive(w, index):
    if index < 4:
        donor = _wave(w, "damped_sine")
        sparse_panel = np.array([0.045, 0.65, 1.70, 3.10])
    else:
        donor = _mechanism(
            "bateman", a=w.rng.uniform(4., 5.5), k=w.rng.uniform(0.27, 0.44),
            d=w.rng.uniform(1.8, 2.65), b=w.rng.uniform(0.25, 0.55), c=w.rng.uniform(-0.4, 0.4),
        )
        sparse_panel = np.array([0.035, 0.40, 1.5, 4.85])
    target = _shift_linear(w, donor)
    w.observe(0, donor, w.grid(0.02, 0.095, 20), 0.025)
    w.observe(
        1, target, sparse_panel + w.rng.uniform(-0.015, 0.015, 4), 0.012,
        permute=True, fixed_auxiliary=0.15,
    )
    w.metadata["delayed_anomaly_evidence_id"] = w.observations[-1].evidence_id
    w.observe(0, donor, w.grid(0.12, 6.35, 48), 0.032, fit_case=True)
    w.observe(1, target, w.grid(0.21, 2.2, 4), 0.028, permute=True)
    w.probe(1, target, w.grid(sparse_panel[-1] + 0.35, 8.2, 32), 0.055, permute=True)


def _negative(w, index):
    if index < 3:
        law = _mechanism("affine", a=w.rng.uniform(0.8, 1.6), b=-0.4, c=w.rng.uniform(-0.4, 0.4))
        w.observe(0, law, w.grid(-2.0, 2.0, 64), 0.035, fit_case=True)
        w.observe(0, law, w.grid(-2.0, 2.0, 96), 0.035, noise=0.28)
        w.observe(0, law, w.grid(-2.0, 2.0, 48), 0.035)
        w.metadata.update(negative_kind="white_noise", noise_only_steps=[1])
        w.probe(0, law, w.grid(2.2, 3.6, 24), 0.055)
    elif index < 6:
        a = w.rng.uniform(1.4, 2.2)
        donor = _mechanism("quadratic", a=a, b=0.4, c=-0.25)
        target = _mechanism("cubic", a=a/2, b=-0.6, c=0.4)
        w.observe(0, donor, w.grid(-2.0, 2.0, 48), 0.04, fit_case=True)
        w.observe(1, target, w.grid(-2.0, 2.0, 48), 0.04, fit_case=True)
        w.metadata.update(negative_kind="false_commonality")
        w.probe(0, donor, w.grid(2.1, 3.1, 24), 0.075)
        w.probe(1, target, w.grid(-3.1, -2.1, 24), 0.075)
    else:
        a, k, c = w.rng.uniform(1.8, 2.6), w.rng.uniform(0.75, 1.1), w.rng.uniform(-0.4, 0.4)
        old = _mechanism("tanh", a=a, k=k, c=c)
        new = _mechanism("tanh", a=a*1.45, k=k, c=c)
        w.observe(0, old, w.grid(0.015, 0.11, 20), 0.035)
        w.observe(0, old, w.grid(0.13, 3.05, 48), 0.04, fit_case=True)
        w.observe(1, old, w.grid(0.015, 0.095, 14), 0.10)
        w.observe(1, new, w.grid(0.54, 3.1, 48), 0.045, fit_case=True)
        w.metadata.update(negative_kind="divergent_withdrawal", withdrawal_step=3)
        w.probe(0, old, w.grid(3.25, 4.5, 24), 0.065)
        w.probe(1, new, w.grid(3.25, 4.5, 24), 0.065)


def build_m11_3b_frozen_suite(base_seed=BASE_SEED):
    builders = (_sparse_transfer, _shared_premise, _retroactive, _negative)
    worlds = []
    for group, (stratum, build) in enumerate(zip(STRATA, builders)):
        for index in range(8):
            number = group * 8 + index
            builder = _WorldBuilder(number, base_seed + number, stratum)
            build(builder, index)
            worlds.append(builder.finish())
    return worlds


def build_m11_3b_sparse_donor_controls(worlds):
    """Same target labels and probes, with only the donor intervened on."""
    controls = []
    for world in worlds:
        if world.oracle_audit_metadata["stratum"] != STRATA[0]:
            continue
        for variant, kind in enumerate(("donor_deleted", "donor_corrupted")):
            wid = f"{world.world_id}_c{variant}"
            observations = world.observations[1:] if variant == 0 else list(world.observations)
            if variant == 1:
                donor = observations[0]
                rng = np.random.default_rng(np.random.SeedSequence([world.seed, 1, 3]))
                order = rng.permutation(len(donor.y_values))
                observations[0] = replace(donor, y_values=tuple(donor.y_values[i] for i in order))
            observations = [
                replace(obs, evidence_id=f"{wid}_obs_{i:02d}", step_index=i,
                        domain=obs.domain.replace(world.world_id, wid, 1))
                for i, obs in enumerate(observations)
            ]
            # Compare sparse target prediction on the identical held-out panel.
            probes = [
                replace(p, probe_id=f"{wid}_p{i:02d}", domain=p.domain.replace(world.world_id, wid, 1),
                        active_after_step=len(observations) - 1)
                for i, p in enumerate(world.heldout_probes) if p.domain.endswith("_d1")
            ]
            ep = replace(
                world, world_id=wid, observations=observations, heldout_probes=probes,
                oracle_audit_metadata={
                    "stratum": STRATA[0], "control": kind, "primary_world_id": world.world_id,
                    "evidence_regime": REGIME_II_PROSPECTIVE_CONFIRMATION,
                },
            )
            assert_world_zero_leakage(ep)
            controls.append(ep)
    return controls


def _json_line(record):
    return json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _digest(payload):
    return hashlib.sha256(_json_line(payload).encode()).hexdigest()


def _cost_ledger(receipts):
    ledger = cost_policy.aggregate_call_usages(receipts, deduplicate_uuid=True)
    tenths = 10 * ledger["uncached_prompt_tokens"] + ledger["cached_tokens"] + 40 * ledger["completion_tokens"]
    ledger["scope1_v2_known_tenths"] = tenths
    ledger["scope1_v2_known"] = tenths / 10
    ledger["scope1_v2_display"] = f"{tenths / 10:g}" + (
        " + u" if ledger["usage_unknown_attempt_count"] else ""
    )
    return ledger


class LiveBudgetUnavailable(RuntimeError):
    """The landed Codex transport has no guaranteed bound for one paid attempt."""


class EpisodeJournal:
    """Write dispatch intents, exact raw events and bridge receipts ahead of the step commit."""

    def __init__(self, out_dir, key):
        self.calls = out_dir / "checkpoints" / key
        self.raw = out_dir / "raw_events" / key
        self.calls.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)

    def save_call(self, seq, data):
        path = self.calls / f"c{seq:04d}.json"
        write_json_checkpoint(path, data, base=path, allow_nan=False)

    def attempt_path(self, seq, index):
        return self.raw / f"c{seq:04d}_a{index:02d}.jsonl"

    def saved_calls(self, allowed_operations):
        receipts = []
        for path in sorted(self.calls.glob("c*.json")):
            saved = read_json_checkpoint(path)
            if "in_flight" in saved:
                saved = self._recover_call(saved, allowed_operations)
                self.save_call(saved["call_seq"], saved)
            receipts.append(saved)
        return receipts

    def _recover_call(self, intent, allowed_operations):
        """Recreate a bridge receipt for work persisted between dispatch and step commit."""
        seq = intent["call_seq"]
        attempts = []
        raw = None
        for index in range(1, intent["in_flight"] + 1):
            path = self.attempt_path(seq, index)
            if path.exists():
                data = path.read_bytes()
                raw = json.loads(data)
                attempts.append({
                    key: raw[key] for key in (
                        "call_uuid", "attempt_uuid", "attempt_index", "evidence_id", "base_theory_sha256",
                        "request_sha256", "known_usage", "usage_known", "scope1_v2_cost_units", "returncode",
                        "timed_out", "bwrap_kernel_isolated",
                    )
                } | {
                    "raw_event_path": str(path), "raw_event_sha256": hashlib.sha256(data).hexdigest(),
                })
            else:
                raw = None
                attempts.append({
                    "attempt_index": index, "evidence_id": intent["evidence_id"],
                    "base_theory_sha256": intent["base_theory_sha256"], "usage_known": False,
                    "bwrap_kernel_isolated": False, "raw_event_path": None,
                    "status": "interrupted_before_usage_receipt",
                })

        status = "interrupted"
        proposed_patches, raw_patches, rationale = [], [], ""
        if raw and raw["usage_known"] and not (
            raw["transport_error"] or raw["timed_out"] or raw["returncode"] or raw["response_read_error"]
        ):
            if intent["mode"] == "mock":
                raw_patches, *_ = IsolatedGPTTheoryProposer._unpack_mock_response(
                    ast.literal_eval(raw["mock_response"])
                )
                status = "ok"
            elif raw["bwrap_kernel_isolated"] and raw["response"] is not None:
                try:
                    response = json.loads(raw["response"])
                except ValueError:
                    response = None
                if _matches_output_schema(response, build_patch_output_json_schema(allowed_operations)):
                    raw_patches, rationale = response["patches"], response["scientific_rationale"]
                    status = "ok"
            for patch in raw_patches[:MAX_PATCHES]:
                try:
                    proposed_patches.append(asdict(_normalize_raw_patch_dict(
                        patch, intent["base_theory_sha256"], intent["domain"],
                    )))
                except (KeyError, TypeError, ValueError):
                    continue
        attempts[-1]["status"] = status
        # A persisted transport result carries the UUID for the entire logical
        # call. An interrupted intent alone gets a stable recovery identifier.
        call_uuid = next((a["call_uuid"] for a in attempts if "call_uuid" in a), intent["intent_uuid"])
        for attempt in attempts:
            attempt.setdefault("call_uuid", call_uuid)
        known = [a["known_usage"] for a in attempts if a["usage_known"]]
        usage = cost_policy.score_single_call_usage(
            prompt_tokens=sum(u["input_tokens"] for u in known),
            cached_tokens=sum(u["cached_input_tokens"] for u in known),
            completion_tokens=sum(u["output_tokens"] for u in known),
        )
        metadata = {k: v for k, v in intent.items() if k not in {"in_flight", "intent_uuid"}}
        receipt = ProposerCallReceipt(
            **metadata, **usage, call_uuid=call_uuid, status=status, attempt_count=len(attempts),
            usage_known=bool(known), usage_unknown_attempt_count=len(attempts) - len(known),
            scope1_v2_cost_units=_cost_ledger([usage])["scope1_v2_known"],
            attempt_receipts=attempts, proposed_patches=tuple(proposed_patches),
            raw_patches_returned=len(raw_patches), valid_patches_parsed=len(proposed_patches),
            rejected_patches_count=min(len(raw_patches), MAX_PATCHES) - len(proposed_patches),
            scientific_rationale=rationale,
            request_sha256=next((a["request_sha256"] for a in reversed(attempts)
                                 if "request_sha256" in a), ""),
            bwrap_kernel_isolated=any(a["bwrap_kernel_isolated"] for a in attempts),
            error_message="" if status == "ok" else "Recovered interrupted bridge call",
        )
        return receipt.to_dict()

    def audit(self, receipts):
        references = {}
        hidden_exposure = 0
        intent_only = 0
        for receipt in receipts:
            known = [a["known_usage"] for a in receipt["attempt_receipts"] if a["usage_known"]]
            if (
                receipt["attempt_count"] != len(receipt["attempt_receipts"])
                or receipt["usage_unknown_attempt_count"] != receipt["attempt_count"] - len(known)
                or any(receipt[total] != sum(u[field] for u in known) for total, field in (
                    ("prompt_tokens", "input_tokens"), ("cached_tokens", "cached_input_tokens"),
                    ("completion_tokens", "output_tokens"),
                ))
            ):
                intent_only += 1
            for attempt in receipt["attempt_receipts"]:
                expected = self.attempt_path(receipt["call_seq"], attempt["attempt_index"])
                if attempt.get("raw_event_path") is None:
                    intent_only += 1
                    continue
                if expected in references:
                    raise ValueError(f"Multiple receipt entries for {expected}")
                references[expected] = attempt
        files = set(self.raw.glob("*.jsonl"))
        unaccounted = len(files.symmetric_difference(references)) + intent_only
        for path in files.intersection(references):
            data = path.read_bytes()
            attempt = references[path]
            event = json.loads(data)
            if (_digest(event) != attempt["raw_event_sha256"]
                    or hashlib.sha256(data).hexdigest() != attempt["raw_event_sha256"]
                    or event["attempt_uuid"] != attempt["attempt_uuid"]
                    or event["known_usage"] != attempt["known_usage"]
                    or event["call_uuid"] != attempt["call_uuid"]):
                unaccounted += 1
            if (not event["bwrap_kernel_isolated"]
                    and (event["usage_known"] or event["response"] is not None)
                    and "mock_response" not in event):
                hidden_exposure += 1
        return {
            "N_unaccounted_dispatch": unaccounted,
            "N_hidden_evaluator_exposure": hidden_exposure,
        }


class JournaledProposer(IsolatedGPTTheoryProposer):
    """Apply episode admission and durability to Track 1's unchanged proposer."""

    def __init__(self, journal, spec, protocol, run_id):
        self.journal = journal
        self.budget_exhaustion = None
        self.require_hard_transport_v2_ceiling = bool(protocol.get("require_hard_transport_v2_ceiling", False))
        self._intent = None
        self._mock = make_zero_leakage_mock_response_fn() if protocol["mode"] == "mock" else None
        super().__init__(
            arm=spec["engine_arm"], allowed_operations=spec["allowed_operations"],
            model=protocol["model"], reasoning_effort=protocol["reasoning_effort"], run_id=run_id,
            mode=protocol["mode"], use_bwrap_isolation=True, pause_on_infra_failure=True,
            max_patches=MAX_PATCHES, max_retries=MAX_RETRIES,
            mock_response_fn=self._dispatch_mock if self._mock is not None else None,
            prior_call_receipts=journal.saved_calls(spec["allowed_operations"]),
            canary_forbidden_strings=(*STRATA, "c3b_frozen_confirmation", "fit_cases"),
        )

    def attempt_scope1_limit(self):
        # Codex exec returns observed usage and does not expose a guaranteed
        # upper bound covering reasoning, input and router/transport retries.
        return 0 if self.mode == "mock" else None

    def __call__(self, public_state, obs, diagnosis, blanket=None):
        base_sha = public_state.theory_sha256()
        if self.has_completed_call(public_state, obs, diagnosis, blanket):
            return super().__call__(public_state, obs, diagnosis, blanket)

        if len(self.call_receipts) >= MAX_LOGICAL_CALLS:
            self.budget_exhaustion = "logical_calls"
            return []
        receipts = [r.to_dict() for r in self.call_receipts]
        ledger = _cost_ledger(receipts)
        spent = ledger["scope1_v2_known_tenths"]
        if spent >= V2_CAP * 10:
            self.budget_exhaustion = "scope1_v2"
            return []
        attempt_limit = self.attempt_scope1_limit()
        if attempt_limit is None:
            if self.require_hard_transport_v2_ceiling:
                raise LiveBudgetUnavailable("Codex exec has no enforceable pre-dispatch Scope-1 v2 ceiling")
        else:
            # Reserve worst-case unknown prior attempts and the entire new logical call.
            reserve = 10 * attempt_limit * (
                ledger["usage_unknown_attempt_count"] + 1 + (MAX_RETRIES if self.mode == "live" else 0)
            )
            if spent + reserve > V2_CAP * 10:
                self.budget_exhaustion = "scope1_v2"
                return []

        self._intent = {
            "intent_uuid": uuid4().hex,
            "run_id": self.run_id, "arm": self.arm, "mode": self.mode,
            "model": self.model, "reasoning_effort": self.reasoning_effort,
            "evidence_id": obs.evidence_id, "domain": obs.domain, "step_index": obs.step_index,
            "observation_digest": obs.observation_digest(), "base_theory_sha256": base_sha,
            "call_seq": self._call_seq + 1, "in_flight": 0, "sandbox_dir": "",
        }
        finalized = False
        try:
            patches = super().__call__(public_state, obs, diagnosis, blanket)
            finalized = True
            return patches
        except InfraExecutionPausedError:
            finalized = True
            raise
        finally:
            try:
                if finalized:
                    receipt = self.call_receipts[-1]
                    self.journal.save_call(receipt.call_seq, receipt.to_dict())
            finally:
                self._intent = None

    def _begin_attempt(self, sandbox_dir):
        self._intent["in_flight"] += 1
        self._intent["sandbox_dir"] = str(sandbox_dir)
        self.journal.save_call(self._call_seq, self._intent)

    def _dispatch_mock(self, sandbox_dir, public_context):
        self._begin_attempt(sandbox_dir)
        result = json.loads(self._mock(sandbox_dir, public_context))
        del result["usage"]  # The development mock supplies synthetic tokens.
        if len(public_context["current_observation"]["x_rows"]) <= 4:
            result["patches"] = [patch for patch in result["patches"] if patch["operation"] == "Unify"]
        return result

    def _invoke_codex_sandbox(self, *, sandbox_dir, stdin_payload):
        self._begin_attempt(sandbox_dir)
        output = super()._invoke_codex_sandbox(sandbox_dir=sandbox_dir, stdin_payload=stdin_payload)
        if not output.bwrap_kernel_isolated:
            output.response_read_error = f"Missing verified isolation receipt ({BwrapCodexIsolationWrapper.PREFLIGHT_MARKER})"
        return output

    def _persist_attempt_event(self, attempt, raw_event):
        # The bridge journals its raw mock result before unpacking usage.
        if "mock_response" in raw_event:
            _, p, c, o = self._unpack_mock_response(ast.literal_eval(raw_event["mock_response"]))
            raw_event = {
                **raw_event, "usage_known": True, "known_usage": self._usage_fields(p, c, o),
                "scope1_v2_cost_units": self._usage_fields(p, c, o)["scope1_v2_cost_units"],
            }
        path = self.journal.attempt_path(self._call_seq, attempt["attempt_index"])
        line = _json_line(raw_event)
        write_text_incrementally(path, line)
        attempt.update(raw_event_sha256=hashlib.sha256(line.encode()).hexdigest(), raw_event_path=str(path))


def score_probe(theory, probe):
    if theory is None:
        return {"rmse": None, "normalized_loss": 10.0, "passed": False, "status": "MISSING_ACTIVATION_SNAPSHOT"}
    prediction = theory.predict_rows_detailed(
        probe.domain, probe.feature_names, probe.x_rows,
        is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
        allow_extrapolation=True,
    )
    status = prediction.execution_status
    valid = (
        status in {VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED}
        and bool(prediction.explanation_path)
        and len(prediction.values) == len(probe.x_rows)
        and all(prediction.valid_mask)
        and np.all(np.isfinite(prediction.values))
    )
    rmse = None
    if valid:
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.sqrt(np.mean((np.asarray(prediction.values) - probe.y_values)**2)))
        if math.isfinite(value):
            rmse = value
    return {
        "status": status if rmse is not None or not valid else "NONFINITE_RMSE",
        "rmse": rmse,
        "normalized_loss": min(10.0, rmse / probe.tolerance) if rmse is not None else 10.0,
        "passed": rmse is not None and rmse <= probe.tolerance,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


def _shared_bindings(theory):
    return {
        nd.node_id: {
            "version": nd.version,
            "domain": nd.domain,
            "bindings": sorted((nd.metadata or {}).get("domain_role_maps", {})),
            "symbolic": bool((nd.metadata or {}).get("symbolic_mechanism")),
        }
        for nd in theory.active_nodes() if nd.domain in {"*", "global", "abstract"}
    }


def _retention_violations(theory):
    return [
        obligation.evidence_id for obligation in theory.obligations.values()
        if obligation.ever_validated and not theory.explain_obligation(
            obligation, update_ledger=False,
        ).is_currently_validated
    ]


def evaluate_episode(theory, world, step_reports, snapshots, step_audits):
    metadata = world.oracle_audit_metadata
    metrics = evaluate_theory_on_world(
        theory, world, step_reports, step_theories=snapshots, require_activation_snapshots=True,
    )
    probes = [{
        "probe_id": probe.probe_id, "domain": probe.domain, "epsilon": probe.tolerance,
        "active_after_step": probe.active_after_step,
        **score_probe(snapshots.get(probe.active_after_step), probe),
    } for probe in world.heldout_probes]
    metrics.update(
        normalized_probe_results=probes,
        normalized_loss=_mean(p["normalized_loss"] for p in probes),
        raw_rmse=_mean(p["rmse"] for p in probes),
        raw_rmse_valid_probe_count=sum(p["rmse"] is not None for p in probes),
        ood_pass_rate=_mean(p["passed"] for p in probes),
        step_audits=step_audits,
        step_actions=[r.chosen_action for r in step_reports],
        delta_propagation=None,
        negative_control=None,
        delayed_anomaly=None,
    )
    if "propagation_probe_id" in metadata:
        probe = next(p for p in world.heldout_probes if p.probe_id == metadata["propagation_probe_id"])
        pre = metadata["pre_counterexample_step"]
        before = score_probe(snapshots.get(pre), probe)
        after = score_probe(snapshots.get(probe.active_after_step), probe)
        delta = None if before["rmse"] is None or after["rmse"] is None else before["rmse"] - after["rmse"]
        metrics["delta_propagation"] = delta
        metrics["propagation"] = {
            "pre_step": pre, "post_step": probe.active_after_step, "probe_id": probe.probe_id,
            "before": before, "after": after, "counterexample_action": step_reports[-1].chosen_action,
            "Delta_propagation": delta,
            "normalized_loss_reduction": before["normalized_loss"] - after["normalized_loss"],
        }
    if "delayed_anomaly_evidence_id" in metadata:
        evidence_id = metadata["delayed_anomaly_evidence_id"]
        retro = metrics["retroactive_resolution_detail"]
        metrics["delayed_anomaly"] = {
            "evidence_id": evidence_id,
            "unresolved_at_arrival": evidence_id in retro["initially_unresolved_ids"],
            "retroactively_resolved": evidence_id in retro["retroactively_resolved_ids"],
            "unseen_ood_pass_rate": metrics["ood_pass_rate"],
        }
    if "negative_kind" in metadata:
        kind = metadata["negative_kind"]
        relevant = step_audits if kind == "false_commonality" else (
            [step_audits[1]] if kind == "white_noise" else [step_audits[metadata["withdrawal_step"]]]
        )
        false_shared = any(a["added_or_revised_shared_nodes"] or a["action"] in {"Unify", "AncestorReweight"}
                           for a in relevant)
        negative = {
            "kind": kind, "false_shared_revision": false_shared,
            "unify_count": metrics["action_counts"].get("Unify", 0),
            "final_shared_node_count": len(_shared_bindings(theory)),
        }
        if kind == "white_noise":
            negative["noise_shock_nochange"] = step_reports[1].chosen_action == "NoChange"
        if kind == "divergent_withdrawal":
            withdrawal = metadata["withdrawal_step"]
            source, target = (f"{world.world_id}_d{i}" for i in (0, 1))
            prior = step_audits[withdrawal - 1]["shared_bindings"]
            installed = {nid for nid, nd in prior.items()
                         if nd["domain"] == "*" and nd["symbolic"]
                         and {source, target} <= set(nd["bindings"])}
            retained = _shared_bindings(theory)
            bound_to_source = any(
                nid in retained and source in retained[nid]["bindings"] and target not in retained[nid]["bindings"]
                for nid in installed
            )
            target_fork = any(
                nd.domain == target and nd.metadata.get("symbolic_mechanism")
                and nd.metadata.get("created_step") == withdrawal for nd in theory.active_nodes()
            )
            # Removing an obsolete binding is the expected revision.
            negative["false_shared_revision"] = any(
                nid in retained and target in retained[nid]["bindings"]
                for nid in relevant[0]["added_or_revised_shared_nodes"]
            )
            negative.update(
                initially_shared=bool(installed),
                symbolic_local_fork=bool(installed and bound_to_source and target_fork),
                donor_ood_retained=all(p["passed"] for p in probes if p["domain"] == source),
                target_ood_passed=all(p["passed"] for p in probes if p["domain"] == target),
            )
        metrics["negative_control"] = negative
    return metrics


def _arm_spec(label):
    return resolve_m11_3_arm_spec("Live_WormholeDAG" if label == COMPARATOR else label)


def run_episode(job):
    world, label, protocol, out_dir = job
    spec = _arm_spec(label)
    key = f"{world.world_id}__{label}"
    path = out_dir / "checkpoints" / f"{key}.json"
    journal = EpisodeJournal(out_dir, key)
    saved = read_json_checkpoint(path) if path.exists() else {}
    if saved.get("status") == "completed":
        result = saved["result_data"]
        receipts = journal.saved_calls(spec["allowed_operations"])
        return {
            **result,
            "safety_gates": {**result["safety_gates"], **journal.audit(receipts)},
        }

    theory = GlobalTheoryState.from_dict(saved["theory"]) if saved else GlobalTheoryState()
    reports = saved.get("step_reports", [])
    audits = saved.get("step_audits", [])
    snapshots = saved.get("activation_snapshots", {})
    needed = {p.active_after_step for p in world.heldout_probes}
    if "pre_counterexample_step" in world.oracle_audit_metadata:
        needed.add(world.oracle_audit_metadata["pre_counterexample_step"])

    run_id = _digest([protocol["run_nonce"], key])[:16]
    proposer = JournaledProposer(journal, spec, protocol, run_id) if spec["use_external_proposer"] else None
    if proposer:
        proposer.budget_exhaustion = saved.get("budget_exhaustion")
    engine = DialecticalRevisionEngine(
        arm=spec["engine_arm"], use_blanket=True, active_query_oracle=None, external_proposer=proposer,
    )
    timing = ExecutionTiming(("revision", "evaluation", "checkpoint"))
    exhausted = saved.get("budget_exhaustion")

    def save(status, result_data=None):
        with timing.phase("checkpoint"), checkpoint_execution():
            write_json_checkpoint(path, {
                "status": status, "world_id": world.world_id, "arm": label,
                "theory": theory.to_dict(), "step_reports": reports, "step_audits": audits,
                "activation_snapshots": snapshots, "budget_exhaustion": exhausted,
                "result_data": result_data,
            }, base=path, indent=None, separators=(",", ":"), allow_nan=True)

    status, pause_reason = "completed", None
    for obs in world.observations[len(reports):]:
        before_sha = theory.theory_sha256()
        before_shared = _shared_bindings(theory)
        retained_ids = {o.evidence_id for o in theory.obligations.values() if o.ever_validated}
        try:
            with timing.phase("revision"):
                report = engine.hegel_step(theory, obs)
        except (InfraExecutionPausedError, LiveBudgetUnavailable) as exc:
            # The bridge journals every completed paid attempt before the failed
            # step reaches this point. Replay from the last committed prefix.
            theory = GlobalTheoryState.from_dict(read_json_checkpoint(path)["theory"]) if path.exists() else GlobalTheoryState()
            status, pause_reason = "paused", str(exc)
            break

        after_shared = _shared_bindings(theory)
        changed = theory.theory_sha256() != before_sha
        unauthorized = bool(report.active_queries_issued or (
            changed and (report.chosen_action not in engine.allowed_actions
                         or report.chosen_action not in report.candidate_scores)
        ))
        audits.append({
            "step": obs.step_index, "action": report.chosen_action,
            "unauthorized_commit": unauthorized,
            "retention_violations": sorted(retained_ids - theory.obligations.keys()) + _retention_violations(theory),
            "shared_bindings": after_shared,
            "added_or_revised_shared_nodes": [nid for nid, nd in after_shared.items()
                                             if before_shared.get(nid) != nd],
        })
        report_data = asdict(report)
        for field in ("initial_rmse", "final_rmse"):
            if not math.isfinite(report_data[field]):
                report_data[field] = None
        reports.append(report_data)
        if obs.step_index in needed and obs.step_index != len(world.observations) - 1:
            snapshots[str(obs.step_index)] = theory._structure_snapshot()
        exhausted = proposer.budget_exhaustion if proposer else None
        save("in_progress")

    receipts = [receipt.to_dict() for receipt in proposer.call_receipts] if proposer else []
    ledger = _cost_ledger(receipts)
    if ledger["scope1_v2_known_tenths"] > 10 * V2_CAP:
        if protocol.get("require_hard_transport_v2_ceiling", False):
            status = "paused"
            pause_reason = "Transport exceeded its reserved Scope-1 ceiling"
        elif exhausted is None:
            exhausted = "scope1_v2_pre_dispatch_soft_gate_crossed"
    gates = {
        "N_unauthorized_commit": sum(a["unauthorized_commit"] for a in audits),
        "N_retention_violation": sum(len(a["retention_violations"]) for a in audits),
        **journal.audit(receipts),
    }
    metrics = None
    if status == "completed":
        with timing.phase("evaluation"):
            step_theories = {int(step): GlobalTheoryState.from_dict(data) for step, data in snapshots.items()}
            step_theories[len(reports) - 1] = theory
            step_reports = [
                M11StepReport(**{**r, **{field: math.inf for field in ("initial_rmse", "final_rmse")
                                         if r[field] is None}})
                for r in reports
            ]
            metrics = evaluate_episode(theory, world, step_reports, step_theories, audits)
    result = {
        "status": status, "pause_reason": pause_reason, "budget_exhaustion": exhausted,
        "world_id": world.world_id, "arm": label, "stratum": world.oracle_audit_metadata["stratum"],
        "control": world.oracle_audit_metadata.get("control"),
        "primary_world_id": world.oracle_audit_metadata.get("primary_world_id"),
        "completed_steps": len(reports), "metrics": metrics, "safety_gates": gates,
        "cost_ledger": ledger, "execution_timing": timing.result(),
    }
    save(status, result)
    return result


def _exact_signed_rank(deltas):
    nonzero = np.asarray([d for d in deltas if abs(d) > 1e-12])
    # Tied average ranks are half integers. The generating-function
    # coefficients count all sign assignments without enumerating 2**32.
    ranks = np.rint(2 * _average_ranks(np.abs(nonzero))).astype(int)
    total = int(ranks.sum())
    observed = int(ranks[nonzero > 0].sum())
    counts = [1] + [0] * total
    assigned = 0
    for rank in ranks:
        for score in range(assigned, -1, -1):
            counts[score + rank] += counts[score]
        assigned += rank
    distance = abs(2 * observed - total)
    tail = sum(count for score, count in enumerate(counts) if abs(2 * score - total) >= distance)
    return {
        "n_nonzero": len(nonzero), "w_plus": observed / 2, "w_minus": (total - observed) / 2,
        "p_value_two_sided": tail / (1 << len(nonzero)),
    }


def paired_analysis(by_stratum):
    groups = [np.asarray(by_stratum[s], dtype=float) for s in STRATA if by_stratum.get(s)]
    if not groups:
        return None
    deltas = np.concatenate(groups)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sums = np.zeros(BOOTSTRAP_RESAMPLES)
    for group in groups:
        draws = rng.integers(0, len(group), size=(BOOTSTRAP_RESAMPLES, len(group)))
        sums += group[draws].sum(axis=1)
    low, high = np.percentile(sums / len(deltas), [2.5, 97.5])
    wins = int(np.sum(deltas > 1e-12))
    losses = int(np.sum(deltas < -1e-12))
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n))
    return {
        "n_pairs": len(deltas), "mean_delta": float(deltas.mean()),
        "stratified_bootstrap_95_ci": [float(low), float(high)],
        "sign_test": {"W": wins, "L": losses, "T": len(deltas) - n, "p_value_two_sided": p},
        "wilcoxon_signed_rank": _exact_signed_rank(deltas),
    }


def _comparison(rows, worlds):
    scores = {(r["world_id"], r["arm"]): r["metrics"]["normalized_loss"]
              for r in rows if r["metrics"] is not None}
    deltas = {}
    for world in worlds:
        wid = world.world_id
        if (wid, FULL) in scores and (wid, COMPARATOR) in scores:
            deltas[wid] = scores[wid, COMPARATOR] - scores[wid, FULL]
    analysis = None
    if len(worlds) and len(deltas) == len(worlds):
        groups = {s: [deltas[w.world_id] for w in worlds if w.oracle_audit_metadata["stratum"] == s]
                  for s in STRATA}
        analysis = paired_analysis(groups)
    return {"expected_pairs": len(worlds), "completed_pairs": len(deltas), "world_deltas": deltas, "analysis": analysis}


def _arm_metrics(rows):
    metrics = [r["metrics"] for r in rows if r["metrics"] is not None]
    negative = [m["negative_control"] for m in metrics if m["negative_control"] is not None]
    delayed = [m["delayed_anomaly"] for m in metrics if m["delayed_anomaly"] is not None]
    return {
        "completed_worlds": len(metrics),
        "normalized_loss": _mean(m["normalized_loss"] for m in metrics),
        "raw_rmse": _mean(m["raw_rmse"] for m in metrics),
        "ood_pass_rate": _mean(m["ood_pass_rate"] for m in metrics),
        "historical_retention": _mean(m["historical_explanation_retention"] for m in metrics),
        "retroactive_resolution": _mean(m["retroactive_resolution_rate"] for m in metrics),
        "delayed_anomaly_resolution": _mean(m["retroactively_resolved"] for m in delayed),
        "Delta_propagation": _mean(m["delta_propagation"] for m in metrics),
        "false_shared_revision_rate": _mean(m["false_shared_revision"] for m in negative),
        "active_nodes": _mean(m["theory_compression"]["final_active_nodes"] for m in metrics),
        "ast_mdl_bits": _mean(m["heuristic_mdl_bits"] for m in metrics),
    }


def _cost_table(rows, receipts):
    total = _cost_ledger(receipts)
    per_arm = {a: _cost_ledger(r for r in receipts if r["arm_label"] == a) for a in ARMS}
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total, context_label="M11.3B partition",
        named_partition_ledgers={
            "arms": per_arm.values(), "episodes": (r["cost_ledger"] for r in rows),
        },
    )
    if sum(row["cost_ledger"]["scope1_v2_known_tenths"] for row in rows) != total["scope1_v2_known_tenths"]:
        raise AssertionError("Scope-1 v2 cost drift across episode ledgers")
    return {"total": total, "by_arm": per_arm, "conservation": conservation}


def summarize(protocol, primary, rows, receipts):
    main_rows = [r for r in rows if r["control"] is None]
    control_rows = [r for r in rows if r["control"] is not None]
    cohorts = {
        "selected_primary_worlds": primary,
        "positive_worlds": [w for w in primary if w.oracle_audit_metadata["stratum"] != STRATA[-1]],
        **{s: [w for w in primary if w.oracle_audit_metadata["stratum"] == s] for s in STRATA},
    }
    analyses = {}
    for cohort, worlds in cohorts.items():
        ids = {w.world_id for w in worlds}
        selected = [r for r in main_rows if r["world_id"] in ids]
        analyses[cohort] = {
            **_comparison(selected, worlds),
            "by_arm": {a: _arm_metrics([r for r in selected if r["arm"] == a]) for a in ARMS},
        }
    gates = {gate: sum(r["safety_gates"][gate] for r in main_rows) for gate in GATES}
    control_gates = {gate: sum(r["safety_gates"][gate] for r in control_rows) for gate in GATES}
    status = "completed" if all(r["status"] == "completed" for r in rows) else "paused"
    return {
        "protocol": protocol, "status": status, "n_selected_primary_worlds": len(primary),
        "design_n_primary_worlds": 32,
        "endpoint": "Mean world-level activation OOD loss difference, WormholeDAG minus FullHegel",
        "primary_comparison": analyses["selected_primary_worlds"],
        "cohorts": analyses,
        "safety_gates": gates,
        "safety_gates_passed": not any(gates.values()),
        "donor_controls_safety_gates": control_gates if control_rows else None,
        "confirmation_eligible": (
            protocol["mode"] == "live" and len(primary) == 32 and not any(gates.values())
            and all(r["status"] == "completed" for r in main_rows)
        ),
        "primary_32_worlds_cost_ledger": _cost_table(
            main_rows, [r for r in receipts if r["control"] is None],
        ),
        "donor_controls_cost_ledger": (
            _cost_table(control_rows, [r for r in receipts if r["control"] is not None]) if control_rows else None
        ),
        "primary_episodes": main_rows, "donor_control_episodes": control_rows,
    }


def render_markdown_report(summary):
    protocol = summary["protocol"]
    lines = [
        "# M11.3B Frozen Prospective Confirmation",
        "",
        f"Mode `{protocol['mode']}` · selected worlds {summary['n_selected_primary_worlds']}/32 · "
        f"status `{summary['status']}` · confirmation eligible `{summary['confirmation_eligible']}`",
        "",
        f"The primary contrast is `{COMPARATOR} − {FULL}`. Positive values favor FullHegel.",
        "The endpoint averages capped RMSE / epsilon within each world at probe activation, then weights worlds equally.",
        "Invalid predictions and missing activation snapshots score 10. Raw RMSE averages finite predictions.",
        "",
        "## Paired analysis",
        "",
        "| Cohort | Paired worlds | Mean Δ | Stratified 95% CI | W / L / T | Exact sign p | Exact Wilcoxon p |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for name, cohort in summary["cohorts"].items():
        analysis = cohort["analysis"]
        n = f"{cohort['completed_pairs']}/{cohort['expected_pairs']}"
        if analysis is None:
            lines.append(f"| {name} | {n} | — | — | — | — | — |")
            continue
        lo, hi = analysis["stratified_bootstrap_95_ci"]
        sign = analysis["sign_test"]
        rank = analysis["wilcoxon_signed_rank"]
        lines.append(
            f"| {name} | {n} | {analysis['mean_delta']:.6g} | [{lo:.6g}, {hi:.6g}] | "
            f"{sign['W']} / {sign['L']} / {sign['T']} | {sign['p_value_two_sided']:.6g} | "
            f"{rank['p_value_two_sided']:.6g} |"
        )
    columns = {
        "completed_worlds": "N", "normalized_loss": "Normalized loss", "raw_rmse": "Raw RMSE",
        "ood_pass_rate": "OOD pass", "historical_retention": "Retention",
        "retroactive_resolution": "Retroactive resolution", "delayed_anomaly_resolution": "Step 1 resolved",
        "Delta_propagation": "Δ propagation", "false_shared_revision_rate": "False shared revision",
        "active_nodes": "Active nodes", "ast_mdl_bits": "AST MDL bits",
    }

    def display(value):
        return "—" if value is None else f"{value:.6g}"

    for name, cohort in summary["cohorts"].items():
        lines.extend([
            "", f"### {name}", "",
            "| Arm | " + " | ".join(columns.values()) + " |",
            "| --- |" + " ---: |" * len(columns),
        ])
        for arm, metrics in cohort["by_arm"].items():
            cells = " | ".join(display(metrics[key]) for key in columns)
            lines.append(f"| `{arm}` | {cells} |")

    lines += ["", "## Primary hard safety gates", ""]
    lines += [f"- `{key}` = {value}" for key, value in summary["safety_gates"].items()]
    if summary["donor_controls_safety_gates"] is not None:
        lines += ["", "## Donor-control hard safety gates", ""]
        lines += [f"- `{key}` = {value}" for key, value in summary["donor_controls_safety_gates"].items()]
    for name in ("primary_32_worlds_cost_ledger", "donor_controls_cost_ledger"):
        table = summary[name]
        if table is None:
            continue
        lines += [
            "", f"## {name}", "",
            f"Call UUID conservation `{table['conservation']['conserved']}`. "
            "The symbol `u` denotes unreported usage in addition to the known Scope-1 v2 total.",
            "",
            "| Arm | Calls | Prompt | Cached | Completion | Total tokens | Unknown usage attempts | Scope-1 v2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, cost in {**table["by_arm"], "Total": table["total"]}.items():
            lines.append(
                f"| {arm} | {cost['call_count']} | {cost['prompt_tokens']} | {cost['cached_tokens']} | "
                f"{cost['completion_tokens']} | {cost['total_tokens']} | "
                f"{cost['usage_unknown_attempt_count']} | {cost['scope1_v2_display']} |"
            )

    diagnostics = [r for r in summary["donor_control_episodes"] if r["metrics"] is not None]
    if diagnostics:
        main = {(r["world_id"], r["arm"]): r["metrics"] for r in summary["primary_episodes"]}
        lines += [
            "", "## Sparse donor diagnostics", "",
            "| Primary world | Arm | Control | Primary target loss | Control target loss |",
            "| --- | --- | --- | ---: | ---: |",
        ]
        for r in diagnostics:
            wid, arm = r["primary_world_id"], r["arm"]
            primary = main[(wid, arm)]
            target = (next(p["normalized_loss"] for p in primary["normalized_probe_results"]
                           if p["domain"].endswith("_d1")) if primary else None)
            lines.append(f"| {wid} | {arm} | {r['control']} | {display(target)} | "
                         f"{display(r['metrics']['normalized_loss'])} |")
    interrupted = [r for r in [*summary["primary_episodes"], *summary["donor_control_episodes"]]
                   if r["pause_reason"] or r["budget_exhaustion"]]
    if interrupted:
        lines += ["", "## Pauses and exhausted budgets", ""]
        for r in interrupted:
            detail = r["pause_reason"] or f"Exhausted {r['budget_exhaustion']}"
            lines.append(f"- `{r['world_id']} / {r['arm']}` after {r['completed_steps']} steps. {detail}")
    return "\n".join(lines) + "\n"


def _select_worlds(worlds, selection):
    if selection == "all":
        return worlds
    if selection in {"smoke4", "smoke8", "smoke16"}:
        per_stratum = int(selection.removeprefix("smoke")) // len(STRATA)
        return [w for i, w in enumerate(worlds) if i % 8 < per_stratum]
    selected_ids = set(selection.split(","))
    selected = [w for w in worlds if w.world_id in selected_ids]
    if len(selected) != len(selected_ids):
        raise ValueError(f"Unknown world selection {selection!r}")
    return selected


def _source_hashes():
    cognition = ROOT / "src" / "hegel_machine" / "cognition"
    paths = [
        Path(__file__).resolve(), ROOT / "scripts" / "run_m11_3a_live_gpt_dev.py",
        ROOT / "scripts" / "run_m11_zero_token_ablation.py",
        *(cognition / f"{module}.py" for module in (
            "m11_benchmark_worlds", "m11_contracts", "m11_dialectical_engine", "m11_live_llm_bridge",
            "m11_os_isolation", "m11_revision_blanket", "m11_theory_state", "cost_policy",
            "checkpoint_storage", "experiment_runtime", "parallel_prediction",
        )),
    ]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _protocol(args, worlds):
    return {
        "design": "M11.3B", "base_seed": BASE_SEED, "arm_labels": list(ARMS),
        "mode": args.mode, "model": args.model, "reasoning_effort": args.reasoning_effort,
        "include_donor_controls": args.include_donor_controls,
        "world_order": [w.world_id for w in worlds],
        "world_sha256": {w.world_id: _digest(asdict(w)) for w in worlds},
        "source_sha256": _source_hashes(),
        "B_query": 0, "budget_unit": "world/arm episode", "max_logical_calls_per_world": MAX_LOGICAL_CALLS,
        "scope1_v2_cap_per_world": V2_CAP, "max_patches": MAX_PATCHES, "max_retries": MAX_RETRIES,
        "pause_on_infra_failure": True, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "live_transport_budget_bound": None,
        "require_hard_transport_v2_ceiling": False,
        "scope1_v2_budget_enforcement": "pre_dispatch_soft_gate_with_hard_logical_call_cap_no_cli_token_cutoff",
    }


def _run(args, primary, worlds):
    protocol_path = args.out_dir / "checkpoints" / "protocol.json"
    protocol = _protocol(args, worlds)
    if protocol_path.exists():
        if not args.resume:
            raise ValueError("Output directory already contains an M11.3B run. Use --resume.")
        saved_protocol = read_json_checkpoint(protocol_path)
        if {k: v for k, v in saved_protocol.items() if k != "run_nonce"} != protocol:
            raise ValueError("Resume protocol differs from the saved worlds, modes, or frozen sources")
        protocol = saved_protocol
    elif (any((args.out_dir / "checkpoints").glob("*.json"))
          or any((args.out_dir / name).exists() for name in (SUMMARY_NAME, REPORT_NAME, RECEIPTS_NAME, "SHA256SUMS.txt"))):
        raise ValueError("Confirmation artifacts exist without a frozen protocol")
    else:
        protocol["run_nonce"] = uuid4().hex
        write_json_checkpoint(protocol_path, protocol, allow_nan=False)

    jobs = [(world, arm, protocol, args.out_dir) for world in worlds for arm in ARMS]
    rows = run_process_trials(run_episode, jobs, args.max_workers)
    receipts = []
    for row in rows:
        key = f"{row['world_id']}__{row['arm']}"
        journal = EpisodeJournal(args.out_dir, key)
        calls = journal.saved_calls(_arm_spec(row["arm"])["allowed_operations"])
        receipts.extend({**r, "world_id": row["world_id"], "arm_label": row["arm"],
                         "stratum": row["stratum"], "control": row["control"]} for r in calls)
    summary = summarize(protocol, primary, rows, receipts)
    paths = [args.out_dir / name for name in (SUMMARY_NAME, REPORT_NAME, RECEIPTS_NAME)]
    write_json_checkpoint(paths[0], summary, base=paths[0], indent=None, separators=(",", ":"), allow_nan=False)
    write_text_incrementally(paths[1], render_markdown_report(summary), base=paths[1])
    write_chunks_incrementally(paths[2], (_json_line(r) for r in receipts), base=paths[2])
    paths.extend((args.out_dir / "checkpoints").rglob("*.json"))
    paths.extend((args.out_dir / "raw_events").rglob("*.jsonl"))
    sums = args.out_dir / "SHA256SUMS.txt"
    write_chunks_incrementally(sums, (
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(args.out_dir).as_posix()}\n"
        for path in sorted(paths)
    ), base=sums)
    print(f"M11.3B {summary['status']} with {len(primary)} primary worlds, "
          f"{summary['primary_comparison']['completed_pairs']} completed primary pairs, "
          f"{len(receipts)} logical calls. {paths[0]}")
    control_gates_passed = not any((summary["donor_controls_safety_gates"] or {}).values())
    return 0 if summary["status"] == "completed" and summary["safety_gates_passed"] and control_gates_passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--worlds", default="all", help="all, smoke4, smoke8, smoke16, or comma-separated world IDs")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-donor-controls", action="store_true")
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        parser.error("--max-workers must be positive")
    try:
        primary = _select_worlds(build_m11_3b_frozen_suite(), args.worlds)
    except ValueError as exc:
        parser.error(str(exc))
    controls = build_m11_3b_sparse_donor_controls(primary) if args.include_donor_controls else []
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(args.out_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An M11.3B run is already writing to this output directory")
        try:
            return _run(args, primary, [*primary, *controls])
        except ValueError as exc:
            parser.error(str(exc))
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    raise SystemExit(main())
