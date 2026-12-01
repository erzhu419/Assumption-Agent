"""Stage U3 / U3.2.1 Track B tests (`test_u3_runner_and_bridge.py`).

Covers all Track B `U3.2.1` contracts and adversarial counterexamples:
1. Bridge (`P1-01`): opt-in `generation_context`, `u3_public_context_v5`, pre-truncation `compound_group_id` atomicity
   (bad group member, member truncated past `max_patches`, ambiguous non-dict item), and 100% legacy invariance.
2. Lineages & Manifest (`P1-03`, `P1-09`): disjoint `u3z_00..03` / `u3dev_00..11` / `u3conf_00..47` seed namespaces,
   bit-identical `u3dev_00..05` vs sealed `U3.2` pilot, `--lineage-indices 6,7,8,9,10,11`, strict 4-way split & oracle
   confinement, ordered `explore` + `oracle` manifest binding, restorable `(H, pi)` generation checkpoints & swap rejection,
   and explicit `expected_lineages` fixed-denominator `factorial_inference` (never silently dropping incomplete blocks).
3. Runner & Engine Integration (`P0-01`, `P0-03`, `P1-05`, `P1-06`, `P1-07`, `P1-08`):
   - `P0-03`: `full_checkpoint_digest` zero-writeback across `panel_utility` and `decision_calibration_utility`;
   - `P0-01`: non-rollback public evidence & active-query rows across `00/01` frozen arms and rejected `10/11` `H` gates;
   - `P1-06`: strict separation of scientific abstention vs unexpected engine contract error in `panel_utility`;
   - `P1-05`: post-intake 37-D `executed_feature_vector` parity, winning-path `executed_concept_versions`, observable
     `promotion_pi` discrimination on frozen `H`, opportunity funnel, and matched `do(pi_g)` / `do(H^+)` interventions;
   - `P1-07` & `P1-08`: `mock_32cli` live `one_shot_batch` & `concept_withdrawal` (preserving unrelated wormholes,
     separated diagnostic cost ledger) and manifest `budget_vector` enforcement.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields, replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    ConceptContract,
    GeneralizedWormhole,
    TheoryNode,
    TheoryPatch,
    WorldObservation,
)
from hegel_machine.cognition.m11_revision_blanket import ConflictDiagnosis  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import LearnedRevisionPolicy, PolicyGuidedRevisionEngine  # noqa: E402

import run_u3_recursive_coevolution as u3  # noqa: E402
from run_u1_unified_kernel_validation import paired_bootstrap_ci  # noqa: E402

_READY = u3.TrackA.status()["ready"]
_needs_track_a = pytest.mark.skipif(not _READY, reason="Waiting for Track A U3.2.1 core contract")
_HINTS = ("saturat", "exp(", "sin(", "tanh(", "damp", "decay", "oscillat", "michaelis", "peak", "wave", "logistic")


def _sums_ok(out: Path) -> int:
    lines = (out / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest, rel
    return len(lines)


# ============================================================================
# 1. Bridge (`P1-01` pre-truncation compound-group atomicity + legacy invariance)
# ============================================================================


def test_bridge_generation_schema_and_prompt_alignment() -> None:
    ops = bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)
    legacy = bridge.build_patch_output_json_schema(ops, allow_concept_invention=True)
    assert legacy == bridge._build_patch_output_json_schema_base(ops, allow_concept_invention=True)
    assert "compound_group_id" not in json.dumps(legacy)
    u3s = bridge.build_patch_output_json_schema(ops, allow_concept_invention=True, generation_context=True)
    item = u3s["properties"]["patches"]["items"]
    assert "compound_group_id" in item["required"] and item["properties"]["compound_group_id"]["type"] == ["string", "null"]
    assert bridge._matches_output_schema({"scientific_rationale": "", "patches": []}, u3s)

    u24 = bridge._build_proposer_system_instructions(4, allow_concept_invention=True, dialectical_context=True)
    assert u24 == bridge._build_u2_4_dialectical_instructions(4, allow_concept_invention=True)
    for invent in (False, True):
        txt = bridge._build_proposer_system_instructions(4, allow_concept_invention=invent, generation_context=True)
        low = txt.lower()
        assert txt.startswith(u24.split("\n")[0]) and txt.endswith("Return valid JSON matching the output schema.")
        for needle in ("compound_group_id", "revisable_historical_domains", "generation_index", "persistent_epistemic_debt"):
            assert needle in txt
        assert ("same `concept_id`" in low and "reference_gauge" in txt) is invent
        assert not [t for t in u3.U3_CANARY_FORBIDDEN_STRINGS if t.lower() in low]
        assert not [h for h in _HINTS if h in low]

    digests = {
        bridge.compute_prompt_schema_digest(allow_concept_invention=a, dialectical_context=d, generation_context=g)
        for a, d, g in ((False, False, False), (True, False, False), (True, True, False), (True, True, True), (False, True, True))
    }
    assert len(digests) == 5 and all(len(x) == 64 for x in digests)
    assert bridge.prompt_schema_digest(generation_context=True) == bridge.compute_prompt_schema_digest(generation_context=True)


def test_bridge_compound_group_normalization() -> None:
    p = bridge._normalize_raw_patch_dict({"operation": "NoChange", "compound_group_id": None}, "a" * 64, "dom_0")
    assert p.operation == "NoChange"
    supported = "compound_group_id" in {f.name for f in fields(TheoryPatch)}
    if supported:
        g = bridge._normalize_raw_patch_dict({"operation": "NoChange", "compound_group_id": "g1"}, "a" * 64, "dom_0")
        assert getattr(g, "compound_group_id") == "g1"
    else:
        with pytest.raises(ValueError, match="compound_group_id"):
            bridge._normalize_raw_patch_dict({"operation": "NoChange", "compound_group_id": "g1"}, "a" * 64, "dom_0")


def test_p1_01_bridge_compound_group_pre_truncation_atomicity() -> None:
    base_sha = "b" * 64
    # 1. Bad member inside `g_bad` rejects the ENTIRE `g_bad` group while `g_good` and singleton survive
    raw_bad_member = [
        {"operation": "NoChange", "domain": "dom_0", "compound_group_id": "g_bad"},
        {"operation": "UnknownInvalidOp", "domain": "dom_1", "compound_group_id": "g_bad"},
        {"operation": "NoChange", "domain": "dom_2", "compound_group_id": "g_good"},
        {"operation": "NoChange", "domain": "dom_3", "compound_group_id": "g_good"},
    ]
    valid_1, rej_1 = bridge.normalize_raw_patch_portfolio(
        raw_bad_member, max_patches=4, base_theory_sha256=base_sha, default_domain="dom_0"
    )
    assert [p.domain for p in valid_1] == ["dom_2", "dom_3"]
    assert all(getattr(p, "compound_group_id", None) == "g_good" for p in valid_1)
    assert any(r["stage"] == "proposer_compound_group_atomic_reject" and r["compound_group_id"] == "g_bad" for r in rej_1)

    # 2. Group `g_trunc` straddling `max_patches=2` (member at index 2 >= 2) is rejected atomically; singleton survives
    raw_truncated = [
        {"operation": "NoChange", "domain": "dom_0", "compound_group_id": None},
        {"operation": "NoChange", "domain": "dom_1", "compound_group_id": "g_trunc"},
        {"operation": "NoChange", "domain": "dom_2", "compound_group_id": "g_trunc"},
    ]
    valid_2, rej_2 = bridge.normalize_raw_patch_portfolio(
        raw_truncated, max_patches=2, base_theory_sha256=base_sha, default_domain="dom_0"
    )
    assert len(valid_2) == 1 and valid_2[0].domain == "dom_0" and getattr(valid_2[0], "compound_group_id", None) in (None, "")
    assert any("truncated_past_max_patches" in r["reason"] and r["compound_group_id"] == "g_trunc" for r in rej_2)

    # 3. Unparseable non-dict item taints declared groups (cannot prove group completeness), singleton still survives
    raw_ambiguous: list[Any] = [
        {"operation": "NoChange", "domain": "dom_0", "compound_group_id": None},
        {"operation": "NoChange", "domain": "dom_1", "compound_group_id": "g_ambig"},
        "not_a_dict_patch_item",
    ]
    valid_3, rej_3 = bridge.normalize_raw_patch_portfolio(
        raw_ambiguous, max_patches=4, base_theory_sha256=base_sha, default_domain="dom_0"
    )
    assert len(valid_3) == 1 and valid_3[0].domain == "dom_0"
    assert any("ambiguous_due_to_unparseable_item" in r["reason"] for r in rej_3)

    # 4. End-to-end through `IsolatedGPTTheoryProposer` with `max_patches=2`
    th, obs = _u3_state_and_obs()
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    prop = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel",
        allow_concept_invention=True,
        mode="mock",
        max_patches=2,
        mock_response_fn=lambda _sb, _ctx: {
            "patches": deepcopy(raw_truncated),
            "usage": {"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 5},
        },
        generation_context=True,
    )
    out_patches = prop(th, obs, diag, None)
    assert len(out_patches) == 1 and out_patches[0].domain == "dom_0"
    assert prop.call_receipts[-1].valid_patches_parsed == 1
    assert prop.call_receipts[-1].rejected_patches_count == 1


def _u3_state_and_obs() -> tuple[GlobalTheoryState, Any]:
    spec = u3.build_lineage("zero_token", 0)
    th = GlobalTheoryState()
    th.register_concept_node(ConceptContract(
        concept_id="c_k0", version=1, input_roles=("__a0",), output_role="y", body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",), parameter_values={"p0": 1.2}, parameter_constraints={"p0": (0.01, 50.0)}, epistemic_status="active",
    ))
    th.generation_index = 2
    th.persistent_epistemic_debt = [{"kind": "abstraction", "domain": "dom_1", "noise_std_hint": 1.0}, {"kind": "abstraction", "domain": "dom_1"}]
    return th, spec.explore[0][0]


def test_u322_p0_10_post_query_context_change_misses_proposer_cache_while_identical_resume_reuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = u3.build_lineage("dev_pilot", 0)
    obs = spec.explore[0][0]
    arm = "11_UnifiedCoEvolution"
    key = f"{spec.lineage_id}__{arm}__g0"
    protocol = {
        "run_nonce": "p0_10", "transport_mode": "mock", "model": "mock", "reasoning_effort": "high",
        "budget_vector": {"max_logical_calls_per_generation_stream": 2},
    }
    ctx = u3.StreamContext(transport="mock", out_dir=tmp_path, protocol=protocol)
    journal_dir = tmp_path / "checkpoints" / key
    dispatched: list[dict[str, Any]] = []
    intents: list[dict[str, Any]] = []
    native_mock = u3.make_u3_mock_response_fn()

    def observe_dispatch(sandbox: Path, public_context: dict[str, Any]) -> Any:
        dispatched.append(deepcopy(public_context))
        intent = json.loads((journal_dir / f"c{len(dispatched):04d}.json").read_text())
        intents.append(intent)
        serialized = [
            (sandbox / name).read_text().removesuffix("\n")
            for name in ("instructions.txt", "patch_schema.json", "public_context.json")
        ]
        assert intent["request_sha256"] == hashlib.sha256("\0".join(serialized).encode()).hexdigest()
        return native_mock(sandbox, public_context)

    monkeypatch.setattr(u3, "make_u3_mock_response_fn", lambda: observe_dispatch)

    def explore() -> dict[str, Any]:
        rows, cost = u3.run_generation_explore(
            u3.TrackA.new_state(spec.lineage_id, 0), u3.TrackA.initial_policy(), spec, 0, ctx, arm,
            observations=[obs],
        )
        assert cost["status"] == "completed" and rows[0]["active_queries_issued"] == 1
        return cost

    first = explore()
    pre, post = dispatched
    assert pre["current_observation"] == post["current_observation"]
    assert pre["base_theory_sha256"] == post["base_theory_sha256"]
    assert pre["historical_prefix_summary"] == []
    assert [o["evidence_id"] for o in post["historical_prefix_summary"]] == [f"{obs.evidence_id}_active_query"]
    assert pre["historical_domain_summary"] != post["historical_domain_summary"]
    assert pre["epistemic_debt"] != post["epistemic_debt"]
    assert first["proposer_request_audit"] == {
        "physical_uuids": 2, "logical_reuses": 0, "post_query_reproposals": 1, "soft_cap_overshoots": 0,
    }
    assert len({i["request_sha256"] for i in intents}) == 2
    receipts = {p: p.read_bytes() for p in journal_dir.glob("c*.json")}
    resumed = explore()
    assert len(dispatched) == 2 and resumed["call_ledger"] == first["call_ledger"]
    assert resumed["proposer_request_audit"] == dict(first["proposer_request_audit"], logical_reuses=2)
    assert receipts == {p: p.read_bytes() for p in journal_dir.glob("c*.json")}

    # A process can die after flushing the intent but before writing its raw attempt event.
    for label, journal_type in (("u2", u3.u2r.U2EpisodeJournal), ("u3", u3.U3EpisodeJournal)):
        journal = journal_type(tmp_path / label, "ep")
        journal.save_call(1, intents[0])
        recovered, = journal.saved_calls((*u3.r24._LIVE_BASE_OPS, "InventOperator"), True)
        assert recovered["usage_unknown_attempt_count"] == 1
        assert recovered["request_sha256"] == recovered["attempt_receipts"][0]["request_sha256"] == intents[0]["request_sha256"]

    # Even a later untagged legacy receipt cannot revive a superseded pre-query success.
    journal = u3.U3EpisodeJournal(tmp_path, key)
    pre_call, post_call = journal.saved_calls((*u3.r24._LIVE_BASE_OPS, "InventOperator"), True)
    journal.save_call(3, dict(pre_call, call_seq=3, request_sha256=""))
    journal.save_call(4, dict(pre_call, call_seq=4, status="cli_error"))
    journal.save_call(5, dict(post_call, call_seq=5, model="other-model"))
    journal.save_call(6, dict(post_call, call_seq=6, model="other-model", status="cli_error"))
    proposer = u3.U3JournaledProposer(ctx, key)
    assert (obs.evidence_id, pre_call["base_theory_sha256"]) not in proposer._completed_calls
    assert proposer._request_cache_key(pre_call["request_sha256"]) not in proposer._completed_calls_by_request
    assert proposer._request_cache_key(post_call["request_sha256"]) in proposer._completed_calls_by_request
    assert all(key[1] != "other-model" for key in proposer._completed_calls_by_request)
    assert [k[-1] for k in proposer._unresolved_calls] == [pre_call["request_sha256"]]


def test_bridge_u3_public_context_v5() -> None:
    th, obs = _u3_state_and_obs()
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    ops = bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)
    common = dict(public_state=th, obs=obs, diagnosis=diag, blanket=None, allowed_operations=ops, allow_concept_invention=True)
    v4 = bridge.build_public_proposer_context(**common, dialectical_context=True)
    assert v4["schema_version"] == "u2_4_public_context_v4" and "concept_lineage" not in v4
    v5 = bridge.build_public_proposer_context(**common, generation_context=True)
    assert v5["schema_version"] == "u3_public_context_v5"
    assert v5["generation_index"] == 2
    (lin,) = v5["concept_lineage"]
    assert lin["concept_id"] == "c_k0" and set(lin) >= {"parameter_scopes", "reference_gauge", "introduced_generation", "lifecycle_state"}
    assert v5["persistent_epistemic_debt"] == [{"kind": "abstraction", "domain": "dom_1"}]
    assert v5["revisable_historical_domains"] == []
    assert "noise_std_hint" not in json.dumps(v5)
    for key in ("historical_domain_summary", "wormhole_status_summary", "epistemic_debt", "inspection_scope"):
        assert key in v5


def test_u322_historical_request_replay_keeps_same_step_query_evidence() -> None:
    theory, obs = _u3_state_and_obs()
    diagnosis = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    proposer = bridge.IsolatedGPTTheoryProposer(
        generation_context=True, mock_response_fn=lambda *_: {"patches": [], "usage": {"prompt_tokens": 1}},
    )
    proposer(theory, obs, diagnosis)
    theory.append_observation(replace(obs, evidence_id="later_intake", step_index=obs.step_index + 1))
    proposer(theory, obs, diagnosis)
    assert proposer.logical_cache_reuses == 1
    theory.append_observation(replace(obs, evidence_id=f"{obs.evidence_id}_active_query"))
    with pytest.raises(ValueError, match="Future leakage blocked"):
        proposer(theory, obs, diagnosis)
    assert len(proposer.call_receipts) == 1
    assert {o.evidence_id for o in theory.obligations.values()} == {"later_intake", f"{obs.evidence_id}_active_query"}
    legacy = bridge.IsolatedGPTTheoryProposer(
        generation_context=True, mock_response_fn=lambda *_: pytest.fail("legacy replay dispatched"),
        prior_call_receipts=[replace(proposer.call_receipts[0], request_sha256="")],
    )
    assert legacy(theory, obs, diagnosis) == [] and legacy.logical_cache_reuses == 1
    with pytest.raises(ValueError, match="Future leakage blocked"):
        legacy(theory, replace(obs, evidence_id="uncached"), diagnosis)


def test_bridge_u3_mock_sandbox_isolation() -> None:
    th, obs = _u3_state_and_obs()
    seen: list[dict[str, Any]] = []

    def _mock(sb: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        disk = json.loads((sb / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sb / "patch_schema.json").read_text(encoding="utf-8"))
        seen.append({"schema": disk["schema_version"], "cg": "compound_group_id" in schema["properties"]["patches"]["items"]["required"]})
        return {"patches": [], "usage": {"prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 1}}

    prop = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel", allow_concept_invention=True, mode="mock", mock_response_fn=_mock,
        canary_forbidden_strings=u3.U3_CANARY_FORBIDDEN_STRINGS, generation_context=True,
        timeout_seconds=u3.U3_TIMEOUT_SECONDS,
    )
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    assert prop(th, obs, diag, None) == [] and prop.call_receipts[-1].status == "ok"
    assert seen == [{"schema": "u3_public_context_v5", "cg": True}]
    assert prop.dialectical_context and prop.replay_callback_id.endswith(":u3_generation_context=1")
    assert prop.timeout_seconds == 1200.0


# ============================================================================
# 2. Lineages, splits, schedule, manifest, checkpoints, & fixed denominator
# ============================================================================


def test_lineage_namespaces_disjoint_and_deterministic() -> None:
    seen: dict[str, set[str]] = {}
    assert u3.U3_SUITES["dev_pilot"]["n_lineages"] == 12
    for suite, cfg in u3.U3_SUITES.items():
        specs = u3.build_suite(suite)
        assert [s.lineage_id for s in specs] == [f"{cfg['prefix']}_{i:02d}" for i in range(cfg["n_lineages"])]
        assert all(
            s.generations == cfg["generations"]
            and len(s.explore) == len(s.promotion) == len(s.promotion_pi) == s.generations
            for s in specs
        )
        seen[suite] = {d for s in specs for v in u3.lineage_digests(s).values() for d in v}
    assert u3.lineage_digests(u3.build_lineage("dev_pilot", 3)) == u3.lineage_digests(u3.build_lineage("dev_pilot", 3))
    suites = list(seen)
    for i, a in enumerate(suites):
        for b in suites[i + 1 :]:
            assert not seen[a] & seen[b], (a, b)
    seeds = {(s, i): u3.U3_SUITES[s]["base_seed"] + 97 * i for s in u3.U3_SUITES for i in range(u3.U3_SUITES[s]["n_lineages"])}
    assert len(set(seeds.values())) == len(seeds)


def test_three_way_split_oracle_confinement_and_g5c_mutation_scope() -> None:
    spec = u3.build_lineage("confirmation", 7)
    u3.assert_lineage_neutral_and_split(spec)
    assert spec.promotion_pi_oracle is not None
    # Explore oracle cannot query promotion_H, promotion_pi, or holdout
    for t in (*[t for tr in spec.promotion for t in tr], *[t for tr in spec.promotion_pi for t in tr], *spec.holdout):
        with pytest.raises(KeyError):
            spec.oracle(t.domain, t.calibration[0].feature_names, [t.calibration[0].x_rows[0]])
    # promotion_pi oracle CAN query promotion_pi, and CANNOT query explore, promotion_H, or holdout
    pi_task = spec.promotion_pi[0][0]
    vals = spec.promotion_pi_oracle(pi_task.domain, pi_task.calibration[0].feature_names, [pi_task.calibration[0].x_rows[0]])
    assert len(vals) == 1
    for o_bad in (spec.explore[0][0], spec.promotion[0][0].calibration[0], spec.holdout[0].calibration[0]):
        with pytest.raises(KeyError):
            spec.promotion_pi_oracle(o_bad.domain, o_bad.feature_names, [o_bad.x_rows[0]])

    mutated = u3.mutate_holdout_labels(spec)
    a, b = u3.lineage_digests(spec), u3.lineage_digests(mutated)
    assert a["explore"] == b["explore"] and a["promotion"] == b["promotion"] and a["promotion_pi"] == b["promotion_pi"]
    assert a["holdout"] != b["holdout"]

    bad = u3.build_lineage("zero_token", 1)
    leak = bad.holdout[0].calibration[0].__class__(**{**bad.holdout[0].calibration[0].to_dict(), "domain": bad.explore[0][0].domain})
    bad.holdout[0] = bad.holdout[0].__class__(task_id="x", kind="first", domain=leak.domain, calibration=(leak,), probes=bad.holdout[0].probes)
    with pytest.raises(u3.U3ProtocolError):
        u3.assert_lineage_neutral_and_split(bad)


def test_balanced_schedule_manifest_and_guards(tmp_path: Path) -> None:
    lids = [f"L{i}" for i in range(4)]
    sched = u3.balanced_arm_schedule(lids)
    assert sorted(sched) == sorted((lid, a) for lid in lids for a in u3.U3_ARMS)
    for block in range(len(u3.U3_ARMS)):
        assert sorted(a for _, a in sched[block * 4 : (block + 1) * 4]) == sorted(u3.U3_ARMS)
    specs = u3.build_suite("zero_token", 2)
    man = u3.build_protocol_manifest(specs, suite="zero_token", transport="zero_token", model="none", reasoning_effort="none", workers=4)
    assert set(u3.SCIENTIFIC_MANIFEST_KEYS) <= set(man)
    assert man["prompt_schema_digest"] == bridge.compute_prompt_schema_digest(
        allow_concept_invention=True, dialectical_context=True, generation_context=True
    )
    assert man["parameter_gauge_version"] == "u3_ref_gauge_v1" and man["timeout_seconds"] == 1200.0
    assert man["panel_protocol_digest"] == u3.panel_protocol_digest(u3.build_suite("zero_token", 2))
    for sealed_sub in (
        "u2_4_zero_token_and_forensic_20261130",
        "u3_0_and_u3_1_zero_token_20261201",
        "u3_2_live_pilot_gpt62_sol_high_20261201",
    ):
        with pytest.raises(u3.U3ProtocolError):
            u3.assert_writable_output_dir(_REPO_ROOT / "docs" / "evidence" / sealed_sub)
    u3.assert_writable_output_dir(tmp_path / "ok")
    with pytest.raises(SystemExit, match="allow-paid-live"):
        u3.main(["--mode", "live_32cli", "--suite", "dev_pilot", "--output-dir", str(tmp_path / "live")])
    assert not (tmp_path / "live").exists()
    parsed = u3.parse_args(["--mode", "zero_token", "--generations", "2", "--workers", "32", "--lineage-indices", "6,7,8,9,10,11"])
    assert parsed.generations == 2 and parsed.workers == 32 and u3.parse_lineage_indices(parsed.lineage_indices) == [6, 7, 8, 9, 10, 11]
    assert u3.build_lineage("dev_pilot", 0, generations=2).generations == 2


def test_dynamic_32cli_pool_no_16_core_cap_and_upfront_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import Future

    captured_workers: list[int] = []
    executed_keys: list[str] = []

    class _RecordingPool:
        def __init__(self, *, max_workers: int, mp_context: Any = None, initializer: Any = None) -> None:
            _ = (mp_context, initializer)
            captured_workers.append(int(max_workers))

        def __enter__(self) -> "_RecordingPool":
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def submit(self, fn: Any, job: Any) -> Future:
            fut: Future = Future()
            fut.set_result(fn(job))
            return fut

    def _fake_cli_job(job: tuple[str, int, str, dict[str, Any], str, int | None]) -> dict[str, Any]:
        suite, idx, arm, _proto, _out, _gens = job
        lid = f"{u3.U3_SUITES[suite]['prefix']}_{idx:02d}"
        executed_keys.append(f"{lid}__{arm}")
        return {"lineage_id": lid, "arm": arm, "status": "completed", "from_pool": True}

    monkeypatch.setattr(u3, "_CLI_POOL_EXECUTOR", _RecordingPool)
    monkeypatch.setattr(u3, "_cli_job", _fake_cli_job)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    proto = {"transport_mode": "mock"}
    jobs = [("confirmation", i, arm, proto, str(tmp_path), 1) for i in range(9) for arm in u3.U3_ARMS]

    # Bare unverified cache without S_0..S_G chain MUST fail closed (`P0-04`)
    bad_cache = ckpt_dir / "u3conf_00__00_Frozen.json"
    bad_cache.write_text(
        json.dumps({"status": "completed", "result_data": {"lineage_id": "u3conf_00", "arm": "00_Frozen", "status": "completed"}}),
        encoding="utf-8",
    )
    with pytest.raises(u3.U3ProtocolError, match="generation chain"):
        u3._run_u3_dynamic_cli_pool(jobs, workers=32)

    # Write genuinely verified S_0..S_1 generation chains + bound `u3_completed_stream_cache_v2` headers for `u3conf_00`
    spec0 = u3.build_lineage("confirmation", 0, generations=1)
    ctx0 = u3.StreamContext(transport="mock", protocol=proto, out_dir=tmp_path)
    manifest_dig = u3._manifest_scientific_digest(proto)
    expected_cached_rows = []
    for arm in u3.U3_ARMS:
        lid = spec0.lineage_id
        dec_dig = u3._stream_decision_config_digest(spec0, arm, ctx0)
        h0 = u3.TrackA.new_state(lid, 0)
        pi0 = u3.TrackA.initial_policy()
        sha0 = u3._save_stream_generation_checkpoint(
            tmp_path, lineage_id=lid, arm=arm, gen_idx=0, parent_ckpt_sha256="",
            decision_config_digest=dec_dig, theory=h0, policy=pi0, trajectory=[], gates=[], costs=[],
        )
        h1 = u3.TrackA.set_generation(h0.clone(purpose="isolated_branch"), 1)
        costs1 = [{"generation_index": 0, "status": "completed"}]
        sha1 = u3._save_stream_generation_checkpoint(
            tmp_path, lineage_id=lid, arm=arm, gen_idx=1, parent_ckpt_sha256=sha0,
            decision_config_digest=dec_dig, theory=h1, policy=pi0, trajectory=[], gates=[], costs=costs1,
        )
        empty_traj_dig = hashlib.sha256(json.dumps([[], []], sort_keys=True).encode("utf-8")).hexdigest()
        stream = u3.load_persisted_stream(tmp_path, spec0, arm, ctx0)
        assert stream is not None
        rd = u3._summarize_stream(spec0, stream, u3.evaluate_stream(spec0, stream))
        expected_cached_rows.append(rd)
        (ckpt_dir / f"{lid}__{arm}.json").write_text(
            json.dumps(
                {
                    "cache_schema": "u3_completed_stream_cache_v2",
                    "status": "completed",
                    "lineage_id": lid,
                    "arm": arm,
                    "manifest_digest": manifest_dig,
                    "final_checkpoint_sha256": sha1,
                    "trajectory_digest": empty_traj_dig,
                    "result_data": rd,
                }
            ),
            encoding="utf-8",
        )

    rows = u3._run_u3_dynamic_cli_pool(jobs, workers=32)
    assert len(rows) == 36
    assert captured_workers == [32] and captured_workers[0] > 16
    assert len(executed_keys) == 32
    assert all(not k.startswith("u3conf_00__") for k in executed_keys)
    assert [r for r in rows if not r.get("from_pool")] == expected_cached_rows


def test_u322c_live_429_resilience_timeout_stagger_and_account_striping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import Future
    from unittest.mock import MagicMock

    key = "CODEX_ROUTER_ACCOUNT"
    monkeypatch.setenv(key, "inherited")
    events: list[str | float | None] = []
    monkeypatch.setattr(u3.time, "sleep", events.append)

    def submit(fn: Any, job: tuple) -> Future:
        future = Future()
        future.set_result(fn(job))
        assert os.environ[key] == "inherited"
        return future

    executor = MagicMock()
    executor.return_value.__enter__.return_value.submit.side_effect = submit
    monkeypatch.setattr(u3, "_CLI_POOL_EXECUTOR", executor)

    def paused_stream(*args: Any) -> dict[str, Any]:
        events.append(os.environ.get(key))
        return {"status": "paused_cli_failure", "costs": []}

    monkeypatch.setattr(u3, "run_arm_stream", paused_stream)
    cli = ["--mode", "live_32cli", "--allow-paid-live", "--suite", "zero_token", "--output-dir", str(tmp_path),
           "--lineages", "1", "--generations", "1"]
    a, b = "acct_a", "acct_b"
    u3.main([*cli, "--workers", "2", "--codex-accounts", " acct_a , acct_b "])
    assert events == [a, 1.5, b, a, b]

    protocol = u3.read_json_checkpoint(tmp_path / "checkpoints" / "protocol.json")
    ctx = u3.StreamContext(transport="live", protocol=protocol, out_dir=tmp_path)
    proposer = u3.U3JournaledProposer(ctx, "timeout_probe")
    assert proposer.timeout_seconds == protocol["timeout_seconds"] == u3.U3_TIMEOUT_SECONDS == 1200.0
    assert "timeout_seconds" in u3.SCIENTIFIC_MANIFEST_KEYS
    operational = dict(workers=3, worker_stagger_sec=0.25, codex_accounts=["acct_c"], max_workers_per_account=3)
    assert set(operational).isdisjoint(u3.SCIENTIFIC_MANIFEST_KEYS)
    digest = u3._manifest_scientific_digest(protocol)
    assert u3._manifest_scientific_digest({**protocol, **operational}) == digest
    assert u3._manifest_scientific_digest({**protocol, "timeout_seconds": 600.0}) != digest
    events.clear()
    u3.main([*cli, "--resume", "--workers", "3", "--worker-stagger-sec", "0.25", "--codex-accounts", "acct_c",
             "--max-workers-per-account", "3"])
    assert events == ["acct_c", 0.25, "acct_c", 0.25, "acct_c", "acct_c"]
    for invalid in ("", ",acct_a", "acct_a,  ,acct_b", "acct_b,"):
        with pytest.raises(ValueError):
            u3.main([*cli, "--codex-accounts", invalid])

    def missing_stream(out_dir: Path, spec: Any, arm: str, ctx: Any) -> None:
        if arm == "11_UnifiedCoEvolution":
            events.append(os.environ.get(key))

    monkeypatch.setattr(u3, "load_persisted_stream", missing_stream)
    arm = u3.U3_ARMS[0]
    stream_job = ("zero_token", 0, arm, protocol, str(tmp_path), 1)
    diag_job = ("zero_token", 0, protocol, str(tmp_path), 1)
    events.clear()
    assert u3._cli_job(stream_job)["status"] == "paused_cli_failure"
    assert u3._cli_diagnostic_job(diag_job)["status"] == "incomplete_diagnostics"
    assert events == ["inherited", "inherited"]

    for transport, workers, stagger, expected in (
        ("live", 2, None, [a, 1.5, b, a]), ("live", 1, 2.0, [a, b, a]),
        ("live", 2, 0.0, [a, b, a]), ("mock", 2, 2.0, [a, b, a]), ("zero_token", 2, 2.0, [a, b, a]),
    ):
        proto = {**protocol, "transport_mode": transport}
        for pool, jobs in (
            (u3._run_u3_dynamic_cli_pool, [("zero_token", i, arm, proto, str(tmp_path), 1) for i in range(3)]),
            (u3._run_u3_diagnostics_pool, [("zero_token", i, proto, str(tmp_path), 1) for i in range(3)]),
        ):
            events.clear()
            assert len(pool(jobs, workers=workers, worker_stagger_sec=stagger, codex_accounts=(a, b))) == 3
            assert events == expected
            assert os.environ[key] == "inherited"

    def fail(*args: Any) -> None:
        assert os.environ[key] == b
        raise RuntimeError("injected job failure")

    monkeypatch.setattr(u3, "run_arm_stream", fail)
    monkeypatch.setattr(u3, "load_persisted_stream", fail)
    monkeypatch.delenv(key)
    for worker, job in ((u3._cli_job, stream_job), (u3._cli_diagnostic_job, diag_job)):
        with pytest.raises(RuntimeError, match="injected job failure"):
            worker((*job, b))
        assert key not in os.environ


@pytest.mark.parametrize("diagnostic", [False, True], ids=["main", "diagnostic"])
def test_account_cap_assigns_skewed_jobs_to_free_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic: bool,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event, Lock

    cli = ["--mode", "live_32cli"]
    assert u3.parse_args(cli).max_workers_per_account == 0
    assert u3.parse_args([*cli, "--codex-accounts", "slow,fast"]).max_workers_per_account == 8
    assert u3.parse_args([*cli, "--codex-accounts", "single", "--max-workers-per-account", "0"]).max_workers_per_account == 0
    with pytest.raises(ValueError, match="positive with multiple accounts"):
        u3.parse_args([*cli, "--codex-accounts", "slow,fast", "--max-workers-per-account", "0"])
    with pytest.raises(ValueError, match="--max-workers-per-account"):
        u3.parse_args([*cli, "--max-workers-per-account", "-1"])

    active = {"slow": 0, "fast": 0}
    peak = active.copy()
    lock, first_wave, last_job = Lock(), Barrier(4), Event()
    count = 10

    def run(job: tuple) -> dict[str, Any]:
        idx, account = job[1], job[-1]
        with lock:
            active[account] += 1
            peak[account] = max(peak[account], active[account])
        try:
            if idx < 4:
                first_wave.wait(timeout=10)
            if idx == count - 1:
                last_job.set()
            if account == "slow":
                assert last_job.wait(timeout=10)
            return {"index": idx, "account": account}
        finally:
            with lock:
                active[account] -= 1

    def executor(max_workers: int, **kwargs: Any) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=max_workers)

    monkeypatch.setattr(u3, "_CLI_POOL_EXECUTOR", executor)
    protocol = {"transport_mode": "live"}
    if diagnostic:
        monkeypatch.setattr(u3, "_cli_diagnostic_job", run)
        jobs = [("confirmation", i, protocol, str(tmp_path), 1) for i in range(count)]
        pool = u3._run_u3_diagnostics_pool
    else:
        monkeypatch.setattr(u3, "_cli_job", run)
        jobs = [("confirmation", i, u3.U3_ARMS[0], protocol, str(tmp_path), 1) for i in range(count)]
        pool = u3._run_u3_dynamic_cli_pool
    rows = pool(jobs, workers=6, codex_accounts=("slow", "fast", "slow"), max_workers_per_account=2,
                worker_stagger_sec=0)
    assert peak == {"slow": 2, "fast": 2}
    assert [row["index"] for row in rows] == list(range(count))
    assert [row["account"] for row in rows] == ["slow", "fast", "slow", "fast", *(["fast"] * (count - 4))]


def test_u321c_p1_03_source_code_digest_covers_u2_cost_policy_and_os_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9-P1-05 extends the U3.2.1c resume check to every scientific dependency."""
    source = tmp_path / "source"
    cognition = (_REPO_ROOT / "src/hegel_machine/cognition").rglob("*.py")
    expected = {p.relative_to(_REPO_ROOT).as_posix() for p in cognition}
    expected.update({
        "scripts/run_u1_unified_kernel_validation.py",
        "scripts/run_u2_wormhole_concept_validation.py",
        "scripts/run_u2_4_retrospective_dialectics.py",
        "scripts/run_u3_recursive_coevolution.py",
    })
    assert expected <= set(u3.CORE_SOURCE_FILES)
    for rel in u3.CORE_SOURCE_FILES:
        assert (_REPO_ROOT / rel).is_file()
        dest = source / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("# baseline\n", encoding="utf-8")
    monkeypatch.setattr(u3, "_REPO_ROOT", source)
    out = tmp_path / "run"
    options = dict(suite="zero_token", transport="mock", model="test", reasoning_effort="high", workers=8)
    specs = u3.build_suite("zero_token", 1, generations=1)
    monkeypatch.setattr(u3, "build_suite", lambda *args, **kwargs: specs)
    protocol = u3.build_protocol_manifest(specs, **options)
    u3.write_json_checkpoint(out / "checkpoints" / "protocol.json", protocol)
    evidence = source / "docs/evidence/new_result.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("{}\n", encoding="utf-8")
    assert u3.source_code_digest() == protocol["source_code_digest"]
    for rel in u3.CORE_SOURCE_FILES:
        path = source / rel
        original = path.read_bytes()
        path.write_bytes(original + b"\n# source drift\n")
        with pytest.raises(u3.U3ProtocolError, match="mismatch.*source_code_digest"):
            u3.run_cli_suite(out_dir=out, n_lineages=1, generations=1, resume=True, **options)
        path.write_bytes(original)
    assert u3.source_code_digest() == protocol["source_code_digest"]


def test_u321c_p1_11_sealed_ancestor_dir_child_output_rejected(tmp_path: Path) -> None:
    sealed = _REPO_ROOT / "docs" / "evidence" / "m11_0_to_m11_2_zero_token_20261129"
    assert (sealed / "SHA256SUMS.txt").is_file()
    link = tmp_path / "ancestor"
    link.symlink_to(sealed, target_is_directory=True)
    for parent in (sealed, link):
        for resume in (False, True):
            with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
                u3.assert_writable_output_dir(parent / "new_child" / "run", allow_cli_resume=resume)
    # A child's own CLI protocol cannot exempt it from a parent seal outside docs/evidence.
    local = tmp_path / "bundle"
    child = local / "nested" / "run"
    u3.write_json_checkpoint(child / "checkpoints" / "protocol.json", {"transport_mode": "mock"})
    (local / "SHA256SUMS.txt").touch()
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(out_dir=child, suite="zero_token", transport="mock", model="test",
                         reasoning_effort="high", workers=8, resume=True)
    (local / "SHA256SUMS.txt").unlink()
    u3.assert_writable_output_dir(child, allow_cli_resume=True)
    (child / "SHA256SUMS.txt").touch()
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.assert_writable_output_dir(child, allow_cli_resume=True)


def test_factorial_inference_estimand() -> None:
    y = {
        "a": {"00_Frozen": 0.1, "10_StructureEvolution": 0.5, "01_PolicyEvolution": 0.2, "11_UnifiedCoEvolution": 0.9},
        "b": {"00_Frozen": 0.2, "10_StructureEvolution": 0.4, "01_PolicyEvolution": 0.2, "11_UnifiedCoEvolution": 0.6},
    }
    fi = u3.factorial_inference(y, expected_lineages=["a", "b"])
    assert fi["primary_inference_valid"] is True and fi["missing_lineages"] == []
    assert fi["primary_interaction"]["per_lineage"] == [0.3, 0.2]
    assert fi["primary_interaction"]["mean"] == pytest.approx(0.25)
    primary = fi["primary_interaction"]
    assert primary["primary_decision_outcome"] == "positive_interaction"
    assert primary["mcid_005_supported"] is True
    assert primary["secondary_sensitivity_tests"] == ["exact_sign_test", "exact_wilcoxon_signed_rank"]
    assert "paired_bootstrap_95pct_ci" in u3._primary_decision_markdown(primary)
    assert fi["secondary"]["11_minus_00"]["per_lineage"] == [0.8, 0.4]
    assert "primary_decision_rule" not in fi["secondary"]["11_minus_00"]


def test_r9_p1_04_exact_signed_rank_and_formal_ci_decision() -> None:
    rank = u3.exact_wilcoxon_signed_rank([*range(1, 25), *range(-25, -49, -1)])
    assert (rank["method"], rank["n_nonzero"]) == ("exact_dp", 48)
    assert rank["p_value"] == pytest.approx(0.00264003, abs=1e-8)
    assert rank["p_value_two_sided"] == 0.00264003
    assert u3.exact_wilcoxon_signed_rank([0, 1, -1, 2])["p_value"] == 0.75
    assert u3.exact_wilcoxon_signed_rank([0])["p_value"] == 1.0
    tied = u3.exact_wilcoxon_signed_rank([1] * 64)
    assert tied["method"] == "exact_dp" and tied["p_value"] == 2 / (1 << 64)
    assert u3.exact_wilcoxon_signed_rank([1] * 65)["method"] == "normal_erfc_approx"

    for deltas, outcome, mcid in (
        ([0.05], "positive_interaction", True),
        ([0.0499999], "positive_interaction", False),
        ([-0.0000001], "negative_interaction", False),
        ([-1, 1], "inconclusive_direction", False),
        ([0], "inconclusive_direction", False),
    ):
        paired = u3._paired(deltas)
        assert paired["primary_decision_rule"] == "paired_bootstrap_95pct_ci"
        assert paired["primary_decision_outcome"] == outcome
        assert paired["mcid_005_supported"] is mcid


@pytest.mark.parametrize(
    ("rows", "bound", "outcome", "mcid"),
    [
        ([(0.10, 0.20, 0.20, 0.30)] * 48, 0, "inconclusive_direction", False),
        ([(0.20, 0.30, 0.30, 0.40)] * 48, 0, "inconclusive_direction", False),
        ([
            (0.10, 0.15, 0.12, 0.17), (0.20, 0.23, 0.29, 0.32),
            (0.20, 0.30, 0.30, 0.40), (0.40, 0.45, 0.49, 0.54),
            (0.50, 0.57, 0.59, 0.66), (0.60, 0.70, 0.69, 0.79),
        ] * 8, 0, "inconclusive_direction", False),
        ([(0, 0, 0, 0.05)] * 48, 0.05, "positive_interaction", True),
        ([(0, 0, 0, 0.049999)] * 48, 0.049999, "positive_interaction", False),
        ([(0, 1e-9, 0, 0)] * 48, -1e-9, "negative_interaction", False),
        ([(0, 0, 0, Decimal("0.049999999999999999999"))] * 48, 0.05, "positive_interaction", False),
    ],
    ids=["zero-from-0.10", "zero-from-0.20", "mixed-exact-zeros", "at-mcid", "below-mcid",
         "sub-micro-unit", "below-mcid-displayed-at-mcid"],
)
def test_r10_p1_01_exact_factorial_interaction(
    rows: list[tuple[float | Decimal, ...]], bound: float, outcome: str, mcid: bool,
) -> None:
    values = {f"u3conf_{i:02d}": dict(zip(u3.U3_ARMS, row)) for i, row in enumerate(rows)}
    interaction = u3.factorial_inference(values)["primary_interaction"]
    assert interaction["status"] == "valid"
    assert interaction["bootstrap"]["ci95_low"] == interaction["bootstrap"]["ci95_high"] == bound
    assert interaction["primary_decision_outcome"] == outcome
    assert interaction["mcid_005_supported"] is mcid
    assert interaction["sign_test"]["n_ties"] == (48 if bound == 0 else 0)
    assert interaction["wilcoxon"]["n_nonzero"] == (0 if bound == 0 else 48)


def test_r10_p1_01_bootstrap_interpolates_between_integer_sums() -> None:
    # Seed 2 gives sorted sums [2, 3, 4, 6, 7] in tenths. The two-sided
    # quantiles interpolate to 2.1 and 6.9 before division by 3 pairs.
    bootstrap = paired_bootstrap_ci([0, 0.1, 0.3], seed=2, n_boot=5, full_precision_ci=True)
    assert bootstrap["ci95_low"] == 0.07
    assert bootstrap["ci95_high"] == 0.23
    assert bootstrap["ci95_one_sided_low"] == 0.073333
    assert bootstrap["ci95_one_sided_high"] == 0.226667


@pytest.mark.parametrize(
    ("model", "effort", "n_lineages", "primary"),
    [
        ("gpt-6.2-astra", "max", 8, False), ("gpt-6.2-sol", "high", 48, True),
        ("gpt-6.1-terra", "high", 8, False), ("gpt-6.2-sol", "high", 8, False),
        ("gpt-6.2-sol", "medium", 48, False), ("gpt-6.1-terra", "high", 48, False),
    ],
    ids=["cell-1", "cell-5", "cell-6", "sol-subset", "sol-medium", "terra-full"],
)
def test_r10_p1_02_confirmation_cell_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, effort: str, n_lineages: int, primary: bool,
) -> None:
    def completed_pool(jobs: list[u3._StreamJob], workers: int, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "lineage_id": f"u3conf_{idx:02d}", "arm": arm, "status": "completed",
                "terminal_holdout_details": {"status": "ok", "engine_error_count": 0},
                "Y_terminal": 0.05 if arm == "11_UnifiedCoEvolution" else 0.0,
            }
            for _, idx, arm, _, _, _ in jobs
        ]

    monkeypatch.setattr(u3, "_run_u3_dynamic_cli_pool", completed_pool)
    u3.run_cli_suite(
        out_dir=tmp_path, transport="mock", suite="confirmation", n_lineages=n_lineages,
        generations=1, workers=1, model=model, reasoning_effort=effort, resume=False,
    )
    summary = json.loads((tmp_path / "u3_cli_summary.json").read_text(encoding="utf-8"))
    report = (tmp_path / "u3_cli_report.md").read_text(encoding="utf-8")
    fi = summary["factorial"]
    interaction = fi["primary_interaction"]
    assert summary["status"] == "completed"
    assert fi["cell_role"] == ("primary_confirmation" if primary else "secondary_descriptive")
    assert fi["formal_primary_decision_applicable"] is primary
    assert fi["primary_inference_valid"] is interaction["primary_inference_valid"] is primary
    assert interaction["status"] == "valid" and interaction["n_lineages"] == n_lineages
    assert interaction["mean"] == interaction["bootstrap"]["ci95_low"] == interaction["bootstrap"]["ci95_high"] == 0.05
    assert interaction["sign_test"]["n_positive"] == interaction["wilcoxon"]["n_nonzero"] == n_lineages
    assert interaction["primary_decision_outcome"] == ("positive_interaction" if primary else None)
    assert interaction["mcid_005_supported"] is (True if primary else None)
    assert "[0.05, 0.05]" in report
    if primary:
        assert "positive_interaction" in report and "MCID 0.05 supported = `True`" in report
    else:
        assert "descriptive" in report.lower() and "Cell 5" in report
        assert "gpt-6.2-sol @ high" in report and "N=48" in report
        assert "positive_interaction" not in report


def test_p1_09_explicit_lineage_indices_and_incomplete_block_never_silently_dropped() -> None:
    # 1. Disjoint `u3dev_06..11` via `--lineage-indices 6,7,8,9,10,11` + bit-identical `u3dev_00..05`
    first_half = u3.build_suite("dev_pilot", lineage_indices=[0, 1, 2, 3, 4, 5])
    second_half = u3.build_suite("dev_pilot", lineage_indices=u3.parse_lineage_indices("6,7,8,9,10,11"))
    assert [s.lineage_id for s in second_half] == [f"u3dev_{i:02d}" for i in range(6, 12)]
    dig_0_5 = {d for s in first_half for v in u3.lineage_digests(s).values() for d in v}
    dig_6_11 = {d for s in second_half for v in u3.lineage_digests(s).values() for d in v}
    assert not (dig_0_5 & dig_6_11)

    # Verify `u3dev_00..05` explore observation digests are 100% bit-identical to sealed U3.2 pilot receipts
    if u3.SEALED_U3_2_PILOT_DIR.is_dir():
        by_eid = {o.evidence_id: o.observation_digest() for s in first_half for gen in s.explore for o in gen}
        for line in (u3.SEALED_U3_2_PILOT_DIR / "u3_cli_call_receipts.jsonl").read_text(encoding="utf-8").splitlines()[:40]:
            rec = json.loads(line)
            assert by_eid[rec["evidence_id"]] == rec["observation_digest"]

    # 2. GPT-6 Pro counterexample (`P1-09`): dropping `u3dev_01 / 11_UnifiedCoEvolution` MUST NOT emit N=5 mean!
    y_pilot = {
        "u3dev_00": {"00_Frozen": 0.442621, "01_PolicyEvolution": 0.442621, "10_StructureEvolution": 0.573811, "11_UnifiedCoEvolution": 0.665132},
        "u3dev_01": {"00_Frozen": 0.203864, "01_PolicyEvolution": 0.203864, "10_StructureEvolution": 0.203864},  # 11 missing!
        "u3dev_02": {"00_Frozen": 0.205528, "01_PolicyEvolution": 0.205528, "10_StructureEvolution": 0.740032, "11_UnifiedCoEvolution": 0.783286},
        "u3dev_03": {"00_Frozen": 0.132422, "01_PolicyEvolution": 0.132422, "10_StructureEvolution": 0.132422, "11_UnifiedCoEvolution": 0.385791},
        "u3dev_04": {"00_Frozen": 0.332707, "01_PolicyEvolution": 0.332707, "10_StructureEvolution": 0.596789, "11_UnifiedCoEvolution": 0.596789},
        "u3dev_05": {"00_Frozen": 0.077760, "01_PolicyEvolution": 0.077760, "10_StructureEvolution": 0.656667, "11_UnifiedCoEvolution": 0.656667},
    }
    expected = [f"u3dev_{i:02d}" for i in range(6)]
    for fi in (u3.factorial_inference(y_pilot, expected_lineages=expected), u3.factorial_inference(y_pilot)):
        assert fi["primary_inference_valid"] is False
        assert fi["missing_lineages"] == ["u3dev_01"]
        assert fi["missing_arms_by_lineage"] == {"u3dev_01": ["11_UnifiedCoEvolution"]}
        assert fi["n_expected_lineages"] == 6 and fi["n_complete_lineages"] == 5
        assert fi["primary_interaction"]["mean"] is None
        assert fi["primary_interaction"]["status"] == "invalid_incomplete_blocks"
        assert fi["primary_interaction"]["primary_decision_outcome"] is None
        assert "primary_decision_outcome" not in fi["complete_case_diagnostic_only"]["primary_interaction"]
        assert fi["complete_case_diagnostic_only"]["primary_interaction"]["mean"] == pytest.approx(0.077589, abs=1e-6)


@_needs_track_a
def test_p1_03_explore_manifest_binding_and_restorable_checkpoint_swap_rejection(tmp_path: Path) -> None:
    # 1. Mutating `explore[0][0].y_values` or `oracle` MUST change `panel_protocol_digest` & `protocol.json`
    spec_a = u3.build_lineage("dev_pilot", 0, generations=2)
    spec_b = u3.build_lineage("dev_pilot", 0, generations=2)
    o0 = spec_b.explore[0][0]
    spec_b.explore[0][0] = replace(o0, y_values=(round(o0.y_values[0] + 0.05, 8), *o0.y_values[1:]))
    assert u3.panel_protocol_digest([spec_a]) != u3.panel_protocol_digest([spec_b])
    man_a = u3.build_protocol_manifest([spec_a], suite="dev_pilot", transport="mock", model="gpt-6.2-sol", reasoning_effort="high", workers=4)
    man_b = u3.build_protocol_manifest([spec_b], suite="dev_pilot", transport="mock", model="gpt-6.2-sol", reasoning_effort="high", workers=4)
    assert man_a["panel_protocol_digest"] != man_b["panel_protocol_digest"]

    spec_c = u3.build_lineage("dev_pilot", 0, generations=2)
    spec_c.oracle.bank.p["a"] = round(spec_c.oracle.bank.p["a"] + 0.25, 4)
    assert u3.panel_protocol_digest([spec_a]) != u3.panel_protocol_digest([spec_c])

    # 2. Restorable generation checkpoints (`S_0..S_G`): atomic mid-stream resume + swapped arm/lineage/gen rejection
    spec_z = u3.build_lineage("zero_token", 0, generations=2)
    full_dir = tmp_path / "full_run"
    ctx_full = u3.StreamContext(transport="zero_token", out_dir=full_dir)
    s_full = u3.run_arm_stream(spec_z, "11_UnifiedCoEvolution", ctx_full)
    s_00 = u3.run_arm_stream(spec_z, "00_Frozen", ctx_full)

    resume_dir = tmp_path / "resume_run"
    (resume_dir / "checkpoints" / "generations").mkdir(parents=True, exist_ok=True)
    for g_keep in (0, 1):
        src = u3._generation_checkpoint_path(full_dir, spec_z.lineage_id, "11_UnifiedCoEvolution", g_keep)
        dst = u3._generation_checkpoint_path(resume_dir, spec_z.lineage_id, "11_UnifiedCoEvolution", g_keep)
        shutil.copy(src, dst)
    ctx_res = u3.StreamContext(transport="zero_token", out_dir=resume_dir)
    s_resumed = u3.run_arm_stream(spec_z, "11_UnifiedCoEvolution", ctx_res)
    assert s_resumed["trajectory_digest"] == s_full["trajectory_digest"]
    assert u3.TrackA.full_checkpoint_digest(*s_resumed["states"][-1]) == u3.TrackA.full_checkpoint_digest(*s_full["states"][-1])
    assert s_00["trajectory_digest"] != s_full["trajectory_digest"]

    # Reject swapped arm checkpoint (`00_Frozen__S1` copied over `11_UnifiedCoEvolution__S1`)
    bad_arm_dir = tmp_path / "bad_arm"
    shutil.copytree(resume_dir, bad_arm_dir)
    shutil.copy(
        u3._generation_checkpoint_path(full_dir, spec_z.lineage_id, "00_Frozen", 1),
        u3._generation_checkpoint_path(bad_arm_dir, spec_z.lineage_id, "11_UnifiedCoEvolution", 1),
    )
    with pytest.raises(u3.U3ProtocolError, match="Swapped arm checkpoint rejected"):
        u3.run_arm_stream(spec_z, "11_UnifiedCoEvolution", u3.StreamContext(transport="zero_token", out_dir=bad_arm_dir))

    # Reject swapped lineage checkpoint (`u3z_01__11__S0` copied over `u3z_00__11__S0`)
    spec_z1 = u3.build_lineage("zero_token", 1, generations=1)
    other_dir = tmp_path / "other_lin"
    u3.run_arm_stream(spec_z1, "11_UnifiedCoEvolution", u3.StreamContext(transport="zero_token", out_dir=other_dir))
    bad_lin_dir = tmp_path / "bad_lin"
    (bad_lin_dir / "checkpoints" / "generations").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        u3._generation_checkpoint_path(other_dir, spec_z1.lineage_id, "11_UnifiedCoEvolution", 0),
        u3._generation_checkpoint_path(bad_lin_dir, spec_z.lineage_id, "11_UnifiedCoEvolution", 0),
    )
    with pytest.raises(u3.U3ProtocolError, match="Swapped lineage checkpoint rejected"):
        u3.run_arm_stream(spec_z, "11_UnifiedCoEvolution", u3.StreamContext(transport="zero_token", out_dir=bad_lin_dir))


# ============================================================================
# 3. Track-A-dependent Runner Contracts (`P0-01`, `P0-03`, `P1-05..08`)
# ============================================================================


@_needs_track_a
def test_r9_p1_01_calibration_instantiates_only_accepted_concepts(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.linspace(0.4, 6.0, 12)
    obs = WorldObservation(
        evidence_id="new-target", domain="target", feature_names=("x",), x_rows=tuple((float(v),) for v in x),
        y_values=tuple(2.5 * x / (1.0 + 0.4 * x)), step_index=0, tolerance=0.03,
    )
    task = u3.PanelTask("transfer", "reuse", obs.domain, (obs,), ())
    policy = u3.TrackA.initial_policy()
    frozen = u3.TrackA.new_state("control", 0)
    evolved = frozen.clone(purpose="isolated_branch")
    evolved.register_concept_node(ConceptContract(
        concept_id="accepted", version=2, input_roles=("__a0",), output_role="y",
        body_ir="__a0 / (1.0 + p0 * __a0)", parameter_names=("p0",), parameter_values={"p0": 0.4},
        parameter_constraints={"p0": (0.01, 1.0)}, epistemic_status="active", scope_tier="global",
        source_evidence_ids=("source-observation",),
    ))

    engine_cls = u3.DialecticalRevisionEngine
    for evolution in (False, True):
        default = engine_cls(concept_evolution_enabled=evolution)
        explicit = engine_cls(concept_evolution_enabled=evolution, concept_instantiation_enabled=evolution)
        split = engine_cls(concept_evolution_enabled=evolution, concept_instantiation_enabled=not evolution)
        assert default.export_replay_config() == explicit.export_replay_config()
        assert split.export_replay_config()["concept_instantiation_enabled"] is not evolution
        wrapped = PolicyGuidedRevisionEngine(split, mode="learned", learned_policy=policy).export_replay_config()
        assert wrapped["config_supported_for_exact_replay"]
        assert wrapped["extra_config"]["concept_instantiation_enabled"] is not evolution

    def forbid_invention(*args, **kwargs):
        pytest.fail("Concept invention or relifting entered during calibration")

    monkeypatch.setattr(engine_cls, "_propose_concept_lift", forbid_invention)
    monkeypatch.setattr(engine_cls, "_propose_retrospective_relifting", forbid_invention)
    real_step = PolicyGuidedRevisionEngine.hegel_step

    def check_clone(wrapper, theory, observation):
        assert wrapper.engine.concept_instantiation_enabled and not wrapper.engine.concept_evolution_enabled
        assert wrapper.engine.external_proposer is None and "InventOperator" not in wrapper.engine.allowed_actions
        assert wrapper.engine.resolved_concept_proposal_mode == "open_dialectical"
        before = {cid: c.to_dict() for cid, c in theory.all_concept_contracts().items()}
        report = real_step(wrapper, theory, observation)
        assert {cid: c.to_dict() for cid, c in theory.all_concept_contracts().items()} == before
        assert bool(theory.wormholes) == bool(before)
        return report

    monkeypatch.setattr(PolicyGuidedRevisionEngine, "hegel_step", check_clone)
    for parent in (frozen, evolved):
        before = parent.full_checkpoint_digest(policy)
        result = u3.decision_calibration_utility(parent, policy, [task], calibration_oracle=None, strict_engine_errors=True)
        assert result["status"] == "ok" and parent.full_checkpoint_digest(policy) == before
        if parent is evolved:
            assert result["chosen_actions"] == ["Unify"]


@_needs_track_a
def test_p0_03_panel_and_decision_calibration_full_digest_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # GPT-6 Pro exact counterexample: empty `u3dev_00` state + first holdout task MUST leave full digest & receipts 0
    spec = u3.build_lineage("dev_pilot", 0, generations=2)
    h0 = u3.TrackA.new_state(spec.lineage_id, 0)
    pi0 = u3.TrackA.initial_policy()
    pre_hash = u3.TrackA.full_checkpoint_digest(h0, pi0)
    assert len(h0.verification_receipts.events) == 0 and not h0.obligations and not h0.active_query_ledger

    res_ho = u3.panel_utility(h0, pi0, spec.holdout[:1])
    assert res_ho["verification_cost"] > 0
    assert u3.TrackA.full_checkpoint_digest(h0, pi0) == pre_hash
    assert len(h0.verification_receipts.events) == 0 and not h0.obligations and not h0.active_query_ledger

    assert spec.promotion_pi_oracle is not None
    res_pi = u3.decision_calibration_utility(h0, pi0, spec.promotion_pi[0], calibration_oracle=spec.promotion_pi_oracle)
    assert res_pi["decision_cost"] > 0
    assert u3.TrackA.full_checkpoint_digest(h0, pi0) == pre_hash
    assert len(h0.verification_receipts.events) == 0 and not h0.obligations and not h0.active_query_ledger

    # Fail-closed guard if parent state is ever mutated during evaluation
    orig_step = PolicyGuidedRevisionEngine.hegel_step

    def _leaky_step(self: Any, th: GlobalTheoryState, obs: WorldObservation) -> Any:
        h0.verification_receipts.record("explain_obligation", evidence_id="illegal_parent_leak")
        return orig_step(self, th, obs)

    monkeypatch.setattr(PolicyGuidedRevisionEngine, "hegel_step", _leaky_step)
    with pytest.raises(u3.U3ProtocolError, match="P0-03 violation"):
        u3.panel_utility(h0, pi0, spec.holdout[:1])


@_needs_track_a
def test_p1_06_panel_utility_separates_abstention_and_engine_contract_error(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = u3.build_lineage("zero_token", 0, generations=1)
    h0 = u3.TrackA.new_state(spec.lineage_id, 0)
    pi0 = u3.TrackA.initial_policy()

    # 1. Pure scientific abstention (zero calibration data on unseen domain -> unexplained, zero engine errors)
    uncalibrated_task = replace(spec.holdout[0], calibration=())
    res_abs = u3.panel_utility(h0, pi0, [uncalibrated_task])
    assert res_abs["status"] == "ok"
    assert res_abs["scientific_abstention_count"] == 1
    assert res_abs["engine_error_count"] == 0 and res_abs["calibration_errors"] == []
    assert list(res_abs["task_classifications"].values()) == ["scientific_abstention"]
    assert res_abs["utility"] == 0.0

    # 2. Unexpected internal engine exception MUST NOT be masked as `scientific_abstention`!
    def _crashing_step(self: Any, th: GlobalTheoryState, obs: WorldObservation) -> Any:
        raise RuntimeError("simulated internal engine contract bug")

    monkeypatch.setattr(PolicyGuidedRevisionEngine, "hegel_step", _crashing_step)
    res_err = u3.panel_utility(h0, pi0, spec.holdout[:1], strict_engine_errors=False)
    assert res_err["status"] == "engine_contract_error"
    assert res_err["engine_error_count"] == 1
    assert res_err["scientific_abstention_count"] == 0
    assert len(res_err["calibration_errors"]) == 1 and res_err["calibration_errors"][0]["error_type"] == "RuntimeError"
    assert list(res_err["task_classifications"].values()) == ["engine_contract_error"]

    with pytest.raises(RuntimeError, match="simulated internal engine contract bug"):
        u3.panel_utility(h0, pi0, spec.holdout[:1], strict_engine_errors=True)


@_needs_track_a
def test_arm_write_permission_isolation_and_p0_01_non_rollback_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = u3.build_lineage("zero_token", 0, generations=2)
    pi0 = u3.TrackA.policy_digest(u3.TrackA.initial_policy())
    s00 = u3.run_arm_stream(spec, "00_Frozen")
    s10 = u3.run_arm_stream(spec, "10_StructureEvolution")
    s01 = u3.run_arm_stream(spec, "01_PolicyEvolution")

    # `00` and `01` keep frozen structure (`nodes == {}`, `concepts == {}`, `wormholes == {}`) AND retain ALL public evidence!
    for stream in (s00, s01):
        assert not stream["states"][0][0].obligations
        for g in range(1, spec.generations + 1):
            th_g, _ = stream["states"][g]
            assert not th_g.active_concept_index() and not th_g.nodes and not th_g.wormholes
            assert set(spec.explore_evidence_ids(g)) <= set(th_g.obligations.keys())

    assert all(u3.TrackA.policy_digest(pi) == pi0 for _, pi in (*s00["states"], *s10["states"]))
    assert all(not g["H"]["promoted"] for g in (*s00["gates"], *s01["gates"]))
    assert all(not g["pi"]["promoted"] for g in (*s00["gates"], *s10["gates"]))
    for generation in s01["gates"]:
        gate = generation["pi"]
        for side in ("candidate", "incumbent"):
            costs = list(gate[f"per_task_{side}"]["costs"].values())
            assert gate[f"queries_attempted_{side}"] == sum(t["query_attempts"] for t in costs)
            assert gate[f"queries_failed_{side}"] == gate[f"queries_attempted_{side}"] - gate[f"queries_{side}"]
            assert gate[f"query_rows_requested_{side}"] == sum(t["query_rows_requested"] for t in costs)
            assert gate[f"cost_{side}"] == sum(t["explain"] + t["candidate_eval"] + t["query_rows_requested"] for t in costs)

    # `P0-01` rejected-`H` active-query retention (`u3dev_02/11` `obs_07` counterexample):
    # Inject an active-query observation + ledger entry during explore and force `H` promotion to reject.
    spec_1g = u3.build_lineage("zero_token", 1, generations=1)
    orig_explore = u3.run_generation_explore

    def _explore_with_acquired_row(
        state: GlobalTheoryState,
        policy: LearnedRevisionPolicy,
        sp: u3.LineageSpec,
        gen: int,
        ctx: u3.StreamContext,
        arm: str,
        observations: Any = None,
        **kw: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        recs, cost = orig_explore(state, policy, sp, gen, ctx, arm, observations=observations, **kw)
        o_base = sp.explore[0][0]
        aq_obs = WorldObservation(
            evidence_id=f"{sp.lineage_id}_aq_gen0_00",
            step_index=o_base.step_index,
            domain=o_base.domain,
            feature_names=o_base.feature_names,
            x_rows=o_base.x_rows[:3],
            y_values=o_base.y_values[:3],
            tolerance=o_base.tolerance,
        )
        state.append_obligation(aq_obs)
        state.active_query_ledger["req_aq_gen0_00"] = {
            "request_id": "req_aq_gen0_00",
            "status": "succeeded",
            "generation_index": 0,
            "step_index": int(o_base.step_index),
            "evidence_id": o_base.evidence_id,
            "acquired_evidence_id": aq_obs.evidence_id,
            "rows_requested": 3,
        }
        return recs, cost

    monkeypatch.setattr(u3, "run_generation_explore", _explore_with_acquired_row)
    monkeypatch.setattr(u3, "PROMOTION_DELTA", 99.0)  # guarantee H candidate is rejected
    s_rej = u3.run_arm_stream(spec_1g, "11_UnifiedCoEvolution")
    assert s_rej["gates"][0]["H"]["promoted"] is False
    th_s1 = s_rej["states"][1][0]
    assert f"{spec_1g.lineage_id}_aq_gen0_00" in th_s1.obligations
    assert "req_aq_gen0_00" in th_s1.active_query_ledger
    assert not th_s1.nodes  # incumbent structure stayed empty while acquired evidence & query ledger survived!


@_needs_track_a
def test_p1_05_decision_time_features_promotion_pi_discrimination_and_funnel() -> None:
    spec = u3.build_lineage("zero_token", 0, generations=2)
    h0 = u3.TrackA.new_state(spec.lineage_id, 0)
    pi0 = u3.TrackA.initial_policy()

    # 1. Decision-time 37-D feature parity & winning-path `executed_concept_versions`
    h_run = h0.clone(purpose="isolated_branch")
    recs, _ = u3.run_generation_explore(h_run, pi0, spec, 0, u3.StreamContext(), "11_UnifiedCoEvolution")
    assert recs and recs[0]["decision_transitions"]
    dt0 = recs[0]["decision_transitions"][0]
    assert len(recs[0]["executed_feature_vector"]) == len(pi0.feature_names) == 37
    assert recs[0]["executed_feature_vector"] == [round(float(v), 6) for v in dt0["executed_feature_vector"]]
    # Post-ingest feature check: at step 0, `obs_00` is ALREADY ingested into `obligations`, so unresolved count/debt > 0!
    feat_map = dict(zip(pi0.feature_names, dt0["executed_feature_vector"]))
    assert feat_map.get("unresolved_obligation_ratio", 1.0) > 0.0
    assert recs[0]["used_concept_ids"] == sorted(dt0["executed_concept_versions"].keys())

    # 2. `promotion_pi` observable policy discrimination on FROZEN `H` (`h0`)
    assert spec.promotion_pi_oracle is not None
    # Construct a policy strongly preferring cheap local verification & high query threshold vs `pi0`
    pi_selective = LearnedRevisionPolicy.from_dict(pi0.to_dict())
    for fam in pi_selective.operator_families:
        is_local = fam in {"LocalRefit", "VerifyOrReuse", "Specialize"}
        d_tail = len(pi_selective.pass_weights[fam]) - 1
        pi_selective.pass_weights[fam] = [2.5 if is_local else -2.5] + [0.0] * d_tail
        pi_selective.advantage_weights[fam] = [1.5 if is_local else -1.5] + [0.0] * d_tail
        pi_selective.cost_weights[fam] = [0.1 if is_local else 3.0] + [0.0] * d_tail
    pi_selective.query_trigger_threshold = 50.0  # suppress expensive active query on narrow window
    pi_selective.weights_sha256 = pi_selective.compute_weights_sha256()
    pi0_eager = LearnedRevisionPolicy.from_dict(pi0.to_dict())
    pi0_eager.query_trigger_threshold = 0.01  # eagerly issue active query on underdetermination
    pi0_eager.weights_sha256 = pi0_eager.compute_weights_sha256()

    cal_eager = u3.decision_calibration_utility(h0, pi0_eager, spec.promotion_pi[0], calibration_oracle=spec.promotion_pi_oracle)
    cal_sel = u3.decision_calibration_utility(h0, pi_selective, spec.promotion_pi[0], calibration_oracle=spec.promotion_pi_oracle)
    assert (
        cal_eager["decision_cost"] != cal_sel["decision_cost"]
        or cal_eager["queries_issued"] != cal_sel["queries_issued"]
        or cal_eager["utility"] != cal_sel["utility"]
    )

    # 3. Opportunity funnel + matched bidirectional interventions (`do(pi_g)` and `do(H^+)`)
    swap = u3.matched_policy_swap_diagnostic(spec, h0, pi_selective, pi0_eager, generation_index=1)
    assert swap["classification"] in {
        "structure_or_evidence_and_utility_changed",
        "structure_or_evidence_changed",
        "action_changed_same_prediction",
        "cost_only_changed",
        "no_change",
    }
    h_with_c = h_run.clone(purpose="isolated_branch")
    if not h_with_c.active_concept_index():
        h_with_c.register_concept_node(ConceptContract(
            concept_id="c_test", version=1, input_roles=("__a0",), output_role="y",
            body_ir="(__a0 / (1.0 + p0 * __a0))", parameter_names=("p0",), parameter_values={"p0": 1.2},
            parameter_constraints={"p0": (0.01, 50.0)}, epistemic_status="active",
        ))
    do_h = u3.matched_structure_withdrawal_diagnostic(spec, h_with_c, pi0, generation_index=1, prior_trajectory=recs)
    assert do_h["applicable"] is True and "policy_updated_differently" in do_h


def test_u322_p1_18_and_p2_04_fixed_pi_prev_rediscovery_nested_panel_digest_funnel_and_cross_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scipy.stats import spearmanr

    _assert_fixed_pi_rediscovery(monkeypatch)
    spec = u3.build_lineage("dev_pilot", 0)
    # Fingerprints of every original calibration, probe, ID and tolerance at 860c15d21.
    for tasks, expected in (
        (spec.holdout, "5726328e976629d05e012266d41af1390659e463754013222ef5db946065fee0"),
        (sum(spec.promotion, []), "5fa185efc71f192804403efcad70983bdae4c31567119b4289a360e2526e8b26"),
        (sum(spec.promotion_pi, []), "eb727224c6e072169d3f42e0b5b82afc0917ae537393923c75ce65ef1a61aa34"),
    ):
        assert hashlib.sha256(json.dumps([asdict(t) for t in tasks], sort_keys=True).encode()).hexdigest() == expected
    for panel in ("promotion", "promotion_pi"):
        g0, g1, *rest = getattr(spec, panel)
        shifted = replace(spec, **{panel: [g0[:-1], [g0[-1], *g1], *rest]})
        assert u3.panel_protocol_digest([shifted]) != u3.panel_protocol_digest([spec])

    primary = {t.task_id: t for t in spec.holdout}
    assert [t.task_id for t in spec.secondary_cross_grid_holdout] == ["ho_c", "ho_d", "ho_e"]
    for t in spec.secondary_cross_grid_holdout:
        assert t.calibration == primary[t.task_id].calibration
        p = t.probes[0]
        assert p.domain == primary[t.task_id].domain and p.feature_names == primary[t.task_id].probes[0].feature_names
        u, v = zip(*p.x_rows)
        assert len(set(u)) == 4 and len(set(v)) == 5 and len(set(p.x_rows)) == len(p.y_values) == 20
        assert abs(spearmanr(u, v).statistic) < 1e-9
        assert spearmanr(*zip(*primary[t.task_id].probes[0].x_rows)).statistic == pytest.approx(1)
    th = u3.TrackA.new_state(spec.lineage_id, 0)
    pi = u3.TrackA.initial_policy()
    before = u3.TrackA.full_checkpoint_digest(th, pi)
    ev = u3.evaluate_stream(replace(spec, generations=1), {"states": [(th, pi), (th, pi)]})
    assert ev["Y_terminal"] == u3.panel_utility(th, pi, spec.holdout)["utility"]
    assert ev["secondary_cross_grid_utility"] == ev["secondary_cross_grid_details"]["utility"]
    assert set(ev["secondary_cross_grid_details"]["per_task_loss"]) == {t.probes[0].probe_id for t in spec.secondary_cross_grid_holdout}
    assert u3.TrackA.full_checkpoint_digest(th, pi) == before

    step = {"generation_index": 1, "evidence_id": "event", "eligible_actions": ["Reuse"],
            "chosen_action": "Reuse", "selected_meta_action": "VerifyOrReuse", "budget_before": {"remaining_active_queries": 1}}
    a = {"trajectory": [{**step, "policy_digest": "p0", "pre_state_digest": "A", "post_state_digest": "A"}]}
    b = {"trajectory": [{**step, "policy_digest": "p1", "pre_state_digest": "B", "post_state_digest": "B"}],
         "gates": [{"generation_index": g, "pi": {"promoted": True}} for g in range(2)]}
    funnel = u3.compute_opportunity_funnel(a, b)
    assert funnel["N1_nominal_opportunities"] == 1 and funnel["N1_actionable_opportunities"] == 0
    assert funnel["N2_policy_divergences"] == funnel["N3_evidence_or_structure_changes"] == 0
    assert funnel["pi_promotions_entering_next_gen"] == funnel["terminal_pi_promotion"] == 1
    b["trajectory"][0].update(initial_rmse=4, tolerance=0.1, candidate_scores={"only": 1})
    assert u3.compute_opportunity_funnel(a, b)["N1_actionable_opportunities"] == 0
    b["trajectory"][0].update(verifier_calls=1)
    funnel = u3.compute_opportunity_funnel(a, b)
    assert funnel["cost_only_divergences"] == 1 and funnel["N3_evidence_or_structure_changes"] == 0
    b["trajectory"][0].update(post_state_digest="C", candidate_scores={"x": 1, "y": 2})
    funnel = u3.compute_opportunity_funnel(a, b)
    assert funnel["N1_actionable_opportunities"] == funnel["N3_evidence_or_structure_changes"] == 1
    assert funnel["cost_only_divergences"] == 0
    a["trajectory"][0].update(chosen_action="Collapse", post_state_digest="D")
    b["trajectory"][0].update(chosen_action="Specialize")
    assert u3.compute_opportunity_funnel(a, b)["N3_evidence_or_structure_changes"] == 1


def test_u322_query_telemetry_counts_failed_and_successful_oracle_attempts_by_arm() -> None:
    spec = u3.build_lineage("zero_token", 2)
    obs = spec.explore[0][0]
    pi = u3.TrackA.initial_policy()
    pi.query_trigger_threshold = 0.10
    pi.weights_sha256 = pi.compute_weights_sha256()

    def failing_oracle(*args):
        raise ValueError("recorded exploratory oracle failure")

    rows = []
    for arm, oracle in (("01_PolicyEvolution", failing_oracle), ("11_UnifiedCoEvolution", spec.oracle)):
        th = u3.TrackA.new_state(spec.lineage_id, 0)
        recs, cost = u3.run_generation_explore(
            th, pi, replace(spec, oracle=oracle), 0, u3.StreamContext(), arm, observations=[obs],
        )
        counts = cost["query_telemetry"]
        assert recs[0]["decision_transitions"][0]["discriminating_query_available"] is True
        assert recs[0]["query_telemetry"] == counts == cost["query_telemetry_by_domain"][obs.domain]
        assert counts["selected"] == counts["attempted"] == len(th.active_query_ledger) == 1
        assert counts["succeeded"] == recs[0]["queries_used"] == int(oracle is spec.oracle)
        assert counts["failed"] == 1 - counts["succeeded"]
        assert 0 <= counts["winner_changed"] <= counts["discriminative"] <= counts["succeeded"]
        rows.append({"arm": arm, **u3._stream_telemetry({"costs": [cost]})})
    summary = u3._summary_telemetry(rows)
    assert summary["query_telemetry_by_arm"] == {r["arm"]: r["query_telemetry"] for r in rows}
    assert summary["proposer_request_audit"]["physical_uuids"] == 0


def test_u321c_p1_05_matched_state_divergence_stops_counting_after_pre_state_split() -> None:
    spec = u3.build_lineage("zero_token", 0, generations=3)
    stream = u3.run_arm_stream(spec, "01_PolicyEvolution")
    theory, evolved = stream["states"][2]
    swap = u3.matched_policy_swap_diagnostic(spec, theory, evolved, generation_index=2)
    assert swap["status"] == "completed"
    assert sum(
        a != b for a, b in zip(swap["selected_meta_actions_evolved"], swap["selected_meta_actions_baseline"])
    ) == 5
    # The third choice changes the theory. The last two choices start on different branches.
    assert swap["matched_state_policy_divergences"] == 3
    assert swap["post_divergence_branch_steps"] == 2

    control = u3.matched_policy_swap_diagnostic(spec, theory, evolved, evolved, generation_index=2)
    assert control["matched_state_policy_divergences"] == control["post_divergence_branch_steps"] == 0


@_needs_track_a
def test_p1_07_and_p1_08_mock_cli_live_counterfactuals_and_manifest_budgets(tmp_path: Path) -> None:
    # 1. `P1-08`: Manifest `budget_vector` hard call cap + soft Scope-1 v2 cap overshoot disclosure + hierarchical query caps
    eng = u3.make_engine(
        u3.TrackA.initial_policy(),
        oracle=None,
        external_proposer=None,
        concept_proposal_mode="open_dialectical",
        max_active_queries=2,
        max_active_queries_per_step=1,
        max_active_queries_per_generation=2,
        max_active_queries_per_lineage=5,
        active_query_points_per_call=4,
    )
    assert eng.engine.max_active_queries_per_step == 1
    assert eng.engine.max_active_queries_per_generation == 2
    assert eng.engine.max_active_queries_per_lineage == 5
    assert eng.engine.active_query_points_per_call == 4

    spec_b = u3.build_lineage("dev_pilot", 6, generations=1)
    tight_bv = {
        **u3.U3_BUDGET_VECTOR,
        "max_logical_calls_per_generation_stream": 1,
        "soft_scope1_v2_cap_per_generation_stream": 10.0,
    }
    b_dir = tmp_path / "tight_budget"
    b_dir.mkdir(parents=True, exist_ok=True)
    proto = {
        **u3.build_protocol_manifest(
            [spec_b], suite="dev_pilot", transport="mock", model="gpt-6.2-sol",
            reasoning_effort="high", workers=1, budget_vector=tight_bv,
        ),
        "run_nonce": "tight_budget_nonce",
    }
    ctx_b = u3.StreamContext(transport="mock", protocol=proto, out_dir=b_dir)
    h_b = u3.TrackA.new_state(spec_b.lineage_id, 0)
    _, cost_b = u3.run_generation_explore(h_b, u3.TrackA.initial_policy(), spec_b, 0, ctx_b, "11_UnifiedCoEvolution")
    # Gen 0 has 2 observations (`dom_0`, `dom_1`): call 1 runs & overshoots 10.0 soft cap; call 2 is blocked by hard cap=1!
    assert cost_b["call_ledger"]["call_count"] == 1
    assert cost_b["budget_exhaustion"] == "logical_calls"
    assert cost_b["soft_scope1_v2_overshoot"] is True and cost_b["soft_scope1_v2_overshoot_units"] > 0.0

    # 2. `P1-07`: `concept_withdrawal` preserves unrelated validated wormholes on a prior-generation (`g_intro < G - 1`) concept
    spec_w = u3.build_lineage("dev_pilot", 6, generations=2)
    ctx_w = u3.StreamContext(
        transport="mock",
        protocol={
            **u3.build_protocol_manifest(
                [spec_w], suite="dev_pilot", transport="mock", model="gpt-6.2-sol",
                reasoning_effort="high", workers=1, budget_vector=tight_bv,
            ),
            "run_nonce": "withdrawal_wormhole_nonce",
        },
        out_dir=b_dir,
    )
    h_prev = u3.TrackA.new_state(spec_w.lineage_id, 0)
    h_prev.register_concept_node(ConceptContract(
        concept_id="c_withdrawn", version=1, input_roles=("__a0",), output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))", parameter_names=("p0",), parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.01, 20.0)}, epistemic_status="active",
        introduced_generation=0,
    ))
    f0 = spec_w.explore[0][0].feature_names[0]
    f1 = spec_w.explore[0][1].feature_names[1]
    nd_a = TheoryNode(node_id="plain_a", layer_role="mechanism", domain="dom_0", claim="test_a", basis_terms=(f0,), weights=[1.0], epistemic_status="active")
    nd_b = TheoryNode(node_id="plain_b", layer_role="mechanism", domain="dom_1", claim="test_b", basis_terms=(f1,), weights=[1.0], epistemic_status="active")
    h_prev.upsert_node(nd_a)
    h_prev.upsert_node(nd_b)
    h_prev.wormholes["wh_unrelated"] = GeneralizedWormhole(
        wormhole_id="wh_unrelated",
        source_node_id="plain_a",
        target_node_id="plain_b",
        input_mapping={f0: f1},
        epistemic_status="validated",
        verification_receipt_ids=["m11v_1"],
        preservation_contract={"guarantees_valid": True, "requires_verification_receipt": True},
    )
    pi0 = u3.TrackA.initial_policy()
    fake_stream = {
        "states": [
            (h_prev.clone(purpose="isolated_branch"), pi0),
            (u3.TrackA.set_generation(h_prev.clone(purpose="isolated_branch"), 1), pi0),
            (u3.TrackA.set_generation(h_prev.clone(purpose="isolated_branch"), 2), pi0),
        ]
    }
    wd = u3.concept_withdrawal(spec_w, fake_stream, ctx=ctx_w)
    assert wd["applicable"] is True and wd["transport"] == "mock"
    assert wd["unrelated_wormholes_preserved_count"] == 1
    assert {"Y_full_prior", "Y_matched_projection", "Y_mechanical_withdrawal", "Y_fair_rediscovery"} <= set(wd)
    assert wd["terminal_pi_changed"] is False
    assert wd["Y_with_fixed_pi_prev"] == wd["Y_with_full_state"]

    # 3. `P1-07`: `run_cli_suite(..., run_diagnostics_subset=True)` runs live/mock counterfactuals with separated ledger
    cli_dir = tmp_path / "mock_diag_suite"
    s_cli = u3.run_cli_suite(
        out_dir=cli_dir,
        transport="mock",
        suite="dev_pilot",
        lineage_indices=[6],
        generations=2,
        workers=4,
        model="gpt-6.2-sol",
        reasoning_effort="high",
        resume=False,
        run_diagnostics_subset=True,
    )
    assert s_cli["status"] == "completed"
    assert s_cli["diagnostics_status"] == "completed"
    assert s_cli["cost"]["conservation"]["conserved"] is True
    assert s_cli["cost"]["conservation"]["primary_diagnostic_uuid_disjoint"] is True
    assert s_cli["diagnostics_cost"]["conservation"]["conserved"] is True
    assert s_cli["diagnostics"]["u3dev_06"]["one_shot"]["transport"] == "mock"
    assert s_cli["diagnostics"]["u3dev_06"]["matched_interventions"]["paid_llm_calls"] == 0
    os_calls = s_cli["diagnostics"]["u3dev_06"]["one_shot"]["call_ledger"]["call_count"]
    wd_calls = (s_cli["diagnostics"]["u3dev_06"]["withdrawal"].get("call_ledger") or {}).get("call_count", 0)
    assert os_calls > 0
    assert s_cli["diagnostics_cost"]["total"]["call_count"] == os_calls + wd_calls
    assert _sums_ok(cli_dir) >= 6


@_needs_track_a
def test_zero_token_smoke_counterfactuals_and_g5c(tmp_path: Path) -> None:
    out = tmp_path / "zt"
    s = u3.run_zero_token(out, n_lineages=1, generations=2, workers=8)
    assert s["live_llm_calls"] == 0 and s["track_a_status"]["ready"]
    assert s["factorial"]["primary_inference_valid"] is True
    assert set(s["factorial"]["arm_means"]) == set(u3.U3_ARMS)
    assert s["g5c_negative_control"]["byte_identical"] is True
    lid = s["factorial"]["lineages"][0]
    assert lid in s["one_shot"] and lid in s["withdrawal"] and lid in s["g5b_policy_divergence"]
    assert "opportunity_funnel" in s["g5b_policy_divergence"][lid]["01_vs_00"]
    assert lid in s["matched_interventions"]
    assert all(len(c) == 3 for c in s["curves"].values())
    assert _sums_ok(out) == 3


@_needs_track_a
def test_mock_32cli_conservation_and_fail_closed_resume(tmp_path: Path) -> None:
    out = tmp_path / "mock"
    kw = dict(out_dir=out, transport="mock", suite="zero_token", n_lineages=1, generations=2, workers=8, model="gpt-6.2-sol", reasoning_effort="high")
    s = u3.run_cli_suite(**kw, resume=False)
    assert s["status"] == "completed" and s["n_streams"] == 4
    assert s["cost"]["conservation"]["conserved"] is True
    tot = s["cost"]["total"]
    uni = s["cost"]["unified_uncached_total_prompt_plus_4O"]
    lit = s["cost"]["literal_uncached_plus_4O"]
    assert uni["total"] == tot["prompt_tokens"] + 4 * tot["completion_tokens"] == sum(uni["by_arm"].values())
    assert lit["total"] == tot["uncached_prompt_tokens"] + 4 * tot["completion_tokens"] == sum(lit["by_arm"].values())
    rec = [json.loads(line) for line in (out / "u3_cli_call_receipts.jsonl").read_text().splitlines()]
    assert rec and all(r["mode"] == "mock" for r in rec) and s["cost"]["total"]["call_count"] == len(rec)
    assert _sums_ok(out) >= 4
    with pytest.raises(u3.U3ProtocolError, match="append-only"):
        u3.run_cli_suite(**kw, resume=False)
    again = u3.run_cli_suite(**kw, resume=True)
    assert again["cost"]["total"]["call_count"] == s["cost"]["total"]["call_count"]
    assert again["factorial"] == s["factorial"]
    assert again["generated_at_utc"] == s["generated_at_utc"]
    assert _sums_ok(out) >= 4
    proto = out / "checkpoints" / "protocol.json"
    data = json.loads(proto.read_text())
    data["prompt_schema_digest"] = "0" * 64
    proto.write_text(json.dumps(data))
    with pytest.raises(u3.U3ProtocolError, match="mismatch"):
        u3.run_cli_suite(**kw, resume=True)


def test_u321c_p0_04_tampered_cached_terminal_score_rejected_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "mock"
    options = dict(out_dir=out, transport="mock", suite="zero_token", n_lineages=1, generations=1,
                   workers=8, model="gpt-6.2-sol", reasoning_effort="high")
    first = u3.run_cli_suite(**options, resume=False)
    assert first["status"] == "completed" and first["factorial"]["primary_inference_valid"]
    spec = u3.build_lineage("zero_token", 0, generations=1)
    arm = "11_UnifiedCoEvolution"
    path = out / "checkpoints" / f"{spec.lineage_id}__{arm}.json"
    saved = json.loads(path.read_bytes())
    original = saved["result_data"]
    receipts = (out / "u3_cli_call_receipts.jsonl").read_bytes()
    summary_file = out / "u3_cli_summary.json"
    summary_bytes = summary_file.read_bytes()
    monkeypatch.setattr(u3, "_cli_job", lambda *_: pytest.fail("a completed resume scheduled proposal work"))

    # Change only the two evaluation fields. Keep all original identity and digest headers.
    saved["result_data"] = {**original, "Y_terminal": 0.999999, "terminal_holdout_details": {}}
    path.write_text(json.dumps(saved), encoding="utf-8")
    # Layer 1 (`P0-09`): sealed resume catches the tamper via SHA256SUMS.txt first.
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(**options, resume=True)
    # Layer 2 (`P0-04`): unsealed mid-run resume (before SHA256SUMS.txt exists) still rejects forged Y_terminal.
    (out / "SHA256SUMS.txt").unlink()
    with pytest.raises(u3.U3ProtocolError, match="Y_terminal mismatch"):
        u3.run_cli_suite(**options, resume=True)
    assert summary_file.read_bytes() == summary_bytes

    def verified_row() -> dict[str, Any]:
        path.write_text(json.dumps(saved), encoding="utf-8")
        row = u3._load_verified_completed_stream_cache(path, out_dir=out, spec=spec, arm=arm, protocol=first["protocol"])
        assert row is not None
        return row

    for field, value in (
        ("holdout_curve", [0.999999] * len(original["holdout_curve"])),
        ("terminal_holdout_details", {}),
        ("terminal_holdout_details", {k: v for k, v in original["terminal_holdout_details"].items() if k != "engine_error_count"}),
        ("terminal_holdout_details", {**original["terminal_holdout_details"], "engine_error_count": 1}),
    ):
        saved["result_data"] = {**original, field: value}
        with pytest.raises(u3.U3ProtocolError, match=field):
            verified_row()
    saved["result_data"] = {**original, "Y_terminal": original["Y_terminal"] + 1e-10, "n_steps": -1}
    row = verified_row()
    assert row["Y_terminal"] == original["Y_terminal"] and row["n_steps"] == original["n_steps"]
    # The factorial collector also fails closed when presented with an incomplete terminal evaluation.
    for details in ({}, {"status": "ok"}, {"engine_error_count": 0}):
        cells, invalid = u3._collect_valid_factorial_cells([{**row, "terminal_holdout_details": details}], [spec.lineage_id])
        assert arm not in cells[spec.lineage_id] and len(invalid) == 1
    assert (out / "u3_cli_call_receipts.jsonl").read_bytes() == receipts


def test_g4_dev_pilot_monotonic_steps_and_mock_cli_completion(tmp_path: Path) -> None:
    """Regression: G=4 suites must assign strictly monotonic explore step_index (no step 9 > 7 future-leakage abort)."""
    for suite in ("zero_token", "dev_pilot", "confirmation"):
        spec = u3.build_lineage(suite, 0)
        steps = [int(o.step_index) for gen in spec.explore for o in gen]
        assert steps == list(range(len(steps)))
    out = tmp_path / "mock_dev_pilot_g4"
    s = u3.run_cli_suite(
        out_dir=out,
        transport="mock",
        suite="dev_pilot",
        n_lineages=1,
        generations=4,
        workers=4,
        model="gpt-6.2-sol",
        reasoning_effort="high",
        resume=False,
    )
    assert s["status"] == "completed"
    assert all(st["status"] == "completed" for st in s["streams"])
    assert s["cost"]["conservation"]["conserved"] is True


# ============================================================================
# 4. Stage U3.2.1b Offline Fault-Injection & Resume Closure Tests (Batch 005)
# ============================================================================


@_needs_track_a
def test_u321b_p0_04_crash_recovery_normalizer_result_cache_and_unknown_usage(tmp_path: Path) -> None:
    # 1. Exact Codex counterexample: 5 schema-valid live patches with group members at positions 1 and 5 (`idx=0, 4`)
    #    and `max_patches=4` -> BOTH normal path and crash-recovery path MUST return the exact same 3 singletons!
    def _mk_patch(claim: str, gid: str | None) -> dict[str, Any]:
        return {
            "operation": "Specialize",
            "target_node_ids": [],
            "domain": "dom_0",
            "proposed_expression": "A * x0",
            "linear_parameters": ["A"],
            "nonlinear_parameters": [],
            "parameter_constraints": [],
            "basis_terms": [],
            "proposed_guard": [{"field": "x0", "op": ">=", "value": -100.0}],
            "requested_dependencies": [],
            "feature_role_map": [],
            "claim": claim,
            "falsifiable_predictions": [{"regime": "ood", "expected_behavior": "bounded"}],
            "concept_spec": None,
            "compound_group_id": gid,
        }

    five_patches = [
        _mk_patch("grp_member_pos1", "grp_split"),
        _mk_patch("singleton_pos2", None),
        _mk_patch("singleton_pos3", None),
        _mk_patch("singleton_pos4", None),
        _mk_patch("grp_member_pos5", "grp_split"),
    ]
    base_sha = "b" * 64
    normal_valid, normal_rej = bridge.normalize_raw_patch_portfolio(
        five_patches, max_patches=4, base_theory_sha256=base_sha, default_domain="dom_0"
    )
    assert [p.claim for p in normal_valid] == ["singleton_pos2", "singleton_pos3", "singleton_pos4"]
    assert len(normal_rej) == 1

    ops = (*u3.r24._LIVE_BASE_OPS, "InventOperator")
    intent = {
        "intent_uuid": "intent_p004_split",
        "run_id": "run_p004",
        "arm": "FullHegel",
        "mode": "live",
        "model": "gpt-6.2-sol",
        "reasoning_effort": "high",
        "evidence_id": "u3dev_06_obs_00",
        "domain": "dom_0",
        "step_index": 0,
        "observation_digest": "c" * 64,
        "base_theory_sha256": base_sha,
        "call_seq": 1,
        "in_flight": 1,
        "sandbox_dir": "/tmp/fake_sbx",
    }
    raw_ev = {
        "call_uuid": "call_p004_uuid",
        "attempt_uuid": "att_p004_uuid",
        "attempt_index": 1,
        "evidence_id": "u3dev_06_obs_00",
        "base_theory_sha256": base_sha,
        "request_sha256": "d" * 64,
        "known_usage": {"input_tokens": 500, "cached_input_tokens": 100, "output_tokens": 80, "scope1_v2_cost_units": 730.0},
        "usage_known": True,
        "scope1_v2_cost_units": 730.0,
        "returncode": 0,
        "timed_out": False,
        "bwrap_kernel_isolated": True,
        "transport_error": "",
        "response_read_error": "",
        "response": json.dumps({"scientific_rationale": "five-patch portfolio", "patches": five_patches}),
    }
    for label, journal in (
        ("u3", u3.U3EpisodeJournal(tmp_path / "rec_u3", "ep_split", max_patches=4)),
        ("u2", u3.u2r.U2EpisodeJournal(tmp_path / "rec_u2", "ep_split", max_patches=4, generation_context=True)),
    ):
        journal.save_call(1, intent)
        journal.attempt_path(1, 1).write_text(json.dumps(raw_ev) + "\n", encoding="utf-8")
        with u3._generation_schema_for_recovery():
            recovered = journal.saved_calls(ops, True)
        assert len(recovered) == 1, label
        rec0 = recovered[0]
        assert rec0["status"] == "ok", label
        assert rec0["request_sha256"] == raw_ev["request_sha256"], label
        assert [p["claim"] for p in rec0["proposed_patches"]] == ["singleton_pos2", "singleton_pos3", "singleton_pos4"], label
        assert rec0["raw_patches_returned"] == 5 and rec0["valid_patches_parsed"] == 3 and rec0["rejected_patches_count"] == 1

    # 2. Swapped completed-result cache MUST fail closed even when generation chain S_0..S_G is valid!
    cache_dir = tmp_path / "swap_cache_run"
    kw = dict(
        out_dir=cache_dir, transport="mock", suite="zero_token", n_lineages=1, generations=1,
        workers=2, model="gpt-6.2-sol", reasoning_effort="high",
    )
    u3.run_cli_suite(**kw, resume=False)
    c00 = cache_dir / "checkpoints" / "u3z_00__00_Frozen.json"
    c11 = cache_dir / "checkpoints" / "u3z_00__11_UnifiedCoEvolution.json"
    orig_c11_bytes = c11.read_bytes()
    c11.write_bytes(c00.read_bytes())
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(**kw, resume=True)
    (cache_dir / "SHA256SUMS.txt").unlink()
    with pytest.raises(u3.U3ProtocolError, match="Swapped"):
        u3.run_cli_suite(**kw, resume=True)
    # Also reject tampered `final_checkpoint_sha256` inside an unswapped header
    tampered = json.loads(orig_c11_bytes)
    tampered["final_checkpoint_sha256"] = "f" * 64
    c11.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(u3.U3ProtocolError, match="checkpoint digest mismatch"):
        u3.run_cli_suite(**kw, resume=True)

    # 3. Interrupted attempt with unknown usage MUST fail closed (`paused_unknown_usage`), never silently completing!
    unk_dir = tmp_path / "unknown_usage_run"
    spec_u = u3.build_lineage("zero_token", 0, generations=1)
    proto_u = {
        **u3.build_protocol_manifest(
            [spec_u], suite="zero_token", transport="mock", model="gpt-6.2-sol", reasoning_effort="high", workers=1
        ),
        "run_nonce": "unk_nonce",
    }
    u3.write_json_checkpoint(unk_dir / "checkpoints" / "protocol.json", proto_u, allow_nan=False)
    j_unk = u3.U3EpisodeJournal(unk_dir, "u3z_00__11_UnifiedCoEvolution__g0", max_patches=4)
    j_unk.save_call(
        1,
        {
            **intent,
            "mode": "mock",
            "evidence_id": spec_u.explore[0][0].evidence_id,
            "observation_digest": spec_u.explore[0][0].observation_digest(),
        },
    )
    # Missing raw attempt receipt -> recovered as `status="interrupted"`, `usage_known=False`, `usage_unknown_attempt_count=1`
    s_unk = u3.run_cli_suite(
        out_dir=unk_dir, transport="mock", suite="zero_token", n_lineages=1, generations=1,
        workers=1, model="gpt-6.2-sol", reasoning_effort="high", resume=True,
    )
    st_11 = next(r for r in s_unk["streams"] if r["arm"] == "11_UnifiedCoEvolution")
    assert st_11["status"] == "paused_unknown_usage"
    assert s_unk["status"] == "paused_unknown_usage"
    assert s_unk["factorial"]["primary_inference_valid"] is False


@pytest.mark.parametrize(
    ("configured_cap", "first_success"),
    [(1, None), (None, None), (1, 1), (2, 2)],
    ids=["known-failure-one-call", "known-failure-default-cap", "success-at-cap", "successful-retry-at-cap"],
)
def test_u321c_p0_07_known_usage_cli_failure_at_budget_cap_stays_paused_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured_cap: int | None, first_success: int | None,
) -> None:
    # Inject at the CLI boundary to exercise exit-code classification, usage parsing and the durable journal.
    def offline_cli(proposer: Any, *, sandbox_dir: Path, stdin_payload: str) -> Any:
        success = first_success is not None and proposer._call_seq >= first_success
        return bridge._CliAttemptOutput(
            returncode=0 if success else 2,
            stdout=json.dumps({"type": "turn.completed", "usage": {"input_tokens": 12, "cached_input_tokens": 2, "output_tokens": 3}}),
            stderr="" if success else "injected CLI exit 2",
            response=json.dumps({"scientific_rationale": "offline", "patches": []}) if success else None,
            bwrap_kernel_isolated=True,
        )

    monkeypatch.setattr(bridge.IsolatedGPTTheoryProposer, "_invoke_codex_sandbox", offline_cli)
    budget = {"max_retries_per_call": 0}
    if configured_cap is not None:
        budget["max_logical_calls_per_generation_stream"] = configured_cap
    cap = u3.resolve_budget_vector(budget)["max_logical_calls_per_generation_stream"]
    kw = dict(
        out_dir=tmp_path, transport="live", suite="zero_token", n_lineages=1, generations=1,
        workers=8, worker_stagger_sec=0.0, model="gpt-6.2-sol", reasoning_effort="high", budget_vector=budget,
    )

    def assert_paused(summary: dict[str, Any]) -> None:
        assert summary["status"] == "paused_cli_failure"
        assert summary["factorial"]["primary_inference_valid"] is False
        assert all(row["status"] == "paused_cli_failure" for row in summary["streams"])
        assert not list((tmp_path / "checkpoints" / "generations").glob("*__S1.json"))

    summary = u3.run_cli_suite(**kw, resume=False)
    if first_success != 1:
        assert_paused(summary)
        # A replay can finish without invoking the proposer for the old step. It must still pause.
        spec = u3.build_lineage("zero_token", 0, generations=1)
        _, cost = u3.run_generation_explore(
            u3.TrackA.new_state(spec.lineage_id, 0), u3.TrackA.initial_policy(), spec, 0,
            u3.StreamContext(transport="live", protocol=summary["protocol"], out_dir=tmp_path),
            "11_UnifiedCoEvolution", observations=[],
        )
        assert cost["status"] == "paused_cli_failure"

    for _ in range(1, cap):
        summary = u3.run_cli_suite(**kw, resume=True)
        if first_success is None:
            assert_paused(summary)

    receipt_path = tmp_path / "u3_cli_call_receipts.jsonl"
    before_resume = receipt_path.read_bytes()
    calls = [json.loads(line) for line in before_resume.splitlines()]
    assert len(calls) == cap * len(u3.U3_ARMS)
    for call in calls:
        assert call["usage_known"] is True and call["usage_unknown_attempt_count"] == 0
        ok = first_success is not None and call["call_seq"] >= first_success
        assert call["status"] == ("ok" if ok else "cli_error")
        assert call["attempt_receipts"][-1]["returncode"] == (0 if ok else 2)

    resumed = u3.run_cli_suite(**kw, resume=True)
    assert receipt_path.read_bytes() == before_resume
    if first_success is None:
        assert_paused(resumed)
    else:
        assert summary["status"] == resumed["status"] == "completed"
        assert resumed["factorial"]["primary_inference_valid"] is True
        assert len(list((tmp_path / "checkpoints" / "generations").glob("*__S1.json"))) == len(u3.U3_ARMS)


@_needs_track_a
def test_u321b_p0_05_execution_error_never_masked_or_promoted_or_inferred(monkeypatch: pytest.MonkeyPatch) -> None:
    from hegel_machine.cognition.m11_contracts import EXECUTION_ERROR, PredictionResult

    spec = u3.build_lineage("zero_token", 0, generations=1)
    h0 = u3.TrackA.new_state(spec.lineage_id, 0)
    pi0 = u3.TrackA.initial_policy()

    # 1. `EXECUTION_ERROR` with EMPTY `explanation_path = []` MUST be classified as engine error in BOTH evaluators!
    def _fault_predict(
        self: GlobalTheoryState,
        domain: str,
        feature_names: Any,
        x_rows: Any,
        is_interventional: bool = False,
        intervened_var: str | None = None,
        *,
        allow_extrapolation: bool = True,
        _executed_node_ids: list[str | None] | None = None,
    ) -> PredictionResult:
        n = len(x_rows)
        return PredictionResult(
            np.full(n, np.nan), (False,) * n, (False,) * n, [], {}, EXECUTION_ERROR, "injected_empty_path_exec_error"
        )

    with monkeypatch.context() as mp:
        mp.setattr(GlobalTheoryState, "predict_rows_detailed", _fault_predict)
        pu = u3.panel_utility(h0, pi0, spec.promotion[0])
        assert pu["status"] == "engine_contract_error"
        assert pu["engine_error_count"] == sum(len(t.probes) for t in spec.promotion[0])
        assert pu["scientific_abstention_count"] == 0
        assert set(pu["task_classifications"].values()) == {"prediction_execution_error"}

        assert spec.promotion_pi_oracle is not None
        dcu = u3.decision_calibration_utility(h0, pi0, spec.promotion_pi[0], calibration_oracle=spec.promotion_pi_oracle)
        assert dcu["status"] == "engine_contract_error"
        assert dcu["engine_error_count"] == sum(len(t.probes) for t in spec.promotion_pi[0])
        assert dcu["scientific_abstention_count"] == 0
        assert dcu["calibration_errors"]

    # 2. Incumbent failure (`incumbent_engine_errors > 0`) MUST block BOTH `H` and `pi` promotion!
    with monkeypatch.context() as mp:
        pu_calls = {"n": 0}

        def _fake_panel_utility(th: Any, pol: Any, tasks: Any, **kwargs: Any) -> dict[str, Any]:
            pu_calls["n"] += 1
            # Odd call = candidate (ok, utility 0.75); even call = incumbent (engine error, utility 0.0)
            is_inc = (pu_calls["n"] % 2) == 0
            return {
                "status": "engine_contract_error" if is_inc else "ok",
                "utility": 0.0 if is_inc else 0.75,
                "per_task_loss": {},
                "task_classifications": {},
                "verification_cost": 4,
                "scientific_abstention_count": 0,
                "local_stale_edge_count": 0,
                "engine_error_count": 1 if is_inc else 0,
                "calibration_errors": [{"stage": "incumbent_fault"}] if is_inc else [],
            }

        dcu_calls = {"n": 0}

        def _fake_dcu(th: Any, pol: Any, tasks: Any, **kwargs: Any) -> dict[str, Any]:
            dcu_calls["n"] += 1
            is_inc = (dcu_calls["n"] % 2) == 0
            return {
                "status": "engine_contract_error" if is_inc else "ok",
                "utility": 0.0 if is_inc else 0.80,
                "per_task_loss": {},
                "task_classifications": {},
                "verification_cost": 2,
                "candidate_eval_cost": 2,
                "queries_issued": 0,
                "queries_attempted": 0,
                "queries_failed": 0,
                "query_rows_requested": 0,
                "decision_cost": 4 if not is_inc else 20,
                "per_task_decisions": {},
                "selected_meta_actions": [],
                "chosen_actions": [],
                "scientific_abstention_count": 0,
                "engine_error_count": 1 if is_inc else 0,
                "calibration_errors": [{"stage": "incumbent_pi_fault"}] if is_inc else [],
            }

        mp.setattr(u3, "panel_utility", _fake_panel_utility)
        mp.setattr(u3, "decision_calibration_utility", _fake_dcu)
        st_blocked = u3.run_arm_stream(spec, "11_UnifiedCoEvolution")
        g0 = st_blocked["gates"][0]
        assert g0["H"]["incumbent_engine_errors"] == 1 and g0["H"]["promoted"] is False
        assert g0["pi"]["incumbent_engine_errors"] == 1 and g0["pi"]["promoted"] is False

    # 3. Completed stream with terminal holdout `engine_error_count > 0` MUST be excluded from primary factorial inference!
    rows_fake = [
        {
            "lineage_id": "u3z_00",
            "arm": a,
            "status": "completed",
            "Y_terminal": 0.5,
            "terminal_holdout_details": {
                "status": "engine_contract_error" if a == "11_UnifiedCoEvolution" else "ok",
                "engine_error_count": 1 if a == "11_UnifiedCoEvolution" else 0,
            },
        }
        for a in u3.U3_ARMS
    ]
    y_cells, inv_streams = u3._collect_valid_factorial_cells(rows_fake, ["u3z_00"])
    assert len(inv_streams) == 1 and inv_streams[0]["arm"] == "11_UnifiedCoEvolution"
    assert "11_UnifiedCoEvolution" not in y_cells["u3z_00"]
    fi = u3.factorial_inference(y_cells, expected_lineages=["u3z_00"], invalid_terminal_streams=inv_streams)
    assert fi["primary_inference_valid"] is False
    assert fi["primary_interaction"]["status"] == "invalid_terminal_engine_error"
    assert fi["arm_means"]["11_UnifiedCoEvolution"] is None


def test_u321b_p0_06_uuid_deduplicated_scope1_v2_tenths_and_disjoint_partitions() -> None:
    # Exact Codex counterexample: 2 identical receipts with 1 UUID (`u=12, c=2, o=0 -> 122 tenths = 12.2 units`)
    rec = {
        "call_uuid": "dup-uuid-122",
        "prompt_tokens": 14,
        "cached_tokens": 2,
        "completion_tokens": 0,
        "wall_ms": 15.0,
        "usage_unknown_attempt_count": 0,
        "usage_known": True,
    }
    led = u3.u2r._u2_cost_ledger([rec, dict(rec)])
    assert led["call_count"] == 1
    assert led["scope1_v2_known_tenths"] == 122
    assert led["scope1_v2_known"] == 12.2
    assert led["scope1_v2_display"] == "12.2"

    # Conflicting token or usage payload under same `call_uuid` MUST raise ValueError
    with pytest.raises(ValueError, match="Conflicting usage vectors"):
        u3.u2r._u2_cost_ledger([rec, {**rec, "completion_tokens": 1}])
    with pytest.raises(ValueError, match="Conflicting usage vectors"):
        u3.u2r._u2_cost_ledger([rec, {**rec, "usage_known": False}])

    # `scope1_v2_known_tenths` is enforced in hierarchical conservation (double-counted 244 vs 122 MUST fail!)
    cons_ok = u3.cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=led,
        named_partition_ledgers={"single": [led]},
        context_label="p006_ok",
    )
    assert cons_ok["conserved"] is True
    assert cons_ok["reference_totals"]["scope1_v2_known_tenths"] == 122
    with pytest.raises(AssertionError, match="scope1_v2_known_tenths"):
        u3.cost_policy.assert_hierarchical_ledger_conservation(
            reference_arm_ledger={**led, "scope1_v2_known_tenths": 244},
            named_partition_ledgers={"single": [led]},
            context_label="p006_double_counted",
        )


def _assert_fixed_pi_rediscovery(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = u3.build_lineage("zero_token", 0, generations=2)
    prior = u3.TrackA.new_state(spec.lineage_id, 1)
    target = ConceptContract(
        concept_id="c_target", version=1, input_roles=("__a0",), body_ir="__a0 + 1",
        introduced_generation=0, epistemic_status="active",
    )
    prior.register_concept_node(target)
    terminal = u3.TrackA.set_generation(prior.clone(purpose="isolated_branch"), 2)
    pi_prev = u3.TrackA.initial_policy()
    pi_final = u3.TrackA.clone_policy(pi_prev)
    pi_final.query_trigger_threshold += 1.0
    pi_final.weights_sha256 = pi_final.compute_weights_sha256()
    obs = spec.explore[-1][0]

    def rediscover(th, policy, *args):
        assert u3.TrackA.policy_digest(policy) == u3.TrackA.policy_digest(pi_prev)
        th.register_concept_node(replace(target, concept_id="c_again", body_ir="__a0+1", introduced_generation=1))
        th.upsert_node(TheoryNode(
            node_id="rediscovered_law", domain=obs.domain, layer_role="mid_mechanism", claim="rediscovery",
            basis_terms=[f"c_again({obs.feature_names[0]})"], weights=[1.0], epistemic_status="active",
            metadata={"bound_concept_versions": {"c_again": 1}},
        ))
        th.append_observation(obs)
        th.explain_obligation(obs)
        return [], {"status": "completed", "call_ledger": {"call_count": 0}, "verification_cost": 0}

    def utility(th, policy, tasks, **kwargs):
        concepts = th.active_concept_index()
        if "c_target" in concepts:
            value = 0.9 if policy is pi_final else 0.6
        else:
            value = 0.4 if "c_again" in concepts else 0.0
        return {"status": "ok", "engine_error_count": 0, "utility": value}

    with monkeypatch.context() as mp:
        mp.setattr(u3, "run_generation_explore", rediscover)
        mp.setattr(u3, "panel_utility", utility)
        wd = u3.concept_withdrawal(spec, {"states": [(prior, pi_prev), (terminal, pi_final)]})
    assert wd["status"] == "completed"
    assert wd["rediscovery_policy_protocol"] == "fixed_pi_prev"
    assert wd["terminal_pi_changed"] is True
    assert wd["Y_with_full_state"] == 0.9 and wd["Y_with_fixed_pi_prev"] == 0.6
    assert wd["Y_fair_rediscovery"] == 0.4 and wd["delta_fair_rediscovery_fixed_pi_prev"] == 0.2
    assert wd["rediscovered_target_body_matched"] is True
    assert wd["rediscovered_execution_witness_count"] == 1


@_needs_track_a
def test_u322_p1_17_diagnostics_cache_binds_01_and_11_and_reuses_paid_calls_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = u3.build_lineage("zero_token", 0, generations=2)
    protocol = u3.build_protocol_manifest(
        [spec], suite="zero_token", transport="mock", model="gpt-6.2-sol", reasoning_effort="high", workers=1,
    )
    protocol["run_nonce"] = "u322_dual_stream"
    ctx = u3.StreamContext(transport="mock", protocol=protocol, out_dir=tmp_path)
    job = ("zero_token", 0, protocol, str(tmp_path), 2)
    assert u3.run_arm_stream(spec, "11_UnifiedCoEvolution", ctx)["status"] == "completed"
    partial = u3._cli_diagnostic_job(job)
    ckpt = tmp_path / "checkpoints" / "diagnostics" / f"{spec.lineage_id}__diagnostics.json"
    saved = json.loads(ckpt.read_text())
    assert partial["status"] == "incomplete_diagnostics" and partial["reason"] == "missing_completed_01_stream"
    assert saved["cache_schema"] == "u3_completed_diagnostics_cache_v3"
    assert saved["stream_01_final_checkpoint_sha256"] is None
    assert partial["one_shot"]["status"] == "completed" and partial["one_shot"]["call_ledger"]["call_count"] > 0
    assert partial["withdrawal"]["status"] == "completed" and partial["withdrawal"]["call_ledger"]["call_count"] > 0
    assert "do_pi_swap_01" not in partial["matched_interventions"]

    assert u3.run_arm_stream(spec, "01_PolicyEvolution", ctx)["status"] == "completed"

    def unexpected(*args, **kwargs):
        pytest.fail("Re-entered a previously completed diagnostic")

    monkeypatch.setattr(u3, "one_shot_batch", unexpected)
    monkeypatch.setattr(u3, "concept_withdrawal", unexpected)
    complete = u3._cli_diagnostic_job(job)
    assert complete["status"] == "completed" and complete["matched_interventions"]["paid_llm_calls"] == 0
    assert "do_pi_swap_01" in complete["matched_interventions"]
    assert complete["one_shot"] == partial["one_shot"] and complete["withdrawal"] == partial["withdrawal"]
    bound = json.loads(ckpt.read_text())
    for arm, field in (("11_UnifiedCoEvolution", "stream_11_final_checkpoint_sha256"),
                       ("01_PolicyEvolution", "stream_01_final_checkpoint_sha256")):
        assert bound[field] == u3.load_persisted_stream(tmp_path, spec, arm, ctx)["final_checkpoint_sha256"]
        ckpt.write_text(json.dumps({**bound, field: "swapped"}))
        with pytest.raises(u3.U3ProtocolError, match="diagnostic"):
            u3._cli_diagnostic_job(job)
    ckpt.write_text(json.dumps(bound))
    monkeypatch.setattr(u3, "_run_matched_interventions_on_stream", unexpected)
    assert u3._cli_diagnostic_job(job) == complete


@_needs_track_a
def test_u321b_p1_07_and_p1_05_diagnostics_budget_withdrawal_interventions_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. One-Shot Batch matches arm `11`'s cumulative proposal ceiling (`G * per_gen`) AND acquires 0 extra rows when `11` acquired none
    spec_g4 = u3.build_lineage("zero_token", 0, generations=3)
    sched_only = [o for gen in spec_g4.explore for o in gen]
    os_res = u3.one_shot_batch(spec_g4, actual_observations=sched_only)
    assert os_res["matched_proposal_max_logical_calls"] == 3 * int(u3.U3_BUDGET_VECTOR["max_logical_calls_per_generation_stream"])
    assert os_res["matched_soft_scope1_v2_cap"] == 3 * float(u3.U3_BUDGET_VECTOR["soft_scope1_v2_cap_per_generation_stream"])
    assert os_res["additional_active_query_cap"] == 0
    assert os_res["queries_used"] == 0

    # 2. Terminal-generation-only concept (`g_intro >= G - 1`) -> `concept_withdrawal` marks `applicable=False` cleanly
    spec_g2 = u3.build_lineage("zero_token", 0, generations=2)
    h_s0 = u3.TrackA.new_state(spec_g2.lineage_id, 0)
    h_s1 = u3.TrackA.new_state(spec_g2.lineage_id, 1)
    h_s2 = u3.TrackA.new_state(spec_g2.lineage_id, 2)
    h_s2.register_concept_node(ConceptContract(
        concept_id="c_term_only", version=1, input_roles=("__a0",), output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))", parameter_names=("p0",), parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.01, 20.0)}, epistemic_status="active",
        introduced_generation=1,  # G - 1 == 1 -> terminal generation only!
    ))
    pi0 = u3.TrackA.initial_policy()
    wd_term = u3.concept_withdrawal(spec_g2, {"states": [(h_s0, pi0), (h_s1, pi0), (h_s2, pi0)]})
    assert wd_term["applicable"] is False
    assert wd_term["reason"] == "terminal_generation_only_no_cross_gen_reuse"

    # 3. `run_diagnostics_subset` bound in resume manifest + paused diagnostic blocks overall `status="completed"` + UUID disjointness
    d_out = tmp_path / "diag_manifest_and_pause"
    kw = dict(
        out_dir=d_out, transport="mock", suite="zero_token", n_lineages=1, generations=2,
        workers=2, model="gpt-6.2-sol", reasoning_effort="high",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            u3,
            "_run_u3_diagnostics_pool",
            lambda jobs, workers, **kwargs: [{"lineage_id": "u3z_00", "status": "paused", "one_shot": {"status": "paused:net"}}],
        )
        s_paused = u3.run_cli_suite(**kw, resume=False, run_diagnostics_subset=True)
        assert s_paused["diagnostics_status"] == "paused"
        assert s_paused["status"] == "paused"

    # Flipping `run_diagnostics_subset` on `--resume` MUST fail scientific manifest check!
    with pytest.raises(u3.U3ProtocolError, match="run_diagnostics_subset"):
        u3.run_cli_suite(**kw, resume=True, run_diagnostics_subset=False)

    # Resuming with `run_diagnostics_subset=True` completes cleanly and populates matched interventions + funnel labels
    s_done = u3.run_cli_suite(**kw, resume=True, run_diagnostics_subset=True)
    assert s_done["status"] == "completed" and s_done["diagnostics_status"] == "completed"
    mi = s_done["diagnostics"]["u3z_00"]["matched_interventions"]
    assert mi["paid_llm_calls"] == 0 and "do_pi_swap" in mi and "do_H_withdrawal" in mi
    f11 = s_done["g5b_policy_divergence"]["u3z_00"]["11_vs_10"]["opportunity_funnel"]
    assert "unmatched_cross_arm_divergences" in f11 and f11["matched_state_policy_divergences"] is not None

    # Injecting a primary call_uuid into a diagnostic journal MUST fail sealed coverage AND primary/diagnostic UUID disjointness!
    prim_rec = json.loads((d_out / "u3_cli_call_receipts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    j_overlap = u3.U3EpisodeJournal(d_out, "diag__u3z_00__one_shot_batch__g0", max_patches=4)
    j_overlap.save_call(99, {**prim_rec, "call_seq": 99})
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(**kw, resume=True, run_diagnostics_subset=True)
    (d_out / "SHA256SUMS.txt").unlink()
    with pytest.raises(AssertionError, match="overlap"):
        u3.run_cli_suite(**kw, resume=True, run_diagnostics_subset=True)


@_needs_track_a
def test_u321b_p1_11_sealed_output_guard_and_sensitivity_fallback_provenance(tmp_path: Path) -> None:
    # 1. Both sealed evidence directories (including `u3_2_1_zero_token_closure_and_sensitivity_20261201`) are write-protected
    for sealed in (u3.DEFAULT_U3_ZERO_TOKEN_DIR, u3.SEALED_U3_2_PILOT_DIR):
        with pytest.raises(u3.U3ProtocolError, match="sealed evidence directory"):
            u3.assert_writable_output_dir(sealed, allow_cli_resume=False)
        with pytest.raises(u3.U3ProtocolError, match="sealed evidence directory"):
            u3.assert_writable_output_dir(sealed, allow_cli_resume=True)

    # 2. Any arbitrary directory already containing `SHA256SUMS.txt` is protected unless valid CLI `--resume`
    arb_sealed = tmp_path / "already_sealed_bundle"
    arb_sealed.mkdir(parents=True)
    (arb_sealed / "SHA256SUMS.txt").write_text("", encoding="utf-8")
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.assert_writable_output_dir(arb_sealed, allow_cli_resume=False)
    with pytest.raises(u3.U3ProtocolError, match="protocol.json"):
        u3.assert_writable_output_dir(arb_sealed, allow_cli_resume=True)

    # 3. Honest sensitivity fallback provenance: when `exact_anchor=None`, `Y_sealed_anchor_reproduced` MUST be `None`!
    sealed_row = {
        "lineage_id": "u3dev_00",
        "arm": "00_Frozen",
        "Y_terminal": 0.442621,
        "actions": [],
        "gates": [{"H": {"promoted": False}, "pi": {"promoted": False}} for _ in range(4)],
    }
    res = u3._sensitivity_stream_job((0, "00_Frozen", {}, sealed_row, None))
    assert res["Y_sealed"] == 0.442621
    assert res["Y_sealed_anchor_reproduced"] is None
    assert res["anchor_reproduced"] is False
    assert res["fallback_used"] is True


def test_u321d_p0_09_sealed_resume_rejects_tampered_diagnostic_and_journal(tmp_path: Path) -> None:
    """`P0-09`: Read-only sealed resume MUST verify `SHA256SUMS.txt` coverage & hashes before trusting diagnostics or journals."""
    out_dir = tmp_path / "u3_sealed_p0_09"
    s1 = u3.run_cli_suite(
        out_dir=out_dir,
        transport="mock",
        suite="zero_token",
        n_lineages=1,
        generations=1,
        workers=2,
        model="gpt-6.2-sol",
        reasoning_effort="high",
        resume=False,
        run_diagnostics_subset=True,
    )
    assert s1["status"] == "completed"
    assert (out_dir / "SHA256SUMS.txt").is_file()

    # Untampered read-only sealed resume succeeds cleanly
    s_ok = u3.run_cli_suite(
        out_dir=out_dir,
        transport="mock",
        suite="zero_token",
        n_lineages=1,
        generations=1,
        workers=2,
        model="gpt-6.2-sol",
        reasoning_effort="high",
        resume=True,
        run_diagnostics_subset=True,
    )
    assert s_ok["status"] == "completed"

    # 1. Tamper ONLY cached diagnostic one_shot score while keeping identity fields & original SHA256SUMS.txt intact -> REJECTED!
    diag_path = out_dir / "checkpoints" / "diagnostics" / "u3z_00__diagnostics.json"
    orig_diag_bytes = diag_path.read_bytes()
    tampered_diag = json.loads(orig_diag_bytes.decode("utf-8"))
    tampered_diag["result_data"]["one_shot"]["Y_terminal"] = 0.999999
    diag_path.write_text(json.dumps(tampered_diag, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(
            out_dir=out_dir,
            transport="mock",
            suite="zero_token",
            n_lineages=1,
            generations=1,
            workers=2,
            model="gpt-6.2-sol",
            reasoning_effort="high",
            resume=True,
            run_diagnostics_subset=True,
        )
    diag_path.write_bytes(orig_diag_bytes)

    # 2. Tamper a sealed call journal file -> REJECTED before cost-ledger aggregation!
    journal_files = sorted((out_dir / "checkpoints").rglob("c*.json"))
    assert journal_files
    j_path = journal_files[0]
    orig_j_bytes = j_path.read_bytes()
    tampered_j = json.loads(orig_j_bytes.decode("utf-8"))
    tampered_j["prompt_tokens"] = int(tampered_j.get("prompt_tokens", 0)) + 12345
    j_path.write_text(json.dumps(tampered_j, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(u3.U3ProtocolError, match="SHA256SUMS.txt"):
        u3.run_cli_suite(
            out_dir=out_dir,
            transport="mock",
            suite="zero_token",
            n_lineages=1,
            generations=1,
            workers=2,
            model="gpt-6.2-sol",
            reasoning_effort="high",
            resume=True,
            run_diagnostics_subset=True,
        )
    j_path.write_bytes(orig_j_bytes)

    # 3. `SHA256SUMS.txt` itself replaced by a valid symlink OR dangling symlink -> REJECTED across all sealed guards!
    sums_path = out_dir / "SHA256SUMS.txt"
    orig_sums_bytes = sums_path.read_bytes()
    ext_sums = tmp_path / "external_SHA256SUMS.txt"
    ext_sums.write_bytes(orig_sums_bytes)
    for link_target in (ext_sums, tmp_path / "nonexistent_SHA256SUMS.txt"):
        sums_path.unlink()
        sums_path.symlink_to(link_target)
        with pytest.raises(u3.U3ProtocolError, match="symlink"):
            u3._verify_sealed_sha256_manifest(out_dir)
        with pytest.raises(u3.U3ProtocolError, match="symlink"):
            u3.assert_writable_output_dir(out_dir, allow_cli_resume=True)
        with pytest.raises(u3.U3ProtocolError, match="symlink"):
            u3.run_cli_suite(
                out_dir=out_dir,
                transport="mock",
                suite="zero_token",
                n_lineages=1,
                generations=1,
                workers=2,
                model="gpt-6.2-sol",
                reasoning_effort="high",
                resume=True,
                run_diagnostics_subset=True,
            )
        with pytest.raises(u3.U3ProtocolError, match="symlink"):
            u3._cli_diagnostic_job(("zero_token", 0, s1["protocol"], str(out_dir), 1))
        # Also verify `_cli_diagnostic_job` rejects a symlink manifest even when generation checkpoints are absent!
        empty_sym_dir = tmp_path / f"empty_sym_{link_target.name}"
        empty_sym_dir.mkdir(exist_ok=True)
        empty_sums = empty_sym_dir / "SHA256SUMS.txt"
        if empty_sums.is_symlink() or empty_sums.exists():
            empty_sums.unlink()
        empty_sums.symlink_to(link_target)
        with pytest.raises(u3.U3ProtocolError, match="symlink"):
            u3._cli_diagnostic_job(("zero_token", 0, s1["protocol"], str(empty_sym_dir), 1))
    sums_path.unlink()
    sums_path.write_bytes(orig_sums_bytes)
