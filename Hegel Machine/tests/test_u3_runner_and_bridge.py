"""Stage U3 Track B tests (`test_u3_runner_and_bridge.py`).

1. Bridge: opt-in `generation_context` (schema `compound_group_id`, `u3_public_context_v5`, G1-G3 prompt) with byte-identical
   legacy / U2.4 behaviour, `compute_prompt_schema_digest`, sandbox isolation under the U3 canary set.
2. Lineages: disjoint `u3z / u3dev / u3conf` seed namespaces, strict 3-way split, oracle confinement, `G5-C` label mutation
   touches ONLY the sealed holdout panel, balanced Latin-square schedule, frozen manifest, sealed-output guard, paid gate.
3. Track-A-dependent (skipped only until the Track A U3 contract lands): 2x2 write-permission isolation, zero-token smoke
   (One-Shot, Withdrawal, G5-B, G5-C byte-identical), `mock_32cli` conservation + fail-closed resume.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition.m11_contracts import ConceptContract, TheoryPatch  # noqa: E402
from hegel_machine.cognition import m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition.m11_revision_blanket import ConflictDiagnosis  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402

import run_u3_recursive_coevolution as u3  # noqa: E402

_READY = u3.TrackA.status()["ready"]
_needs_track_a = pytest.mark.skipif(not _READY, reason="Waiting for Track A U3 core contract (G1-G5)")
_HINTS = ("saturat", "exp(", "sin(", "tanh(", "damp", "decay", "oscillat", "michaelis", "peak", "wave", "logistic")


def _sums_ok(out: Path) -> int:
    lines = (out / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest, rel
    return len(lines)


# ============================================================================
# 1. Bridge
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


def test_bridge_u3_mock_sandbox_isolation() -> None:
    th, obs = _u3_state_and_obs()
    seen: list[dict[str, Any]] = []

    def _mock(sb: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        disk = json.loads((sb / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sb / "patch_schema.json").read_text(encoding="utf-8"))
        seen.append({"schema": disk["schema_version"], "cg": "compound_group_id" in schema["properties"]["patches"]["items"]["required"]})
        return {"patches": [], "usage": {"prompt_tokens": 5, "cached_tokens": 0, "completion_tokens": 1}}

    prop = bridge.IsolatedGPTTheoryProposer(arm="FullHegel", allow_concept_invention=True, mode="mock", mock_response_fn=_mock,
                                           canary_forbidden_strings=u3.U3_CANARY_FORBIDDEN_STRINGS, generation_context=True)
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    assert prop(th, obs, diag, None) == [] and prop.call_receipts[-1].status == "ok"
    assert seen == [{"schema": "u3_public_context_v5", "cg": True}]
    assert prop.dialectical_context and prop.replay_callback_id.endswith(":u3_generation_context=1")
    assert prop.timeout_seconds == 600.0


# ============================================================================
# 2. Lineages, splits, schedule, manifest, guards
# ============================================================================


def test_lineage_namespaces_disjoint_and_deterministic() -> None:
    seen: dict[str, set[str]] = {}
    for suite, cfg in u3.U3_SUITES.items():
        specs = u3.build_suite(suite)
        assert [s.lineage_id for s in specs] == [f"{cfg['prefix']}_{i:02d}" for i in range(cfg["n_lineages"])]
        assert all(s.generations == cfg["generations"] and len(s.explore) == len(s.promotion) == s.generations for s in specs)
        seen[suite] = {d for s in specs for v in u3.lineage_digests(s).values() for d in v}
    assert u3.lineage_digests(u3.build_lineage("dev_pilot", 3)) == u3.lineage_digests(u3.build_lineage("dev_pilot", 3))
    suites = list(seen)
    for i, a in enumerate(suites):
        for b in suites[i + 1:]:
            assert not seen[a] & seen[b], (a, b)
    seeds = {(s, i): u3.U3_SUITES[s]["base_seed"] + 97 * i for s in u3.U3_SUITES for i in range(u3.U3_SUITES[s]["n_lineages"])}
    assert len(set(seeds.values())) == len(seeds)


def test_three_way_split_oracle_confinement_and_g5c_mutation_scope() -> None:
    spec = u3.build_lineage("confirmation", 7)
    u3.assert_lineage_neutral_and_split(spec)
    for t in (*[t for tr in spec.promotion for t in tr], *spec.holdout):
        with pytest.raises(KeyError):
            spec.oracle(t.domain, t.calibration[0].feature_names, [t.calibration[0].x_rows[0]])
    mutated = u3.mutate_holdout_labels(spec)
    a, b = u3.lineage_digests(spec), u3.lineage_digests(mutated)
    assert a["explore"] == b["explore"] and a["promotion"] == b["promotion"] and a["holdout"] != b["holdout"]
    bad = u3.build_lineage("zero_token", 1)
    bad.holdout[0] = bad.holdout[0].__class__(task_id="x", kind="first", domain=bad.explore[0][0].domain,
                                              calibration=bad.holdout[0].calibration, probes=bad.holdout[0].probes)
    leak = bad.holdout[0].calibration[0].__class__(**{**bad.holdout[0].calibration[0].to_dict(), "domain": bad.explore[0][0].domain})
    bad.holdout[0] = bad.holdout[0].__class__(task_id="x", kind="first", domain=leak.domain, calibration=(leak,), probes=bad.holdout[0].probes)
    with pytest.raises(u3.U3ProtocolError):
        u3.assert_lineage_neutral_and_split(bad)


def test_balanced_schedule_manifest_and_guards(tmp_path: Path) -> None:
    lids = [f"L{i}" for i in range(4)]
    sched = u3.balanced_arm_schedule(lids)
    assert sorted(sched) == sorted((lid, a) for lid in lids for a in u3.U3_ARMS)
    for block in range(len(u3.U3_ARMS)):
        assert sorted(a for _, a in sched[block * 4:(block + 1) * 4]) == sorted(u3.U3_ARMS)
    specs = u3.build_suite("zero_token", 2)
    man = u3.build_protocol_manifest(specs, suite="zero_token", transport="zero_token", model="none", reasoning_effort="none", workers=4)
    assert set(u3.SCIENTIFIC_MANIFEST_KEYS) <= set(man)
    assert man["prompt_schema_digest"] == bridge.compute_prompt_schema_digest(allow_concept_invention=True, dialectical_context=True, generation_context=True)
    assert man["parameter_gauge_version"] == "u3_ref_gauge_v1" and man["timeout_seconds"] == 600.0
    assert man["panel_protocol_digest"] == u3.panel_protocol_digest(u3.build_suite("zero_token", 2))
    with pytest.raises(u3.U3ProtocolError):
        u3.assert_writable_output_dir(_REPO_ROOT / "docs" / "evidence" / "u2_4_zero_token_and_forensic_20261130")
    u3.assert_writable_output_dir(tmp_path / "ok")
    with pytest.raises(SystemExit, match="allow-paid-live"):
        u3.main(["--mode", "live_32cli", "--suite", "dev_pilot", "--output-dir", str(tmp_path / "live")])
    assert not (tmp_path / "live").exists()
    parsed = u3.parse_args(["--mode", "zero_token", "--generations", "2", "--workers", "32"])
    assert parsed.generations == 2 and parsed.workers == 32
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
    # 9 lineages x 4 arms = 36 total streams; 4 pre-completed -> 32 pending streams -> max_workers MUST be 32 (> 16!)
    jobs = [
        ("confirmation", i, arm, {}, str(tmp_path), None)
        for i in range(9)
        for arm in u3.U3_ARMS
    ]
    for i in range(1):
        for arm in u3.U3_ARMS:
            lid = f"u3conf_{i:02d}"
            (ckpt_dir / f"{lid}__{arm}.json").write_text(
                json.dumps({"status": "completed", "result_data": {"lineage_id": lid, "arm": arm, "status": "completed", "from_pool": False}}),
                encoding="utf-8",
            )

    rows = u3._run_u3_dynamic_cli_pool(jobs, workers=32)
    assert len(rows) == 36
    assert captured_workers == [32]
    assert captured_workers[0] > 16
    assert len(executed_keys) == 32
    assert all(not k.startswith("u3conf_00__") for k in executed_keys)
    assert sum(1 for r in rows if not r["from_pool"]) == 4


def test_factorial_inference_estimand() -> None:
    y = {"a": {"00_Frozen": 0.1, "10_StructureEvolution": 0.5, "01_PolicyEvolution": 0.2, "11_UnifiedCoEvolution": 0.9},
         "b": {"00_Frozen": 0.2, "10_StructureEvolution": 0.4, "01_PolicyEvolution": 0.2, "11_UnifiedCoEvolution": 0.6}}
    fi = u3.factorial_inference(y)
    assert fi["primary_interaction"]["per_lineage"] == [0.3, 0.2]
    assert fi["primary_interaction"]["mean"] == pytest.approx(0.25)
    assert fi["secondary"]["11_minus_00"]["per_lineage"] == [0.8, 0.4]


# ============================================================================
# 3. Track-A-dependent
# ============================================================================


@_needs_track_a
def test_arm_write_permission_isolation() -> None:
    spec = u3.build_lineage("zero_token", 0, generations=2)
    pi0 = u3.TrackA.policy_digest(u3.TrackA.initial_policy())
    s00 = u3.run_arm_stream(spec, "00_Frozen")
    s10 = u3.run_arm_stream(spec, "10_StructureEvolution")
    s01 = u3.run_arm_stream(spec, "01_PolicyEvolution")
    assert all(not th.active_concept_index() and not th.obligations for th, _ in s00["states"])
    assert all(u3.TrackA.policy_digest(pi) == pi0 for _, pi in (*s00["states"], *s10["states"]))
    assert all(not th.active_concept_index() and not th.obligations for th, _ in s01["states"])
    assert all(not g["H"]["promoted"] for g in (*s00["gates"], *s01["gates"]))
    assert all(not g["pi"]["promoted"] for g in (*s00["gates"], *s10["gates"]))


@_needs_track_a
def test_zero_token_smoke_counterfactuals_and_g5c(tmp_path: Path) -> None:
    out = tmp_path / "zt"
    s = u3.run_zero_token(out, n_lineages=1, generations=2, workers=8)
    assert s["live_llm_calls"] == 0 and s["track_a_status"]["ready"]
    assert set(s["factorial"]["arm_means"]) == set(u3.U3_ARMS)
    assert s["g5c_negative_control"]["byte_identical"] is True
    lid = s["factorial"]["lineages"][0]
    assert lid in s["one_shot"] and lid in s["withdrawal"] and lid in s["g5b_policy_divergence"]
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
    proto = out / "checkpoints" / "protocol.json"
    data = json.loads(proto.read_text())
    data["prompt_schema_digest"] = "0" * 64
    proto.write_text(json.dumps(data))
    with pytest.raises(u3.U3ProtocolError, match="mismatch"):
        u3.run_cli_suite(**kw, resume=True)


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

