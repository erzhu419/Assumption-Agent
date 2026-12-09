"""
Zero-Call Scripted Parity & Security Boundary Tests for the Clock 5–12 Six-Arm Paid Runner.

Strictly executes ZERO real/paid Codex CLI calls (`ScriptedMockLLMClient` + `unittest.mock.patch` for
subprocess inspection). Exercises all 6 paid arms on a real Source Pilot-10 BioModel, plus all security,
parsimony, modifier-ablation, hard-T- post-polish lock/abstention, modifier-mismatch audit, and
Pilot-10 -> Remaining-25 expansion gate invariants.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any
from unittest.mock import patch

import libsbml
import numpy as np
import pytest

from hegel_v2_scigym.datasets import iter_source_instances
from hegel_v2_scigym.llm_interface import (
    PINNED_CODEX_ACCOUNT,
    CodexCLIZl701465Client,
    ScriptedMockLLMClient,
    extract_first_json_object,
    truncate_prompt_uniformly,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    MODIFIER_PARSIMONY_INSTRUCTION,
    PAID_SIX_ARMS,
    ControllerSafeBrokerProxy,
    audit_modifier_mismatch,
    compare_modifier_ablation,
    compute_species_medians,
    evaluate_pilot10_expansion_gates,
    fit_and_evaluate_candidate_bundle,
    run_paid_six_arm_episode,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_frozen_pilot_split_v1,
    generate_fresh_hidden_panel,
    score_locked_submission,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.run_clock5_12_pilot10 import _deterministic_parity_responder, run_pipeline
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    parse_sbml_structure,
    parse_sedml_uniform_timecourse,
)
from hegel_v2_scigym.tplus_transport import (
    build_weak_integral_and_deriv_targets,
    compile_typed_reactions_to_sbml,
    export_recipient_bank,
    extract_donor_bank_zero_llm,
)


@pytest.fixture(scope="module")
def pilot_fixture() -> dict[str, Any]:
    """Loads one real Source Pilot-10 BioModel and its out-of-family Option-A exported donor bank (0 LLM calls)."""
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)

    # Pick a Fold A Pilot-10 model with >= 2 pure reaction species and its cross-fold Fold B donor bank
    chosen_mid = None
    for mid in split["fold_a_5"]:
        pxml = by_id[mid]["partial_xml_path"].read_text(encoding="utf-8")
        info = parse_sbml_structure(pxml)
        if len(info["pure_reaction_species"]) >= 2:
            chosen_mid = mid
            break
    assert chosen_mid is not None

    bank_b = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_b_5"]], split["model_to_family"])
    fam = split["model_to_family"][chosen_mid]
    exported_bank = export_recipient_bank(bank_b, recipient_family=fam)

    inst = by_id[chosen_mid]
    return {
        "model_id": chosen_mid,
        "family_id": fam,
        "truth_xml": inst["truth_xml_path"].read_text(encoding="utf-8"),
        "partial_xml": inst["partial_xml_path"].read_text(encoding="utf-8"),
        "sedml": parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8")),
        "exported_bank": exported_bank,
        "split": split,
    }


def _make_simple_synthetic_chain_sbml(
    with_reactions: list[dict[str, Any]],
    ics: tuple[tuple[str, float], ...] = (("S1", 2.0), ("S2", 0.2), ("S3", 0.1)),
) -> str:
    """Builds a valid 3-species (`S1`, `S2`, `S3`) constant-compartment SBML L3V1 model for unit tests."""
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId("syn_chain")
    c = m.createCompartment()
    c.setId("cell")
    c.setConstant(True)
    c.setSize(1.0)
    for sid, ic in ics:
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("cell")
        sp.setInitialConcentration(ic)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    base_xml = libsbml.writeSBMLToString(doc)
    if not with_reactions:
        return base_xml
    full_xml, _ = compile_typed_reactions_to_sbml(base_xml, with_reactions)
    return full_xml


# ---------------------------------------------------------------------------
# 1. Sandbox, `zl701465` Pinning, Truncation & Malformed-JSON Tests (`llm_interface.py`)
# ---------------------------------------------------------------------------

def test_codex_cli_zl701465_sandbox_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies `CodexCLIZl701465Client` sets `CODEX_ROUTER_ACCOUNT=zl701465`, disables plugins,
    executes inside an empty temporary directory outside the repo, cleans up after return,
    and fails closed on non-`zl701465` account settings (ZERO real subprocess calls).
    """
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")
    captured_calls: list[dict[str, Any]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        cwd = Path(kwargs["cwd"])
        env = kwargs["env"]
        assert cwd.exists() and cwd.is_dir()
        assert cwd.name.startswith("hegel_v2_llm_sandbox_")
        # Sandbox cwd must be completely empty (zero repo files, zero truth.xml, zero output file inside cwd!)
        assert list(cwd.iterdir()) == []
        worktree_root = Path(__file__).resolve().parents[2]
        assert not str(cwd.resolve()).startswith(str(worktree_root.resolve()))

        out_idx = cmd.index("-o")
        out_file = Path(cmd[out_idx + 1])
        out_file.write_text('```json\n{"selected_candidate_id": "C0"}\n```', encoding="utf-8")

        captured_calls.append({"cmd": list(cmd), "cwd": cwd, "env": dict(env), "input": kwargs["input"]})
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr="[codex-router] routed to zl701465 (zl701465@example.com) | force_alias\n",
        )

    client = CodexCLIZl701465Client(model="gpt-6.2-sol", effort="medium", max_input_chars=1000)
    oversized_prompt = "HEADER_" + ("A" * 1500) + "_TAIL"

    with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_fake_subprocess_run):
        res = client.call(oversized_prompt, slot_meta={"model_id": "M0", "arm": "Hegel_v2_Full", "slot": 3})

    assert res["parse_ok"] is True
    assert res["parsed_json"] == {"selected_candidate_id": "C0"}
    assert res["account"] == PINNED_CODEX_ACCOUNT
    assert res["input_chars"] == 1000
    assert len(captured_calls) == 1

    cap = captured_calls[0]
    assert cap["env"]["CODEX_ROUTER_ACCOUNT"] == "zl701465"
    assert cap["env"]["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] == "0"
    assert "CODEX_ROUTER_DISABLED" not in cap["env"]
    cmd = cap["cmd"]
    assert "exec" in cmd
    assert "-s" in cmd and cmd[cmd.index("-s") + 1] == "read-only"
    assert "--ephemeral" in cmd
    assert "--skip-git-repo-check" in cmd
    assert "features.plugins=false" in cmd
    assert "features.remote_plugin=false" in cmd
    assert "-m" in cmd and cmd[cmd.index("-m") + 1] == "gpt-6.2-sol"
    assert "model_reasoning_effort=medium" in cmd
    # Sandbox directory must be deleted immediately in `finally:`!
    assert not cap["cwd"].exists()

    # Fail-closed if caller environment tries to switch account away from `zl701465`
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "other_account")
    with pytest.raises(RuntimeError, match="zl701465"):
        CodexCLIZl701465Client()


def test_codex_cli_malformed_json_no_retry_and_transient_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies malformed JSON consumes its slot with 0 retries, while transient 429 retries and trips circuit breaker."""
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")
    call_count = 0

    def _malformed_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        nonlocal call_count
        call_count += 1
        out_file = Path(cmd[cmd.index("-o") + 1])
        out_file.write_text("THIS IS NOT VALID JSON { broken", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    client = CodexCLIZl701465Client(max_transport_retries=2, sleep_fn=lambda _: None)
    with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_malformed_run):
        res = client.call("prompt", slot_meta={"slot": 0})
    assert call_count == 1, "Malformed JSON MUST NOT trigger any extra repair/retry subprocess call!"
    assert res["parse_ok"] is False
    assert res["error"] == "malformed_json_output"

    # Transient 429 retries up to `max_transport_retries` and increments circuit breaker
    t_calls = 0

    def _rate_limited_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        nonlocal t_calls
        t_calls += 1
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="HTTP 429 Too Many Requests")

    cb_client = CodexCLIZl701465Client(
        max_transport_retries=1,
        circuit_breaker_threshold=2,
        sleep_fn=lambda _: None,
    )
    with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_rate_limited_run):
        r1 = cb_client.call("p1", {"slot": 0})
        r2 = cb_client.call("p2", {"slot": 1})
        r3 = cb_client.call("p3", {"slot": 2})  # Circuit breaker open -> 0 subprocess calls!

    assert r1["parse_ok"] is False and "429" in (r1["error"] or "")
    assert r2["parse_ok"] is False
    assert t_calls == 4  # 2 attempts for r1 + 2 attempts for r2 + 0 attempts for r3
    assert "circuit_breaker_open" in (r3["error"] or "")


def test_json_extraction_and_uniform_truncation() -> None:
    assert extract_first_json_object('prose before ```json\n{"a": 1}\n``` after') == {"a": 1}
    assert extract_first_json_object('noise {"x": [1, 2]} trailing') == {"x": [1, 2]}
    assert extract_first_json_object("not json at all") is None
    trunc = truncate_prompt_uniformly("START_" + ("X" * 500) + "_END", max_input_chars=120)
    assert len(trunc) == 120
    assert trunc.startswith("START_") and trunc.endswith("_END")


# ---------------------------------------------------------------------------
# 2. All-6-Arm Scripted Parity Test on Real Source Pilot-10 BioModel
# ---------------------------------------------------------------------------

def test_all_six_paid_arms_zero_call_parity_on_pilot10_biomodel(pilot_fixture: dict[str, Any]) -> None:
    """
    Runs ALL 6 paid arms through 4 slots + 2 probe requests + write-once lock on a real Pilot-10 BioModel
    with `ScriptedMockLLMClient` (0 paid calls), verifying:
      - Exact 4 LLM calls/arm & exact `B_pert = 2`
      - Verbatim modifier-parsimony prompt present identically in all 6 arms across all 24 prompts
      - `Static_Indexed_Union` freezes & hashes its candidate universe before Probe 1 and rejects post-freeze expansion
      - `Hegel_v2_NoTminus` receives ZERO witness/certificate fields
      - `Hegel_v2_NoTplus_NoActive` receives ZERO donor cards and uses 2 precommitted fixed probes
      - `ControllerSafeBrokerProxy` conceals `_truth_xml` and enforces write-once locking
    """
    mid = pilot_fixture["model_id"]
    t_xml = pilot_fixture["truth_xml"]
    p_xml = pilot_fixture["partial_xml"]
    sedml = pilot_fixture["sedml"]
    exp_bank = pilot_fixture["exported_bank"]

    prompts_by_arm: dict[str, list[str]] = {}
    outputs_by_arm: dict[str, dict[str, Any]] = {}

    for arm in PAID_SIX_ARMS:
        def _responder(prompt: str, slot_meta: dict[str, Any], _arm: str = arm) -> dict[str, Any]:
            resp = _deterministic_parity_responder(prompt, slot_meta)
            # On Static_Indexed_Union slot 1, intentionally attempt an out-of-index 2-reactant proposal to verify rejection!
            if _arm == "Static_Indexed_Union" and int(slot_meta["slot"]) == 1:
                info_p = parse_sbml_structure(p_xml)
                f_sp = info_p["pure_reaction_species"]
                if len(f_sp) >= 2:
                    resp["candidate_bundles"] = [{
                        "label": "illegal_post_freeze_expansion",
                        "reactions": [{
                            "reactants": [f_sp[0], f_sp[1]],
                            "products": [],
                            "modifiers": [],
                            "kinetic_kind": "mm",
                            "km_mult": 7.777,
                        }],
                    }]
            return resp

        mock_llm = ScriptedMockLLMClient(_responder)
        raw_broker = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=2))
        safe_proxy = ControllerSafeBrokerProxy(raw_broker)
        assert not hasattr(safe_proxy, "_truth_xml")
        assert not hasattr(safe_proxy, "truth_xml")

        ep_out = run_paid_six_arm_episode(
            arm,
            safe_proxy,
            mock_llm,
            model_id=mid,
            exported_donor_bank=exp_bank,
        )
        outputs_by_arm[arm] = ep_out
        prompts_by_arm[arm] = [c["prompt"] for c in mock_llm.calls]

        # Exact 4 LLM calls and exact B_pert = 2
        assert len(mock_llm.calls) == 4, f"{arm} made {len(mock_llm.calls)} calls instead of 4"
        assert ep_out["diagnostics"]["llm_calls_used"] == 4
        assert ep_out["budget"]["perts_used"] == 2
        assert len(ep_out["probe_log"]) == 2

        # Write-once lock check: calling lock_submission again MUST raise RuntimeError
        assert safe_proxy.locked is True
        with pytest.raises(RuntimeError):
            safe_proxy.lock_submission(p_xml)

        if not ep_out["abstained"]:
            assert ep_out["pred_xml"] is not None
            ok_v, reason = validate_candidate_against_scaffold(p_xml, ep_out["pred_xml"], reject_inert=True)
            assert ok_v, f"{arm} locked invalid XML: {reason}"

        # Verbatim modifier-parsimony instruction in ALL 4 slot prompts of EVERY arm
        for s_idx, pr_txt in enumerate(prompts_by_arm[arm]):
            assert MODIFIER_PARSIMONY_INSTRUCTION in pr_txt, f"Missing verbatim parsimony prompt in {arm} slot {s_idx}"

    # Arm-specific information boundary assertions:
    # 1. Static_Indexed_Union froze & hashed before Probe 1 and rejected post-freeze expansion
    st_diag = outputs_by_arm["Static_Indexed_Union"]["diagnostics"]
    assert st_diag["static_index_frozen_before_probe1"] is True
    assert st_diag["static_index_perts_used_at_freeze"] == 0
    assert isinstance(st_diag["static_index_sha256"], str) and len(st_diag["static_index_sha256"]) == 64
    assert "rejected_outside_frozen_static_index" in prompts_by_arm["Static_Indexed_Union"][2]

    # 2. Hegel_v2_NoTminus received ZERO witness/certificate fields across all 4 slots
    for pr_txt in prompts_by_arm["Hegel_v2_NoTminus"]:
        for forbidden_tok in (
            "hard_tminus_status",
            "refuted_repair_queue",
            "live_witness_repair_clauses",
            "violated_invariants",
            "missing_causal_paths",
        ):
            assert forbidden_tok not in pr_txt, f"Leaked {forbidden_tok} into Hegel_v2_NoTminus prompt!"
    assert "anonymized_eligible_donor_cards" in prompts_by_arm["Hegel_v2_NoTminus"][0]

    # 3. Hegel_v2_NoTplus_NoActive received ZERO donor cards and used 2 precommitted probes
    for pr_txt in prompts_by_arm["Hegel_v2_NoTplus_NoActive"]:
        assert "anonymized_eligible_donor_cards" not in pr_txt
        assert "recipient_donor_instantiations" not in pr_txt
    for plog in outputs_by_arm["Hegel_v2_NoTplus_NoActive"]["probe_log"]:
        assert plog["prospective"]["policy"] == "precommitted_model_specific_fixed"
    for pr_txt in prompts_by_arm["Flat_ReAct"] + prompts_by_arm["Flat_Reflexion"]:
        assert "anonymized_eligible_donor_cards" not in pr_txt
        assert "hard_tminus_status" not in pr_txt

    # 4. Flat_Reflexion exposed structured_reflection_ledger on Calls 1..3
    assert "structured_reflection_ledger" not in prompts_by_arm["Flat_Reflexion"][0]
    for slot_i in (1, 2, 3):
        assert "structured_reflection_ledger" in prompts_by_arm["Flat_Reflexion"][slot_i]


def test_malformed_json_slot_consumes_call_with_zero_extra_calls(pilot_fixture: dict[str, Any]) -> None:
    """Verifies a malformed LLM output on Slot 2 consumes its call with 0 extra repair calls (exact 4 calls total)."""
    mid = pilot_fixture["model_id"]
    script = {
        0: lambda p, m: _deterministic_parity_responder(p, m),
        1: lambda p, m: _deterministic_parity_responder(p, m),
        2: "<<<BROKEN MALFORMED JSON OUTPUT WITHOUT CLOSING BRACE",
        3: lambda p, m: _deterministic_parity_responder(p, m),
    }
    mock_llm = ScriptedMockLLMClient(script)
    broker = ExperimentBroker(
        pilot_fixture["truth_xml"],
        pilot_fixture["partial_xml"],
        pilot_fixture["sedml"],
        budget=NumericalBudget(max_perts=2),
    )
    out = run_paid_six_arm_episode("Flat_ReAct", broker, mock_llm, model_id=mid)
    assert len(mock_llm.calls) == 4
    assert out["diagnostics"]["llm_calls_used"] == 4
    assert out["diagnostics"]["malformed_json_slots"] == [2]
    assert out["budget"]["perts_used"] == 2


# ---------------------------------------------------------------------------
# 3. Budgeted Modifier-Ablation & Distinguishable Kinetic Alternatives Tests
# ---------------------------------------------------------------------------

def test_modifier_ablation_not_comparable_and_budget_charging() -> None:
    """
    Verifies `compare_modifier_ablation`:
      1. Returns `status="not_comparable"` when removing the modifier has no lawful matched kinetic law
         (zero reactants with modifier-driven production `[] -> [S2]` modified by `S1`).
      2. Rebuilds the lawful modifier-free law on `[S1] -> [S2]` (removing modifier `S3`), refits the
         entire candidate, and strictly charges `NumericalBudget` (`support_evals` & `forward_sims`).
      3. Keeps kinetic alternatives with the same `rpm_key` (`mass_action` vs `mm`) distinguishable.
    """
    partial_xml = _make_simple_synthetic_chain_sbml([])
    truth_xml = _make_simple_synthetic_chain_sbml([
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "rate": 0.4, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "rate": 0.25, "kinetic_spec": {"kind": "mass_action"}},
    ])
    sedml = SedmlSpec(0.0, 0.0, 6.0, 60)
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    broker.request_perturbation(broker.action_menu[0]["condition_id"])

    info = parse_sbml_structure(partial_xml)
    F_obs = info["pure_reaction_species"]
    sp_to_idx = {s: i for i, s in enumerate(F_obs)}
    tpack = build_weak_integral_and_deriv_targets(partial_xml, F_obs, info["species_has_only_sub"], broker.observations)
    sp_meds = compute_species_medians(F_obs, tpack["X_kin"])

    # Case A: Zero-reactant modifier-driven production -> must return `not_comparable`
    cand_uncomp = fit_and_evaluate_candidate_bundle(
        broker,
        [{"reactants": [], "products": ["S2"], "modifiers": ["S1"], "kinetic_kind": "saturating_auto"}],
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        candidate_id="C_uncomp",
        source_tag="test",
    )
    assert cand_uncomp["valid"] is True
    res_nc = compare_modifier_ablation(
        broker,
        cand_uncomp,
        0,
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        ablated_candidate_id="C_nc",
        before_next_probe=False,
    )
    assert res_nc["status"] == "not_comparable"
    assert "zero_reactants" in res_nc["reason"]

    # Case B: Lawful modifier ablation on `[S1] -> [S2]` with spurious modifier `[S3]` (`inhib_conv`)
    cand_with_mod = fit_and_evaluate_candidate_bundle(
        broker,
        [
            {"reactants": ["S1"], "products": ["S2"], "modifiers": ["S3"], "kinetic_kind": "inhib_conv"},
            {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "kinetic_kind": "mass_action"},
        ],
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        candidate_id="C_mod",
        source_tag="test",
    )
    assert cand_with_mod["valid"] is True

    evals_before = broker.budget.support_evals
    sims_before = broker.budget.forward_sims
    res_ok = compare_modifier_ablation(
        broker,
        cand_with_mod,
        0,
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        ablated_candidate_id="C_free",
        before_next_probe=False,
    )
    assert res_ok["status"] == "ok"
    assert res_ok["comparison_mode"] == "in_sample"
    assert res_ok["modifier_count_diff"] == -1
    assert res_ok["total_complexity_diff"] < 0
    assert broker.budget.support_evals > evals_before
    assert broker.budget.forward_sims > sims_before
    assert set(res_ok["per_condition_smape_diff_free_minus_with_mod"].keys()) == {
        o["condition_id"] for o in broker.observations
    }

    # Case C: Same `rpm_key` (`S1 -> S2`, no modifier) with `mass_action` vs `mm` remain distinguishable!
    c_ma = fit_and_evaluate_candidate_bundle(
        broker,
        [{"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mass_action"}],
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        candidate_id="C_ma",
        source_tag="test",
    )
    c_mm = fit_and_evaluate_candidate_bundle(
        broker,
        [{"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mm", "km_mult": 0.25}],
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=info["rpm_set"],
        arm="Flat_ReAct",
        candidate_id="C_mm",
        source_tag="test",
    )
    assert c_ma["rpm_struct_key"] == c_mm["rpm_struct_key"]
    assert c_ma["exec_key"] != c_mm["exec_key"]


# ---------------------------------------------------------------------------
# 4. Hard T- Post-Polish Re-Certification & Explicit Abstention Tests
# ---------------------------------------------------------------------------

def test_hegel_v2_full_refuted_better_fitting_loses_and_all_refuted_abstains() -> None:
    """
    Proves BOTH mandatory hard-T- treatment properties (`03_web_diagnosis.md` Section 5):
      1. Even when a refuted candidate fits BETTER on admitted trajectories (and is polished AND
         explicitly requested on Call 3!), `Hegel_v2_Full` blocks it at post-polish re-certification
         and locks the worse-fitting non-refuted eligible finalist instead!
      2. When NO non-refuted finalist exists (all candidates refuted), `Hegel_v2_Full` explicitly
         abstains (`pred_xml is None`, `abstained=True`) and scores `F1 = 0.0, SMAPE = 1.0`.
    """
    # Construct truth on `S1(2.0), S2(0.2), S3(1.0)`:
    #   S1 -> S2 (fast mass_action, rate=0.80) AND -> S3 (gentle basal synthesis, rate=0.01).
    # Over t in [0, 8]:
    #   - S3 grows 1.00 -> 1.08 (delta=0.08 >> conservation tolerance ~0.0023 -> exact zero-row refutation!).
    #   - `refuted_better_bundle` (`S1 -> S2` via exact `mass_action` ONLY) matches S1 and S2 perfectly and has
    #     tiny ~0.006 mean SMAPE even before/after polishing, YET is refuted by `StoichiometricConservationCliff`!
    #   - `eligible_worse_bundle` (`S1 -> S2` via saturated `mm` with `km_mult=0.05` + `-> S3` via `mass_action`)
    #     has positive NNLS rates on BOTH reactions, satisfies `S1 + S2 = const` AND `S1 ~> S2` causal cone
    #     (`eligible=True` pre- and post-polish), while fitting noticeably worse (~0.08+ SMAPE) than `refuted_better`!
    syn_ics = (("S1", 2.0), ("S2", 0.2), ("S3", 1.0))
    partial_xml = _make_simple_synthetic_chain_sbml([], ics=syn_ics)
    truth_xml = _make_simple_synthetic_chain_sbml(
        [
            {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "rate": 0.80, "kinetic_spec": {"kind": "mass_action"}},
            {"reactants": [], "products": ["S3"], "modifiers": [], "rate": 0.01, "kinetic_spec": {"kind": "mass_action"}},
        ],
        ics=syn_ics,
    )
    sedml = SedmlSpec(0.0, 0.0, 8.0, 80)

    refuted_better_bundle = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mass_action"},
    ]
    eligible_worse_bundle = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mm", "km_mult": 0.05},
        {"reactants": [], "products": ["S3"], "modifiers": [], "kinetic_kind": "mass_action"},
    ]

    def _adversarial_preference_script(prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        slot = int(slot_meta["slot"])
        if slot in (0, 1, 2):
            return {
                "candidate_bundles": [
                    {"label": "better_fit_but_refuted", "reactions": refuted_better_bundle},
                    {"label": "worse_fit_but_eligible", "reactions": eligible_worse_bundle},
                ]
            }
        # On Call 3, extract the refuted candidate's ID from `refuted_repair_queue` and try to force-select it!
        ctx = extract_first_json_object(prompt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]) or {}
        rq = ctx.get("refuted_repair_queue") or []
        target_refuted_id = rq[0]["candidate_id"] if rq else "C0"
        return {"selected_candidate_id": target_refuted_id}

    broker_a = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    # Prevent automatic seed bundles from adding `S1->S2 + S1->S3` by mocking `_prepare_round_primitives_and_seeds`
    # so ONLY the two exact competing hypotheses (`refuted_better` vs `eligible_worse`) compete head-to-head!
    empty_prep = {
        "native_dkeys": set(),
        "donor_insts": [],
        "donor_prov_lookup": {},
        "valid_prims": [],
        "col_vecs": [],
        "top_primitives_summary": [],
        "seed_bundles": [],
        "counterfactual_donor_differs": False,
    }
    with patch("hegel_v2_scigym.paid_six_arm_runner._prepare_round_primitives_and_seeds", return_value=empty_prep):
        out_a = run_paid_six_arm_episode(
            "Hegel_v2_Full",
            broker_a,
            ScriptedMockLLMClient(_adversarial_preference_script),
            model_id="SYN_HARD_GATE",
        )

    assert out_a["abstained"] is False
    assert out_a["pred_xml"] is not None
    rejected_locks = out_a["diagnostics"]["rejected_at_lock_by_hard_tminus"]
    assert len(rejected_locks) >= 1, "Refuted candidate should have been explicitly rejected at post-polish lock gate"
    assert rejected_locks[0]["polished"] is True
    # Confirm the refuted candidate indeed had LOWER (better) train_smape than the locked eligible winner!
    assert rejected_locks[0]["train_smape"] < out_a["train_smape"]
    locked_info = parse_sbml_structure(out_a["pred_xml"])
    assert ((), ("S3",), ()) in locked_info["rpm_set"]
    assert (("S1",), ("S2",), ()) in locked_info["rpm_set"]

    # Sub-test B: When ONLY refuted candidates exist, `Hegel_v2_Full` MUST abstain (`F1 = 0, SMAPE = 1`)!
    def _only_refuted_script(prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        if int(slot_meta["slot"]) in (0, 1, 2):
            return {"candidate_bundles": [{"label": "refuted_only", "reactions": refuted_better_bundle}]}
        return {"selected_candidate_id": "C0"}

    broker_b = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    with patch("hegel_v2_scigym.paid_six_arm_runner._prepare_round_primitives_and_seeds", return_value=empty_prep):
        out_b = run_paid_six_arm_episode(
            "Hegel_v2_Full",
            broker_b,
            ScriptedMockLLMClient(_only_refuted_script),
            model_id="SYN_ABSTAIN",
        )

    assert out_b["abstained"] is True
    assert out_b["pred_xml"] is None
    assert broker_b.locked is True and broker_b.abstained is True and broker_b.locked_submission_xml is None

    panel = generate_fresh_hidden_panel(
        truth_xml,
        partial_xml,
        sedml,
        "SYN_ABSTAIN",
        secret_salt="a" * 64,
    )
    sc_abstain = score_locked_submission(truth_xml, partial_xml, out_b["pred_xml"], sedml, panel)
    assert sc_abstain["execution_ok"] is False
    assert sc_abstain["primary_f1_with_mod"] == 0.0
    assert sc_abstain["primary_heldout_smape"] == 1.0


# ---------------------------------------------------------------------------
# 5. Post-Lock Modifier-Mismatch Breakdown Audit & Pilot-10 Gate Evaluator Tests
# ---------------------------------------------------------------------------

def test_audit_modifier_mismatch_all_categories() -> None:
    """Verifies exact classification of `exact_match`, `extra`, `missing`, `substituted`, and `unmatched`."""
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId("mod_audit")
    c = m.createCompartment()
    c.setId("cell")
    c.setConstant(True)
    c.setSize(1.0)
    for sid in ("S1", "S2", "S3", "S4", "M1", "M2"):
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("cell")
        sp.setInitialConcentration(1.0)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    partial_xml = libsbml.writeSBMLToString(doc)

    truth_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},  # exact
        {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},      # pred adds extra M1
        {"reactants": ["S3"], "products": ["S4"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},  # pred omits M1
        {"reactants": ["S1"], "products": ["S3"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},  # pred substitutes M2
        {"reactants": ["S4"], "products": ["S1"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},      # unmatched truth
    ]
    pred_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S3"], "products": ["S4"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S1"], "products": ["S3"], "modifiers": ["M2"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S4"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},      # unmatched pred
    ]
    truth_xml, _ = compile_typed_reactions_to_sbml(partial_xml, truth_rxns)
    pred_xml, _ = compile_typed_reactions_to_sbml(partial_xml, pred_rxns)

    res = audit_modifier_mismatch(truth_xml, partial_xml, pred_xml)
    assert res["num_missing_truth_rpm"] == 5
    assert res["num_predicted_added_rpm"] == 5
    assert res["exact_match"] == 1
    assert res["extra_modifier_only"] == 1
    assert res["missing_modifier_only"] == 1
    assert res["substituted_modifier"] == 1
    assert res["unmatched_truth"] == 1
    assert res["unmatched_pred"] == 1


def test_evaluate_pilot10_expansion_gates_pass_and_fail_modes() -> None:
    """Verifies all 6 Pilot-10 -> Remaining-25 expansion gates, SMAPE tie tolerance, and 7-family LOFO diagnostics."""
    families = [
        "fam_1",
        "fam_2",
        "fam_3",
        "fam_4",
        "fam_5",
        "fam_6",
        "fam_7",
        "fam_7",
        "fam_7",
        "fam_6",
    ]  # 10 models across 7 families (including a 3-model family!)
    comparators = [a for a in PAID_SIX_ARMS if a != "Hegel_v2_Full"] + [
        "Native_SINDy_B2",
        "Zero_Token_Full_Twin_v2_Hard",
    ]

    def _make_cell(f1: float, smape: float, exec_ok: bool = True, diag: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "score": {
                "locked": exec_ok,
                "valid_scaffold": exec_ok,
                "baseline_runnable": exec_ok,
                "execution_ok": exec_ok,
                "primary_f1_with_mod": f1,
                "primary_heldout_smape": smape,
                "valid_hidden_items": 8 if exec_ok else 0,
                "item_smapes": [smape] * 8 if exec_ok else [1.0] * 8,
            },
            "diagnostics": diag or {},
        }

    records: list[dict[str, Any]] = []
    for idx in range(10):
        mid = f"BIOMD_{idx:04d}"
        full_diag: dict[str, Any] = {}
        if idx < 3:
            full_diag["live_witness_changed_proposal"] = True
            full_diag["witness_repair_receipts"] = [{
                "slot": 1,
                "addressed_multi_species_or_causal_on_nonempty_draft": (idx == 0),
            }]
        if idx < 2:
            full_diag["locked_donor_receipts"] = [{
                "template_hash": "abcd1234",
                "also_in_native_dictionary": False,
                "role_mapping": {"R0": "S1"},
                "fitted_executable_hash": "ef567890",
            }]
            full_diag["active_probe_receipts"] = [{
                "prospective": {"separation_above_allowance": True, "implicated_pair_ids": ["C0", "C1"]},
                "realized_update": {"applicable": True},
            }]

        arms_dict: dict[str, Any] = {
            "Hegel_v2_Full": _make_cell(f1=0.35, smape=0.12, exec_ok=True, diag=full_diag),
        }
        for comp in comparators:
            if comp == "Zero_Token_Full_Twin_v2_Hard":
                # 7 strict wins (idx 0..6) and 3 exact ties within 1e-5 (< 1e-4 SMAPE tie tolerance!)
                if idx < 7:
                    arms_dict[comp] = _make_cell(f1=0.25, smape=0.18)
                else:
                    arms_dict[comp] = _make_cell(f1=0.35, smape=0.12 + 5e-5)
            else:
                arms_dict[comp] = _make_cell(f1=0.28, smape=0.17)

        records.append({"model_id": mid, "family_id": families[idx], "arms": arms_dict})

    integrity_ok = {
        "false_truth_vetoes": 0,
        "hidden_score_feedback_before_lock": False,
        "cross_arm_state_leakage": False,
        "uncharged_calls": 0,
        "post_result_substitutions": 0,
        "only_zl701465_account_used": True,
        "fresh_secret_differs_from_stage05": True,
    }

    res_pass = evaluate_pilot10_expansion_gates(records, integrity_flags=integrity_ok)
    assert res_pass["release_additional_600_remaining25_calls"] is True
    assert res_pass["verdict"] == "GO_REMAINING_25_600_CALLS"
    assert res_pass["n_families"] == 7
    assert len(res_pass["robustness_diagnostics"]["leave_one_family_out"]) == 7
    # Confirm the 3 `5e-5` SMAPE differences were properly treated as ties (7 strict wins, 3 ties)
    assert res_pass["gates"]["breadth_vs_matched_twin"]["strict_smape_wins"] == 7
    assert len(res_pass["gates"]["breadth_vs_matched_twin"]["smape_tie_models"]) == 3

    # Perturb 2 more models into 5e-5 SMAPE ties -> strict SMAPE wins drop to 5/10 (< 6/10) -> MUST HOLD!
    records_tie_fail = json.loads(json.dumps(records))
    for idx in (5, 6):
        records_tie_fail[idx]["arms"]["Zero_Token_Full_Twin_v2_Hard"]["score"]["primary_heldout_smape"] = 0.12 + 5e-5
    res_fail = evaluate_pilot10_expansion_gates(records_tie_fail, integrity_flags=integrity_ok)
    assert res_fail["gates"]["breadth_vs_matched_twin"]["pass"] is False
    assert res_fail["release_additional_600_remaining25_calls"] is False
    assert res_fail["verdict"] == "HOLD_STOP_AT_PILOT10"


def test_cli_runner_idempotent_checkpoint_and_live_account_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `run_clock5_12_pilot10.run_pipeline`:
      - Fails closed immediately in `pilot10_live` mode if `CODEX_ROUTER_ACCOUNT != "zl701465"`.
      - Executes `mock_parity` (`--max-models 1`) in isolated `spawn` subprocesses, persists atomic
        checkpoints, runs deferred scoring, and reuses finished checkpoints on rerun (`reused_from_checkpoint=True`).
    """
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "wrong_account")
    with pytest.raises(RuntimeError, match="zl701465"):
        run_pipeline(mode="pilot10_live", checkpoint_dir=tmp_path / "ckpt_fail")

    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")
    ckpt_dir = tmp_path / "ckpts"
    out_json_1 = tmp_path / "out1.json"
    summary1 = run_pipeline(
        mode="mock_parity",
        workers=1,
        effort="medium",
        checkpoint_dir=ckpt_dir,
        output_json=out_json_1,
        max_models=1,
    )
    assert summary1["paid_llm_calls_spent"] == 0
    assert summary1["deferred_scoring_enforced"] is True
    assert len(summary1["records"]) == 1
    rec1 = summary1["records"][0]
    for arm in PAID_SIX_ARMS:
        assert arm in rec1["arms"]
        assert rec1["arms"][arm]["reused_from_checkpoint"] is False
        assert "modifier_mismatch_audit" in rec1["arms"][arm]

    # Second run against same `checkpoint_dir` MUST reuse every locked checkpoint without re-running!
    out_json_2 = tmp_path / "out2.json"
    summary2 = run_pipeline(
        mode="mock_parity",
        workers=1,
        effort="medium",
        checkpoint_dir=ckpt_dir,
        output_json=out_json_2,
        max_models=1,
    )
    rec2 = summary2["records"][0]
    for arm in PAID_SIX_ARMS:
        assert rec2["arms"][arm]["reused_from_checkpoint"] is True
        assert rec2["arms"][arm]["locked_xml_sha256"] == rec1["arms"][arm]["locked_xml_sha256"]
