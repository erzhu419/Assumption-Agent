"""
Zero-Call Scripted Parity, Lockdown, Token-Budget, Checkpoint-Binding & Gate Hardening Tests
for the Clock 5–12 Six-Arm Paid Runner.

Strictly executes ZERO real/paid Codex CLI calls (`ScriptedMockLLMClient` + `unittest.mock.patch`).
Designed to pass 100% both on writable host filesystems AND inside read-only audit sandboxes (`EROFS`).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterator
from unittest.mock import patch

import libsbml
import numpy as np
import pytest

from hegel_v2_scigym.datasets import iter_source_instances
from hegel_v2_scigym.llm_interface import (
    CODEX_V0174_LOCKDOWN_FLAGS,
    PINNED_CODEX_ACCOUNT,
    CodexCLIZl701465Client,
    ScriptedMockLLMClient,
    estimate_tokens,
    extract_first_json_object,
    truncate_prompt_to_token_budget,
    truncate_prompt_uniformly,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    EXPECTED_PILOT10_MODEL_IDS,
    MODIFIER_PARSIMONY_INSTRUCTION,
    PAID_SIX_ARMS,
    REQUIRED_PILOT10_COMPARATORS,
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
from hegel_v2_scigym.run_clock5_12_pilot10 import (
    _deterministic_parity_responder,
    _load_valid_checkpoint,
    compute_total_uncharged_calls,
    compute_uncharged_calls_for_cell,
    run_pipeline,
)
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


def _host_tempdir_is_writable() -> bool:
    try:
        d = tempfile.mkdtemp(prefix="hegel_v2_probe_rw_")
        os.rmdir(d)
        return True
    except OSError:
        return False


@contextmanager
def _virtual_temp_if_readonly() -> Iterator[tuple[bool, dict[str, str], set[str]]]:
    """
    On normal writable hosts, yields `(True, {}, set())` without patching anything so real `tempfile.mkdtemp`
    and `shutil.rmtree` execute on disk. Inside a read-only audit mount (`EROFS`), virtualizes temp dirs/files
    in memory so `CodexCLIZl701465Client.call` unit tests still run end-to-end with 0 errors.
    """
    if _host_tempdir_is_writable():
        yield True, {}, set()
        return

    v_files: dict[str, str] = {}
    v_dirs: set[str] = set()
    seq = {"n": 0}
    orig_exists = Path.exists
    orig_is_dir = Path.is_dir
    orig_iterdir = Path.iterdir
    orig_read_text = Path.read_text
    orig_write_text = Path.write_text
    orig_unlink = Path.unlink

    def _v_mkdtemp(prefix: str = "tmp", *args: Any, **kwargs: Any) -> str:
        seq["n"] += 1
        p = f"/virtual_ro_tmp/{prefix}{seq['n']}"
        v_dirs.add(p)
        return p

    def _v_mkstemp(prefix: str = "tmp", suffix: str = "", *args: Any, **kwargs: Any) -> tuple[int, str]:
        seq["n"] += 1
        p = f"/virtual_ro_tmp/{prefix}{seq['n']}{suffix}"
        v_files[p] = ""
        return 999999, p

    def _v_close(fd: int) -> None:
        if fd == 999999:
            return
        os.close(fd)

    def _v_rmtree(path: Any, ignore_errors: bool = False) -> None:
        v_dirs.discard(str(path))

    def _p_exists(self: Path) -> bool:
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            return (s in v_dirs) or (s in v_files)
        return orig_exists(self)

    def _p_is_dir(self: Path) -> bool:
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            return s in v_dirs
        return orig_is_dir(self)

    def _p_iterdir(self: Path):
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            return iter([])
        return orig_iterdir(self)

    def _p_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            return v_files.get(s, "")
        return orig_read_text(self, *args, **kwargs)

    def _p_write_text(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            v_files[s] = data
            return len(data)
        return orig_write_text(self, data, *args, **kwargs)

    def _p_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        s = str(self)
        if s.startswith("/virtual_ro_tmp/"):
            v_files.pop(s, None)
            return
        orig_unlink(self, *args, **kwargs)

    with (
        patch("hegel_v2_scigym.llm_interface.tempfile.mkdtemp", side_effect=_v_mkdtemp),
        patch("hegel_v2_scigym.llm_interface.tempfile.mkstemp", side_effect=_v_mkstemp),
        patch("hegel_v2_scigym.llm_interface.os.close", side_effect=_v_close),
        patch("hegel_v2_scigym.llm_interface.shutil.rmtree", side_effect=_v_rmtree),
        patch.object(Path, "exists", _p_exists),
        patch.object(Path, "is_dir", _p_is_dir),
        patch.object(Path, "iterdir", _p_iterdir),
        patch.object(Path, "read_text", _p_read_text),
        patch.object(Path, "write_text", _p_write_text),
        patch.object(Path, "unlink", _p_unlink),
    ):
        yield False, v_files, v_dirs


@pytest.fixture(scope="module")
def pilot_fixture() -> dict[str, Any]:
    """Loads one real Source Pilot-10 BioModel and its out-of-family Option-A exported donor bank (0 LLM calls)."""
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)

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
# 1. P0-1, P0-2 & P1-5: Lockdown Flags, 1-Launch Ceiling & 12k/2k Token Budget
# ---------------------------------------------------------------------------

def test_codex_cli_zl701465_full_v0174_lockdown_and_token_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies P0-1, P0-2, and P1-5 on `CodexCLIZl701465Client` (ZERO real subprocess calls):
      - Default `max_transport_retries == 0` and `timeout_sec == 240`.
      - Sets `CODEX_ROUTER_ACCOUNT=zl701465` and `CODEX_ROUTER_BACKUP_AUTO_REDEEM=0`.
      - Passes ALL verified Codex v0.174.0 lockdown flags (`--ignore-user-config`, `--ignore-rules`,
        `web_search="disabled"`, `mcp_servers={}`, `default_permissions="none"`, filesystem/network none,
        all shell/plugin/memory/browser/computer/hook/sleep features disabled, `model_max_output_tokens=2000`).
      - Enforces `12,000`-token input budget truncation and logs `estimated_input_tokens`,
        `estimated_output_tokens`, `output_within_2000_tokens`, and `cli_launches == 1`.
    """
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")
    captured_calls: list[dict[str, Any]] = []

    default_client = CodexCLIZl701465Client()
    assert default_client.max_transport_retries == 0
    assert default_client.timeout_sec == 240
    assert default_client.max_input_tokens == 12000
    assert default_client.max_output_tokens == 2000

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        cwd = Path(kwargs["cwd"])
        env = kwargs["env"]
        assert cwd.exists() and cwd.is_dir()
        assert cwd.name.startswith("hegel_v2_llm_sandbox_")
        assert list(cwd.iterdir()) == []
        worktree_root = Path(__file__).resolve().parents[2]
        assert not str(cwd).startswith(str(worktree_root.resolve()))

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

    # Construct a 15,000+ token prompt to verify uniform 12,000-token truncation!
    huge_prompt = "HEADER_START " + ("species_token " * 16000) + " SCHEMA_END"
    assert estimate_tokens(huge_prompt) > 12000

    with _virtual_temp_if_readonly():
        with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_fake_subprocess_run):
            res = default_client.call(huge_prompt, slot_meta={"model_id": "M0", "arm": "Hegel_v2_Full", "slot": 3})
        assert not captured_calls[0]["cwd"].exists()

    assert res["parse_ok"] is True
    assert res["parsed_json"] == {"selected_candidate_id": "C0"}
    assert res["account"] == PINNED_CODEX_ACCOUNT
    assert res["cli_launches"] == 1
    assert default_client.total_cli_launches == 1
    assert res["estimated_input_tokens"] <= 12000
    assert res["estimated_output_tokens"] > 0
    assert res["output_within_2000_tokens"] is True

    cap = captured_calls[0]
    assert cap["input"].startswith("HEADER_START") and cap["input"].endswith("SCHEMA_END")
    assert cap["env"]["CODEX_ROUTER_ACCOUNT"] == "zl701465"
    assert cap["env"]["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] == "0"
    assert "CODEX_ROUTER_DISABLED" not in cap["env"]

    cmd = cap["cmd"]
    for flag_tok in CODEX_V0174_LOCKDOWN_FLAGS:
        assert flag_tok in cmd, f"Missing mandatory v0.174.0 lockdown token: {flag_tok}"
    assert "model_max_output_tokens=2000" in cmd
    assert "-m" in cmd and cmd[cmd.index("-m") + 1] == "gpt-6.2-sol"
    assert "model_reasoning_effort=medium" in cmd

    # Fail-closed if caller environment tries to switch account away from `zl701465`
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "other_account")
    with pytest.raises(RuntimeError, match="zl701465"):
        CodexCLIZl701465Client()


def test_p0_2_single_launch_ceiling_on_timeout_and_malformed_json_and_computed_uncharged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies P0-2:
      1. Under default `max_transport_retries=0`, a timeout OR 429 OR malformed JSON produces
         STRICTLY 1 CLI launch (`cli_launches == 1`), enforcing the 4-launch/episode (240-launch Pilot-10) ceiling!
      2. `compute_uncharged_calls_for_cell` & `compute_total_uncharged_calls` compute excess launches
         directly from receipts (never hardcoded to 0).
    """
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")
    launches = 0

    def _timeout_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        nonlocal launches
        launches += 1
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=240)

    def _malformed_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        nonlocal launches
        launches += 1
        out_file = Path(cmd[cmd.index("-o") + 1])
        out_file.write_text("NOT JSON { broken", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    prod_client = CodexCLIZl701465Client(sleep_fn=lambda _: None)
    with _virtual_temp_if_readonly():
        with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_timeout_run):
            r_to = prod_client.call("slot0", {"slot": 0})
        assert launches == 1, "Timeout under production max_transport_retries=0 MUST NOT launch >1 CLI subprocess!"
        assert r_to["cli_launches"] == 1

        with patch("hegel_v2_scigym.llm_interface.subprocess.run", side_effect=_malformed_run):
            r_mal = prod_client.call("slot1", {"slot": 1})
        assert launches == 2
        assert r_mal["cli_launches"] == 1
        assert r_mal["parse_ok"] is False

    assert prod_client.total_cli_launches == 2

    # Verify computed `uncharged_calls` catches any multi-launch slot or extra episode launch!
    clean_paid_cell = {
        "cell_kind": "paid",
        "arm": "Hegel_v2_Full",
        "total_cli_launches": 4,
        "llm_slot_logs": [{"slot": i, "cli_launches": 1} for i in range(4)],
    }
    retried_paid_cell = {
        "cell_kind": "paid",
        "arm": "Hegel_v2_Full",
        "total_cli_launches": 6,
        "llm_slot_logs": [
            {"slot": 0, "cli_launches": 3},
            {"slot": 1, "cli_launches": 1},
            {"slot": 2, "cli_launches": 1},
            {"slot": 3, "cli_launches": 1},
        ],
    }
    leaked_control_cell = {
        "cell_kind": "control",
        "arm": "Native_SINDy_B2",
        "total_cli_launches": 1,
        "llm_slot_logs": [],
    }
    assert compute_uncharged_calls_for_cell(clean_paid_cell) == 0
    assert compute_uncharged_calls_for_cell(retried_paid_cell) == 2
    assert compute_uncharged_calls_for_cell(leaked_control_cell) == 1
    assert compute_total_uncharged_calls([clean_paid_cell, retried_paid_cell, leaked_control_cell]) == 3


def test_json_extraction_and_token_budget_truncation() -> None:
    assert extract_first_json_object('prose before ```json\n{"a": 1}\n``` after') == {"a": 1}
    assert extract_first_json_object('noise {"x": [1, 2]} trailing') == {"x": [1, 2]}
    assert extract_first_json_object("not json at all") is None

    trunc_c = truncate_prompt_uniformly("START_" + ("X" * 500) + "_END", max_input_chars=120)
    assert len(trunc_c) == 120
    assert trunc_c.startswith("START_") and trunc_c.endswith("_END")

    long_prompt = "TOP_HEADER " + ("alpha beta gamma " * 2000) + " BOTTOM_FOOTER"
    trunc_t = truncate_prompt_to_token_budget(long_prompt, max_input_tokens=400)
    assert estimate_tokens(trunc_t) <= 400
    assert trunc_t.startswith("TOP_HEADER") and trunc_t.endswith("BOTTOM_FOOTER")

    # Conservative granular punctuation/digit token count: 15,000 digit+comma pairs MUST count as >= 30,000 tokens
    dense_nums = "1," * 15000
    assert estimate_tokens(dense_nums) >= 30000
    trunc_dense = truncate_prompt_to_token_budget(dense_nums, max_input_tokens=12000)
    assert estimate_tokens(trunc_dense) <= 12000

    # Verify >2000 output token cap is STRICTLY ENFORCED (rejected as parse_ok=False, parsed_json=None!)
    big_out_client = ScriptedMockLLMClient({0: {"blob": "word " * 3000}})
    r_big = big_out_client.call("hello", {"slot": 0})
    assert r_big["estimated_output_tokens"] > 2000
    assert r_big["output_within_2000_tokens"] is False
    assert r_big["parse_ok"] is False and r_big["parsed_json"] is None
    assert "output_token_limit_exceeded" in str(r_big["error"])


# ---------------------------------------------------------------------------
# 2. All-6-Arm Scripted Parity + Proxy Zero-`__self__` Leak + P1-3 Static Tests
# ---------------------------------------------------------------------------

def test_all_six_paid_arms_zero_call_parity_and_proxy_zero_broker_leak(pilot_fixture: dict[str, Any]) -> None:
    """
    Runs ALL 6 paid arms through 4 slots + 2 probe requests + write-once lock on a real Pilot-10 BioModel
    with `ScriptedMockLLMClient` (0 paid calls), verifying:
      - `ControllerSafeBrokerProxy` has ZERO `ExperimentBroker` in `__dict__` and ZERO `.__self__` on any method!
      - Exact 4 LLM calls/arm, `total_cli_launches == 4`, `estimated_input_tokens <= 12000`, exact `B_pert = 2`
      - Verbatim modifier-parsimony prompt present identically in all 6 arms across all 24 prompts
      - `Static_Indexed_Union` freezes & hashes before Probe 1, honors `prioritize_candidate_ids`, and rejects expansion
      - `Hegel_v2_NoTminus` receives ZERO witness/certificate fields
      - `Hegel_v2_NoTplus_NoActive` receives ZERO donor cards and uses 2 precommitted fixed probes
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
            if _arm == "Static_Indexed_Union" and int(slot_meta["slot"]) == 1:
                # Reverse the top-2 evaluated candidates in `prioritize_candidate_ids` AND test illegal expansion rejection!
                ctx = extract_first_json_object(prompt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]) or {}
                ev_cands = ctx.get("evaluated_candidates") or []
                if len(ev_cands) >= 2:
                    resp["prioritize_candidate_ids"] = [ev_cands[1]["candidate_id"], ev_cands[0]["candidate_id"]]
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

        # P0-1 Proxy Isolation Check: ZERO `_truth_xml`, ZERO `ExperimentBroker` in `__dict__`, ZERO `.__self__` leak!
        assert not hasattr(safe_proxy, "_truth_xml")
        assert not hasattr(safe_proxy, "truth_xml")
        for attr_name, attr_val in getattr(safe_proxy, "__dict__", {}).items():
            assert not isinstance(attr_val, ExperimentBroker), f"Proxy leaked broker in __dict__[{attr_name!r}]"
            assert getattr(attr_val, "__self__", None) is None, f"Proxy bound method {attr_name!r} leaked __self__"
        for method_name in ("get_baseline", "request_perturbation", "simulate_candidate", "lock_submission"):
            fn = getattr(safe_proxy, method_name)
            assert getattr(fn, "__self__", None) is None, f"Proxy.{method_name}.__self__ must be None!"

        ep_out = run_paid_six_arm_episode(
            arm,
            safe_proxy,
            mock_llm,
            model_id=mid,
            exported_donor_bank=exp_bank,
        )
        outputs_by_arm[arm] = ep_out
        prompts_by_arm[arm] = [c["prompt"] for c in mock_llm.calls]

        assert len(mock_llm.calls) == 4
        assert ep_out["total_cli_launches"] == 4
        assert ep_out["diagnostics"]["total_cli_launches"] == 4
        assert ep_out["diagnostics"]["max_slot_estimated_input_tokens"] <= 12000
        assert compute_uncharged_calls_for_cell({**ep_out, "cell_kind": "paid"}) == 0
        assert ep_out["budget"]["perts_used"] == 2
        assert len(ep_out["probe_log"]) == 2

        assert safe_proxy.locked is True
        with pytest.raises(RuntimeError):
            safe_proxy.lock_submission(p_xml)

        if not ep_out["abstained"]:
            assert ep_out["pred_xml"] is not None
            ok_v, reason = validate_candidate_against_scaffold(p_xml, ep_out["pred_xml"], reject_inert=True)
            assert ok_v, f"{arm} locked invalid XML: {reason}"

        for s_idx, pr_txt in enumerate(prompts_by_arm[arm]):
            assert MODIFIER_PARSIMONY_INSTRUCTION in pr_txt, f"Missing verbatim parsimony prompt in {arm} slot {s_idx}"

    st_diag = outputs_by_arm["Static_Indexed_Union"]["diagnostics"]
    assert st_diag["static_index_frozen_before_probe1"] is True
    assert st_diag["static_index_perts_used_at_freeze"] == 0
    assert isinstance(st_diag["static_index_sha256"], str) and len(st_diag["static_index_sha256"]) == 64
    assert "rejected_outside_frozen_static_index" in prompts_by_arm["Static_Indexed_Union"][2]
    assert isinstance(st_diag["static_prioritized_candidate_ids"], list)

    for pr_txt in prompts_by_arm["Hegel_v2_NoTminus"]:
        for forbidden_tok in (
            "hard_tminus_status",
            "refuted_repair_queue",
            "live_witness_repair_clauses",
            "violated_invariants",
            "missing_causal_paths",
        ):
            assert forbidden_tok not in pr_txt
    assert "anonymized_eligible_donor_cards" in prompts_by_arm["Hegel_v2_NoTminus"][0]

    for pr_txt in prompts_by_arm["Hegel_v2_NoTplus_NoActive"]:
        assert "anonymized_eligible_donor_cards" not in pr_txt
        assert "recipient_donor_instantiations" not in pr_txt
    for plog in outputs_by_arm["Hegel_v2_NoTplus_NoActive"]["probe_log"]:
        assert plog["prospective"]["policy"] == "precommitted_model_specific_fixed"

    assert "structured_reflection_ledger" not in prompts_by_arm["Flat_Reflexion"][0]
    for slot_i in (1, 2, 3):
        assert "structured_reflection_ledger" in prompts_by_arm["Flat_Reflexion"][slot_i]


def test_p1_3_static_indexed_union_discards_out_of_index_refit_drop_and_orders_prioritized_ids() -> None:
    """
    Verifies P1-3 on `Static_Indexed_Union`:
      1. If post-probe refitting drops a reaction (zero NNLS weight) and produces an `exec_key` NOT in
         `static_index_specs`, Static DISCARDS it (`static_refit_out_of_index_discards >= 1`) and NEVER
         installs or locks the out-of-index structure!
      2. `prioritize_candidate_ids` on Slots 1–2 places the prioritized valid frozen candidate FIRST in
         the next prompt's `evaluated_candidates` list and prioritizes it for Call 3 polishing!
    """
    syn_ics = (("S1", 2.0), ("S2", 0.2), ("S3", 0.5))
    partial_xml = _make_simple_synthetic_chain_sbml([], ics=syn_ics)
    truth_xml = _make_simple_synthetic_chain_sbml(
        [
            {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "rate": 0.6, "kinetic_spec": {"kind": "mass_action"}},
            {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        ],
        ics=syn_ics,
    )
    sedml = SedmlSpec(0.0, 0.0, 6.0, 60)

    # Candidate A (2 reactions): `[S1->S2 (ma), S2->S3 (ma)]` (lower score / better fit)
    # Candidate B (1 reaction):  `[S1->S2 (mm, km_mult=4.0)]` (worse score, so normally ranked AFTER Candidate A!)
    # Candidate C (2 reactions): `[S1->S2 (mm, km_mult=2.5), S2->S3 (mm, km_mult=2.5)]` — we simulate a post-probe
    # zero-weight drop on `S2->S3 (mm, 2.5)` so refit produces `[S1->S2 (mm, 2.5)]` which was NOT indexed at Slot 0!
    cand_a_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mass_action"},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "kinetic_kind": "mass_action"},
    ]
    cand_b_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mm", "km_mult": 4.0},
    ]
    cand_c_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": [], "kinetic_kind": "mm", "km_mult": 2.5},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "kinetic_kind": "mm", "km_mult": 2.5},
    ]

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

    orig_fit_eval = fit_and_evaluate_candidate_bundle

    def _fit_with_simulated_post_probe_drop(broker_arg: Any, raw_rxns: Any, **kwargs: Any) -> dict[str, Any]:
        # After Probe 1 is purchased (`len(broker_arg.observations) >= 2`), simulate NNLS zero-weight drop
        # of the second reaction on `cand_c` (`km_mult == 2.5`), yielding un-indexed single reaction `mm(2.5)`!
        if len(broker_arg.observations) >= 2 and len(raw_rxns) == 2:
            ks0 = raw_rxns[0].get("kinetic_spec") or {}
            if ks0.get("kind") == "mm" and abs(float(ks0.get("km_mult", 0.0)) - 2.5) < 1e-6:
                return orig_fit_eval(broker_arg, [raw_rxns[0]], **kwargs)
        return orig_fit_eval(broker_arg, raw_rxns, **kwargs)

    worse_cid_holder: dict[str, str] = {}

    def _static_script(prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        slot = int(slot_meta["slot"])
        if slot == 0:
            return {
                "candidate_bundles": [
                    {"label": "cand_a", "reactions": cand_a_rxns},
                    {"label": "cand_b_worse", "reactions": cand_b_rxns},
                    {"label": "cand_c_drops_post_probe", "reactions": cand_c_rxns},
                ]
            }
        ctx = extract_first_json_object(prompt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]) or {}
        ev = ctx.get("evaluated_candidates") or []
        # Confirm `mm(2.5)` single-reaction out-of-index drop is NEVER present in `evaluated_candidates`!
        for c_summary in ev:
            em = c_summary.get("emitted_reactions") or []
            assert not (len(em) == 1 and em[0].get("km_mult") == 2.5), "Out-of-index dropped refit leaked into Static!"
        if slot == 1:
            # Find the worse-scoring `mm(4.0)` candidate and prioritize it FIRST!
            for c_summary in ev:
                em = c_summary.get("emitted_reactions") or []
                if len(em) == 1 and em[0].get("km_mult") == 4.0:
                    worse_cid_holder["cid"] = c_summary["candidate_id"]
            assert "cid" in worse_cid_holder
            return {"prioritize_candidate_ids": [worse_cid_holder["cid"]]}
        if slot == 2:
            # Verify Slot 1's `prioritize_candidate_ids` placed `worse_cid` at index 0 of Slot 2's prompt!
            assert ev[0]["candidate_id"] == worse_cid_holder["cid"]
            return {"prioritize_candidate_ids": [worse_cid_holder["cid"]]}
        # Slot 3: verify `worse_cid` remained first AND got polished due to prioritization!
        assert ev[0]["candidate_id"] == worse_cid_holder["cid"]
        assert ev[0]["polished"] is True
        return {"selected_candidate_id": worse_cid_holder["cid"]}

    mock_client = ScriptedMockLLMClient(_static_script)
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    with (
        patch("hegel_v2_scigym.paid_six_arm_runner._prepare_round_primitives_and_seeds", return_value=empty_prep),
        patch("hegel_v2_scigym.paid_six_arm_runner.fit_and_evaluate_candidate_bundle", side_effect=_fit_with_simulated_post_probe_drop),
    ):
        ep_out = run_paid_six_arm_episode("Static_Indexed_Union", broker, mock_client, model_id="SYN_STATIC_P1_3")

    assert ep_out["diagnostics"]["static_refit_out_of_index_discards"] >= 1
    assert ep_out["diagnostics"]["static_prioritized_candidate_ids"] == [worse_cid_holder["cid"]]
    assert ep_out["diagnostics"]["selected_candidate_id"] == worse_cid_holder["cid"]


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
    assert out["total_cli_launches"] == 4
    assert out["diagnostics"]["malformed_json_slots"] == [2]
    assert out["budget"]["perts_used"] == 2


# ---------------------------------------------------------------------------
# 3. Budgeted Modifier-Ablation & Distinguishable Kinetic Alternatives Tests
# ---------------------------------------------------------------------------

def test_modifier_ablation_not_comparable_and_budget_charging() -> None:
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
        ctx = extract_first_json_object(prompt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]) or {}
        rq = ctx.get("refuted_repair_queue") or []
        target_refuted_id = rq[0]["candidate_id"] if rq else "C0"
        return {"selected_candidate_id": target_refuted_id}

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

    broker_a = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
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
    assert len(rejected_locks) >= 1
    assert rejected_locks[0]["polished"] is True
    assert rejected_locks[0]["train_smape"] < out_a["train_smape"]
    locked_info = parse_sbml_structure(out_a["pred_xml"])
    assert ((), ("S3",), ()) in locked_info["rpm_set"]
    assert (("S1",), ("S2",), ()) in locked_info["rpm_set"]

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
    panel = generate_fresh_hidden_panel(truth_xml, partial_xml, sedml, "SYN_ABSTAIN", secret_salt="a" * 64)
    sc_abstain = score_locked_submission(truth_xml, partial_xml, out_b["pred_xml"], sedml, panel)
    assert sc_abstain["execution_ok"] is False
    assert sc_abstain["primary_f1_with_mod"] == 0.0
    assert sc_abstain["primary_heldout_smape"] == 1.0


# ---------------------------------------------------------------------------
# 5. Post-Lock Modifier-Mismatch Audit & P1-4b Hardened Gate Evaluator Tests
# ---------------------------------------------------------------------------

def test_audit_modifier_mismatch_all_categories() -> None:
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
        {"reactants": ["S1"], "products": ["S2"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S3"], "products": ["S4"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S1"], "products": ["S3"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S4"], "products": ["S1"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
    ]
    pred_rxns = [
        {"reactants": ["S1"], "products": ["S2"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S3"], "modifiers": ["M1"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S3"], "products": ["S4"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S1"], "products": ["S3"], "modifiers": ["M2"], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["S2"], "products": ["S4"], "modifiers": [], "rate": 0.2, "kinetic_spec": {"kind": "mass_action"}},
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


def test_p1_4b_evaluate_pilot10_expansion_gates_strict_completeness_and_integrity() -> None:
    """
    Verifies P1-4b:
      - Passes (`GO_REMAINING_25_600_CALLS`) ONLY when all 10 exact distinct Pilot-10 models, all 11
        registered comparators, all 6 scientific thresholds, and all 5 explicit integrity receipts pass.
      - Strictly rejects (`HOLD_STOP_AT_PILOT10`):
        (a) 10 duplicate copies of one Pilot-10 model,
        (b) missing any of the 11 registered comparators,
        (c) missing or failing any of the 5 explicit integrity receipts (`integrity_flags=None` or `{}` or `uncharged_calls=1`),
        (d) SMAPE ties within `1e-4` dropping strict wins below `6/10`.
    """
    families = [
        "fam_1",
        "fam_2",
        "fam_2",
        "fam_2",
        "fam_3",
        "fam_4",
        "fam_5",
        "fam_6",
        "fam_7",
        "fam_6",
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
    for idx, mid in enumerate(EXPECTED_PILOT10_MODEL_IDS):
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
        for comp in REQUIRED_PILOT10_COMPARATORS:
            if comp == "Zero_Token_Full_Twin_v2_Hard":
                if idx < 7:
                    arms_dict[comp] = _make_cell(f1=0.25, smape=0.18)
                else:
                    arms_dict[comp] = _make_cell(f1=0.35, smape=0.12 + 5e-5)
            else:
                arms_dict[comp] = _make_cell(f1=0.28, smape=0.17)

        records.append({"model_id": mid, "family_id": families[idx], "arms": arms_dict})

    integrity_ok = {
        "truth_false_vetoes": 0,
        "uncharged_calls": 0,
        "deferred_scoring_enforced": True,
        "distinct_secret_commitment": True,
        "account_enforced": "zl701465",
    }

    res_pass = evaluate_pilot10_expansion_gates(records, integrity_flags=integrity_ok)
    assert res_pass["release_additional_600_remaining25_calls"] is True
    assert res_pass["verdict"] == "GO_REMAINING_25_600_CALLS"
    assert res_pass["n_families"] == 7
    assert len(res_pass["comparators_evaluated"]) == 11

    # (a) 10 copies of 1 model MUST FAIL CLOSED!
    dup_10 = [json.loads(json.dumps(records[0])) for _ in range(10)]
    res_dup = evaluate_pilot10_expansion_gates(dup_10, integrity_flags=integrity_ok)
    assert res_dup["completeness_checks"]["exact_pilot10_models_ok"] is False
    assert res_dup["release_additional_600_remaining25_calls"] is False
    assert res_dup["verdict"] == "HOLD_STOP_AT_PILOT10"

    # (b) Missing 1 registered control comparator MUST FAIL CLOSED!
    missing_comp_recs = json.loads(json.dumps(records))
    del missing_comp_recs[0]["arms"]["Classical_SINDy_Tminus_v2_Hard"]
    res_mcomp = evaluate_pilot10_expansion_gates(missing_comp_recs, integrity_flags=integrity_ok)
    assert res_mcomp["completeness_checks"]["all_11_required_comparators_complete_ok"] is False
    assert res_mcomp["release_additional_600_remaining25_calls"] is False
    assert res_mcomp["verdict"] == "HOLD_STOP_AT_PILOT10"

    # (c) Missing integrity receipts (`None` or `{}`) or `uncharged_calls > 0` MUST FAIL CLOSED!
    res_no_int = evaluate_pilot10_expansion_gates(records, integrity_flags=None)
    assert res_no_int["gates"]["integrity"]["pass"] is False
    assert res_no_int["release_additional_600_remaining25_calls"] is False

    bad_int = dict(integrity_ok, uncharged_calls=1)
    res_uncharged = evaluate_pilot10_expansion_gates(records, integrity_flags=bad_int)
    assert res_uncharged["gates"]["integrity"]["pass"] is False
    assert res_uncharged["release_additional_600_remaining25_calls"] is False

    # (d) Frozen SMAPE tie tolerance `1e-4` drops strict wins from 7/10 to 5/10 -> HOLD!
    records_tie_fail = json.loads(json.dumps(records))
    for idx in (5, 6):
        records_tie_fail[idx]["arms"]["Zero_Token_Full_Twin_v2_Hard"]["score"]["primary_heldout_smape"] = 0.12 + 5e-5
    res_tie = evaluate_pilot10_expansion_gates(records_tie_fail, integrity_flags=integrity_ok)
    assert res_tie["gates"]["breadth_vs_matched_twin"]["pass"] is False
    assert res_tie["release_additional_600_remaining25_calls"] is False


# ---------------------------------------------------------------------------
# 6. P1-2b Bound Checkpoint Validation & CLI Runner Idempotency Tests
# ---------------------------------------------------------------------------

def test_p1_2b_bound_checkpoint_rejection_and_cli_runner_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies P1-2b & CLI runner:
      1. Fails closed immediately in `pilot10_live` mode if `CODEX_ROUTER_ACCOUNT != "zl701465"`.
      2. `_load_valid_checkpoint` strictly rejects mock-mode checkpoints in `pilot10_live`, zero-slot
         paid records, wrong `panel_manifest_sha256`, wrong `effort`, and non-`zl701465` live slot logs.
      3. On writable host filesystems, executes `run_pipeline(mode="mock_parity", max_models=1)` end-to-end
         in `spawn` subprocesses and verifies bound checkpoint reuse (`reused_from_checkpoint=True`).
    """
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "wrong_account")
    with pytest.raises(RuntimeError, match="zl701465"):
        run_pipeline(mode="pilot10_live")

    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "zl701465")

    sample_xml = "<sbml/>"
    sample_sha = hashlib.sha256(sample_xml.encode("utf-8")).hexdigest()
    manifest_sha = "f" * 64
    valid_live_ckpt = {
        "status": "locked_complete",
        "cell_kind": "paid",
        "mode": "pilot10_live",
        "model_id": "BIOMD0000000076",
        "arm": "Hegel_v2_Full",
        "effort": "medium",
        "panel_manifest_sha256": manifest_sha,
        "expected_slots": 4,
        "actual_slots": 4,
        "total_cli_launches": 4,
        "pred_xml": sample_xml,
        "locked_xml_sha256": sample_sha,
        "abstained": False,
        "budget": {"forward_sims": 10},
        "llm_slot_logs": [{"slot": i, "cli_launches": 1, "account": "zl701465"} for i in range(4)],
    }

    def _check_checkpoint_matrix(write_and_load_fn) -> None:
        # Exact bound checkpoint passes
        assert write_and_load_fn(
            valid_live_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is not None

        # 1. Mock-mode checkpoint loaded in `pilot10_live` -> REJECTED!
        mock_ckpt = dict(valid_live_ckpt, mode="mock_parity")
        assert write_and_load_fn(
            mock_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is None

        # 2. Zero-slot record loaded for paid arm (`expected_slots=4`) -> REJECTED!
        zero_slot_ckpt = dict(valid_live_ckpt, actual_slots=0, total_cli_launches=0, llm_slot_logs=[])
        assert write_and_load_fn(
            zero_slot_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is None

        # 3. Wrong `panel_manifest_sha256` -> REJECTED!
        assert write_and_load_fn(
            valid_live_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256="0" * 64,
            expected_slots=4,
        ) is None

        # 4. Wrong account inside `pilot10_live` slot log -> REJECTED!
        bad_acct_ckpt = dict(
            valid_live_ckpt,
            llm_slot_logs=[{"slot": i, "cli_launches": 1, "account": "other"} for i in range(4)],
        )
        assert write_and_load_fn(
            bad_acct_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is None

        # 5. Circuit-breaker terminal 4-slot episode `[1,1,1,0]` -> ACCEPTED (never re-run on resume!)
        cb_ckpt = dict(
            valid_live_ckpt,
            total_cli_launches=3,
            llm_slot_logs=[
                {"slot": 0, "cli_launches": 1, "account": "zl701465"},
                {"slot": 1, "cli_launches": 1, "account": "zl701465"},
                {"slot": 2, "cli_launches": 1, "account": "zl701465"},
                {"slot": 3, "cli_launches": 0, "account": "zl701465"},
            ],
        )
        assert write_and_load_fn(
            cb_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is not None

        # 6. Overrun 5-launch checkpoint (`total_cli_launches > expected_slots`) -> REJECTED!
        over_ckpt = dict(
            valid_live_ckpt,
            total_cli_launches=5,
            llm_slot_logs=[
                {"slot": 0, "cli_launches": 2, "account": "zl701465"},
                {"slot": 1, "cli_launches": 1, "account": "zl701465"},
                {"slot": 2, "cli_launches": 1, "account": "zl701465"},
                {"slot": 3, "cli_launches": 1, "account": "zl701465"},
            ],
        )
        assert write_and_load_fn(
            over_ckpt,
            expected_mode="pilot10_live",
            expected_model_id="BIOMD0000000076",
            expected_arm="Hegel_v2_Full",
            expected_effort="medium",
            expected_manifest_sha256=manifest_sha,
            expected_slots=4,
        ) is None

    if not _host_tempdir_is_writable():
        # Read-only audit mount path: validate full `_load_valid_checkpoint` matrix via virtual Path
        v_payload = {"txt": ""}
        v_path = Path("/virtual_ro_ckpt/cell.json")
        orig_exists = Path.exists
        orig_read = Path.read_text

        with (
            patch.object(Path, "exists", lambda self: True if self == v_path else orig_exists(self)),
            patch.object(Path, "read_text", lambda self, *a, **kw: v_payload["txt"] if self == v_path else orig_read(self, *a, **kw)),
        ):
            def _virtual_check(obj: dict[str, Any], **expect_kw: Any) -> dict[str, Any] | None:
                v_payload["txt"] = json.dumps(obj)
                return _load_valid_checkpoint(v_path, **expect_kw)

            _check_checkpoint_matrix(_virtual_check)
        return

    with tempfile.TemporaryDirectory(prefix="hegel_v2_ckpt_test_") as td:
        tmp_dir = Path(td)
        probe_path = tmp_dir / "probe_ckpt.json"

        def _disk_check(obj: dict[str, Any], **expect_kw: Any) -> dict[str, Any] | None:
            probe_path.write_text(json.dumps(obj), encoding="utf-8")
            return _load_valid_checkpoint(probe_path, **expect_kw)

        _check_checkpoint_matrix(_disk_check)

        ckpt_dir = tmp_dir / "ckpts"
        out_json_1 = tmp_dir / "out1.json"
        summary1 = run_pipeline(
            mode="mock_parity",
            workers=1,
            effort="medium",
            checkpoint_dir=ckpt_dir,
            output_json=out_json_1,
            max_models=1,
        )
        assert summary1["paid_llm_calls_spent"] == 0
        assert summary1["uncharged_calls"] == 0
        assert summary1["deferred_scoring_enforced"] is True
        # Incomplete 1-model subset MUST evaluate to HOLD_STOP_AT_PILOT10 under hardened P1-4b gate!
        assert summary1["pilot10_expansion_gate_evaluation"]["verdict"] == "HOLD_STOP_AT_PILOT10"
        rec1 = summary1["records"][0]
        for arm in PAID_SIX_ARMS:
            assert rec1["arms"][arm]["reused_from_checkpoint"] is False
            assert rec1["arms"][arm]["actual_slots"] == 4
            assert rec1["arms"][arm]["total_cli_launches"] == 4

        out_json_2 = tmp_dir / "out2.json"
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
