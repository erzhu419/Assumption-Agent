#!/usr/bin/env python3
"""Offline Track-2 regression suite using mock proposals, live Lean and in-memory checkpoints."""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2 import run_track2_neural as track2
from cai_v2.lean_backend import LeanVerifierBackend, get_initial_state, reflect_types_and_relations
from cai_v2.upstream_dag import UpstreamDAGIndex
from cai_v2.run_track2_neural import (
    TRACK2_ARMS,
    analyze_round1_backward_constraints,
    analyze_track2_experiment,
    run_single_track2_stream,
    sanitize_candidate_tactic,
    validate_track2_checkpoint,
)


def test_t1_sanitizer_soundness() -> None:
    for bad in (
        "sorry",
        "simp; admit",
        "axiom cheat : False\nexact cheat.elim",
        "set_option debug.skipKernelTC true\nrfl",
        "theorem sneaky : True := by trivial\nrfl",
    ):
        clean, rej = sanitize_candidate_tactic(bad)
        assert clean is None and rej is not None, f"Failed to block unsafe tactic: {bad!r}"

    # Comment mentioning `sorry` MUST NOT falsely reject a valid tactic
    clean_ok, rej_ok = sanitize_candidate_tactic("-- do not use sorry\n  rfl")
    assert clean_ok is not None and rej_ok is None and "rfl" in clean_ok

    # Strips accidental matching `theorem foo := by` wrapper cleanly AND preserves internal `have ... := by`!
    clean_w, _ = sanitize_candidate_tactic(
        "```lean4\ntheorem foo : True := by\n  have h : 1 = 1 := by rfl\n  trivial\n```",
        allowed_header_names=("foo",),
    )
    assert clean_w == "have h : 1 = 1 := by rfl\ntrivial", f"Unexpected wrapper strip: {clean_w!r}"
    # Internal `have ... := by` without outer theorem wrapper stays intact!
    clean_h, _ = sanitize_candidate_tactic("have h : 1 = 1 := by rfl\nsimp [h]")
    assert clean_h == "have h : 1 = 1 := by rfl\nsimp [h]", f"Corrupted have:=by: {clean_h!r}"
    for token in (
        "#eval", "#print", "#check", "#reduce", "by_elab", "run_tac", "run_meta", "include_str",
        "IO.println", "System.FilePath", "Lean.Elab", "Lean.Meta", "Lean.Core", "TacticM", "MetaM",
        "CoreM", "unsafe", "implemented_by", "extern", "partial", "opaque", "macro_rules",
        "declare_syntax_cat", "open_locale", "local example", "scoped example", "universe", "variable",
        "section", "end", "inductive", "structure", "class", "abbrev", "noncomputable", "private", "protected",
    ):
        assert sanitize_candidate_tactic(f"first | {token}")[0] is None, token
    assert sanitize_candidate_tactic("rfl /- run_tac and IO. -/")[0] is not None
    body = "    intro h\n    exact h"
    for wrapped in (body, "\n" + body + "\n", "```lean4\n" + body + "\n```"):
        assert sanitize_candidate_tactic(wrapped) == ("intro h\nexact h", None)
    # Multibyte Lean input distinguishes the byte budget from a character limit.
    at_cap = "rfl --" + "α" * 2045
    assert len(at_cap.encode()) == 4096
    assert sanitize_candidate_tactic(at_cap)[0] is not None
    assert sanitize_candidate_tactic(at_cap + "α")[0] is None
    print("[PASS] T1: Tactic sanitizer blocks sorry/admit/axiom/set_option/extra-decls while preserving have:=by & comments!")


class _MockProposer:
    """Deterministic mock proposer recording every prompt per arm & round for strict separation verification."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def propose(self, prompt: str, k: int = 4, allowed_header_names=()) -> dict:
        self.prompts.append(prompt)
        is_r2 = (
            "Previous Round-1 attempts FAILED" in prompt
            or "BACKWARD CONSTRAINT CARVING" in prompt
            or "fresh, diverse Lean 4 tactic proof candidates" in prompt
        )
        if "Target theorem (clean name `_cv2_t1`" in prompt:
            cands = [{"strategy": "direct", "tactic": "cases xs; rfl"}]
        elif "Target theorem (clean name `_cv2_t2`" in prompt:
            if not is_r2:
                # Deliberately fail Round 1 with an unknown constant + partial unsolved goals!
                cands = [
                    {"strategy": "bad_const", "tactic": "exact FakeMathlib.magic_lemma"},
                    {"strategy": "partial", "tactic": "cases xs"},
                ]
            else:
                guard = "have prev := _cv2_t1 xs"
                if "Previously proved theorems in this module" not in prompt:
                    guard = f"fail_if_success {guard}"
                cands = [{"strategy": "fixed", "tactic": guard + "\ncases xs; simp"}]
        else:
            cands = [{"strategy": "fallback", "tactic": "rfl"}]
        return _mock_response(prompt, cands[:k], k)


def _mock_response(prompt, cands, k):
    return {
        "ok": True, "error": "", "candidates": cands, "rejected": [],
        "physical_llm_attempts": 1, "raw_candidates_returned": k, "rejected_candidates": 0,
        "duplicate_candidates": k - len(cands), "candidates_generated": len(cands),
        "wall_ms": 1.0, "input_tokens": 50, "cached_input_tokens": 0, "output_tokens": 10,
        "returned_models": ["mock"], "prompt_chars": len(prompt),
    }


def _config():
    return {"model": "mock", "effort": "low", "max_rounds": 2, "k_per_round": 4,
            "lean_timeout_s": 4.0, "lean_workers": 2, "llm_timeout_s": 90,
            "max_retries": 2, "protocol_version": track2.TRACK2_PROTOCOL_VERSION}


def _synthetic_module(family=0, module=0):
    label = f"F{family}_M{module}"
    return {
        "family": f"Fam{family}", "label": label, "module": f"M/{label}.lean",
        "extra_imports": [], "track2_neural_panel_indices": list(range(5)),
        "targets": [
            {"name": f"t{k}", "clean_name": f"_t{k}", "fq_name": f"{label}.t{k}",
             "sig": f"theorem _t{k} : True", "section_vars": [], "never_exposed_in_dev": True}
            for k in range(5)
        ],
    }


def _module_meta(mod):
    return {"module_name": mod["label"], "imports": ["import Init"], "preamble_decls": []}


def _synthetic_replay(meta, extra_imports, accepted_pairs, **kwargs):
    return {"ok": True, "rc": 0, "timed_out": False, "has_axiom_decl": False,
            "expected_count": len(accepted_pairs), "replayed_count": len(accepted_pairs),
            "bad_axioms": [], "replay_ms": 1.0, "error_tail": ""}


def _synthetic_context(mod):
    return {"meta": _module_meta(mod), "init_states": [{"goal": "True"} for _ in mod["targets"]],
            "target_rows": mod["targets"], "upstream_idx": None, "type_info": {}}


@contextmanager
def _synthetic_runner(modules):
    by_path = {mod["module"]: mod for mod in modules}

    def parse(path, **kwargs):
        mod = by_path[path]
        return _module_meta(mod), mod["targets"]

    with patch.object(track2, "parse_file_preamble_and_theorems", side_effect=parse), \
         patch.object(track2, "build_arm_prompt", side_effect=lambda **kw: kw["row"]["clean_name"]), \
         patch.object(track2, "certify_full_arm_replay", side_effect=_synthetic_replay), \
         patch.object(track2, "LeanVerifierBackend") as backend:
        verifier = backend.return_value.__enter__.return_value
        verifier.check_tactic_verified.side_effect = lambda m, ei, row, tac, **kwargs: (
            tac == "trivial", 0.5, "" if tac == "trivial" else "error: tactic failed", False, [])
        yield


def _synthetic_cell(mod, arm, solves):
    def propose(prompt, k, **kwargs):
        tactic = "trivial" if prompt in solves else "rfl"
        return _mock_response(prompt, [{"strategy": "direct", "tactic": tactic}], k)

    return run_single_track2_stream(
        mod_spec=mod, manifest_sha="fixture", arm=arm, proposer=Mock(propose=propose),
        config=_config(), prepared_module_ctx=_synthetic_context(mod),
    )


def test_t2_checkpoint_validator_fail_closed():
    mod = _synthetic_module()
    arm = TRACK2_ARMS[3]
    with _synthetic_runner([mod]):
        def validate(payload):
            return validate_track2_checkpoint(
                payload, expected_sha="fixture", expected_config=_config(), mod_spec=mod, expected_arm=arm,
            )

        valid = _synthetic_cell(mod, arm, {"_t0"})
        assert validate(valid) == (True, "ok")
        row = ("per_theorem", 0)
        rnd = (*row, "rounds", 0)
        cert = ("replay_certified",)
        for path, value in (
            (("schema_version",), "old"), (("solved",), True), (("total_llm_calls",), 99),
            (("total_physical_llm_attempts",), 0), (("total_output_tokens",), 0),
            (("config", "lean_workers"), True), (("config", "llm_timeout_s"), 240),
            (("config", "max_retries"), 1), (("config", "protocol_version"), "legacy"),
            ((*row, "solved_round"), 0), (("per_theorem", 1, "solved_round"), 2),
            ((*row, "llm_calls"), 3), ((*row, "candidates_generated"), 5),
            ((*row, "candidates_verified"), 2), ((*row, "input_tokens"), True),
            ((*row, "rounds"), []), ((*rnd, "llm_ok"), False),
            ((*row, "llm_wall_ms"), float("nan")), ((*row, "fq_name"), "other"),
            ((*row, "clean_name"), "_other"), ((*row, "sig"), "theorem _t0 : False"),
            ((*row, "section_vars"), ["variable (x : Nat)"]), ((*row, "win_tactic"), "exact True.intro"),
            ((*row, "win_axioms"), ["propext"]), ((*row, "win_axioms"), ["sorryAx"]),
            ((*cert, "ok"), False), ((*cert, "rc"), False), ((*cert, "expected_count"), True),
            ((*cert, "pairs_sha256"), "0" * 64), ((*cert, "header_sha256"), "0" * 64),
            ((*cert, "replay_mode"), "independent"),
        ):
            changed = copy.deepcopy(valid)
            obj = changed
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            if path == (*row, "win_tactic"):
                changed["per_theorem"][0]["rounds"][0]["attempts"][0]["tactic"] = value
            result, reason = validate(changed)
            assert not result, f"Validator accepted mutation at {path}"
            if path == (*row, "win_tactic") or (path == (*row, "win_axioms") and value == ["propext"]):
                assert reason == "replay_pairs_mismatch", reason
        changed = copy.deepcopy(valid)
        del changed["replay_certified"]["bad_axioms"]
        assert not validate(changed)[0]
        changed = copy.deepcopy(valid)
        for obj in (changed, changed["per_theorem"][0], changed["per_theorem"][0]["rounds"][0]):
            obj["returned_models"] = ["different-model"]
        assert not validate(changed)[0]
        # The canonical source is independent of both the saved row and its saved hash.
        altered = copy.deepcopy(mod)
        altered["targets"][0]["sig"] = "theorem _t0 : False"
        with patch.object(track2, "parse_file_preamble_and_theorems", return_value=(
            _module_meta(altered), altered["targets"],
        )):
            assert not validate(valid)[0]
    print("[PASS] T2: Checkpoint accounting, protocol, model provenance and replay tamper checks")


def test_t3_live_lean_arm_separation_and_replay() -> None:
    meta = {
        "rel_path": "Init/Data/Array/Basic.lean",
        "module_name": "Init.Data.Array.Basic",
        "is_module": False,
        "imports": ["import Init.Data.Array.Basic"],
        "preamble_decls": [],
        "namespaces": [],
    }
    row1 = {
        "name": "t1", "fq_name": "Mock.t1", "clean_name": "_cv2_t1", "short_name": "t1",
        "sig": "theorem _cv2_t1 (xs : Array Nat) : xs.toList = xs.toList",
        "section_vars": [],
    }
    row2 = {
        "name": "t2", "fq_name": "Mock.t2", "clean_name": "_cv2_t2", "short_name": "t2",
        "sig": "theorem _cv2_t2 (xs : Array Nat) : (Array.mk xs.toList) = xs",
        "section_vars": [],
    }
    raw_sts = [get_initial_state(meta, [], r)[0] for r in (row1, row2)]
    ti = reflect_types_and_relations(meta, [], raw_sts)
    sts = [get_initial_state(meta, [], r, type_info=ti)[0] for r in (row1, row2)]
    uidx = UpstreamDAGIndex("Init/Data/Array/Lemmas.lean", meta["imports"], max_depth=2, max_files=20)
    mod_spec = {
        "family": "MockFam", "label": "MockMod", "module": "Init/Data/Array/Basic.lean",
        "extra_imports": [],
        "track2_neural_panel_indices": [0, 1],
        "targets": [{"fq_name": "Mock.t1"}, {"fq_name": "Mock.t2"}],
    }
    prep = {"meta": meta, "target_rows": [row1, row2], "init_states": sts, "type_info": ti, "upstream_idx": uidx}
    cfg = _config()

    seen_prompts: dict[str, list[str]] = {}
    for arm in TRACK2_ARMS:
        mp = _MockProposer()
        real_eval = LeanVerifierBackend.eval_code_structured
        with patch.object(track2, "parse_file_preamble_and_theorems", return_value=(meta, [row1, row2])), \
             patch.object(track2, "certify_full_arm_replay", wraps=track2.certify_full_arm_replay) as replay, \
             patch.object(LeanVerifierBackend, "eval_code", side_effect=AssertionError("extra Lean evaluation")), \
             patch.object(LeanVerifierBackend, "eval_code_structured", autospec=True, side_effect=real_eval) as ev:
            res = run_single_track2_stream(
                mod_spec=mod_spec, manifest_sha="mock_sha", arm=arm,
                proposer=mp, config=cfg, prepared_module_ctx=prep,
            )
            ok_v, reason = validate_track2_checkpoint(
                res, expected_sha="mock_sha", expected_config=cfg, mod_spec=mod_spec, expected_arm=arm,
            )
        assert ev.call_count == res["total_candidates_verified"] == 4, (arm, ev.call_count)
        replay_batches = [[r["fq_name"] for r, _ in call.args[2]] for call in replay.call_args_list]
        independent = arm in TRACK2_ARMS[:2]
        assert replay_batches == ([["Mock.t1"], ["Mock.t2"]] if independent else [["Mock.t1", "Mock.t2"]])
        assert res["replay_certified"]["replay_mode"] == ("independent" if independent else "cumulative")
        assert ok_v, f"Arm {arm} failed validation: {reason}"
        assert res["solved"] == 2 and res["solved_round1"] == 1 and res["solved_round2"] == 1
        assert res["replay_certified"]["ok"] is True and res["replay_certified"]["replayed_count"] == 2
        seen_prompts[arm] = mp.prompts

    # Verify strict prompt separation on Theorem 2 Round 1 (index 1) & Round 2 (index 2)!
    assert "Relevant strictly-upstream lemmas" not in seen_prompts["N0_PlainPassK"][1]
    assert "Lean error:" not in seen_prompts["N0_PlainPassK"][2]

    assert "Relevant strictly-upstream lemmas" not in seen_prompts["N1_ErrorRetry"][1]
    assert "Previous Round-1 attempts FAILED" in seen_prompts["N1_ErrorRetry"][2]

    assert "Relevant strictly-upstream lemmas" in seen_prompts["N2_RAG_Continual"][1]
    assert "Previously proved theorems in this module" in seen_prompts["N2_RAG_Continual"][1]
    assert "Reflected Type & Carrier Structure Geometry" not in seen_prompts["N2_RAG_Continual"][1]
    assert "Verified proof patterns" not in seen_prompts["N2_RAG_Continual"][1]

    assert "Reflected Type & Carrier Structure Geometry" in seen_prompts["N3_Hegel_Bidirectional"][1]
    assert "Verified proof patterns that ALREADY succeeded" in seen_prompts["N3_Hegel_Bidirectional"][1]
    assert "BACKWARD CONSTRAINT CARVING" in seen_prompts["N3_Hegel_Bidirectional"][2]
    assert "FakeMathlib.magic_lemma" in seen_prompts["N3_Hegel_Bidirectional"][2]
    assert "BEST PARTIAL PROGRESS CUT-POINT" in seen_prompts["N3_Hegel_Bidirectional"][2]

    assert "grind" not in seen_prompts[TRACK2_ARMS[0]][2] and "omega" not in seen_prompts[TRACK2_ARMS[0]][2]
    for arm in TRACK2_ARMS[1:]:
        assert seen_prompts[arm][2].count("Lean error:") == 2
    print("[PASS] T3: Live Lean verified all four arms, budget parity and independent/cumulative replay")


def test_t4_backward_carving_error_isolation():
    upstream = Mock()
    goal_lemma = {"name": "CurrentGoal.helper", "body": "CurrentGoal"}
    upstream.retrieve.return_value = [{"name": "P.helper", "body": "P"}, goal_lemma]
    wormholes = Mock()
    wormholes.retrieve_carrier_premises.return_value = {"per_var": [{"all_h_bridges": ["P.bridge"]}]}

    def analyze(failures):
        return analyze_round1_backward_constraints(
            type_info={}, upstream_idx=upstream, wormholes=wormholes, round1_failures=failures,
        )

    bad = [{"tactic": "cases x\nexact Missing", "raw_out": (
        "error: Unknown identifier `Missing`\nerror: unsolved goals\n⊢ Poison")}]
    result = analyze(bad)
    assert result["best_cut"] is None and result["forbidden_consts"] == ["Missing"]
    upstream.retrieve.assert_not_called()
    for diagnostic in ("unexpected token ')'", "unknown tactic", "unknown tactic `bogus`"):
        result = analyze([{"tactic": "intro n\nbogus", "raw_out": (
            "error: " + diagnostic + "\nerror: unsolved goals\n⊢ Poison")}])
        assert result["best_cut"] is None and "intro" not in result["forbidden_tactics"]
        if "`bogus`" in diagnostic:
            assert "bogus" in result["forbidden_tactics"]
    clean = {"tactic": "constructor", "raw_out": (
        "info: trace_state\n⊢ EarlierGoal\nerror: unsolved goals\n⊢ FirstGoal\n"
        "error: unsolved goals\nh : P\n⊢ CurrentGoal\ninfo: trace_state\n⊢ LaterTrace")}
    result = analyze([*bad, clean])
    cut = result["best_cut"]
    assert cut["prefix"] == "constructor" and cut["n_residual_goals"] == 1
    assert cut["residual_goal"]["goal"] == "CurrentGoal" and cut["residual_goal"]["hyps"] == [("h", "P")]
    assert result["residual_bridges"] == ["P.bridge"] and result["residual_lemmas"] == [goal_lemma]
    query = upstream.retrieve.call_args.args[0]
    assert "CurrentGoal" in query and "P" in query and "EarlierGoal" not in query
    assert wormholes.retrieve_carrier_premises.call_args.args[0] == cut["residual_goal"]
    print("[PASS] T4: Mixed Lean errors exclude cuts and retrieval uses the final residual goal")


def test_t5_domain_neutrality_and_exact_gate() -> None:
    src = (WT / "cai_v2/run_track2_neural.py").read_text(encoding="utf-8")
    for forbidden in ("Nat_MinMax", "Int_Lemmas", "Fin_Lemmas", "BitVec_Lemmas", "DTreeMap", "HashMap", "List.mem_toArray"):
        assert forbidden not in src, f"Domain/Holdout hardcoding leaked into run_track2_neural.py: {forbidden}"

    modules = [_synthetic_module(f, m) for f in range(5) for m in range(4)]
    manifest = {"manifest_sha256": "fixture", "modules": modules}
    root = Path("/in-memory-track2")
    symbolic = root / "symbolic"
    files = {}
    with _synthetic_runner(modules), \
         patch.object(track2, "STAGE2B_PRIMARY_DIR", symbolic), \
         patch.object(Path, "is_dir", lambda path: False), \
         patch.object(Path, "exists", lambda path: path in files), \
         patch.object(Path, "is_file", lambda path: path in files), \
         patch.object(Path, "read_text", lambda path, **kwargs: files[path]):
        for i, mod in enumerate(modules):
            for arm in TRACK2_ARMS:
                solves = {"_t0", "_t1"}
                if arm == TRACK2_ARMS[3] and i in (0, 4, 8, 12):
                    solves.add("_t2")
                files[root / f"{mod['label']}__{arm}.json"] = json.dumps(_synthetic_cell(mod, arm, solves))
        for delta, verdict in [(4, "FAIL"), (5, "PASS")]:
            if delta == 5:
                mod, arm = modules[16], TRACK2_ARMS[3]
                files[root / f"{mod['label']}__{arm}.json"] = json.dumps(_synthetic_cell(mod, arm, {"_t0", "_t1", "_t2"}))
            report = analyze_track2_experiment(manifest, root, TRACK2_ARMS, _config(), n_boot=2000)
            assert report["valid_checkpoints"] == 80
            assert report["comparisons"]["N3_vs_N2_RAG_Continual"]["delta_pp"] == delta
            assert report["gates"]["G1_beat_all_baselines_5pp"] == verdict
            assert report["gates"]["ROUTE_A_OVERALL"] == verdict, report["gates"]
        argv = ["track2", "--analyze-only", "--exp-name", root.name, "--n-boot", "100",
                "--model", "mock", "--lean-workers", "2"]
        with patch.object(track2, "TRACK2_RESULTS_ROOT", root.parent), \
             patch.object(track2, "load_verified_manifest", return_value=manifest), \
             patch.object(track2, "_atomic_write_json") as write, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            for args, name, cells in [
                (["--modules", modules[0]["label"]], "_TRACK2_SUMMARY_PARTIAL.json", 4),
                (["--arms", TRACK2_ARMS[0]], "_TRACK2_SUMMARY_PARTIAL.json", 20),
                ([], "_TRACK2_SUMMARY.json", 80),
            ]:
                with patch.object(sys, "argv", argv + args):
                    track2.main()
                path, summary = write.call_args.args
                assert path == root / name and summary["valid_checkpoints"] == cells
            for args in (["--modules", "missing"], ["--modules", ""], ["--arms", ",".join(TRACK2_ARMS[:1] * 2)]):
                with patch.object(sys, "argv", argv + args), _expect_raises(ValueError):
                    track2.main()
            for args in (["--max-rounds", "1"], ["--k-per-round", "2"], ["--lean-timeout-s", "nan"],
                         ["--llm-timeout-s", "0"], ["--lean-workers", "0"], ["--concurrency", "0"]):
                with patch.object(sys, "argv", argv + args), _expect_raises(SystemExit):
                    track2.main()
            assert write.call_count == 3

        # A present but unrelated symbolic checkpoint must stop the hybrid calculation.
        fake_symbolic = symbolic / f"{modules[0]['label']}__source__CTMR_Flat.json"
        files[fake_symbolic] = "{}"
        with patch.object(Path, "is_dir", lambda path: path == symbolic), \
             patch.object(track2.run_stage2b_holdout, "validate_checkpoint",
                          wraps=track2.run_stage2b_holdout.validate_checkpoint) as symbolic_validator:
            with _expect_raises(RuntimeError):
                analyze_track2_experiment(manifest, root, TRACK2_ARMS, _config(), n_boot=100)
            symbolic_validator.assert_called_once_with(
                {}, expected_sha="fixture", expected_budget=track2.run_stage2b_holdout.BUDGET_PROFILES["wall_only_5s"],
                expected_backend="persistent", expected_n_workers=4, mod_spec=modules[0],
                expected_ordering="source", expected_arm="CTMR_Flat",
            )
    print("[PASS] T5: Domain neutrality and Route A at +4/100 (FAIL) and +5/100 (PASS) in memory")


@contextmanager
def _expect_raises(error):
    try:
        yield
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


@contextmanager
def _mock_cli(attempts):
    """Route CLI input and output through memory without spawning a router or process."""
    files = {}
    launches = []
    catalog = json.dumps({"models": [{"slug": "mock", "shell_type": "disabled"}]})

    def launch(cmd, **kwargs):
        assert kwargs["start_new_session"] is True
        assert "--ignore-user-config" in cmd and "exec" in cmd
        assert kwargs["env"].get("CODEX_HOME") == track2.os.environ.get("CODEX_HOME")
        catalog_setting = next(setting for setting in cmd if setting.startswith("model_catalog_json="))
        catalog_path = Path(json.loads(catalog_setting.split("=", 1)[1]))
        assert files[catalog_path] == catalog
        launches.append(cmd)
        output, response, rc = attempts[len(launches) - 1]
        if response is not None:
            files[Path(cmd[cmd.index("--output-last-message") + 1])] = json.dumps(response)
        proc = Mock(returncode=rc)

        def communicate(*args, **kwargs_):
            kwargs["stdout"].write(output.encode())
            return None, None

        proc.communicate.side_effect = communicate
        return proc

    def stat(path):
        if path not in files:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_size=len(files[path].encode()))

    with patch.object(track2, "_tool_free_catalog", return_value=catalog), \
         patch.object(track2.tempfile, "TemporaryFile", side_effect=lambda *args, **kw: BytesIO()), \
         patch.object(track2.tempfile, "TemporaryDirectory", return_value=nullcontext("/in-memory-cli")), \
         patch.object(Path, "write_text", lambda path, data, **kwargs: files.__setitem__(path, data)), \
         patch.object(Path, "exists", lambda path: path in files), \
         patch.object(Path, "is_file", lambda path: path in files), \
         patch.object(Path, "stat", stat), \
         patch.object(Path, "read_text", lambda path, **kwargs: files[path]), \
         patch.object(Path, "unlink", lambda path, **kwargs: files.pop(path, None)), \
         patch.object(track2.subprocess, "Popen", side_effect=launch):
        yield launches


def _verify_catalog_preflight():
    metadata = {
        "slug": "mock", "shell_type": "default", "experimental_supported_tools": ["run_command"],
        "apply_patch_tool_type": "freeform", "tool_mode": "code_mode", "multi_agent_version": "v2",
        "node_repl_disabled": False, "supports_search_tool": True, "multi_agent_tools_in_code_mode": True,
        "context_window": 1000,
    }
    bundled = {"models": [{"slug": "unrelated"}, metadata]}
    sentinel = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "inventory"}]}
    cases = [
        ("mock", [], [sentinel], None),
        ("missing", [], [sentinel], track2.ProposerTransportError),
        ("mock", [{"name": "inherited"}], [sentinel], track2.ToolIsolationViolationError),
        ("mock", [], [{"type": "additional_tools", "tools": [{"name": "inherited"}]}, sentinel],
         track2.ToolIsolationViolationError),
        ("mock", [], [{}], track2.ProposerTransportError),
    ]
    for model, servers, prompt_input, error in cases:
        proposer = track2.CodexTacticProposer(model=model)
        results = [(0, json.dumps(reply), "", False) for reply in (bundled, servers, prompt_input)]
        with patch.object(track2.tempfile, "TemporaryDirectory", return_value=nullcontext("/in-memory-inventory")), \
             patch.object(Path, "write_text") as write, patch.object(proposer, "_run_attempt", side_effect=results) as cli:
            if error:
                with _expect_raises(error):
                    track2._tool_free_catalog(proposer, {})
            else:
                catalog = track2._tool_free_catalog(proposer, {})
                assert json.loads(catalog)["models"] == [dict(
                    metadata, shell_type="disabled", experimental_supported_tools=[], apply_patch_tool_type=None,
                    tool_mode=None, multi_agent_version=None, node_repl_disabled=True, supports_search_tool=False,
                    multi_agent_tools_in_code_mode=False,
                )]
                assert write.call_args.args[0] == catalog
                commands = [entry.args[0] for entry in cli.call_args_list]
                assert commands[0][-3:] == ["debug", "models", "--bundled"]
                assert commands[1][-3:] == ["mcp", "list", "--json"]
                assert commands[2][-3:] == ["debug", "prompt-input", "inventory"]
                for entry in cli.call_args_list:
                    assert entry.args[2]["CODEX_HOME"] == "/in-memory-inventory"


def test_t6_cli_isolation_and_accounting():
    _verify_catalog_preflight()
    valid = {"candidates": [
        {"strategy": f"s{i}", "tactic": tactic} for i, tactic in enumerate(("rfl", "rfl", "sorry", "simp"))
    ]}
    completed = json.dumps({"type": "turn.completed", "model": "mock",
                            "usage": {"input_tokens": 12, "cached_input_tokens": 1, "output_tokens": 5}})
    for kind in ("command_execution", "mcp_tool_call", "file_change", "web_search", "function_call", "tool_use"):
        event = json.dumps({"type": "item.completed", "item": {"type": kind}})
        with _mock_cli([(completed + "\n" + event, valid, 0)]) as launches:
            proposer = track2.CodexTacticProposer(model="mock")
            with _expect_raises(track2.ToolIsolationViolationError):
                proposer.propose("fixture")
            assert len(launches) == 1

    with _mock_cli([(completed, {}, 0), (completed, valid, 0)]) as launches:
        proposer = track2.CodexTacticProposer(model="mock")
        with patch.object(proposer.stop_event, "wait", return_value=False):
            response = proposer.propose("fixture")
        assert response["ok"] is True and response["physical_llm_attempts"] == len(launches) == 2
        assert (response["input_tokens"], response["cached_input_tokens"], response["output_tokens"]) == (24, 2, 10)
        assert response["returned_models"] == ["mock"]
        assert (response["raw_candidates_returned"], response["rejected_candidates"],
                response["duplicate_candidates"], response["candidates_generated"]) == (4, 1, 1, 2)

    for attempt in ((completed, None, 0), (completed, {}, 0), ("invalid json", valid, 0), (completed, valid, 1)):
        with _mock_cli([attempt]):
            with _expect_raises(track2.ProposerTransportError):
                track2.CodexTacticProposer(model="mock", max_retries=0).propose("fixture")

    # Benign CLI advisory `item.completed` (type=error) must NOT trigger ToolIsolationViolationError,
    # whereas a quota error inside `item.completed` (type=error) MUST trip QuotaCircuitBreakerError!
    advisory = json.dumps({"type": "item.completed", "item": {"type": "error", "message": "Under-development features enabled: skip_host_skill_discovery."}})
    with _mock_cli([(advisory + "\n" + completed, valid, 0)]):
        res_adv = track2.CodexTacticProposer(model="mock").propose("fixture")
        assert res_adv["ok"] is True and res_adv["candidates_generated"] == 2
    quota_item = json.dumps({"type": "item.completed", "item": {"type": "error", "message": "insufficient_quota"}})
    with _mock_cli([(quota_item, valid, 1)]):
        with _expect_raises(track2.QuotaCircuitBreakerError):
            track2.CodexTacticProposer(model="mock").propose("fixture")

    for code in ("insufficient_quota", "quota_exceeded", "rate_limit_exceeded"):
        failed = json.dumps({"type": "turn.failed", "error": {"code": code}})
        with _mock_cli([(failed, valid, 1)]) as launches:
            proposer = track2.CodexTacticProposer(model="mock")
            with _expect_raises(track2.QuotaCircuitBreakerError):
                proposer.propose("fixture")
            with _expect_raises(track2.QuotaCircuitBreakerError):
                proposer.propose("fixture")
            assert proposer.stop_event.is_set() and len(launches) == 1

    with _mock_cli([(completed, {}, 0)]) as launches:
        proposer = track2.CodexTacticProposer(model="mock")

        def cancel_during_backoff(*args, **kwargs):
            proposer.stop_event.set()
            return True

        with patch.object(proposer.stop_event, "wait", side_effect=cancel_during_backoff):
            with _expect_raises(track2.QuotaCircuitBreakerError):
                proposer.propose("fixture")
        assert len(launches) == 1
    # A router group that ignores SIGTERM must be killed and reaped before another attempt.
    proc = Mock(pid=42, returncode=-9)
    proc.communicate.side_effect = [track2.subprocess.TimeoutExpired("mock", 2), ("", "")]
    with patch.object(track2.subprocess, "Popen", return_value=proc), \
         patch.object(track2.tempfile, "TemporaryFile", side_effect=lambda *args, **kw: BytesIO()), \
         patch.object(track2.time, "monotonic", side_effect=[0, 2, 3]), patch.object(track2.os, "killpg") as kill:
        proposer = track2.CodexTacticProposer(model="mock", timeout_s=1)
        _, _, _, timed_out = proposer._run_attempt(["mock"], "fixture", {}, Path("/in-memory-cli"))
        assert timed_out
        assert kill.call_args_list == [call(42, track2.signal.SIGTERM), call(42, track2.signal.SIGKILL)]
        assert proc.communicate.call_args_list == [call(timeout=2.0), call()]
    print("[PASS] T6: Tool events abort turns and retry accounting and quota cancellation are enforced")


def test_t7_cell_noncommit_and_retry():
    mod = _synthetic_module()
    context = _synthetic_context(mod)
    arm = TRACK2_ARMS[0]
    root = Path("/in-memory-run")
    checkpoint = root / f"{mod['label']}__{arm}.json"
    claim = checkpoint.with_suffix(".lock")
    files = {}
    proposer = Mock(stop_event=track2.threading.Event())

    def acquire(path, flags, mode):
        assert flags & track2.os.O_CREAT and flags & track2.os.O_EXCL
        if path in files:
            raise FileExistsError(path)
        files[path] = ""
        return 100

    def read(path, **kwargs):
        assert claim in files, "Checkpoint read occurred outside the claim"
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def run():
        return track2._run_track2_cell(root, mod, arm, "fixture", _config(), proposer, context)

    with _synthetic_runner([mod]), \
         patch.object(track2.os, "open", side_effect=acquire), \
         patch.object(track2.os, "fdopen", side_effect=lambda *args, **kw: StringIO()), \
         patch.object(Path, "read_text", read), \
         patch.object(Path, "write_text", lambda path, data, **kw: files.__setitem__(path, data)), \
         patch.object(Path, "unlink", lambda path, **kw: files.pop(path)), \
         patch.object(track2.os, "replace", side_effect=lambda src, dst: files.__setitem__(dst, files.pop(src))):
        proposer.propose.return_value = {"ok": False, "error": "response missing"}
        with _expect_raises(track2.ProposerTransportError):
            run()
        assert files == {} and proposer.propose.call_count == 1
        files[claim] = "other holder"
        with _expect_raises(RuntimeError):
            run()
        assert files == {claim: "other holder"} and proposer.propose.call_count == 1
        del files[claim]
        proposer.propose.side_effect = lambda prompt, k, **kw: _mock_response(
            prompt, [{"strategy": "direct", "tactic": "trivial"}], k)
        with patch.object(track2.os, "replace", side_effect=OSError("simulated write failure")):
            with _expect_raises(OSError):
                run()
        assert files == {}
        run()
        assert set(files) == {checkpoint} and json.loads(files[checkpoint])["solved"] == 5
        proposer.propose.reset_mock()
        assert run() is None
        proposer.propose.assert_not_called()

    # Both stages of initial-state extraction and the prepared-context entry point must fail early.
    with _synthetic_runner([mod]), patch.object(track2, "reflect_types_and_relations", return_value={}):
        for which in ("raw", "reflected"):
            def get_state(meta, extra_imports, row, **kw):
                bad = row["clean_name"] == "_t2" and (("type_info" in kw) == (which == "reflected"))
                return {"goal": "  " if bad else "True"}, ""
            with patch.object(track2, "get_initial_state", side_effect=get_state):
                with _expect_raises(RuntimeError):
                    track2.prepare_module_context(mod)
        context["init_states"][-1]["goal"] = " "
        with _expect_raises(RuntimeError):
            run_single_track2_stream(mod_spec=mod, manifest_sha="fixture", arm=arm, proposer=proposer,
                                     config=_config(), prepared_module_ctx=context)
        proposer.propose.assert_not_called()
    print("[PASS] T7: Transport failures leave cells retryable, claims and failed writes clean up, empty goals abort")


def test_t8_round5_reaudit_closures():
    # 1) Inline `by ` multiline alignment preserved (`P1-2`)
    clean_inline, rej = sanitize_candidate_tactic("by intro h\n   exact h")
    assert rej is None and clean_inline == "intro h\nexact h", repr(clean_inline)

    # 2) Nested `have := by` unsolved goal excluded as compiling outer prefix (`P1-3`)
    upstream = Mock()
    wormholes = Mock()
    res_nested = analyze_round1_backward_constraints(
        type_info={}, upstream_idx=upstream, wormholes=wormholes,
        round1_failures=[{"tactic": "have h : True := by\n  skip\nexact h", "raw_out": "error: unsolved goals\n⊢ True"}],
    )
    assert res_nested["best_cut"] is None

    # 3) All-policy-rejected schema-valid round counts as 0 verified (NO resampling!) & validates (`P0-NEW-2`, `P1-8`)
    mod = _synthetic_module()
    context = _synthetic_context(mod)
    arm = TRACK2_ARMS[0]
    all_sorry_proposer = Mock(stop_event=track2.threading.Event())
    all_sorry_proposer.propose.side_effect = lambda prompt, k, **kw: {
        "ok": True, "error": "", "candidates": [], "rejected": [{"strategy": "s", "reason": "forbidden:sorry"}] * k,
        "raw_candidates_returned": k, "rejected_candidates": k, "duplicate_candidates": 0, "candidates_generated": 0,
        "physical_llm_attempts": 1, "returned_models": ["mock"], "wall_ms": 1.0, "prompt_chars": len(prompt),
        "input_tokens": 50, "cached_input_tokens": 0, "output_tokens": 10,
    }
    with _synthetic_runner([mod]):
        res0 = run_single_track2_stream(
            mod_spec=mod, manifest_sha="fixture", arm=arm, proposer=all_sorry_proposer,
            config=_config(), prepared_module_ctx=context,
        )
        ok0, reason0 = validate_track2_checkpoint(
            res0, expected_sha="fixture", expected_config=_config(), mod_spec=mod, expected_arm=arm,
        )
        assert ok0 and res0["solved"] == 0 and res0["total_candidates_verified"] == 0, reason0
        # cached_tok > in_tok MUST fail validation (`P1-8`)
        bad_cache = copy.deepcopy(res0)
        bad_cache["per_theorem"][0]["rounds"][0]["cached_tok"] = 999
        bad_cache["per_theorem"][0]["cached_input_tokens"] += 999
        bad_cache["total_cached_tokens"] += 999
        ok_bc, _ = validate_track2_checkpoint(
            bad_cache, expected_sha="fixture", expected_config=_config(), mod_spec=mod, expected_arm=arm,
        )
        assert not ok_bc

    # 4) Lean LSP_BROKEN_PIPE raises VerifierTransportError instead of committing certified 0/5 loss (`P0-NEW-1`)
    good_proposer = Mock(stop_event=track2.threading.Event())
    good_proposer.propose.side_effect = lambda prompt, k, **kw: _mock_response(
        prompt, [{"strategy": "direct", "tactic": "trivial"}], k
    )
    class _BrokenPipeBackend:
        def __init__(self, *args, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def warmup_prefix(self, *args, **kw): pass
        def check_tactic_verified(self, *args, **kw): return (False, 5.0, "LSP_BROKEN_PIPE", True, [])
    with _synthetic_runner([mod]), patch.object(track2, "LeanVerifierBackend", _BrokenPipeBackend):
        with _expect_raises(track2.VerifierTransportError):
            run_single_track2_stream(
                mod_spec=mod, manifest_sha="fixture", arm=arm, proposer=good_proposer,
                config=_config(), prepared_module_ctx=context,
            )

    print("[PASS] T8: LSP broken-pipe abort, zero-admissible non-resampling, inline `by`, nested cut & cached-token checks!")


def test_t9_definition_reflection_and_signal_gate() -> None:
    # The second theorem seeds a real definition that is visible only after the first theorem's cut.
    mod = _synthetic_module()
    mod["track2_neural_panel_indices"] = [0, 1]
    rows = mod["targets"][:2]
    rows[0]["sig"] = ("theorem _t0 (xs ys : List Nat) (le : Nat → Nat → Bool) : "
                      "List.merge xs ys le = List.merge xs ys le")
    rows[1]["sig"] = "theorem _t1 (xs : List Nat) : xs.reverse = xs.reverse"
    meta = _module_meta(mod)
    meta["imports"] = ["import Init.Prelude"]
    mod["extra_imports"] = ["import Init"]
    index = UpstreamDAGIndex(mod["module"], [])
    noise = {"name": "Bool.ite_true_right", "body": "ite b true false = b"}
    merge_rules = [{"name": f"Fixture.merge_rule_{i}", "body": "List.merge xs [] le = xs"} for i in range(6)]
    reverse_rule = {"name": "List.reverse_reverse", "body": "xs.reverse.reverse = xs"}
    lemmas = [noise, reverse_rule, *merge_rules]
    for lemma in lemmas:
        lemma["tokens"] = track2.tokenize_lean_expr(lemma["name"] + " " + lemma["body"])

    with patch.object(track2, "parse_file_preamble_and_theorems", return_value=(meta, rows)), \
         patch.object(track2, "UpstreamDAGIndex", return_value=index), \
         patch.object(track2, "reflect_goal_definitions", wraps=track2.reflect_goal_definitions) as reflect, \
         patch.object(track2, "run_lean_subprocess", wraps=track2.run_lean_subprocess) as probe:
        ctx = track2.prepare_module_context(mod)
    reflect.assert_called_once()
    header = "\n".join(track2.build_header(meta, mod["extra_imports"]))
    queries = []
    for probe_call in probe.call_args_list:
        prefix, command = probe_call.args[0].rstrip().rsplit("set_option pp.notation false in\n#print ", 1)
        assert prefix.rstrip() == header
        queries.append(command)
    assert 0 < len(queries) == len(set(queries)) <= 40
    assert {"List.merge", "List.reverse"}.issubset(queries)
    assert set(queries).isdisjoint({"Nat", "Bool", "Eq", "le", "xs", "ys"})

    defs = ctx["def_info"]
    merge, reverse = defs["List.merge"], defs["List.reverse"]
    assert merge == defs["merge"] and reverse == defs["reverse"]
    assert len(merge) <= 280 and "@[irreducible]" in merge and "def List.merge" in merge
    assert ":=" in merge and "List.merge._unary" in merge and "reverseAux" in reverse
    assert track2._filter_high_signal_lemmas(lemmas, ctx["init_states"][0], index) == merge_rules[:5]
    assert track2._filter_high_signal_lemmas(lemmas, {"goal": "true = false"}, index) == lemmas[:3]

    partial = "suffices List.reverse (List.merge ([] : List Nat) [] le) = [] by rfl"
    real_eval = LeanVerifierBackend.eval_code_structured
    for arm in TRACK2_ARMS:
        proposer = Mock()
        tactics = iter([partial, "rfl", "rfl"])

        def propose(prompt, k, **kwargs):
            candidate = {"strategy": "fixture", "tactic": next(tactics)}
            return _mock_response(prompt, [candidate], k)

        proposer.propose.side_effect = propose
        with patch.object(index, "retrieve", side_effect=lambda query, k: lemmas[:k]), \
             patch.object(track2, "run_lean_subprocess", side_effect=AssertionError("per-theorem probe")) as probe, \
             patch.object(LeanVerifierBackend, "eval_code", side_effect=AssertionError("extra Lean evaluation")), \
             patch.object(LeanVerifierBackend, "eval_code_structured", autospec=True, side_effect=real_eval) as ev:
            res = run_single_track2_stream(
                mod_spec=mod, manifest_sha="fixture", arm=arm, proposer=proposer,
                config=_config(), prepared_module_ctx=ctx,
            )
        probe.assert_not_called()
        assert ev.call_count == res["total_candidates_verified"] == 3
        assert res["solved"] == 2 and res["solved_round2"] == 1 and res["replay_certified"]["ok"]
        first, retry, second = [c.args[0] for c in proposer.propose.call_args_list]
        if arm == "N3_Hegel_Bidirectional":
            for prompt in (first, retry):
                assert prompt.count(merge) == 1 and all(rule["name"] in prompt for rule in merge_rules[:5])
                assert merge_rules[5]["name"] not in prompt
                assert "Optional high-signal upstream lemmas (ignore if unneeded):" in prompt
            assert reverse not in first and retry.count(reverse) == 1
            assert merge not in second and second.count(reverse) == 1
            assert all(noise["name"] not in prompt for prompt in (first, retry, second))
            summary = res["per_theorem"][0]["rounds"][1]["backward_summary"]
            assert summary["residual_lemmas"] == [rule["name"] for rule in [reverse_rule, *merge_rules[:3]]]
        else:
            assert all(merge not in prompt and reverse not in prompt for prompt in (first, retry, second))
            if arm == "N2_RAG_Continual":
                assert all(rule["name"] in first for rule in lemmas)
            else:
                assert all(rule["name"] not in first for rule in lemmas)
    print("[PASS] T9: Prep-only live definitions, four-arm Lean call parity, and initial/residual signal gates")


if __name__ == "__main__":
    test_t1_sanitizer_soundness()
    test_t2_checkpoint_validator_fail_closed()
    test_t3_live_lean_arm_separation_and_replay()
    test_t4_backward_carving_error_isolation()
    test_t5_domain_neutrality_and_exact_gate()
    test_t6_cli_isolation_and_accounting()
    test_t7_cell_noncommit_and_retry()
    test_t8_round5_reaudit_closures()
    test_t9_definition_reflection_and_signal_gate()
    print("\nALL 9 TRACK-2 INTEGRITY TESTS PASSED!")
