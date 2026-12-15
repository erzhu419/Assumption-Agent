"""Phase 2 protocol checks. All executed streams are offline development streams."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import yaml

# The pytest console entry point can start with only the test directory on sys.path.
ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rht_2d.arenas import HyperProtoArena, TxRecoveryArena
from rht_2d.contracts import canonical_json
from rht_2d.engine import RHT2DEngine
from rht_2d.fork_eval import _snapshot
from rht_2d.llm import CodexCLIProposer, LLMResponse
from scripts import analyze_phase2_confirmation as analyzer
from scripts import run_phase2_confirmation as driver


COMMIT = "823a77169fbf953c6e516f4e4332471c4dbc7e45"
ARENAS = {"hyper_proto": HyperProtoArena, "tx_recovery": TxRecoveryArena}
SLOTS = {"hyper_proto": [12, 13, 14], "tx_recovery": [0, 2, 5, 6, 12, 13, 14]}
ARMS = {
    "sol": ("flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full", "flat_strong"),
    "luna": ("flat_strong", "full_no_diag", "full"),
}
CELLS = ("F_00", "F_01", "F_10", "F_11", "F_sham")
FLAGS = ("template_lookup_attempted", "template_value_hit", "template_value_miss",
         "template_shape_access", "read_template_metadata", "priority_changed_order", "resynthesized")


def read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    json.dumps(value, allow_nan=False)
    return value


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    run_episode = RHT2DEngine.run_episode

    def dev_episode(engine, episode_id):
        if engine.seed not in (101, 102):
            pytest.fail("Only development episodes may run in this suite")
        return run_episode(engine, episode_id)

    def forbid_cli(*args, **kwargs):
        pytest.fail("The confirmation tests must never invoke a real CLI process")

    monkeypatch.setattr(RHT2DEngine, "run_episode", dev_episode)
    monkeypatch.setattr(CodexCLIProposer, "_attempt", forbid_cli)
    for cls in ARENAS.values():
        build = cls.build_standard_stream

        def dev_stream(seed, build=build):
            if abs(seed) in range(201, 209):
                pytest.fail("Attempted to construct a blind world")
            return build(seed)

        monkeypatch.setattr(cls, "build_standard_stream", staticmethod(dev_stream))


def test_frozen_core():
    assert driver.APPROVED_CODE_COMMIT == COMMIT
    assert driver.verify_frozen_core(COMMIT) == driver.APPROVED_CORE_TREE == "49b40aa7301a8c946e2f1cfae7876c22b23c78e0"
    assert sha256(driver.FREEZE.read_bytes()).hexdigest() == driver.APPROVED_FREEZE_YAML_SHA256 == (
        "24e1ea5e68d93f2287befc1ee81efd383db010acab0479d01b43226dbf218fd0")
    with pytest.raises(RuntimeError):
        driver.verify_frozen_core("0" * 40)


def test_freeze_matches_batch_008():
    raw = driver.FREEZE.read_bytes()
    copied = yaml.safe_load(raw)
    assert sha256(raw).hexdigest() == driver.APPROVED_FREEZE_YAML_SHA256 == (
        "24e1ea5e68d93f2287befc1ee81efd383db010acab0479d01b43226dbf218fd0")
    assert driver._digest({k: copied[k] for k in driver.PROTOCOL_FIELDS}) == driver.PROTOCOL_DIGEST == (
        "7fbc719fe67c0bd0d6afb95196dbbe07b82d27e487723319a3a484e3923dc8da")
    assert copied["status"] == "reviewer_approved_protocol_not_executed"
    assert copied["review_declaration"]["phase_2_freeze"] == "approved"
    assert copied["code_commit"] == copied["review_declaration"]["reviewed_code_commit"] == COMMIT
    assert copied["total_episodes"] == 3520
    source = (driver.ROOT / "workflow/03_diagnosis/batch_008_phase1g-6arm-dev-verify-and-refreeze"
              / "attachments/RHT2D_Phase2_freeze.yaml")
    if source.exists():
        original = yaml.safe_load(source.read_bytes())
        for field in driver.PROTOCOL_FIELDS:
            assert copied[field] == original[field]


def test_untracked_core_guard(monkeypatch):
    def git(*args):
        if args[0] == "status":
            assert args == ("status", "--porcelain", "--untracked-files=all", "--", "rht_2d/")
            return "?? rht_2d/untracked.py"
        return COMMIT if args[0] == "rev-parse" else ""

    monkeypatch.setattr(driver, "_git", git)
    with pytest.raises(RuntimeError, match="untracked"):
        driver.verify_frozen_core(COMMIT)


def test_mismatched_approved_tree(monkeypatch):
    git = driver._git
    monkeypatch.setattr(driver, "_git", lambda *args: "0" * 40 if args[-1] == f"{COMMIT}:rht_2d" else git(*args))
    with pytest.raises(RuntimeError, match="core tree"):
        driver.verify_frozen_core(COMMIT)


def test_blind_pins_checked_before_pool_or_worlds(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Started a run before verifying its approval")

    monkeypatch.setattr(driver, "_RecordingPool", forbidden)
    monkeypatch.setattr(driver, "_prepare", forbidden)
    args = ["--mode", "live", "--allow-blind-seeds", "--output-dir", str(tmp_path / "run")]
    assert driver.parse_args(args).seeds == list(range(201, 209))
    raw = driver.FREEZE.read_bytes()
    replacement = raw.replace(COMMIT.encode(), b"0" * 40)
    monkeypatch.setattr(driver, "FREEZE", SimpleNamespace(read_bytes=lambda: replacement))
    with pytest.raises(RuntimeError, match="approved code commit"):
        driver.main([*args, "--expected-code-commit", "0" * 40])
    replacement = raw + b"\n"
    with pytest.raises(RuntimeError, match="SHA-256"):
        driver.main(args)
    replacement = raw
    freeze = yaml.safe_load(raw)
    monkeypatch.setattr(yaml, "safe_load", lambda _: dict(freeze, code_commit="0" * 40))
    with pytest.raises(RuntimeError, match="expected commit"):
        driver.main(args)
    assert not (tmp_path / "run").exists()


def test_blind_seeds_refused_before_building_worlds(tmp_path, monkeypatch, capsys):
    for cls in ARENAS.values():
        monkeypatch.setattr(cls, "build_standard_stream", lambda *_: pytest.fail("blind world requested"))
    args = ["--mode", "scripted", "--seeds", "201", "--output-dir", str(tmp_path / "run")]
    with pytest.raises(SystemExit) as exc:
        driver.main(args)
    assert exc.value.code == 2
    assert "--allow-blind-seeds" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("seeds", ["0", "-101", "101,0", "-201", "-208", "101,-205"])
def test_nonpositive_seeds_always_rejected(tmp_path, capsys, seeds):
    for permission in ([], ["--allow-blind-seeds"]):
        with pytest.raises(SystemExit) as exc:
            driver.parse_args(["--output-dir", str(tmp_path), "--mode", "live", f"--seeds={seeds}", *permission])
        assert exc.value.code == 2 and "positive" in capsys.readouterr().err


@pytest.mark.parametrize("option,value", [
    ("mode", "scripted"), ("seeds", "201"), ("seeds", "101,202,203,204,205,206,207,208"),
    ("seeds", "208,207,206,205,204,203,202,201"), ("seeds", "101,102"),
    ("arenas", "hyper_proto"), ("arenas", "tx_recovery,hyper_proto"),
    ("sol-model", "other"), ("sol-effort", "medium"), ("luna-model", "other"), ("luna-effort", "high"),
    ("accounts", "none"), ("accounts", " "), ("accounts", " , "), ("accounts", "offline,none"),
])
def test_off_protocol_blind_options_fail_at_parse(tmp_path, option, value):
    with pytest.raises(SystemExit) as exc:
        driver.parse_args(["--mode", "live", "--allow-blind-seeds", "--output-dir", str(tmp_path),
                           f"--{option}", value])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_run_order_recovery_only_tolerates_a_torn_tail(tmp_path):
    path = tmp_path / "run_order.jsonl"
    first = {"unit": "fork_b/hyper_proto/seed_101", "event": "started"}
    line = json.dumps(first).encode()
    warnings = []
    path.write_bytes(line + b'\n{"unit":"\xe4\xb8')
    assert driver._resume_journal(path, warnings) == [first]
    assert path.read_bytes() == line + b"\n" and len(warnings) == 1
    path.write_bytes(line)
    assert driver._resume_journal(path, warnings) == [first]
    driver._append_durable(path, first)
    assert rows(path) == [first, first]
    for separator in (b"\n", b"\r"):
        corrupt = line + b"\n{not json" + separator + line + b"\n"
        path.write_bytes(corrupt)
        with pytest.raises(json.JSONDecodeError):
            driver._resume_journal(path, warnings)
        assert path.read_bytes() == corrupt


@pytest.mark.parametrize("option", ["--output-json", "--output-md"])
def test_analyzer_rejects_artifact_outputs_before_analysis(tmp_path, monkeypatch, option):
    root = tmp_path / "run"
    targets = [root / name for name in (
        "manifest.json", "world_recipe.json", "run_order.jsonl", "account_pool_stats.json", "run_summary.json",
        "main/sol/hyper_proto/seed_101/full/trace.jsonl", "main/luna/tx_recovery/seed_102/full/status.json",
        "main/sol/hyper_proto/seed_101/full/attempts.jsonl", "fork_a/hyper_proto/seed_101/provenance.json",
        "fork_b/tx_recovery/seed_102/result.json", "snapshots/hyper_proto/seed_101/after_ep14.pkl",
    )]
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"preserve")
    alias = tmp_path / "alias"
    alias.symlink_to(targets[-1])
    inside = root / "main" / "link"
    inside.symlink_to(tmp_path / "outside")
    monkeypatch.setattr(analyzer, "analyze", lambda *_: pytest.fail("unsafe output reached analysis"))
    for path in [*targets, alias, inside, root / "snapshots/new-file", driver.FREEZE]:
        with pytest.raises(SystemExit) as exc:
            analyzer.main(["--input-dir", str(root), option, str(path)])
        assert exc.value.code == 2
    assert all(path.read_bytes() == b"preserve" for path in targets)
    assert inside.is_symlink() and alias.is_symlink()


def serialized(spec):
    return json.loads(json.dumps(asdict(spec), default=sorted))


def signature(spec):
    return canonical_json({k: v for k, v in spec.items() if k not in {"episode_id", "step_index"}})


@pytest.mark.parametrize("name", ARENAS)
@pytest.mark.parametrize("seed", [101, 102])
def test_recipe_selects_first_distinct_pinned_world(name, seed):
    cls = ARENAS[name]
    recipe = driver.build_fork_b_world_recipe(name, seed)
    assert recipe == driver.build_fork_b_world_recipe(name, seed)
    assert [entry["slot"] for entry in recipe] == SLOTS[name]
    primary = cls.build_standard_stream(seed).stream_summary(include_audit=True).audit_metadata
    assert list(primary) == [f"ep_{i:02d}" for i in range(20)]
    seen = {signature(serialized(spec)) for spec in primary.values()}
    mechanism = ("sigma",) if name == "tx_recovery" else ("channel_map", "channel_offsets")
    for entry in recipe:
        slot = entry["slot"]
        assert 0 <= entry["j"] <= 127
        for j in range(entry["j"] + 1):
            token = f"RHT2D-ForkB-v1|{cls.__name__}|{seed}|{slot}|{j}"
            derived = int.from_bytes(sha256(token.encode()).digest(), "big")
            specs = cls.build_standard_stream(derived).stream_summary(include_audit=True).audit_metadata
            candidate = serialized(specs[f"ep_{slot:02d}"])
            candidate.update({key: getattr(primary["ep_00"], key) for key in mechanism})
            sig = signature(candidate)
            if j < entry["j"]:
                assert sig in seen
                continue
            assert sig not in seen
            seen.add(sig)
            candidate["episode_id"] = f"forkb_{name}_s{seed}_slot{slot}_j{j}"
            assert entry["token"] == token and entry["derived_seed_str"] == str(derived)
            assert entry["eval_episode_id"] == candidate["episode_id"]
            assert entry["spec"] == candidate
            assert entry["signature_sha256"] == sha256(sig.encode()).hexdigest()


class MockCLI(CodexCLIProposer):
    """Use the real request machinery with a deterministic offline timeout."""

    def _attempt(self, command, prompt, alias):
        record = LLMResponse("", None, self.model, self.effort, 1, len(prompt), 0, 1, False, "timeout after 1s",
                             alias, sha256(prompt.encode()).hexdigest())
        with self._lock:
            self.call_ledger.append(record)
        return record, True, ""


def test_snapshot_roundtrip_preserves_history_and_isolates_branches(tmp_path):
    old_pool = SimpleNamespace(lock=threading.Lock())
    new_pool = SimpleNamespace(lock=threading.Lock())
    proposer = MockCLI(account_pool=old_pool)
    lock = proposer._lock
    proposer._attempt([], "history", "")
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), proposer=proposer, seed=101)
    engine._passive_methods[("retained",)] = ("method", "law")
    path = tmp_path / "snapshot.pkl"
    driver.save_engine_snapshot(engine, path)
    assert proposer._lock is lock and proposer.account_pool is old_pool
    after = driver.load_engine_snapshot(path, account_pool=new_pool)
    assert isinstance(after.proposer, MockCLI)
    assert after.proposer._lock is not lock and after.proposer.account_pool is new_pool
    assert after.proposer.call_count == 1
    without_asset = _snapshot(after)
    without_asset._passive_methods.clear()
    without_asset.proposer.call_ledger.clear()
    assert after._passive_methods == engine._passive_methods
    assert after.proposer.call_ledger == proposer.call_ledger
    assert without_asset.proposer.account_pool is new_pool
    assert without_asset.proposer._lock is not after.proposer._lock


@pytest.mark.parametrize("df,q95,q975", [
    (1, 6.313751514675043, 12.706204736174705),
    (3, 2.353363434801824, 3.182446305283710),
    (7, 1.894578605090007, 2.364624251592785),
    (15, 1.753050355692574, 2.131449545559776),
])
def test_exact_student_quantiles(df, q95, q975):
    assert abs(analyzer.student_t_ppf(.95, df) - q95) < 1e-10
    assert abs(analyzer.student_t_ppf(.975, df) - q975) < 1e-10
    assert abs(analyzer.student_t_ppf(.025, df) + q975) < 1e-10


def test_paired_inference_degeneracy_ties_and_margin():
    contrast = analyzer.compute_paired_contrast
    for sample in ({101: 1}, {101: 1, 102: 1}):
        result = contrast(list(sample), sample)
        assert result["t_test_degenerate"] and not result["one_sided_lcb_strictly_positive"]
        assert result["lcb_95_one_sided"] is None and result["ci_95_two_sided"] is None
    seeds = [101, 102]
    tiny = contrast(seeds, {101: 1e-13, 102: -1e-13})
    assert 0 < tiny["sample_sd_ddof1"] < 1e-12 and not tiny["t_test_degenerate"]
    assert tiny["lcb_95_one_sided"] < 0 and tiny["ci_95_two_sided"][0] < 0 < tiny["ci_95_two_sided"][1]
    assert tiny["win_tie_loss"] == {"wins": 0, "ties": 2, "losses": 0}
    assert contrast(seeds, {101: 1, 102: 1 + 1e-13})["one_sided_lcb_strictly_positive"]
    ties = contrast(seeds, {101: 1e-12, 102: -1e-12})
    assert ties["win_tie_loss"] == {"wins": 0, "ties": 2, "losses": 0}
    result = contrast(seeds, {101: -0.02, 102: -0.021}, margin=.05)
    assert result["per_seed_diffs"] == pytest.approx({"101": .03, "102": .029})
    assert result["win_tie_loss"] == {"wins": 2, "ties": 0, "losses": 0}
    assert result["sample_sd_ddof1"] == pytest.approx(.001 / 2 ** .5)
    assert result["pop_sd_ddof0"] == pytest.approx(.0005)
    assert result["se"] == pytest.approx(.0005)
    assert result["lcb_95_one_sided"] == pytest.approx(.0295 - .0005 * 6.313751514675043)
    assert result["one_sided_lcb_strictly_positive"]
    assert result["leave_one_seed_out_means"] == pytest.approx({"101": .029, "102": .03})


def assert_constant_contrast(result, mean):
    assert result["mean"] == result["median"] == mean
    assert set(result["per_seed_diffs"].values()) == set(result["leave_one_seed_out_means"].values()) == {mean}
    assert result["sample_sd_ddof1"] == result["pop_sd_ddof0"] == 0.0
    assert result["t_test_degenerate"] is True
    assert result["lcb_95_one_sided"] is result["ci_95_two_sided"] is None
    assert result["one_sided_lcb_strictly_positive"] is False


@pytest.mark.parametrize("constant,failed,mean,steps", [
    ("optimal", {"Opt_D-Opt_F+0.05", "Opt_L-Opt_F+0.05"}, 0.0, (False, False, False)),
    ("hits", {"S4_R00_D-S4_R00_F"}, 1/3, (True, False, False)),
    ("cost", {"PC_F-PC_D"}, 0.06, (True, False, False)),
    ("capability_hits", {"S4_R00"}, 1/3, (True, True, False)),
    ("capability_payoff", {"G_tau"}, 0.06, (True, True, False)),
])
def test_constant_contrasts_block_hierarchy(constant, failed, mean, steps):
    spec = yaml.safe_load(driver.FREEZE.read_bytes())["statistics_review_spec"]
    seeds = [f"synthetic-{i}" for i in range(8)]
    streams = {}
    # Include prices where float subtraction rounds both above and below 0.06.
    prices = ((.26, .20), (.16, .10), (.36, .30), (.46, .40), (.56, .50), (.86, .80))
    for i, seed in enumerate(seeds):
        high, low = prices[i % len(prices)]
        d_opt, f_opt = (18, 17 - i % 2)
        if constant == "optimal":
            d_opt, f_opt = (18, 19) if i < 7 else (17, 18)
        # The default Sol contrast alternates between 1/3 - 0/3 and 3/3 - 1/3.
        d_hits, f_hits = (1, 0) if i % 2 == 0 else (3, 1)
        luna_d = luna_f = 0
        if constant == "hits":
            d_hits, f_hits = i % 3 + 1, i % 3
            luna_f = i % 2  # Keep the capability contrast nonconstant.
        elif constant == "capability_hits":
            luna_d = i % 2
        full = dict(optimal_rate=d_opt/20, S4_R00=d_hits/3, G_tau=high, probe_cost=low if constant == "cost" else 0)
        flat = dict(optimal_rate=f_opt/20, S4_R00=f_hits/3, G_tau=0, probe_cost=high)
        for arena in ARENAS:
            sol = streams["sol", arena, seed] = dict.fromkeys(ARMS["sol"], flat)
            sol["full"] = sol["full_no_diag"] = full
            streams["luna", arena, seed] = {
                "full": dict(S4_R00=luna_d/3, G_tau=low if constant == "capability_payoff" else 0),
                "flat_strong": dict(S4_R00=luna_f/3, G_tau=0)}

    result = analyzer._hierarchy(streams, seeds, spec)
    json.dumps(result, allow_nan=False)
    primary, knowledge, capability = (result[k] for k in
                                      ("primary_T1_sol", "T1_knowledge_after_primary", "capability"))
    assert (primary["passed"], knowledge["confirmatory_passed"], capability["confirmatory_passed"]) == steps
    contrasts = {**primary["contrasts"], **knowledge["contrasts"], **capability["T1"]}
    assert {k for k, c in contrasts.items() if not c["one_sided_lcb_strictly_positive"]} == failed
    for key in failed:
        c = contrasts[key]
        assert c["n"] == 8
        assert_constant_contrast(c, mean)
        if constant == "optimal":
            assert c["win_tie_loss"] == {"wins": 0, "ties": 8, "losses": 0}
            assert set(c["raw_per_seed_diffs"].values()) == {-0.05}
            assert_constant_contrast(result["TX_sol"]["contrasts"][key.removesuffix("+0.05")], -0.05)


@pytest.mark.parametrize("last", [Fraction(21, 20), Decimal("1.001"), Decimal("1.00000000000000000001"), 1 + 1e-9])
def test_paired_contrast_preserves_nonzero_spreads(last):
    sample = dict(enumerate([1] * 7 + [last]))
    result = analyzer.compute_paired_contrast(sample, sample, margin=Decimal("0.05"))
    assert result["t_test_degenerate"] is False
    assert result["sample_sd_ddof1"] == pytest.approx(float(last - 1) / 8**.5, rel=1e-6, abs=0)
    assert result["pop_sd_ddof0"] > 0 and result["one_sided_lcb_strictly_positive"] is True
    json.dumps(result, allow_nan=False)


def test_exact_sd_survives_variance_underflow():
    sample = dict(enumerate([0] * 7 + [Decimal("1e-200")]))
    result = analyzer.compute_paired_contrast(sample, sample)
    assert result["sample_sd_ddof1"] == pytest.approx(1e-200 / 8**.5, abs=0)
    assert result["pop_sd_ddof0"] > 0 and result["t_test_degenerate"] is False
    assert result["lcb_95_one_sided"] < 0 and result["one_sided_lcb_strictly_positive"] is False


def test_exact_sd_survives_variance_overflow():
    sample = {101: 0, 102: 10**180}
    result = analyzer.compute_paired_contrast(sample, sample)
    assert result["sample_sd_ddof1"] == pytest.approx(1e180 / 2**.5)
    assert result["pop_sd_ddof0"] == 5e179
    assert result["t_test_degenerate"] is False
    json.dumps(result, allow_nan=False)


def test_exact_ties_before_float_rounding():
    boundary = Fraction(1, 10**12)
    outside = boundary + Fraction(1, 10**30)
    assert float(outside) == float(boundary) == analyzer.FLOAT_TIE_TOLERANCE
    sample = dict(enumerate([boundary, -boundary, outside, -outside]))
    result = analyzer.compute_paired_contrast(sample, sample)
    assert result["win_tie_loss"] == {"wins": 1, "ties": 2, "losses": 1}


def economic_row(probes=(), calls=0):
    probe_cost = sum(probes, 0.0)
    llm_cost = .2 * calls
    return dict(utility=0, probe_cost=probe_cost, llm_calls=calls, llm_cost=llm_cost,
                G_tau=0 - probe_cost - llm_cost)


@pytest.mark.parametrize("field,value,error", [
    ("probe_cost", .060001, "probe_cost .* off exact unit grid"),
    ("utility", .001, "utility .* off exact unit grid"),
    ("llm_calls", True, "invalid llm_calls"),
    ("llm_calls", 1.0, "invalid llm_calls"),
    ("llm_calls", -1, "invalid llm_calls"),
    ("llm_cost", .21, "differs from"),
    ("G_tau", -.25, "differs from"),
])
def test_exact_row_rejects_corrupt_economics(field, value, error):
    row = economic_row([.06], calls=1)
    row[field] = value
    with pytest.raises(ValueError, match=error):
        analyzer._exact_row(row)


@pytest.fixture(params=["probe_cost", "llm_cost"])
def constant_cost_gap(request):
    # Alternate two ways to incur the same extra cost using the engine's float arithmetic.
    if request.param == "probe_cost":
        return Fraction(6, 100), [
            (economic_row([.06]), economic_row()),
            (economic_row([.06, .01]), economic_row([.01])),
        ]
    return Fraction(1, 5), [(economic_row(calls=k+1), economic_row(calls=k)) for k in (1, 2)]


def test_trace_cost_drift_blocks_hierarchy(tmp_path, constant_cost_gap):
    gap, pairs = constant_cost_gap
    spec = yaml.safe_load(driver.FREEZE.read_bytes())["statistics_review_spec"]
    seeds = list(range(101, 109))
    streams = defaultdict(dict)
    for i, seed in enumerate(seeds):
        expensive, cheap = pairs[i % 2]
        sol = streams["sol", analyzer.T1, seed]
        for arm in ARMS["sol"]:
            full = arm in ("full", "full_no_diag")
            hits = 1 + i % 2 if full else 0
            episodes = [dict(economic_row(), episode_id=eid, mode=arm, optimal=12 <= j < 12 + hits,
                             abstained=False, D_tau=0) for j, eid in enumerate(analyzer.MAIN_EPISODES)]
            episodes[15].update(cheap if full else expensive)
            summary = driver._summarize(episodes)
            summary.update(driver._s4_rates(episodes[12:15]), C_S5=summary["cost"],
                           external_references={"random_legal": {"G_tau": 0}})
            driver.write_json_atomic(tmp_path / "summary.json", dict(mode=arm, seed=seed, summary=summary))
            trace = tmp_path / "trace.jsonl"
            trace.write_text("".join(json.dumps(r) + "\n" for r in episodes), encoding="utf-8")
            sol[arm], _ = analyzer._main_metrics(tmp_path, rows(trace), seed, arm)
        streams["luna", analyzer.T1, seed] = dict.fromkeys(ARMS["luna"], sol["flat_strong"])

    result = analyzer._hierarchy(streams, seeds, spec)
    primary, knowledge = result["primary_T1_sol"], result["T1_knowledge_after_primary"]
    assert primary["all_T1_sol_complete"]
    assert primary["passed"] is False
    assert knowledge["confirmatory_passed"] is False
    assert result["capability"]["confirmatory_passed"] is False
    assert primary["contrasts"]["Opt_D-Opt_F+0.05"]["one_sided_lcb_strictly_positive"]
    assert knowledge["contrasts"]["S4_R00_D-S4_R00_F"]["one_sided_lcb_strictly_positive"]
    probe_gap = gap if gap == Fraction(6, 100) else 0
    pc = knowledge["contrasts"]["PC_F-PC_D"]
    assert pc["n"] == len(seeds)
    assert_constant_contrast(pc, float(probe_gap))
    for key in ("G_D-G_F", "G_L-G_F"):
        assert primary["contrasts"][key]["n"] == len(seeds)
        assert_constant_contrast(primary["contrasts"][key], float(gap))
    assert_constant_contrast(result["capability"]["T1"]["G_tau"], float(gap))
    for seed in seeds:
        sol = streams["sol", analyzer.T1, seed]
        for key, expected in (("probe_cost", probe_gap), ("llm_cost", gap - probe_gap),
                              ("cost", gap), ("S5_cost", gap), ("S5_G_tau", -gap)):
            assert sol["flat_strong"][key] - sol["full"][key] == expected


def test_exact_stream_totals_and_factorial_contrasts(tmp_path):
    freeze = yaml.safe_load(driver.FREEZE.read_bytes())
    main, refs = {}, {}
    for seed, high, low in ((101, .26, .20), (102, .56, .50)):
        arms = main["sol", analyzer.T1, seed] = {}
        main["luna", analyzer.T1, seed] = {}
        for arm in ("full", "flat_base"):
            price = high if arm == "full" else low
            episodes = [dict(episode_id=eid, mode=arm, optimal=i < 17, abstained=False,
                             G_tau=0, utility=0, probe_cost=0, llm_cost=0, llm_calls=0)
                        for i, eid in enumerate(analyzer.MAIN_EPISODES)]
            episodes[12].update(llm_calls=1, llm_cost=.2, G_tau=-.2)
            episodes[13].update(probe_cost=.01, G_tau=-.01)
            episodes[15].update(utility=.21, G_tau=.21)
            episodes[16].update(probe_cost=price, utility=2*price, G_tau=price)
            summary = dict(episodes=20, optimal_rate=.85, abstentions=0, G_tau=price, utility=.21 + 2*price,
                           probe_cost=price + .01, llm_cost=.2, llm_calls=1, R0=2/3, R00=1/3, C_S5=price,
                           external_references={"random_legal": {"G_tau": low}, "mirror": {"G_tau": low}})
            driver.write_json_atomic(tmp_path / "summary.json", dict(mode=arm, seed=seed, summary=summary))
            metrics, refs[seed] = analyzer._main_metrics(tmp_path, episodes, seed, arm)
            assert metrics["optimal_rate"] == Fraction(17, 20)
            assert metrics["S4_R0"] == Fraction(2, 3) and metrics["S4_R00"] == Fraction(1, 3)
            assert metrics["G_tau"] == metrics["S5_cost"] == Fraction(str(price))
            assert metrics["cost"] == metrics["S5_G_tau"] == Fraction(str(price)) + Fraction(21, 100)
            assert all(ref["G_tau"] == Fraction(str(low)) for ref in refs[seed].values())
            arms[arm] = metrics
        for arm in ARMS["sol"]:
            arms.setdefault(arm, arms["flat_base"])
    manifest = dict(arenas=[analyzer.T1], seeds=[101, 102])
    audit = dict(identities=[], errors=[])
    tables = analyzer._summarize_main(manifest, freeze, main, {analyzer.T1: refs}, audit)
    json.dumps([tables, audit], allow_nan=False)
    factorial = tables[2][analyzer.T1]
    for name in ("I_VH", "delta_D_lifecycle", "delta_D_suffix", "G_D-G_H", "G_D-random_legal"):
        assert_constant_contrast(factorial[name], .06)
    assert_constant_contrast(factorial["I_U"], .12)
    assert_constant_contrast(factorial["I_cost_savings"], -.06)
    assert_constant_contrast(factorial["phi_V"], .03)


def test_fork_differences_use_episode_prices(constant_cost_gap):
    gap, pairs = constant_cost_gap
    freeze = yaml.safe_load(driver.FREEZE.read_bytes())
    diagonal, held_out = {}, {}
    for seed, (expensive, cheap) in enumerate(pairs, 101):
        flags = dict.fromkeys(FLAGS, False)
        result = diagonal[seed] = dict(flags, warm_start_target_contact=False)
        for cell in CELLS:
            row = cheap if cell == "F_10" else expensive
            result[cell] = dict(flags, episodes=[row] + [economic_row()] * 4, G_tau=row["G_tau"])
        result["delta_package"] = result["F_10"]["G_tau"] - result["F_00"]["G_tau"]
        held_out[seed] = dict(intervention_active=True, passive_methods_before_clear=1,
                              feasibility_transition="both_feasible", asset_feasibility_transition="both_feasible")
        for name in freeze["fork_B_review_spec"]["snapshots"]:
            row = cheap if name == "after" else expensive
            episodes = [dict(r, abstained=False, passed=True) for r in (row, economic_row(), economic_row())]
            held_out[seed][name] = dict(episodes=episodes, kappa_feasible_at_delta=True,
                                        mean_cost=(row["probe_cost"] + row["llm_cost"]) / 3)
        for key, source in (("delta_kappa_reg", "before"), ("asset_cost_saving", "without_asset")):
            held_out[seed][key] = held_out[seed][source]["mean_cost"] - held_out[seed]["after"]["mean_cost"]
    a = analyzer._fork_a(diagonal, freeze["fork_A"])
    b = analyzer._fork_b(held_out, freeze["fork_B_review_spec"])
    json.dumps([a, b], allow_nan=False)
    assert_constant_contrast(a["cold_start"]["delta_package"], float(gap))
    assert_constant_contrast(a["cold_start"]["I_TP"], -float(gap))
    expected_mean = Fraction(7, 300) if gap == Fraction(6, 100) else Fraction(1, 5)
    for name in ("before", "without_asset"):
        assert b["per_seed"][102]["snapshots"][name]["mean_cost"] == float(expected_mean)
    for key in ("delta_kappa_reg", "asset_cost_saving"):
        assert_constant_contrast(b["all"][key], float(gap / 3))
        assert_constant_contrast(b["active"][key], float(gap / 3))

    diagonal[101]["F_10"]["G_tau"] += .01
    with pytest.raises(ValueError, match="differs from"):
        analyzer._fork_a(diagonal, freeze["fork_A"])
    for field in ("mean_cost", "delta_kappa_reg", "asset_cost_saving"):
        corrupted = deepcopy(held_out)
        target = corrupted[101]["after"] if field == "mean_cost" else corrupted[101]
        target[field] += .01
        with pytest.raises(ValueError, match="differs from"):
            analyzer._fork_b(corrupted, freeze["fork_B_review_spec"])


def test_hierarchy_propagates_a_failed_gate():
    spec = yaml.safe_load(driver.FREEZE.read_bytes())["statistics_review_spec"]
    seeds = [101, 102]
    streams = {}
    for seed, d in zip(seeds, (0.3, 0.31), strict=True):
        for arena in ARENAS:
            for model, arms in ARMS.items():
                data = streams[model, arena, seed] = {}
                for arm in arms:
                    x = d if model == "sol" and arm in ("full", "full_no_diag") else 0.0
                    data[arm] = dict(G_tau=x, optimal_rate=x, S4_R00=x, probe_cost=1-x)
    results = analyzer._hierarchy(streams, seeds, spec)
    assert results["primary_T1_sol"]["passed"] and results["capability"]["confirmatory_passed"]
    for seed in seeds:
        streams["sol", "hyper_proto", seed]["full"]["probe_cost"] = 1
    results = analyzer._hierarchy(streams, seeds, spec)
    assert results["primary_T1_sol"]["passed"]
    assert not results["T1_knowledge_after_primary"]["confirmatory_passed"]
    assert not results["capability"]["confirmatory_passed"]
    del streams["sol", "hyper_proto", 101]["vertical_only"]
    assert not analyzer._hierarchy(streams, seeds, spec)["primary_T1_sol"]["passed"]


def verify_unit(path, cells):
    assert read(path / "status.json")["status"] == "completed"
    provenance = read(path / "provenance.json")
    expected = Counter((name, r["episode_id"], method)
                       for name, episodes in cells.items() for r in episodes for method in r["calls"])
    actual = Counter((c.get("cell"), c["episode_id"], c["method"]) for c in provenance["calls"])
    assert actual == expected
    assert provenance["llm_calls"] == expected.total()
    assert "program_digests" in provenance and "programs_by_digest" in provenance
    return sum(map(len, cells.values()))


def verify_forks(root, arena, seed, recipe, counts):
    suffix = Path(arena, f"seed_{seed}")
    snapshots = root / "snapshots" / suffix
    before = driver.load_engine_snapshot(snapshots / "before_ep00.pkl")
    after = driver.load_engine_snapshot(snapshots / "after_ep14.pkl")
    assert not before.credit.settlements
    assert [r.window_id for r in after.credit.settlements] == [f"ep_{i:02d}" for i in range(15)]
    a = root / "fork_a" / suffix
    diagonal = read(a / "result.json")
    assert len(diagonal["cells"]) == 4 and not diagonal["warm_start_target_contact"]
    assert abs(diagonal["delta_package"] - diagonal["delta_structure"] - diagonal["delta_metadata"]) <= 1e-12
    for flag in FLAGS:
        assert diagonal[flag] is any(diagonal[c][flag] for c in CELLS)
    cells = {c: diagonal[c]["episodes"] for c in CELLS}
    assert all(len(episodes) == 5 for episodes in cells.values())
    counts["fork_a"] += verify_unit(a, cells)

    b = root / "fork_b" / suffix
    held_out = read(b / "result.json")
    assert held_out["eval_world_recipe"] == recipe
    assert held_out["passive_methods_before_clear"] == len(after._passive_methods)
    assert held_out["intervention_active"] is bool(after._passive_methods)
    ids = [e["eval_episode_id"] for e in recipe]
    assert len(set(ids)) == len(SLOTS[arena])
    cells = {c: held_out[c]["episodes"] for c in ("before", "after", "without_asset")}
    for episodes in cells.values():
        assert [r["episode_id"] for r in episodes] == ids
    assert len({(r["public_episode_id"], r["step_index"]) for group in cells.values() for r in group}) == 1
    counts["fork_b"] += verify_unit(b, cells)
    return held_out["intervention_active"]


def verify_analysis(root, lineage, active):
    analyzer.main(["--input-dir", str(root)])
    report = read(root / "phase2_confirmation_summary.json")
    markdown = (root / "rht_2d_phase2_confirmation_report.md").read_text(encoding="utf-8")
    assert report["integrity"]["complete"]
    assert report["safety"]["total_episodes"] == 880
    assert not report["confirmatory_positive_claims"]
    identities = report["integrity"]["identities"]
    assert len(identities) == 4
    for entry in identities:
        assert entry["ok"]
        assert abs(entry["I_VH"] - (entry["I_local"] + entry["delta_D_lifecycle"])) <= 1e-12
    audit = report["zero_cost_optimal_receipt_lineage"]
    assert report["S4_R00_receipt_lineage"] == [item for item in audit if item["phase"] == "S4"]
    assert len(audit) == len(lineage) > len(report["S4_R00_receipt_lineage"]) > 0
    assert {(i["model"], i["arena"], i["seed"], i["arm"], i["episode_id"]) for i in audit} == set(lineage)
    for item in audit:
        row = lineage[item["model"], item["arena"], item["seed"], item["arm"], item["episode_id"]]
        index = int(row["episode_id"].split("_")[1])
        assert item["phase"] == next(k for k, (lo, hi) in driver._PHASES.items() if lo <= index < hi)
        for field in ("dispatch_events", "evidence_source_class", "amortization_receipt"):
            assert item[field] == row[field]
        assert [r["code_digest"] for r in item["receipts"]] == [r["code_digest"] for r in row["receipts"]]
        assert item["amortization_receipt"]["executed_digest"] in markdown
        assert [r["receipt_id"] for r in item["ancestor_receipts"]] == row["amortization_receipt"]["ancestor_receipts"]
    for arena in ARENAS:
        a = report["fork_A"][arena]
        assert not a["warm_start_seeds"] and a["cold_start"]["delta_package"]["n"] == 2
        assert all(a["flags"][key]["rate"] == a["flags"][key]["count"] / 2 for key in FLAGS)
        b = report["fork_B"][arena]
        assert b["all"]["n"] == b["active"]["n"] + b["inactive"]["n"] == 2
        assert b["active"]["n"] == active[arena]
        assert b["mechanism_availability"] == active[arena] / 2


def test_scripted_matrix_analysis_and_resume(tmp_path, monkeypatch):
    args = ["--mode", "scripted", "--stage", "all", "--seeds", "101,102",
            "--output-dir", str(tmp_path), "--max-workers", "24", "--quiet"]
    # The first wave must fill the shared pool. Nested workers may never exceed it.
    started = threading.Event()
    wave = threading.Barrier(24, action=started.set, timeout=30)
    lock = threading.Lock()
    original = RHT2DEngine.run_episode
    active_workers = peak = 0

    def metered(engine, episode_id):
        nonlocal active_workers, peak
        with lock:
            active_workers += 1
            peak = max(peak, active_workers)
        try:
            if not started.is_set():
                wave.wait()
            return original(engine, episode_id)
        finally:
            with lock:
                active_workers -= 1

    monkeypatch.setattr(RHT2DEngine, "run_episode", metered)
    summary = driver.main(args)
    assert peak == 24
    assert summary["executed_episodes"] == 880
    assert summary["completed"] == 44 and not summary["incomplete"]
    manifest = read(tmp_path / "manifest.json")
    assert manifest["code_commit"] == COMMIT and manifest["seeds"] == [101, 102]
    assert manifest["mode"] == "scripted" and manifest["stage"] == "all"
    recipe = read(tmp_path / "world_recipe.json")
    assert manifest["world_recipe_digest"] == sha256(canonical_json(recipe).encode()).hexdigest()
    for key in ("driver_digest", "analyzer_digest", "freeze_yaml_digest", "execution_config_digest", "prompt_digest"):
        assert len(manifest[key]) == 64
    assert read(tmp_path / "run_summary.json")["executed_episodes"] == 880
    assert (tmp_path / "account_pool_stats.json").is_file()
    order = rows(tmp_path / "run_order.jsonl")
    assert all(event["timestamp_utc"] for event in order)
    starts = [event["unit"] for event in order if event["event"] == "started"]
    finishes = [event["unit"] for event in order if event["event"] == "completed"]
    assert len(starts) == len(set(starts)) == 44 and sorted(starts) == sorted(finishes)

    lineage, active = {}, Counter()
    for seed in (101, 102):
        counts = Counter()
        for arena in ARENAS:
            for model, arms in ARMS.items():
                for arm in arms:
                    path = tmp_path / "main" / model / arena / f"seed_{seed}" / arm
                    trace = rows(path / "trace.jsonl")
                    assert [r["episode_id"] for r in trace] == [f"ep_{i:02d}" for i in range(20)]
                    counts[model] += verify_unit(path, {None: trace})
                    refs = read(path / "summary.json")["summary"]["external_references"]
                    assert "random_legal" in refs and ("mirror" in refs) == (arena == "tx_recovery")
                    for row in trace:
                        if row["optimal"] and row["probe_cost"] == row["llm_calls"] == 0:
                            lineage[model, arena, seed, arm, row["episode_id"]] = row
            active[arena] += verify_forks(tmp_path, arena, seed, recipe[arena][str(seed)], counts)
        assert counts == {"sol": 240, "luna": 120, "fork_a": 50, "fork_b": 30}
    verify_analysis(tmp_path, lineage, active)

    monkeypatch.setattr(RHT2DEngine, "run_episode", lambda *_: pytest.fail("repeated completed episode"))
    with (tmp_path / "run_order.jsonl").open("ab") as stream:
        stream.write(b'{"unit":"main/sol/hyper_proto')
    resumed = driver.main(args)
    assert resumed["executed_episodes"] == 0 and resumed["skipped_completed"] == 44
    assert "truncated" in resumed["warnings"][0] and "run_order.jsonl" in resumed["warnings"][0]
    assert read(tmp_path / "run_summary.json")["warnings"] == resumed["warnings"]
    assert rows(tmp_path / "run_order.jsonl")[:len(order)] == order
    assert read(tmp_path / "manifest.json") == manifest
    a = tmp_path / "fork_a/hyper_proto/seed_101/result.json"
    changed = read(a)
    changed["warm_start_target_contact"] = True
    a.write_text(json.dumps(changed), encoding="utf-8")
    audit = analyzer.analyze(tmp_path)
    assert audit["integrity"]["warm_start_deviations"] == ["fork_a/hyper_proto/seed_101"]
    assert audit["fork_A"]["hyper_proto"]["cold_start"]["delta_package"]["seeds"] == [102]
    assert audit["fork_A"]["hyper_proto"]["warm_start"]["delta_package"]["seeds"] == [101]
    recipe["hyper_proto"]["101"][0]["j"] += 1
    (tmp_path / "world_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    with pytest.raises(RuntimeError):
        driver.main(args)


def test_offline_timeouts_partial_failure_and_resume_only_pending_fork(tmp_path, monkeypatch):
    root = tmp_path / "run"
    args = ["--mode", "live", "--accounts", "none", "--stage", "sol_main_and_forks", "--seeds", "101",
            "--arenas", "hyper_proto", "--output-dir", str(root), "--quiet", "--max-workers", "1"]
    monkeypatch.setattr(CodexCLIProposer, "_attempt", MockCLI._attempt)
    original = RHT2DEngine.run_episode
    submit = driver._Run.submit_forks

    def defer_b(run, source, forks, before=None, after=None):
        submit(run, source, [f for f in forks if f.kind == "fork_a"], before, after)

    def interrupt(engine, episode_id):
        if engine.mode == "horizontal_only" and episode_id == "ep_01":
            raise RuntimeError("simulated unit error")
        return original(engine, episode_id)

    monkeypatch.setattr(RHT2DEngine, "run_episode", interrupt)
    monkeypatch.setattr(driver._Run, "submit_forks", defer_b)
    first = driver.main(args)
    assert first["incomplete"] == 1
    main = root / "main/sol/hyper_proto/seed_101"
    failed = main / "horizontal_only"
    status = read(failed / "status.json")
    assert status["status"] == "incomplete_error" and "simulated unit error" in status["traceback"]
    assert [r["episode_id"] for r in rows(failed / "trace.jsonl")] == ["ep_00"]
    assert read(failed / "provenance.json")["calls"] == driver.fold_attempt_journal(rows(failed / "attempts.jsonl"))
    a, b = (root / fork / "hyper_proto/seed_101" for fork in ("fork_a", "fork_b"))
    assert a.exists() and not b.exists()
    monkeypatch.setattr(driver._Run, "submit_forks", submit)
    monkeypatch.setattr(RHT2DEngine, "run_episode", original)
    monkeypatch.setattr(driver, "_proposer", lambda *_: pytest.fail("restarted an existing main stream"))
    resumed = driver.main(args)
    assert resumed["executed_episodes"] == 9 and resumed["skipped_incomplete"] == 1
    assert read(failed / "status.json") == status
    expected = sum(r["phase"] == "started" for path in root.rglob("attempts.jsonl") for r in rows(path))
    assert read(root / "account_pool_stats.json")[""]["calls"] == expected
    for path, names in ((main / "full", ()), (a, CELLS), (b, ("before", "after", "without_asset"))):
        if names:
            report = read(path / "result.json")
            cells = {name: report[name]["episodes"] for name in names}
        else:
            cells = {None: rows(path / "trace.jsonl")}
        verify_unit(path, cells)
        log = read(path / "provenance.json")
        assert log["physical_calls"] == len(log["calls"]) > 0
        assert driver.fold_attempt_journal(rows(path / "attempts.jsonl")) == log["calls"]
        for call in log["calls"]:
            assert call["attempt_state"] == "returned" and call["outcome_unknown"] is False
            assert call["model"] == "gpt-6.2-sol" and call["effort"] == "low"
            assert call["account"] == "" and len(call["prompt_sha256"]) == 64
            assert call["timeout"] and call["error"] == "timeout after 1s"
            assert call["elapsed_sec"] == 1

    # Simulate losing a completed directory while retaining the append-only run order.
    b.rename(tmp_path / "saved_fork")
    assert driver.main(args)["executed_episodes"] == 0
    assert read(b / "status.json")["status"] == "incomplete_error"


def test_completed_nonpooled_live_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(CodexCLIProposer, "_attempt", MockCLI._attempt)
    run = driver.main(["--mode", "live", "--accounts", "none", "--stage", "luna_contrast", "--seeds", "101",
                       "--arenas", "hyper_proto", "--output-dir", str(tmp_path), "--quiet"])
    assert run["completed"] == 3
    report = analyzer.analyze(tmp_path)
    assert report["integrity"]["complete"], report["integrity"]["errors"]
    assert report["safety"]["physical_calls"] == report["safety"]["account_pool_stats"][""]["timeouts"] > 0


def _offline_pool(monkeypatch):
    pool_init = driver._RecordingPool.__init__

    def offline_init(self, *args, **kwargs):
        pool_init(self, *args, **kwargs, verify_auth=False, cooldown_sec=0)

    monkeypatch.setattr(driver._RecordingPool, "__init__", offline_init)


def _crash_pooled_worker(args, phase):
    def crash(*args, **kwargs):
        os._exit(73)  # Bypass both the pool release and unit finalization.

    with pytest.MonkeyPatch.context() as patch:
        _offline_pool(patch)
        patch.setattr(CodexCLIProposer, "_attempt", crash if phase == "started" else MockCLI._attempt)
        if phase == "returned":
            patch.setattr(driver._RecordingPool, "release", crash)
        driver.main(args)


@pytest.mark.parametrize("phase", ["started", "returned"], ids=["mid-call", "timeout-before-release"])
def test_pooled_crash_recovers_one_attempt_without_retry(tmp_path, monkeypatch, phase):
    root = tmp_path / "run"
    args = ["--mode", "live", "--stage", "luna_contrast", "--seeds", "101", "--arenas", "hyper_proto",
            "--accounts", "a,b", "--accounts-root", str(tmp_path), "--max-workers", "1",
            "--output-dir", str(root), "--quiet"]
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # Keep the interrupted schema file inside the fixture.
    worker = multiprocessing.get_context("spawn").Process(target=_crash_pooled_worker, args=(args, phase))
    worker.start()
    worker.join(30)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 73

    start, = rows(root / "run_order.jsonl")
    unit = root / start["unit"]
    assert start["event"] == "started" and read(unit / "status.json")["status"] == "running"
    assert not (unit / "provenance.json").exists()
    events = rows(unit / "attempts.jsonl")
    unknown = phase == "started"
    assert [e["phase"] for e in events] == (["started"] if unknown else ["started", "returned"])
    first = events[0]
    assert first["account"] == "a" and first["physical"] is True
    assert len(first["attempt_id"]) == 32 and len(first["prompt_sha256"]) == 64
    assert all(e["attempt_id"] == first["attempt_id"] for e in events)

    # Run the normal resume checks, omitting unrelated streams that never started.
    plan = driver._Run._plan

    def resume_only_interrupted(run):
        _, streams, _ = plan(run)
        return [], [entry for entry in streams if entry[0].path == unit], []

    _offline_pool(monkeypatch)
    monkeypatch.setattr(driver._Run, "_plan", resume_only_interrupted)
    resumed = driver.main(args)
    assert resumed["skipped_incomplete"] == 1 and resumed["executed_episodes"] == 0
    assert read(unit / "status.json")["status"] == "incomplete_error"
    assert [r["event"] for r in rows(root / "run_order.jsonl")] == ["started", "skipped_incomplete"]
    assert rows(unit / "attempts.jsonl") == events
    provenance = read(unit / "provenance.json")
    assert provenance["physical_calls"] == 1 and provenance["outcome_unknown_calls"] == int(unknown)
    call, = provenance["calls"]
    for key in ("attempt_id", "account", "model", "effort", "episode_id", "method", "prompt_sha256", "started_at_utc"):
        assert call[key] == first[key]
    assert call["physical"] is True and call["ok"] is False and call["outcome_unknown"] is unknown
    assert call["failovers"] == call["rate_limits"] == 0
    if unknown:
        assert call["attempt_state"] == "started_only" and call["timeout"] is False
        assert call["error"] == "outcome_unknown: process interrupted during physical call"
        assert call["elapsed_sec"] is call["latency_sec"] is call["estimated_tokens"] is None
    else:
        assert call["attempt_state"] == "returned" and call["timeout"] is True
        assert call["error"] == "timeout after 1s" and call["elapsed_sec"] == call["latency_sec"] == 1
        assert call["estimated_tokens"] == events[1]["estimated_tokens"] > 0
    stats = read(root / "account_pool_stats.json")
    assert stats["a"]["calls"] == stats["a"]["errors"] == 1 and stats["b"]["calls"] == 0
    assert stats["a"]["outcome_unknown"] == int(unknown) and stats["a"]["timeouts"] == int(not unknown)
    assert stats["a"]["ok"] == stats["a"]["failovers"] == stats["a"]["rate_limits"] == 0
    audit = analyzer.analyze(root)
    assert not audit["integrity"]["complete"] and audit["safety"]["physical_calls"] == 1
    assert not any("account_pool_stats" in error for error in audit["integrity"]["errors"])


@pytest.fixture
def offline_pooled_run(tmp_path, monkeypatch):
    """Use the live accounting path with offline responses and no account access."""
    root = tmp_path / "run"
    args = ["--mode", "live", "--stage", "sol_main_and_forks", "--seeds", "101", "--arenas", "hyper_proto",
            "--accounts", "a,b", "--accounts-root", str(tmp_path), "--max-workers", "1",
            "--output-dir", str(root), "--quiet"]
    stats_path = root / "account_pool_stats.json"
    attempts = []

    def offline_attempt(self, command, prompt, alias):
        # Only the first process failure should trigger a real account failover.
        error = "rate limit" if not attempts else "" if len(attempts) == 1 else "timeout after 1s"
        attempts.append(alias)
        response = LLMResponse("", None if error else {}, self.model, self.effort, 1, len(prompt), 0, 1,
                               not error, error, alias, sha256(prompt.encode()).hexdigest())
        with self._lock:
            self.call_ledger.append(response)
        return response, bool(error), error

    _offline_pool(monkeypatch)
    monkeypatch.setattr(CodexCLIProposer, "_attempt", offline_attempt)
    write = driver.write_json_atomic
    before_commit = []

    def inspect_commit(path, value):
        if path.name == "status.json" and value["status"] == "completed":
            calls = read(path.parent / "provenance.json")["calls"]
            events = rows(path.parent / "attempts.jsonl")
            assert calls == driver.fold_attempt_journal(events)
            assert [e["phase"] for e in events] == ["started", "returned", "released"] * len(calls)
            assert len({e["attempt_id"] for e in events}) == len(calls)
            assert all(c["attempt_state"] == "released" and c["outcome_unknown"] is False for c in calls)
            assert len(calls) == value["physical_calls"] == value["llm_calls"]
            before_commit.append(read(stats_path))
        write(path, value)

    monkeypatch.setattr(driver, "write_json_atomic", inspect_commit)
    first = driver.main(args)
    assert first["completed"] == len(before_commit) == 8
    monkeypatch.setattr(driver, "write_json_atomic", write)
    monkeypatch.setattr(RHT2DEngine, "run_episode", lambda *_: pytest.fail("attempted to replay a unit"))
    return SimpleNamespace(args=args, root=root, attempts=attempts, stale=before_commit[-1],
                           stats_path=stats_path, stats=read(stats_path))


def test_pooled_receipts_recover_from_crash_after_status(offline_pooled_run):
    run = offline_pooled_run
    # Stateless workers can finish in the opposite order to their first writes.
    unit = run.root / "main/sol/hyper_proto/seed_101/flat_base"
    events = rows(unit / "attempts.jsonl")
    interleaved = [events[0], *events[3:6], *events[1:3]]
    assert driver.fold_attempt_journal(interleaved) == read(unit / "provenance.json")["calls"][:2]
    with pytest.raises(ValueError, match="attempt journal"):
        driver.fold_attempt_journal([events[0], events[2]])

    calls = [call for path in run.root.rglob("provenance.json") for call in read(path)["calls"]]
    attempts = run.attempts
    assert len(calls) == len(attempts) > 2
    assert sum(c["failovers"] for c in calls) == 1
    assert all(c["physical"] and c["elapsed_sec"] == 1 and c["model"] == "gpt-6.2-sol"
               and c["effort"] == "low" and len(c["prompt_sha256"]) == 64 for c in calls)
    for alias, data in run.stats.items():
        receipts = [c for c in calls if c["account"] == alias]
        assert data["calls"] == data["live"]["calls"] == len(receipts) == attempts.count(alias)
        assert data["ok"] == data["live"]["ok"] == sum(c["ok"] for c in receipts)
        assert data["errors"] == len(receipts) - data["ok"]
        assert data["outcome_unknown"] == 0
        assert data["timeouts"] == sum(c["timeout"] for c in receipts)
        assert data["failovers"] == data["live"]["failovers"] == sum(c["failovers"] for c in receipts)

    # Restore the pool file from just before the last status commit, as after a crash.
    stale = run.stale
    assert sum(v["calls"] for v in stale.values()) < len(calls)
    driver.write_json_atomic(run.stats_path, stale)
    assert driver.main(run.args)["skipped_completed"] == 8
    recovered = read(run.stats_path)
    for alias in run.stats:
        assert recovered[alias]["calls"] == run.stats[alias]["calls"]
        assert recovered[alias]["live"] == stale[alias]["live"]
    report = analyzer.analyze(run.root)
    assert report["integrity"]["complete"], report["integrity"]["errors"]
    assert report["safety"]["llm_calls"] == report["safety"]["physical_calls"] == len(calls)


def test_live_analyzer_rejects_receipt_and_account_discrepancies(offline_pooled_run):
    run = offline_pooled_run
    root, stats_path = run.root, run.stats_path
    write = driver.write_json_atomic

    def rejected(reason):
        audit = analyzer.analyze(root)["integrity"]
        assert not audit["complete"] and any(reason in error for error in audit["errors"]), audit

    manifest = read(root / "manifest.json")
    write(root / "manifest.json", dict(manifest, accounts=None))
    rejected("account_pool_stats accounts")
    write(root / "manifest.json", manifest)
    write(stats_path, {})
    rejected("account_pool_stats")
    for field in ("calls", "ok", "errors", "timeouts", "failovers", "rate_limits", "outcome_unknown"):
        changed = deepcopy(run.stats)
        changed["a"][field] += 1
        if field == "calls":
            changed["b"][field] -= 1  # The global count alone still agrees.
        write(stats_path, changed)
        rejected(f"account_pool_stats a {field}")
    legacy = deepcopy(run.stats)
    for data in legacy.values():
        del data["outcome_unknown"]
    write(stats_path, legacy)
    assert analyzer.analyze(root)["integrity"]["complete"]
    write(stats_path, run.stats)

    fork = root / "fork_b/hyper_proto/seed_101"
    journal = fork / "attempts.jsonl"
    original = journal.read_bytes()
    journal.write_bytes(b"")
    rejected("attempt journal mismatch")
    # A matching folded receipt is still incomplete if the pool never released it.
    provenance = fork / "provenance.json"
    original_provenance = read(provenance)
    journal.write_bytes(b"".join(original.splitlines(keepends=True)[:-1]))
    write(provenance, dict(original_provenance, calls=driver.fold_attempt_journal(rows(journal))))
    rejected("physical call provenance")
    write(provenance, original_provenance)
    journal.write_bytes(original)
    trace = fork / "trace.jsonl"
    original = trace.read_bytes()
    changed = rows(trace)
    changed[0]["llm_calls"] += 1
    trace.write_text("".join(json.dumps(row) + "\n" for row in changed), encoding="utf-8")
    rejected("fork trace call mismatch")
    trace.write_bytes(original)

    # Simulate scripted billing mislabeled as live, with no physical receipts.
    for path in root.rglob("provenance.json"):
        provenance = read(path)
        for call in provenance["calls"]:
            call["physical"] = False
        write(path, provenance)
    rejected("Live physical receipts (0)")


def test_interrupted_attempts_recovered_before_marking_incomplete(offline_pooled_run, tmp_path):
    run = offline_pooled_run
    # A worker killed before finalization leaves only its per-attempt journal.
    interrupted = run.root / "main/sol/hyper_proto/seed_101/full"
    provenance = interrupted / "provenance.json"
    provenance.rename(tmp_path / "saved_provenance.json")
    driver.write_json_atomic(interrupted / "status.json", {"status": "running"})
    driver.write_json_atomic(run.stats_path, {})
    resumed = driver.main(run.args)
    assert resumed["skipped_incomplete"] == 1 and resumed["executed_episodes"] == 0
    assert read(provenance)["calls"] == driver.fold_attempt_journal(rows(interrupted / "attempts.jsonl"))
    assert read(interrupted / "status.json")["status"] == "incomplete_error"
    assert not analyzer.analyze(run.root)["integrity"]["complete"]
    for alias, data in read(run.stats_path).items():
        assert data["calls"] == run.stats[alias]["calls"] and data["errors"] == run.stats[alias]["errors"]
