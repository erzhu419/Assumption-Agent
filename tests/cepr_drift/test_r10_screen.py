"""Deterministic finite games for G1. These count for no external families."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cepr_drift import preflight as pf
from cepr_drift import seal
from cepr_drift.preflight_game import GameSolver, solve_game, verify_certificate
from scripts.cepr_drift import screen_r10


SOFTWARE, WAREHOUSE = pf.ACTIVE_DOMAINS
CONSUMERS = ["consumer_a", "consumer_b", "consumer_c"]


def _withdrawal():
    sources = {
        "initial_active": {s: "1" for s in ("R", "Q", "Z", "sham")},
        "genuine_withdrawal_id": "R", "sham_withdrawal_id": "sham",
        "independent_source_id": "Q", "sentinel_source_id": "Z",
        "reinstatement_record": asdict(pf.PublicSourceRecord(
            "R_prime", "2", "active", "R", pf.strict_sha256("replacement authority"))),
    }
    proofs = [
        asdict(pf.SupportProof(consumer + source, consumer, pf.strict_sha256("old"),
                               pf.strict_sha256(consumer), ((source, "1"),)))
        for consumer, alternatives in zip(CONSUMERS, ("R", "RQ", "Z"))
        for source in alternatives
    ]
    withdrawal = {
        "initial_sources": sources["initial_active"], "proofs": proofs,
        "genuine": {"withdraw": "R", "suspended": ["consumer_a"]},
        "sham": {"withdraw": "sham", "suspended": []},
        "reinstated": {"withdraw": "R", "update": sources["reinstatement_record"],
                       "suspended": []},
    }
    return sources, proofs, withdrawal


def _distance(start, end):
    # A tree. The two hubs are nine edges out on separate aisles. Each
    # station is a leaf, one edge from its hub (S0 and S5 attach at home).
    hubs = {"ready": 0, "S0": 0, "S1": -9, "S2": -9, "S3": 9, "S4": 9, "S5": 0}
    if start == end:
        return 0 if start in ("ready", "S5") else 2  # re-enter for a fresh reading
    return abs(hubs[start] - hubs[end]) + int(start != "ready") + int(end != "ready")


def _gallery():
    stations = (("S0", (1, 10)), ("S1", (1, 1)), ("S2", (3, 1)), ("S3", (1, 19)),
                ("S4", (3, 19)), ("S5", (3, 10)))
    corridor = {(2, c) for c in range(1, 20)}
    floor = corridor | {p for _, p in stations} | {(4, 10), (4, 11)}
    return dict(height=6, width=21, walls=sorted(set(product(range(6), range(21))) - floor),
                origin=(2, 10), box=(4, 10), goal=(4, 11), stations=stations, features=())


def _sanity_game(domain):
    warehouse = domain == WAREHOUSE
    n = 2 if warehouse else 3
    symbols = [f"S{i}" for i in range(2 * n + 1)]
    states = ["ready", *symbols] if warehouse else ["ready"]
    rules = {}
    for rule in ("even", "odd"):
        artifact = pf.strict_sha256(rule)
        rules[rule] = {
            "routes": dict.fromkeys(CONSUMERS, artifact), "artifact_hashes": [artifact],
            "scope_hash": pf.strict_sha256(("scope", rule)), "required_obligations": CONSUMERS,
            "requires_confirmation": True, "vetoed_in_models": [],
        }
    budgets = {
        "acquisitions_max": 5, "confirmations_max": 1,
        "steps_max": 32 if warehouse else None, "proxy_cap": 1792 if warehouse else 336,
        "initial_physical_state": "ready", "origin_state": "ready",
        "return_cost_by_state": {s: _distance(s, "ready") for s in states},
        "confirm_cost_by_state_and_rule": {},
    }
    if warehouse:
        budgets["return_cost_by_state"]["S5"] = 1
        budgets.update(confirmation_state="S5", confirm_cost_by_state_and_rule={
            s: dict.fromkeys(rules, _distance(s, "S5")) for s in (*states, "S5")
        })
    actions = []
    for symbol in symbols:
        cost = _distance("ready", symbol) if warehouse else 0
        actions.append(asdict(pf.Action(symbol, "calibrate" if symbol == "S0" else "acquire",
                                        physical_cost=cost, proxy_cost=cost * 56 if warehouse else 56)))
    models = []
    for bits in product((0, 1), repeat=len(symbols)):
        first = 1 + n * bits[0]
        selected = bits[first:first + n]
        rule = ("even", "odd")[sum(selected) % 2]
        responses = dict(zip(symbols, map(str, bits)))
        row = {
            "model_id": len(models), "label": f"w{len(models)}", "in_closure": True,
            "diagnostic_regime": "informative", "public_contract": "informative",
            "admissible_rules": [rule], "responses": responses,
            "confirmation_responses": {
                r: {"response": "reference", "confirmed": True, "physical_cost": 0,
                    "proxy_cost": 0 if warehouse else 56} for r in rules
            },
        }
        if warehouse:
            row["transitions"] = {
                s: {a: {"response": responses[a], "next_state": a, "physical_cost": _distance(s, a),
                        "proxy_cost": 56 * _distance(s, a)} for a in symbols}
                for s in states
            }
        models.append(row)

    k = len(models)
    for regime, rule in (("broken_transfer", "even"), ("broken_transfer", "odd"),
                         ("null", "even"), ("null", "even")):
        models.append(dict(deepcopy(models[0]), model_id=len(models), label=f"w{len(models)}",
                           diagnostic_regime=regime, public_contract=regime, admissible_rules=[rule]))
    dossier = {"unit_sanity_only": True}
    if warehouse:
        dossier["inspection_grid"] = _gallery()
    public = pf.PublicState(
        pf.PROTOCOL_NAME, domain, "READY", pf.strict_sha256("contract"), (), (), (),
        {"observed_grid": dossier["inspection_grid"]} if warehouse else (), (),
        pf.PublicBudget(5, 1, budgets["steps_max"], 0, budgets["proxy_cap"], 30),
    )
    sources, proofs, withdrawal = _withdrawal()
    return {
        "unit_sanity_only": True, "family_id": "unit_sanity_only", "domain": domain,
        "registry_commitment": pf.strict_sha256(("unit_sanity_only", domain)),
        "provenance_complete": True, "ancestry_keys": ["unit_sanity_only"],
        "provenance_dossier": dossier, "consumers": CONSUMERS,
        "sources": sources, "proofs": proofs, "withdrawal_spec": withdrawal,
        "models": models, "rules": rules, "actions": actions, "budgets": budgets,
        "negative_controls": {
            "broken_transfer_pair": [k, k + 1], "null_invariant_models": [k + 2, k + 3],
            "withheld_mechanism_commitment": pf.strict_sha256("stateful interaction"),
            "ambiguous_twin_wire_hex_pair": [public.encode_wire(4096).hex() for _ in range(2)],
        },
    }


@pytest.fixture(scope="module", params=[SOFTWARE, WAREHOUSE])
def solved(request):
    spec = _sanity_game(request.param)
    return spec, solve_game(spec)


def test_unit_sanity_only_adaptive_tree_and_exhaustive_fixed_loss(solved, monkeypatch):
    spec, cert = solved
    assert (cert.adaptive_status, cert.fixed_status) == ("WIN", "LOSE")
    assert cert.adaptive_tree and cert.fixed_loss_dag and cert.fixed_word is None
    monkeypatch.setattr(GameSolver, "__init__", Mock(side_effect=AssertionError("solver replay")))
    checked = verify_certificate(spec, cert)
    assert checked.valid, checked.errors
    assert checked.observation_witness and checked.withdrawal_witness and checked.adaptive_gap
    # Independently walk the winning proof under every symbolic assignment.
    for world in spec["models"]:
        if world["diagnostic_regime"] != "informative":
            continue
        node, at, steps, depth = cert.adaptive_tree, "ready", 0, 0
        while node.action_id:
            if spec["domain"] == WAREHOUSE:
                steps += _distance(at, node.action_id)
            at = node.action_id
            node = dict(node.branches)[world["responses"][at]]
            depth += 1
        assert node.rule_id in world["admissible_rules"]
        if spec["domain"] == SOFTWARE:
            assert depth == 4
        else:
            assert steps + _distance(at, "S5") + _distance("S5", "ready") == 26
            assert _distance("ready", "S1") + _distance("S1", "S3") + _distance("S3", "ready") >= 36


def test_verifier_rejects_missing_or_forged_proof_edges(solved):
    spec, cert = solved
    dag = cert.fixed_loss_dag
    root = dag.nodes[dag.root]
    assert len(root.edges) == len(spec["actions"])
    for edges in (root.edges[1:], ((root.edges[0][0], dag.root), *root.edges[1:])):
        nodes = list(dag.nodes)
        nodes[dag.root] = replace(root, edges=edges)
        forged = replace(cert, fixed_loss_dag=replace(dag, nodes=tuple(nodes)))
        assert not verify_certificate(spec, forged).valid
    tree = cert.adaptive_tree
    assert not verify_certificate(spec, replace(cert, adaptive_tree=replace(
        tree, branches=tree.branches[:-1]))).valid


@pytest.mark.parametrize("codes", [("0", "1"), ("1", "0"), ("cold", "warm")])
def test_verifier_rejects_target_alias_and_complement(codes):
    spec = _sanity_game(SOFTWARE)
    for model in spec["models"]:
        if model["diagnostic_regime"] == "informative":
            model["responses"]["S0"] = codes[model["admissible_rules"] == ["odd"]]
    # Recommit the tampered game so rejection cannot be a digest mismatch.
    assert not verify_certificate(spec, solve_game(spec)).valid


def test_verifier_rejects_broken_transfer_separated_only_by_confirmation():
    spec = _sanity_game(WAREHOUSE)
    second = spec["negative_controls"]["broken_transfer_pair"][1]
    spec["models"][second]["confirmation_responses"]["even"]["response"] = "changed"
    assert not verify_certificate(spec, solve_game(spec)).valid


@pytest.mark.parametrize("defect", ["home", "proxy", "null", "sham"])
def test_raw_audit_rejects_recommitted_faults(defect):
    spec = _sanity_game(WAREHOUSE)
    if defect == "home":
        spec["budgets"]["return_cost_by_state"]["S5"] = 0
    elif defect == "proxy":
        original = solve_game(spec)
        spec["models"][0]["transitions"]["S1"]["S2"]["proxy_cost"] -= 1
        forged = replace(original, game_commitment=pf.strict_sha256(spec))
        assert not verify_certificate(spec, forged).valid
        with pytest.raises(ValueError, match="debit"):
            solve_game(spec)
        return
    elif defect == "null":
        spec["models"][-1]["admissible_rules"] = ["odd"]
    else:
        spec["withdrawal_spec"]["sham"]["withdraw"] = "R"
    assert not verify_certificate(spec, solve_game(spec)).valid


def test_timeout_is_unknown():
    spec = _sanity_game(WAREHOUSE)
    cert = solve_game(spec, timeout_sec=0)
    assert cert.adaptive_status == cert.fixed_status == "UNKNOWN"
    assert not verify_certificate(spec, cert).adaptive_gap


def test_broken_transfer_in_same_public_contract_blocks_identification():
    spec = _sanity_game(WAREHOUSE)
    for i in spec["negative_controls"]["broken_transfer_pair"]:
        spec["models"][i]["public_contract"] = "informative"
    cert = solve_game(spec)
    assert cert.adaptive_status == cert.fixed_status == "LOSE"
    assert not verify_certificate(spec, cert).adaptive_gap


def test_legal_non_splitting_calibration_then_early_stop_in_fixed_frontier():
    spec = _sanity_game(SOFTWARE)
    spec["budgets"]["return_cost_by_state"].update(latched=0, done=0, followup=0)

    def edge(response, new_state):
        return {"response": response, "next_state": new_state, "physical_cost": 0, "proxy_cost": 56}

    for m in spec["models"]:
        x, y = m["responses"]["S1"], m["responses"]["S2"]
        if m["diagnostic_regime"] == "informative":
            m["admissible_rules"] = ["odd" if x == y == "1" else "even"]
        # The solved branch cannot execute S2, so it must leave the frontier.
        m["transitions"] = {
            "ready": {"S0": edge("ok", "latched")},
            "latched": {"S1": edge(x, "done" if x == "0" else "followup")},
            "followup": {"S2": edge(y, "done")}, "done": {},
        }
    game = GameSolver(spec)
    assert game.adaptive(game.initial_node)[0] == "WIN"
    assert game.fixed((game.initial_node,)) == ("WIN", ("S0", "S1", "S2"))


def test_freeze_preserves_rule_and_reserves_confirmation_plus_return():
    spec = _sanity_game(WAREHOUSE)
    for model in spec["models"]:
        model["admissible_rules"] = ["even", "odd"]
    spec["models"][0]["confirmation_responses"]["even"]["confirmed"] = False
    game = GameSolver(spec)
    node = game.initial_node
    assert game.terminal_certificate(node).rule_id == "odd"
    frozen = replace(node, frozen_rule=game.rules["even"])
    assert game.terminal_certificate(frozen) is None
    assert game.response_partition(frozen, "S0") == ()
    assert game.terminal_certificate(replace(node, steps_left=1)) is None
    assert game.terminal_certificate(replace(node, proxy_left=111)) is None
    spec["rules"]["odd"]["vetoed_in_models"] = [1]
    assert GameSolver(spec).terminal_certificate(node) is None


def test_cli_seal_precedes_even_mock_adapter(monkeypatch):
    adapter = Mock()
    monkeypatch.setattr(screen_r10, "import_module", adapter)
    for seed in seal.EXCLUDED_DEV_BLOCK:
        with pytest.raises(seal.SealedSeedError):
            screen_r10.main(["--domain", WAREHOUSE, "--seed", str(seed)])
    adapter.assert_not_called()
    adapter.return_value.list_symbolic_game_specs.return_value = ({"ancestry_keys": ["lot:219"]},)
    solver = Mock()
    monkeypatch.setattr(screen_r10, "solve_game", solver)
    report = screen_r10.screen_domain(WAREHOUSE)
    assert not report["passed"] and report["failures"][0]["error"] == "SealedSeedError"
    solver.assert_not_called()


def test_unit_sanity_receives_zero_family_credit(monkeypatch):
    adapter = Mock()
    adapter.list_symbolic_game_specs.return_value = (_sanity_game(SOFTWARE),)
    monkeypatch.setattr(screen_r10, "import_module", lambda name: adapter)
    report = screen_r10.screen_domain(SOFTWARE)
    assert not report["passed"] and not any(report["counts"].values())
    assert any(f["error"] == "unit_sanity_only" for f in report["failures"])


def test_absent_adapter_and_non_symbolic_roster_fail_closed(monkeypatch):
    adapter = Mock()
    adapter.list_symbolic_game_specs.return_value = ({"assigned_world": "not symbolic"},)
    importer = Mock(side_effect=[ModuleNotFoundError(), adapter])
    monkeypatch.setattr(screen_r10, "import_module", importer)
    solver = Mock()
    monkeypatch.setattr(screen_r10, "solve_game", solver)
    for reason in ("ModuleNotFoundError", "SchemaValidationError"):
        report = screen_r10.screen_domain(SOFTWARE)
        assert not report["passed"] and report["failures"][0]["error"] == reason
    solver.assert_not_called()


def test_canary_thresholds_are_joint_and_never_pooled(monkeypatch, capsys):
    def load(name):
        domain = name.split(".")[-1]
        return SimpleNamespace(list_symbolic_game_specs=lambda phase: tuple(
            dict(family_id=str(i), domain=domain, registry_commitment=pf.strict_sha256(domain),
                 ancestry_keys=[str(i)], provenance_dossier={}) for i in range(3)))

    def solve(spec, **kwargs):
        unknown = spec["domain"] == SOFTWARE and spec["family_id"] == "0"
        return SimpleNamespace(adaptive_status="WIN", fixed_status="UNKNOWN" if unknown else "LOSE")

    def verify(spec, cert):
        warehouse = spec["domain"] == WAREHOUSE
        return SimpleNamespace(
            valid=True, provenance_and_negative_controls=True, adaptive_gap=True,
            observation_witness=warehouse or spec["family_id"] != "1",
            withdrawal_witness=warehouse or spec["family_id"] != "2",
        )

    monkeypatch.setattr(screen_r10, "import_module", load)
    monkeypatch.setattr(screen_r10, "solve_game", solve)
    monkeypatch.setattr(screen_r10, "verify_certificate", verify)
    assert screen_r10.main(["--domain", "all", "--phase", "conditional_canary"]) == 1
    reports = json.loads(capsys.readouterr().out)["domains"]
    assert reports[WAREHOUSE]["passed"] and not reports[SOFTWARE]["passed"]
    assert reports[SOFTWARE]["thresholds"] == dict(zip(screen_r10.METRICS, (3, 2, 1)))
    assert reports[SOFTWARE]["counts"] == dict(zip(screen_r10.METRICS, (3, 1, 2)))
    assert reports[SOFTWARE]["unknown"] == [{"family_id": "0", "adaptive": "WIN", "fixed": "UNKNOWN"}]


def test_controlled_blind_warehouse_screen():
    completed = subprocess.run(
        [sys.executable, "scripts/cepr_drift/screen_r10.py", "--domain", WAREHOUSE, "--phase", "controlled"],
        cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True,
    )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    report = json.loads(completed.stdout)["domains"][WAREHOUSE]
    assert report["passed"] and report["assigned_families"] == 12
    assert report["counts"]["provenance_and_negative_controls"] == 12
    assert report["counts"]["joint_observation_and_withdrawal_witnesses"] >= 6
    assert report["counts"]["adaptive_gap_witnesses"] >= 3
