"""CPU regressions for the XPSR-96 B1b curriculum and release decision."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import fields, replace
import fcntl
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_training as training
from hegel_o2o.cross_domain_revision import (
    domain_views as views, families, memory, neural_data, neural_eval as ev,
    neural_protocol as frozen, neural_train, rl_signal, route_b_data as data,
    route_b_protocol as protocol, route_b_runner as runner, teachers,
)
from hegel_o2o.cross_domain_revision.neutral_env import NeutralRevisionEnv
from hegel_o2o.cross_domain_revision.types import ARMS, DOMAINS, H, SHOCKS
from test_xpsr96_neural import _bundle


BANKS = dict(pin_orbit=3072, ordinary_t5=768, discovery=1536,
             recall_continuations=1152, terminal_s=1248, recovery_abstention=416)
RECOVERY = set(rl_signal.CATEGORIES) - {"reuse_vs_reacquire"}
DEV = families.generate_xpsr96_worlds()


@pytest.fixture(scope="module")
def worlds():
    return data.generate_b1b_train_worlds(64, 1001)


def test_versioned_train_population_and_exact_support(worlds):
    original = families.generate_train_worlds(64, 1001)
    prior = families.generate_train_worlds(32, 1001) + DEV
    by_id = {w.world_id: w for w in worlds}
    assert len(worlds) == len(by_id) == 768
    assert len({w.parent_id for w in worlds}) == 192
    assert set(by_id).isdisjoint(w.world_id for w in prior)
    assert {w.parent_id for w in worlds}.isdisjoint(w.parent_id for w in prior)
    assert Counter(w.domain for w in worlds) == dict.fromkeys(DOMAINS, 256)
    for base in original:
        w = by_id["train-b1b-1001-" + base.world_id]
        assert w.parent_id == "train-b1b-1001-" + base.parent_id
        assert w.split == "xpsr_train_b1b"
        assert replace(w.spec, parameters=base.spec.parameters, units=base.spec.units) == base.spec
        t, q = w.spec.parameters
        assert t != q
        if w.domain == "D1":
            assert (t >= 96) == (base.spec.parameters[0] >= 96)
        elif w.domain == "D3":
            assert (t > 0) == (base.spec.parameters[0] > 0)
        else:
            assert (t, q) == base.spec.parameters == (t, 1 - t)

    d1_units = {u for w in worlds if w.domain == "D1" for u in w.spec.units}
    assert {len(u) for u in d1_units} == {1, 4}
    assert d1_units.isdisjoint(u for w in DEV if w.domain == "D1" for u in w.spec.units)
    magnitudes = ([F(i, 4) for i in (1, 3, 5, 7)] * 2 + [F(9, 8)] * 2
                  + [F(i, 8) for i in range(11, 31, 2)] + [F(i, 8) for i in range(101, 125, 2)])
    expected = dict(D1=[6] * 8 + list(range(11, 35)) + list(range(96, 128)),
                    D2=[0, 1] * 32, D3=[s * m for s in (1, -1) for m in magnitudes])
    for domain in DOMAINS:
        anchors = [w for w in worlds if w.domain == domain and w.shock == "steady"]
        ts, qs = zip(*(w.spec.parameters for w in anchors), strict=True)
        assert Counter(ts) == Counter(qs) == Counter(expected[domain])
        if domain != "D2":
            assert set(ts).isdisjoint(p for w in DEV if w.domain == domain for p in w.spec.parameters)
    assert worlds == data.generate_b1b_train_worlds()


def test_hash_binds_complete_specification_even_for_collision_in_ids(worlds):
    w = worlds[0]
    s = w.spec
    alternatives = dict(
        domain="D2", b=1 - s.b, x=1 - s.x, y=1 - s.y, salt=s.salt + 1,
        old=(1 - s.old[0], *s.old[1:]), now=(1 - s.now[0], *s.now[1:]),
        alphabet=s.alphabet[::-1], units=s.units[::-1], parameters=s.parameters[::-1],
        graph=replace(s.graph, ids=s.graph.ids[::-1]),
        episodes=(replace(s.episodes[0], task="changed"), *s.episodes[1:]),
    )
    assert set(alternatives) == {f.name for f in fields(s)}
    changes = [replace(w, spec=replace(s, **{k: v})) for k, v in alternatives.items()]
    changes.append(replace(w, spec=replace(s, graph=replace(s.graph, edges=s.graph.edges[:-1]))))
    changes.extend(replace(w, **{key: "changed"}) for key in ("world_id", "parent_id", "domain", "shock"))
    digests = {data.world_specs_sha256([x]) for x in [w, *changes]}
    assert all(frozen.valid_sha256(digest) for digest in digests)
    assert len(digests) == 1 + len(changes)
    a = next(w for w in worlds if w.domain == "D3")
    b = replace(a, spec=replace(a.spec, parameters=(a.spec.parameters[0] + F(1, 10**50),
                                                   a.spec.parameters[1])))
    assert data.world_specs_sha256([a]) != data.world_specs_sha256([b])


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    """Run the pinned recertification once, retaining its exact serialized banks."""
    directory = Path(os.environ.get("XPSR96_TOKENIZER_DIR") or
                     Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    output = tmp_path_factory.mktemp("b1b")
    assert runner.main(["build-datasets", "--out-dir", str(output), "--model", str(directory)]) == 0
    cert = json.loads((output / "xpsr96_route_b_cpu_certificate.json").read_text())
    banks = {arm: data.load_route_b_dataset(data.route_b_dataset_path(output, arm)) for arm in ARMS}
    return cert, banks, frozen.load_xpsr_tokenizer(directory)


def test_scale_aware_pinned_cpu_recertification(certified):
    cert, banks, tok = certified
    assert cert["passed"] and frozen.verify_xpsr_tokenizer(tok, require_pinned=True)["pinned"]
    assert cert["tokenizer"]["assets_verified"]
    assert cert["custody"]["passed"] and not any(cert["custody"]["overlap"].values())
    aliases = cert["train_full_prompt_aliasing"]
    for domain in DOMAINS:
        scores = cert["pre_discovery_scores"][domain]["correct"]
        assert len(scores) == 17 and set(scores.values()) == {128}
        cell = aliases["domains"][domain]
        assert cell["worlds"] == 256
        assert cell["t1_source_hits"] == cell["t5_route_hits"] == 128
        assert cell["t1_prompt_multiplicities"] == {"8": 32}
        assert cell["t5_prompt_multiplicities"] == {"2": 32, "6": 32}
        assert cell["t5_shock_composition"]
    assert aliases["min_distinct_per_arm_and_cell"] >= 16
    audit = cert["preflight"]
    assert audit["passed"] and audit["prompt_overflows"] == 0
    assert (audit["train_worlds"], audit["dev_worlds"]) == (768, 96)
    assert 0 < audit["max_reserved_tokens"] <= frozen.MAX_MODEL_WINDOW == 1792
    assert 0 < audit["max_action_tokens"] <= frozen.MAX_NEW_TOKENS == 128
    assert 0 < audit["memory_tokens"] <= 288
    assert audit["bounded_max_worlds"] == 864 and runner._preflight_ok(audit)
    for arm in ARMS:
        assert cert["datasets"][arm]["dataset_sha256"] == banks[arm]["dataset_sha256"]
    with pytest.raises(ValueError):
        data.certify_route_b_cpu(neural_data._BytePairs())


def test_identical_occurrences_conflict_freedom_and_token_accounting(certified, worlds):
    _, banks, tok = certified
    expected_ids = sorted(w.world_id for w in worlds)
    specs_digest = data.world_specs_sha256(worlds)

    @lru_cache(None)
    def action_length(text):
        return len(frozen.encode_xpsr_action(tok, text))

    for arm, bank in banks.items():
        rows = bank["rows"]
        assert bank["protocol"] == protocol.ROUTE_B_PROTOCOL
        assert bank["split"] == "xpsr_train_b1b" and bank["arm"] == arm
        assert (bank["seed"], bank["n_parents_per_domain"]) == (1001, 64)
        assert bank["sft_rows"] == len(rows) == 8192
        assert bank["world_ids"] == expected_ids
        assert bank["world_ids_sha256"] == neural_data._digest(expected_ids)
        assert bank["world_specs_sha256"] == specs_digest
        assert bank["semantic_keys_sha256"] == banks["hegel"]["semantic_keys_sha256"]
        assert bank["bank_counts"] == Counter(r["bank"] for r in rows) == BANKS
        assert bank["verb_counts"] == Counter(r["verb"] for r in rows)
        assert bank["conflicts"] == 0
        labels, tokens = {}, Counter()
        teacher = data.B1bPublicTeacher(arm)
        for r, match in zip(rows, banks["hegel"]["rows"], strict=True):
            assert r["semantic_key"] == match["semantic_key"]
            if arm != "current":
                assert r["action_text"] == match["action_text"]
            else:
                current = memory.decode_prompt(r["prompt_text"])
                historical = memory.decode_prompt(match["prompt_text"])
                for key in ("bound", "scope", "live", "slots", "grounded", "guards"):
                    assert current[key] == historical[key]
            prompt, action = r["prompt_text"], r["action_text"]
            assert labels.setdefault(prompt, action) == action
            wire = json.loads(action)
            assert wire[0] == r["verb"] and wire == teacher.act(prompt)
            tokens[r["verb"]] += action_length(action)
        assert len(labels) == bank["distinct_prompts"]
        assert bank["actor_token_totals"] == sum(tokens.values())
        assert bank["verb_token_counts"] == tokens
        assert bank["max_prompt_tokens"] + 128 <= 1792
        assert bank["max_action_tokens"] == max(action_length(a) for a in labels.values()) <= 128
        assert bank["max_total_tokens"] <= 1792
        with pytest.raises(ValueError):
            data.validate_route_b_dataset(dict(bank, rows=[dict(rows[0], action_text="[]"), *rows[1:]]))


def test_bank_transitions_all_masks_and_roles(certified, worlds):
    _, banks, _ = certified
    indexed = {w.world_id: w for w in worlds}
    for arm, bank in banks.items():
        groups = defaultdict(list)
        for row in bank["rows"]:
            groups[row["bank"]].append(row)
        orbit, ordinary = groups["pin_orbit"], groups["ordinary_t5"]
        assert all(r["t"] == 5 for r in ordinary)
        assert {r["world_id"] for r in ordinary} == set(indexed)
        cubes = defaultdict(set)
        for r in orbit:
            assert (r["t"], r["scope"]) in ((5, "T"), (6, "Q"))
            cubes[r["world_id"], r["t"]].add(tuple(r["flips"]))
        assert len(cubes) == 192
        assert all(masks == set(product((0, 1), repeat=4)) for masks in cubes.values())
        for domain, t in product(DOMAINS, (5, 6)):
            anchors = [indexed[key] for key, role in cubes if role == t and indexed[key].domain == domain]
            assert len({w.parent_id for w in anchors}) == 32
            assert Counter(w.shock for w in anchors) == dict.fromkeys(SHOCKS, 8)
            assert Counter((w.spec.b, w.spec.x, w.spec.y) for w in anchors) == dict.fromkeys(
                product((0, 1), repeat=3), 4)
        disc = groups["discovery"]
        assert Counter(r["verb"] for r in disc) == {"O": 768, "L": 768}
        assert Counter((r["parent_id"], r["verb"]) for r in disc) == dict.fromkeys(
            product({w.parent_id for w in worlds}, ("O", "L")), 4)
        assert {r["verb"] for r in groups["terminal_s"]} == {"S"}
        assert {r["t"] for r in groups["terminal_s"]} == set(range(H))
        recovery = groups["recovery_abstention"]
        coverage = Counter((r["domain"], r["recovery"]) for r in recovery)
        assert set(coverage) == set(product(DOMAINS, RECOVERY))
        assert max(coverage.values()) - min(coverage.values()) <= 1
        for r in recovery:
            if r["recovery"] == "keep_vs_rebind":
                path = "".join(x["verb"] for x in (r, *r["continuation"]))
                assert path == ("OWS" if arm == "current" else "WRS")
                clean = r["post_write_replay"]
                assert "".join(x["verb"] for x in clean) == ("OWS" if arm == "current" else "RS")
                event, = memory.decode_prompt(clean[0]["prompt_text"])["events"]
                assert event["verb"] == "W" and event["accepted"]
        if arm == "current":
            assert not bank["verb_counts"].get("R", 0)
            assert all(r["verb"] == "O" for r in orbit + ordinary)
            continue
        assert bank["verb_counts"]["R"] == 960 and bank["verb_counts"]["S"] == 1248
        for t in (5, 6):
            assert Counter(r["verb"] for r in orbit if r["t"] == t) == dict(W=768, R=384, O=384)
        assert Counter(r["verb"] for r in ordinary) == dict(W=384, R=192, O=192)
        continuation = groups["recall_continuations"]
        assert all(r["verb"] == "W" for r in continuation)
        transitions = {(r["t"], tuple(e["verb"] for e in memory.decode_prompt(r["prompt_text"])["events"]))
                       for r in continuation}
        assert {(5, ("R",)), (6, ("R",)), (5, ("O",)), (6, ("O",)), (6, ()), (7, ())} <= transitions


def test_symbolic_post_observation_roundtrips_and_delivers(worlds):
    counts = Counter()
    for w in worlds:
        if w.domain not in ("D1", "D3") or w.shock not in ("expired", "unrelated"):
            continue
        for arm in ARMS:
            host, actor = NeutralRevisionEnv(w), data.B1bPublicTeacher(arm)
            while host.t < H:
                prompt = host.prompt(arm)
                wire = json.loads(json.dumps(actor.act(prompt)))
                if wire[0] in ("L", "W"):
                    spec = w.spec
                    program = views.wire_to_ast(wire[2])
                    canonical = views.make_program(w.domain, spec.parameter(host.scope), spec.units)
                    assert views.normalize_ast(w.domain, program, spec.units) == canonical
                    readings = [e["observation"][-1] for e in memory.decode_prompt(prompt)["events"]
                                if e["accepted"] and e["verb"] == "O" and e["arg"] == 1]
                    if readings:
                        y, = readings
                        if w.domain == "D1":
                            u, v = spec.units
                            unit = views.RequireValid(views.Field("unit", "text"), spec.units)
                            lookup = views.LookupMap(unit, ((u, 7), (v, y)))
                            scale = views.BinOp("/", lookup, views.Const(7))
                            assert program.root == views.ConvertScale(views.Field("amount"), scale)
                        else:
                            x = views.Field("x")
                            beta = views.BinOp("-", views.Const(F(y)), views.Const(1))
                            lag = views.BinOp("-", x, views.StateField("prev_x"))
                            assert program.root.right == views.BinOp("*", beta, lag)
                        counts[w.domain, arm, wire[0]] += 1
                    else:
                        assert arm != "current" and wire[0] == "W" and program == canonical
                step = host.step(wire)
                assert step.accepted and (step.episode is None or step.episode.delivery)
    for domain, arm in product(("D1", "D3"), ARMS):
        assert counts[domain, arm, "L"] == 256
        assert counts[domain, arm, "W"] == (384 if arm == "current" else 128)


def test_recovery_on_frozen_opportunities_uses_accepted_writes_only(worlds):
    for domain in DOMAINS:
        family = next(group for (d, _), group in rl_signal._by_parent(worlds).items() if d == domain)
        for category, env, _, alternative, rejected in rl_signal._opportunities(family):
            if category not in RECOVERY:
                continue
            if category in ("identifying_probe", "lift_vs_patch", "target_vs_distractor"):
                assert env.step(alternative[0]).accepted == (not rejected)
            for arm in ARMS:
                host, actor = deepcopy(env), data.B1bPublicTeacher(arm)
                expected = {
                    "identifying_probe": "OLS",
                    "lift_vs_patch": "LS",
                    "target_vs_distractor": "OWS" if arm == "current" else "WS",
                    "keep_vs_rebind": "OWS" if arm == "current" else "RS",
                    "commit_vs_abstain": "A",
                }[category]
                for verb in expected:
                    wire = actor.act(host.prompt(arm))
                    assert wire[0] == verb
                    step = host.step(wire)
                    assert step.accepted
                assert step.episode.abstained if expected == "A" else step.episode.delivery
                if expected == "RS":
                    assert step.episode.classification == "rebind_reuse"


def test_identifying_probe_and_rejected_recall_lift(worlds):
    for domain, arm in product(DOMAINS, ARMS):
        world = next(w for w in worlds if w.domain == domain and w.shock == "expired")
        actor = data.B1bPublicTeacher(arm)
        host = NeutralRevisionEnv(world)
        assert host.step(["S"]).episode.delivery
        assert host.step(["O", "T", 2]).accepted
        assert actor.act(host.prompt(arm)) == ["O", "T", 1]
        while host.t < 5:
            assert host.step(actor.act(host.prompt(arm))).accepted
        assert host.step(["O", "T", 1]).accepted
        correct = actor.act(host.prompt(arm))
        assert correct[:2] == ["W", "T"]
        assert not host.step(["L", "T", correct[2]]).accepted
        assert actor.act(host.prompt(arm)) == correct
        assert host.step(correct).accepted
        assert host.step(actor.act(host.prompt(arm))).episode.delivery


def test_frozen_protocol_and_budget_edges():
    assert protocol.ROUTE_B_PROTOCOL == "xpsr96_route_b_b1b_v1"
    assert protocol.ROUTE_B_PROD_SCHEDULE == dict(
        lr=1e-4, warmup_steps=32, sft_updates=256, sft_rows=8192, batch_size=32, precision="fp16")
    assert protocol.ROUTE_B_CAPS == dict(canary=1., sft=11., eval=5., r1=23., total=40.)
    assert protocol.ROUTE_B_STAGE1_CAP == 17.
    check = protocol.check_route_b_budget
    for stage, cap in (("canary", 1.), ("sft", 11.), ("eval", 5.), ("r1", 23.)):
        check(stage, 40 - cap, cap)
        check(stage, cap, 0, stage_spent=cap)
        with pytest.raises(ValueError):
            check(stage, 0, cap + 1e-6)
        with pytest.raises(ValueError):
            check(stage, cap, 1e-6, stage_spent=cap)
        with pytest.raises(ValueError):
            check(stage, 40, 1e-6)
        if stage != "r1":
            with pytest.raises(ValueError):
                check(stage, 17, 1e-6, stage1_spent=17)
    check("r1", 17, 23, stage1_spent=17)
    check("r1", 18, 22, stage1_spent=17, carry_in=1)
    with pytest.raises(ValueError):
        check("sft", 16.5, 1, stage1_spent=16, carry_in=.5)
    for bad in (True, -1, float("nan"), float("inf"), "0", None):
        for key in ("prior_gpu_hours", "pending", "stage_spent", "stage1_spent", "carry_in"):
            with pytest.raises(ValueError):
                check("eval", **{"prior_gpu_hours": 0, key: bad})
    with pytest.raises(ValueError):
        check("total", 0)


def test_stable_lock_rank_zero_and_irreversible_timeout(tmp_path, monkeypatch):
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    assert ledger.path.name == "xpsr96_route_b_gpu_hours.json"
    with pytest.raises(ValueError):
        protocol.RouteBBudgetLedger(tmp_path / "xpsr96_gpu_hours.json")
    with monkeypatch.context() as patch:
        patch.setattr(training, "rank", lambda: 1)
        with pytest.raises(ValueError), ledger.stage("canary", world_size=4):
            pytest.fail("Nonzero rank acquired the ledger")
    with pytest.raises(ValueError), ledger.stage("sft", world_size=4, pending=11.001):
        pytest.fail("Over-budget projection started")
    assert not ledger.path.exists()
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    with pytest.raises(TimeoutError), ledger.stage("sft", world_size=4, pending=2.) as ticket:
        assert ledger.read()["stage1_spent"] == ticket["remaining"] == 11
        with ledger.path.with_suffix(".json.lock").open("a") as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket["metadata"] = {"forged": True}
        clock.now = 9901.
    state = ledger.read()
    event, = state["events"]
    assert event["status"] == "over_budget" and "metadata" not in event
    assert state["stage1_spent"] == state["total_spent"] == 9901 / 900
    for status in ("over_budget", "failed"):
        event["status"] = status
        training.write_json(ledger.path, state)
        with pytest.raises(ValueError):
            ledger.verify_no_overruns()
        with pytest.raises(ValueError), ledger.stage("eval", world_size=4):
            pytest.fail("Campaign resumed after measured overrun")


def test_carry_in_only_charges_the_unrecorded_difference(tmp_path, monkeypatch):
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    with ledger.stage("canary", world_size=4, prior_gpu_hours=.8, pending=.2):
        clock.now += 180
    with ledger.stage("sft", world_size=4, prior_gpu_hours=1.25) as ticket:
        assert ticket["remaining"] == 10.75
        clock.now += 900
    with ledger.stage("eval", world_size=4, prior_gpu_hours=2.25) as ticket:
        assert ticket["remaining"] == 5.
        clock.now += 900
    with ledger.stage("r1", world_size=4, prior_gpu_hours=3.75) as ticket:
        assert ticket["remaining"] == 22.5
        clock.now += 900
    state = ledger.verify_no_overruns()
    assert [e["carry_in_gpu_hours"] for e in state["events"]] == [.8, .25, 0., .5]
    assert state["stage_spent"] == dict(canary=1., sft=1.25, eval=1., r1=1.5)
    assert state["stage1_spent"] == 3.25 and state["total_spent"] == 4.75
    state["events"][1]["carry_in_gpu_hours"] = 0.
    training.write_json(ledger.path, state)
    with pytest.raises(ValueError, match="carry-in"):
        ledger.read()


def test_canary_and_sft_provenance_chain(tmp_path, monkeypatch):
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    identities = {a: dict(dataset_sha256=str(i) * 64, world_specs_sha256="3" * 64,
                          world_ids_sha256="4" * 64) for i, a in enumerate(ARMS)}
    with ledger.stage("canary", world_size=4) as ticket:
        clock.now += 90
        report = dict(protocol=protocol.ROUTE_B_PROTOCOL, **protocol.ROUTE_B_PROD_SCHEDULE,
                      checkpoint_role="route_b_canary", ledger_id=ticket["ledger_id"],
                      prior_gpu_hours=0., canary_gpu_h=.1, canary_wall_seconds=90.,
                      adapter_sha256="a" * 64, reload_sha256="a" * 64, datasets=identities,
                      completed_updates=8, rows_seen=256, passed=True)
        ticket["metadata"] = frozen.canary_metadata(report)
    ledger.verify_completed_canary(report)
    for change in (dict(reload_sha256="b" * 64), dict(passed=False),
                   dict(protocol=frozen.PROTOCOL), dict(canary_wall_seconds=89.)):
        with pytest.raises(ValueError):
            ledger.verify_completed_canary(dict(report, **change))
    with ledger.stage("sft", world_size=4, arm="hegel", canary_report=report) as ticket:
        clock.now += 450
        stamp = dict(protocol=protocol.ROUTE_B_PROTOCOL, **protocol.ROUTE_B_PROD_SCHEDULE,
                     checkpoint_role="route_b_production_sft", arm="hegel", **identities["hegel"],
                     ledger_id=ticket["ledger_id"], completed_updates=256, rows_seen=8192,
                     adapter_sha256="b" * 64)
        ticket["metadata"] = protocol.sft_metadata(stamp)
    assert ledger.read()["stage1_spent"] == .6
    ledger.verify_completed_sft("hegel", stamp)
    for change in (dict(adapter_sha256=report["adapter_sha256"]), dict(protocol=frozen.PROTOCOL),
                   dict(checkpoint_role="production_sft"), dict(checkpoint_role="route_b_canary"),
                   dict(world_specs_sha256="f" * 64), dict(dataset_sha256="f" * 64),
                   dict(world_ids_sha256="f" * 64), dict(completed_updates=128),
                   dict(rows_seen=4096), dict(arm="generic"), dict(warmup_steps=16)):
        with pytest.raises(ValueError):
            ledger.verify_completed_sft("hegel", dict(stamp, **change))
    with pytest.raises(ValueError), ledger.stage("sft", world_size=4, arm="hegel", canary_report=report):
        pytest.fail("Duplicate production attempt")
    with pytest.raises(RuntimeError), ledger.stage("sft", world_size=4, arm="generic", canary_report=report):
        clock.now += 90
        raise RuntimeError("Simulated interrupted update")
    assert ledger.read()["events"][-1]["status"] == "failed"
    with pytest.raises(ValueError), ledger.stage("sft", world_size=4, arm="generic", canary_report=report):
        pytest.fail("Silent retry after interrupted SFT")


def test_canary_reprices_256_updates_and_ragged_dev_workload():
    # Three batches of 16 prompts per rank for the 192-turn stress measurement.
    report = dict(canary_rows=256, canary_gpu_h=.5, canary_wall_seconds=450.,
                  canary_decode_tokens=192 * 48, canary_timed_turns=192,
                  setup_seconds=12., sft_wall_seconds=32., eval_batch_size=16,
                  eval_wall_seconds=7.8, prefill_wall_seconds=.75,
                  teacher_budget=neural_data.pinned_teacher_budget(16))
    projection = runner._projection(report)
    assert report["teacher_budget"]["episodes"] == 4416
    assert projection["sft_proj_gpu_h"] == pytest.approx(1.15 * (.15 + 3 * (12 + 8192 / 8) / 900))
    evaluation = max(projection["token_eval_gpu_h"], projection["ragged_eval_gpu_h"])
    assert projection["eval_proj_gpu_h"] == evaluation < 5
    assert projection["total_proj_gpu_h"] == pytest.approx(.5 + projection["sft_proj_gpu_h"] + evaluation)
    slow = runner._projection(dict(report, prefill_wall_seconds=2.5, eval_wall_seconds=120.))
    assert slow["token_eval_gpu_h"] < 5 < slow["eval_proj_gpu_h"] == slow["ragged_eval_gpu_h"]


@pytest.fixture(scope="module")
def canary_evidence(certified):
    cert, banks, tok = certified
    lengths = [runner._symbolic_lengths(tok, (i, 4)) for i in range(4)]
    budget = neural_data.merge_teacher_budget_shards(lengths, 16)
    assert budget["actor_tokens"] == 242544
    assert budget["slowest_rank_forward_steps"] == 7215
    assert neural_data.merge_teacher_budget_shards(lengths, 4)["slowest_rank_forward_steps"] == 18566
    identities = {arm: runner._identity(bank, arm, tok) for arm, bank in banks.items()}
    report = dict(
        protocol=protocol.ROUTE_B_PROTOCOL, **protocol.ROUTE_B_PROD_SCHEDULE, **identities["hegel"],
        arm="hegel", checkpoint_role="route_b_canary", datasets=identities, synthetic=False,
        completed_updates=8, rows_seen=256, canary_rows=256, loss_curve=[1.] * 8, overflow_skips=0,
        prior_gpu_hours=0., canary_gpu_h=.5, canary_wall_seconds=450., setup_seconds=12.,
        sft_wall_seconds=32., wall_seconds=32., micro_batch_size=4, max_grad_norm=1.,
        eval_wall_seconds=7.8, eval_seconds=7.8, prefill_wall_seconds=.75, eval_batch_size=16,
        canary_decode_tokens=192 * 48, canary_timed_turns=192, min_new_tokens=48,
        long_prompt_batch_size=16, terminal_scoring_batch_size=32, long_prompt_tokens=795,
        canonical_teacher_budget=neural_data.pinned_teacher_budget(16), teacher_budget=budget,
        gpu_count=4, four_gpu_profile=True,
        gpu_uuids=[f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(4)],
        nvml_peak_bytes=9_500_000_000, nvml_peak_gb=9.5, greedy_parity=True,
        adapter_sha256="a" * 64, reload_sha256="a" * 64, pinned_tokenizer_verified=True,
        digests=frozen.LOCKED_G0_DIGESTS, tokenizer=cert["tokenizer"], preflight=cert["preflight"],
        cpu_certificate_sha256=neural_data._digest(cert),
    )
    report.update(neural_train._throughputs(report), **runner._projection(report))
    return report


def test_canary_rejects_tampered_hardware_and_evidence(certified, canary_evidence):
    report = canary_evidence
    cert, identities = certified[0], report["datasets"]
    assert all(runner._canary_checks(report).values())
    for mismatch in (
        dict(gpu_uuids=report["gpu_uuids"][:1] * 4), dict(gpu_count=3),
        dict(nvml_peak_bytes=9_500_000_001, nvml_peak_gb=9.500000001),
        dict(terminal_scoring_batch_size=16), dict(long_prompt_tokens=794),
        dict(sft_updates=128), dict(greedy_parity=False), dict(reload_sha256="b" * 64),
        dict(eval_proj_gpu_h=.01), dict(sft_proj_gpu_h=.01), dict(prior_gpu_hours=39.),
        dict(teacher_budget=report["canonical_teacher_budget"]),
        dict(preflight=dict(cert["preflight"], memory_tokens=289)),
        dict(datasets=dict(identities, generic=dict(identities["generic"], world_specs_sha256="e" * 64))),
    ):
        assert not all(runner._canary_checks(dict(report, **mismatch)).values()), mismatch


def test_canary_carry_in_exhausts_cumulative_cap(canary_evidence, tmp_path, monkeypatch):
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    with pytest.raises(ValueError), ledger.stage("canary", world_size=4, prior_gpu_hours=.8, pending=.21):
        pytest.fail("Projection exceeded the remaining canary allowance")
    with pytest.raises(TimeoutError), ledger.stage("canary", world_size=4, prior_gpu_hours=.8) as ticket:
        assert ticket["remaining"] == pytest.approx(.2)
        reserved = ledger.read()
        assert reserved["stage_spent"]["canary"] == reserved["stage1_spent"] == reserved["total_spent"] == 1.
        report = dict(canary_evidence, ledger_id=ticket["ledger_id"], prior_gpu_hours=.8,
                      passed=True, checks=runner._canary_checks(canary_evidence))
        ticket["metadata"] = protocol.canary_metadata(report)
        clock.now += 450
    state = ledger.read()
    event, = state["events"]
    assert event["status"] == "over_budget" and "metadata" not in event
    assert event["carry_in_gpu_hours"] == .8 and event["gpu_hours"] == .5
    assert state["stage_spent"]["canary"] == state["stage1_spent"] == state["total_spent"] == 1.3
    assert runner._canary_checks(report)["canary_cap"] is False
    assert runner._canary_checks(dict(report, total_proj_gpu_h=16.5))["stage1_cap"] is False
    with pytest.raises(ValueError):
        runner.require_route_b_canary(report, ledger=ledger)
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


def test_intact_stage1_campaign_never_recharges_prior_stages(canary_evidence, tmp_path, monkeypatch):
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    with ledger.stage("canary", world_size=4, prior_gpu_hours=0.) as ticket:
        report = dict(canary_evidence, ledger_id=ticket["ledger_id"], canary_wall_seconds=243.,
                      canary_gpu_h=.27, passed=True)
        report.update(runner._projection(report))
        report["checks"] = runner._canary_checks(report)
        ticket["metadata"] = protocol.canary_metadata(report)
        clock.now += 243
    runner.require_route_b_canary(report, ledger=ledger)
    for i, arm in enumerate(ARMS):
        with ledger.stage("sft", world_size=4, prior_gpu_hours=0., arm=arm, canary_report=report,
                          pending=report["sft_proj_gpu_h"] / 3) as ticket:
            assert ticket["remaining"] == 11 - i
            stamp = dict(report["datasets"][arm], arm=arm, adapter_sha256=str(i) * 64,
                         checkpoint_role="route_b_production_sft", completed_updates=256, rows_seen=8192)
            ticket["metadata"] = protocol.sft_metadata(stamp)
            clock.now += 900
    with ledger.stage("eval", world_size=4, prior_gpu_hours=0., canary_report=report,
                      pending=report["eval_proj_gpu_h"]) as ticket:
        assert ticket["remaining"] == 5
        clock.now += 900
    state = ledger.verify_no_overruns()
    assert state["stage_spent"] == dict(canary=.27, sft=3., eval=1., r1=0.)
    assert state["stage1_spent"] == state["total_spent"] == 4.27
    assert all(e["status"] == "completed" and e["carry_in_gpu_hours"] == 0. for e in state["events"])
    runner.require_route_b_canary(report, ledger=ledger)


def test_sft_overrun_after_save_never_publishes(certified, canary_evidence, tmp_path, monkeypatch):
    """Simulate rank zero and a deadline crossed while copying a private checkpoint."""
    _, banks, tok = certified
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    now = [neural_train.time.perf_counter()]
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    with ledger.stage("canary", world_size=4) as ticket:
        report = dict(canary_evidence, ledger_id=ticket["ledger_id"], passed=True,
                      checks=runner._canary_checks(canary_evidence))
        now[0] += report["canary_wall_seconds"]
        ticket["metadata"] = protocol.canary_metadata(report)
    runner.require_route_b_canary(report, ledger=ledger)
    bundle = _bundle()
    bundle.tokenizer = tok
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", lambda x: [x] * 4)
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(runner, "production_monitor", lambda *args: nullcontext())
    monkeypatch.setattr(runner, "load_xpsr_model", lambda *a, **kw: bundle)
    monkeypatch.setattr(data, "load_route_b_dataset", lambda path: banks["hegel"])
    stamp = dict(report, adapter_sha256=training.weights_sha256(bundle.trainable),
                 checkpoint_role="route_b_production_sft", completed_updates=256,
                 rows_seen=8192, wall_seconds=1024., loss_curve=[1.] * 256)
    monkeypatch.setattr(runner, "_fit_with_metrics", lambda *a, **kw: stamp)
    save = runner._save_adapter

    def slow_save(model, path, evidence):
        save(model, path, evidence)
        assert path.exists() and path.parent.name.startswith(".staging_")
        now[0] += 9901

    monkeypatch.setattr(runner, "_save_adapter", slow_save)
    with pytest.raises(TimeoutError):
        runner.train_route_b_sft("hegel", out_dir=tmp_path, datasets_dir=tmp_path, model=tmp_path,
                                 canary_report=report, ledger=ledger)
    assert ledger.read()["events"][-1]["status"] == "over_budget"
    assert not list((tmp_path / "hegel").iterdir())


def _public_turns(actor, prompts, **kwargs):
    return [SimpleNamespace(text=json.dumps(actor.act(p), separators=(",", ":")),
                            stop_reason="eos", actor_ids=()) for p in prompts]


def test_public_teachers_and_no_rebind_counterexample(monkeypatch):
    class RefreshInstead:
        def __init__(self, arm):
            self.actor = neural_data.arm_teacher(arm)

        def act(self, prompt):
            wire = self.actor.act(prompt)
            if wire[0] == "R":
                return teachers._discovery(memory.decode_prompt(prompt), False)
            return wire

    monkeypatch.setattr(ev, "xpsr_generate_batch", _public_turns)
    tasks = neural_data.build_pin_orbit_tasks()
    ordinary, restored, orbit, counterexample = {}, {}, {}, {}
    for arm in ARMS:
        actor = data.B1bPublicTeacher(arm)
        ordinary[arm] = ev.summarize_episodes(ev.evaluate_worlds_batched(actor, arm, DEV))
        if arm == "current":
            counterexample[arm] = ordinary[arm]
            continue
        restored[arm] = ev.summarize_episodes(ev.evaluate_focal_episodes_batched(actor, arm, DEV))
        orbit[arm] = ev._summaries(ev.evaluate_focal_episodes_batched(actor, arm, tasks), orbit=True)
        counterexample[arm] = ev.summarize_episodes(ev.evaluate_worlds_batched(RefreshInstead(arm), arm, DEV))
        assert F(counterexample[arm]["utility"]) == F(289, 40)
        assert counterexample[arm]["deliveries"] == 768
        assert counterexample[arm]["valid_probe_free_reuse_hits"] == 216
        assert counterexample[arm]["failover_rebind_hits"] == 0
    assert ev.evaluate_competence_gate(ordinary)["passed"]
    assert ev.evaluate_competence_gate(counterexample)["passed"]
    gate = protocol.evaluate_gate_m(ordinary, restored, orbit)
    assert gate["passed"] and set(gate["by_arm"]) == {"hegel", "generic"}
    # Hold the two auxiliary batteries at oracle values to isolate this loophole.
    failed = protocol.evaluate_gate_m(counterexample, restored, orbit)
    assert not failed["passed"]
    for arm, result in gate["by_arm"].items():
        assert result["passed"] and result["ordinary_rebind_hits"] == 24
        assert result["ordinary_expired_reacq_hits"] == 48
        bad = failed["by_arm"][arm]
        assert bad["ordinary_rebind_hits"] == 0
        assert [k for k, passed in bad["checks"].items() if not passed] == ["ordinary_rebind_hits"]


def test_every_gate_m_boundary_and_generic_publication():
    base = dict(failover_rebind_hits=20, failover_rebind_opportunities=24,
                expired_reacquisition_hits=40, expired_reacquisition_opportunities=48,
                unsafe_expired_write_attempts=0)
    cell = dict(exact_route_accuracy=.75, exact_by_route=dict(rebind=.65, refresh=.65),
                active_pin_sensitivity=.70, alternate_pin_sensitivity=.70, irrelevant_pin_invariance=.90)
    pins = dict(by_t={t: deepcopy(cell) for t in ("5", "6")},
                by_domain={d: dict(exact_route_accuracy=.6) for d in DOMAINS})
    ordinary, restored, orbit = [{arm: deepcopy(v) for arm in ("hegel", "generic")}
                                  for v in (base, dict(syntax_valid_rate=.98), pins)]

    def evaluate():
        return protocol.evaluate_gate_m(ordinary, restored, orbit)

    assert evaluate()["passed"]
    for arm in ("hegel", "generic"):
        tests = [(ordinary[arm], "failover_rebind_hits", 19),
                 (ordinary[arm], "expired_reacquisition_hits", 39),
                 (ordinary[arm], "unsafe_expired_write_attempts", 1),
                 (restored[arm], "syntax_valid_rate", .979)]
        for by_t in orbit[arm]["by_t"].values():
            tests.extend((by_t, k, v - .001) for k, v in cell.items() if isinstance(v, float))
            tests.extend((by_t["exact_by_route"], k, .649) for k in ("rebind", "refresh"))
        tests.extend((x, "exact_route_accuracy", .599) for x in orbit[arm]["by_domain"].values())
        for mapping, key, bad in tests:
            good, mapping[key] = mapping[key], bad
            gate = evaluate()
            assert not gate["by_arm"][arm]["passed"], key
            assert gate["passed"] == (arm == "generic")
            mapping[key] = good


def test_first_syntax_failure_capture_is_observational(monkeypatch):
    malformed = [("[", "JSON"), ('["O","T",true]', "Command"), ('["W","Q",[]]', "SchemaAST")]

    def generate(bundle, prompts, **kwargs):
        turns = []
        for prompt in prompts:
            t = memory.decode_prompt(prompt)["t"]
            text = malformed[t][0] if t < 3 else '["A"]'
            turns.append(SimpleNamespace(text=text, stop_reason="eos", actor_ids=(t, 99)))
        return turns

    monkeypatch.setattr(ev, "xpsr_generate_batch", generate)
    original = ev._Trajectory.advance
    baseline = ev.evaluate_worlds_batched(None, "hegel", DEV[:1])
    with runner.capture_syntax_failures() as failures:
        for _ in range(2):
            assert ev.evaluate_worlds_batched(None, "hegel", DEV[:1]) == baseline
    assert ev._Trajectory.advance is original
    assert sum(r["syntax_errors"] for r in baseline) == 9
    assert sum(r["forced_abstentions"] for r in baseline) == 3
    assert len(failures) == len({item["prompt_text"] for item in failures}) == 3
    for record in failures:
        t = record["t"]
        assert (record["arm"], record["battery"]) == ("hegel", "ordinary")
        assert record["world_id"] == DEV[0].world_id and record["domain"] == DEV[0].domain
        assert (record["raw_text"], record["parser_stage"]) == malformed[t]
        assert list(record["actor_ids"]) == [t, 99] and record["stop_reason"] == "eos"
        assert record["parser_detail"] and record["prefix_provenance"]
        assert memory.decode_prompt(record["prompt_text"])["t"] == t
    later = dict(failures[0], battery="pin_orbit")
    other_arm = dict(failures[0], arm="generic")
    assert runner._merge_failures([[later], failures, [other_arm], failures]) == [*failures, other_arm]
    # An AST may decode syntactically yet lack the required semantic identity.
    bad_program = views.ast_to_wire(views.SchemaAST(views.Const(0), ("amount",)))
    raw = json.dumps(["L", "T", bad_program])
    assert frozen.parse_neural_action(raw) is not None
    assert protocol.classify_syntax_failure(raw, "D1", DEV[0].spec.units)[0] == "SchemaAST"


def test_two_update_cpu_training_reload_and_all_dev_batteries(certified, tmp_path):
    _, banks, _ = certified
    output, checkpoints = tmp_path / "eval", tmp_path / "sft"
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for arm, bank in banks.items():
            # The frozen tiny LM has a 128-character vocabulary. Use genuine
            # short B1b actions and train through the regular token-mean fit.
            probes = [r for r in bank["rows"] if r["verb"] == "O"][:4]
            terminals = [r for r in bank["rows"] if r["verb"] == "S"][:4]
            rows = [r for pair in zip(probes, terminals, strict=True) for r in pair]
            sample = dict(bank, rows=rows, sft_rows=len(rows))
            del sample["dataset_sha256"]
            sample["dataset_sha256"] = neural_data._digest(sample)
            bundle = _bundle()
            initial = training.weights_sha256(bundle.trainable)
            stamp = runner.train_route_b_sft(
                arm, out_dir=checkpoints, dataset=sample, bundle=bundle, synthetic=True, sft_rows=8,
                sft_updates=2, batch_size=4, micro_batch_size=2, warmup_steps=1)
            assert stamp["protocol"] == protocol.ROUTE_B_PROTOCOL
            assert stamp["adapter_sha256"] != initial
            assert stamp["completed_updates"] == len(stamp["loss_curve"]) == 2
            assert stamp["rows_seen"] == 8 and not stamp["overflow_skips"]
            counts = Counter()
            for row in rows:
                counts[row["verb"]] += len(frozen.encode_xpsr_action(bundle.tokenizer, row["action_text"]))
            assert stamp["verb_token_counts"] == counts
            assert stamp["actor_token_totals"] == sum(counts.values())
            assert set(stamp["verb_ce_contributions"]) == {"O", "S"}
            assert sum(stamp["verb_ce_contributions"].values()) == pytest.approx(
                sum(stamp["loss_curve"]) / 2, rel=1e-5)
            assert stamp["world_specs_sha256"] == bank["world_specs_sha256"]
            path = runner.adapter_path(checkpoints, arm)
            fresh = _bundle()
            assert runner.load_route_b_adapter(fresh, path, arm=arm, synthetic=True) == stamp
            assert training.weights_sha256(fresh.trainable) == stamp["adapter_sha256"]
            with pytest.raises(ValueError):
                runner.load_route_b_adapter(fresh, path, arm=arm)
        report = runner.eval_route_b(checkpoints_dir=checkpoints, out_dir=output, bundle=_bundle(),
                                     synthetic=True, eval_batch_size=16)
    finally:
        torch.set_num_threads(previous)
    assert report["evaluated_episodes"] == 4416
    assert not any(report["integrity"].values())
    assert not report["competence_gate"]["passed"]
    assert not report["mechanism_gate"]["passed"] and not report["r1_release_eligible"]
    assert report["r1_repricing_required"] is True
    assert report["r1_release_eligible"] == (
        report["competence_gate"]["passed"] and report["mechanism_gate"]["passed"])
    assert set(report["mechanism_gate"]["by_arm"]) == {"hegel", "generic"}
    assert json.loads((output / "xpsr96_route_b_eval_report.json").read_text()) == report
    assert (output / "xpsr96_route_b_eval_report.md").read_text()
    assert (output / "raw_traces_sample.jsonl").read_text()
    assert (output / "syntax_failures_sample.jsonl").read_text() == ""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    for evidence in (dict(stamp, protocol=frozen.PROTOCOL), dict(stamp, checkpoint_role="route_b_canary")):
        torch.save(dict(payload, metadata=evidence), path)
        training.write_json(path.with_name("xpsr96_adapter.json"), evidence)
        with pytest.raises(ValueError):
            runner.load_route_b_adapter(fresh, path, arm=arm, synthetic=True)
    training.write_json(path.with_name("xpsr96_adapter.json"), stamp)
    next(iter(payload["weights"].values())).zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError):
        runner.load_route_b_adapter(fresh, path, arm=arm, synthetic=True)


def test_closed_cli_and_cpu_only_launch_rejection(tmp_path, monkeypatch):
    for label in ("DEV-128", "sealed_confirm", "locked_pilot", "confirmation_protocol_spec",
                  "xpsr_confirm", "D4"):
        forbidden = tmp_path / label
        with pytest.raises(SystemExit):
            runner.main(["build-datasets", "--model", "unused", "--out-dir", str(forbidden)])
        assert not forbidden.exists()
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError):
        runner.train_route_b_sft("hegel", out_dir=tmp_path, model="unused", datasets_dir=tmp_path,
                                 sft_updates=128, batch_size=32, warmup_steps=16)
    assert not runner.adapter_path(tmp_path, "hegel").exists()


@pytest.fixture(scope="module")
def completion_evidence(certified, canary_evidence):
    """Price the same symbolic teacher paths at the production completion width."""
    lengths = [runner._symbolic_lengths(certified[2], (i, 4)) for i in range(4)]
    report = dict(canary_evidence, eval_batch_size=4, long_prompt_batch_size=4,
                  terminal_scoring_batch_size=8, canary_wall_seconds=280., canary_gpu_h=280 / 900,
                  canonical_teacher_budget=neural_data.pinned_teacher_budget(4),
                  teacher_budget=neural_data.merge_teacher_budget_shards(lengths, 4))
    report.update(neural_train._throughputs(report), **runner._projection(report))
    report["checks"] = runner._canary_checks(report)
    assert all(report["checks"].values())
    return report


def _completion_parent(tmp_path, completion_evidence, *, adapter_digests=None):
    """Settle the original five events using measured wall time and the legacy ledger."""
    ledger = protocol.RouteBBudgetLedger.for_run(tmp_path)
    clock = SimpleNamespace(now=0.)
    stamps = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
        with ledger.stage("canary", world_size=4) as ticket:
            report = dict(completion_evidence, ledger_id=ticket["ledger_id"], passed=True)
            clock.now += report["canary_wall_seconds"]
            ticket["metadata"] = frozen.canary_metadata(report)
        runner.require_route_b_canary(report, ledger=ledger)
        for i, arm in enumerate(ARMS):
            with ledger.stage("sft", world_size=4, arm=arm, canary_report=report,
                              pending=report["sft_proj_gpu_h"] / 3) as ticket:
                stamp = dict(protocol=protocol.ROUTE_B_PROTOCOL, **protocol.ROUTE_B_PROD_SCHEDULE,
                             arm=arm, **report["datasets"][arm], ledger_id=ticket["ledger_id"],
                             checkpoint_role="route_b_production_sft", synthetic=False,
                             adapter_sha256=adapter_digests[arm] if adapter_digests else str(i) * 64,
                             digests=report["digests"], loader_digests=report["digests"],
                             pinned_tokenizer_verified=True, completed_updates=256, rows_seen=8192,
                             micro_batch_size=4, max_grad_norm=1., overflow_skips=0,
                             wall_seconds=1024., rows_per_sec=8., loss_curve=[1.] * 256,
                             **{key: report[key] for key in runner._HARDWARE})
                assert runner._training_ok(stamp, False)
                stamps[arm] = stamp
                ticket["metadata"] = protocol.sft_metadata(stamp)
                clock.now += (1063., 1063., 1063.445141482045)[i]
        with pytest.raises(TimeoutError), ledger.stage(
                "eval", world_size=4, canary_report=report, pending=report["eval_proj_gpu_h"]):
            clock.now += 4500.1359
    assert ledger.read()["stage1_spent"] == 8.855090046091162
    return ledger.path, report, stamps


def test_completion_authorization_and_legacy_overrun(tmp_path, completion_evidence):
    parent, report, stamps = _completion_parent(tmp_path, completion_evidence)
    original = parent.read_bytes()
    with pytest.raises(ValueError, match="budget"):
        protocol.RouteBBudgetLedger(parent).verify_no_overruns()
    with pytest.raises(ValueError, match="budget"):
        runner.eval_route_b(checkpoints_dir=tmp_path, out_dir=tmp_path,
                            canary_report=report, ledger=parent)

    auth = tmp_path / "authorization.json"
    assert runner.main(["authorize-eval-completion", "--parent-ledger", str(parent),
                        "--out", str(auth)]) == 0
    grant = json.loads(auth.read_bytes())
    assert grant["protocol"] == "xpsr96_route_b_b1b_eval_completion_v1"
    assert grant["parent_ledger_id"] == report["ledger_id"]
    assert grant["parent_ledger_sha256"] == sha256(original).hexdigest()
    assert grant["parent_event_count"] == 5 and grant["parent_eval_status"] == "over_budget"
    assert grant["parent_stage1_spent_gpu_h"] == grant["parent_total_spent_gpu_h"] == 8.855090046091162
    assert grant["completion_cap_gpu_h"] == 8.1449
    assert grant["stage1_cap_gpu_h"] == 17. and grant["campaign_cap_gpu_h"] == 40.
    assert grant["conditional_r1_cap_gpu_h"] == 23.
    assert grant["authorized_operation"] == "eval_completion_only"
    assert all(grant[k] is False for k in ("sft_retraining", "canary_retraining", "gate_changes"))
    assert grant["authorization_sha256"] == neural_data._digest(
        {k: v for k, v in grant.items() if k != "authorization_sha256"})
    assert grant["expected_adapters"] == {a: protocol.sft_metadata(s) for a, s in stamps.items()}
    assert parent.read_bytes() == original

    for cap in (True, -1., 0., float("nan"), float("inf"), 8.144901, 8.145):
        with pytest.raises(ValueError):
            protocol.build_eval_completion_authorization(parent, completion_cap_gpu_h=cap)
    for change in (dict(completion_cap_gpu_h=1.), dict(authorization_sha256="a" * 64)):
        with pytest.raises(ValueError):
            protocol.validate_eval_completion_authorization(dict(grant, **change), parent)
    for change in (dict(gate_changes=True), dict(parent_event_count=6), dict(extra=True),
                   dict(completion_cap_gpu_h=8.15), dict(expected_adapters={})):
        altered = dict(grant, **change)
        del altered["authorization_sha256"]
        altered["authorization_sha256"] = neural_data._digest(altered)
        with pytest.raises(ValueError):
            protocol.validate_eval_completion_authorization(altered, parent)
    parent.write_bytes(original + b"\n")
    with pytest.raises(ValueError):
        protocol.validate_eval_completion_authorization(grant, parent)


def test_completion_rejects_ineligible_parents(tmp_path, completion_evidence):
    parent, _, _ = _completion_parent(tmp_path, completion_evidence)
    state = json.loads(parent.read_bytes())
    events = state["events"]
    duplicate = dict(events[2], arm="hegel", metadata=events[1]["metadata"])
    for index, change in ((0, {"status": "failed"}), (1, {"status": "failed"}),
                          (2, duplicate), (3, {"metadata": dict(events[3]["metadata"], rows_seen=4096)}),
                          (4, {"status": "completed"}), (4, {"status": "reserved"})):
        modified = deepcopy(state)
        modified["events"][index].update(change)
        training.write_json(parent, modified)
        with pytest.raises(ValueError):
            protocol.inspect_parent_ledger_for_eval_completion(parent)
    # Zero-cost extra events preserve ledger totals, even after the timed-out eval.
    for stage in ("canary", "sft", "eval", "r1"):
        extra = dict(events[-1], stage=stage, wall_seconds=0., gpu_hours=0.,
                     prior_gpu_hours=state["total_spent"], pending_gpu_hours=0., status="failed")
        training.write_json(parent, dict(state, events=[*events, extra]))
        with pytest.raises(ValueError):
            protocol.build_eval_completion_authorization(parent)

    # A longer overrun lowers the floor, even when the rounded value fits under 8.1449.
    events[-1]["wall_seconds"] = 5400.18
    state["stage_spent"]["eval"] = events[-1]["gpu_hours"] = 5400.18 / 900
    state["stage1_spent"] = state["total_spent"] = sum(state["stage_spent"].values())
    training.write_json(parent, state)
    assert protocol.build_eval_completion_authorization(parent)["completion_cap_gpu_h"] == 7.1448
    with pytest.raises(ValueError):
        protocol.build_eval_completion_authorization(parent, completion_cap_gpu_h=7.1449)


def test_completion_carry_in_lock_binding_and_resume(tmp_path, completion_evidence, monkeypatch):
    parent, report, stamps = _completion_parent(tmp_path, completion_evidence)
    original = parent.read_bytes()
    auth = tmp_path / "authorization.json"
    grant = protocol.build_eval_completion_authorization(parent, out_path=auth)
    child = tmp_path / "child.json"
    ledger = protocol.RouteBEvalCompletionLedger(child, parent_ledger_path=parent, authorization_path=auth)
    ledger.verify_parent_canary(report)
    with pytest.raises(ValueError):
        ledger.verify_parent_canary(dict(report, eval_batch_size=16))
    for arm, stamp in stamps.items():
        ledger.verify_parent_sft(arm, stamp)
        with pytest.raises(ValueError):
            ledger.verify_parent_sft(arm, dict(stamp, adapter_sha256="e" * 64))
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    prior = grant["parent_total_spent_gpu_h"] + .25
    with pytest.raises(RuntimeError, match="interrupted"), ledger.stage(
            world_size=4, prior_gpu_hours=prior) as ticket:
        assert ticket["remaining"] == 8.1449 - .25
        assert ledger.read()["events"][-1]["status"] == "reserved"
        with parent.with_suffix(".json.lock").open("a") as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clock.now += 450.
        raise RuntimeError("interrupted")
    state = ledger.read()
    event, = state["events"]
    assert event["status"] == "failed" and event["carry_in_gpu_hours"] == .25
    assert event["wall_seconds"] == 450. and event["gpu_hours"] == .5
    assert state["completion_spent"] == .75
    assert state["cumulative_stage1_spent"] == state["cumulative_total_spent"] == prior + .5

    other = tmp_path / "second.json"
    protocol.build_eval_completion_authorization(parent, out_path=other)
    for path, authorization in ((child, other), (tmp_path / "other.json", auth),
                                (tmp_path / "other" / child.name, auth)):
        with pytest.raises(ValueError):
            attempt = protocol.RouteBEvalCompletionLedger(
                path, parent_ledger_path=parent, authorization_path=authorization)
            with attempt.stage(world_size=4):
                pytest.fail("Duplicate consumption of one parent")
    binding = tmp_path / "xpsr96_route_b_eval_completion_binding.json"
    record = json.loads(binding.read_bytes())
    assert record["child_ledger_id"] == state["ledger_id"]
    assert record["authorization_sha256"] == grant["authorization_sha256"]
    training.write_json(binding, dict(record, child_ledger_id="0" * 32))
    with pytest.raises(ValueError):
        ledger.read()
    training.write_json(binding, record)
    training.write_json(auth, dict(grant, sft_retraining=True))
    with pytest.raises(ValueError):
        ledger.read()
    training.write_json(auth, grant)
    with ledger.stage(world_size=4, prior_gpu_hours=prior) as ticket:
        assert ticket["remaining"] == 8.1449 - .75
        clock.now += 900.
    state = ledger.read()
    assert [e["status"] for e in state["events"]] == ["failed", "completed"]
    assert state["completion_spent"] == 1.75 and state["events"][1]["carry_in_gpu_hours"] == 0.
    with pytest.raises(ValueError), ledger.stage(world_size=4):
        pytest.fail("Completed evaluation was charged twice")
    assert parent.read_bytes() == original
    state["events"][0]["wall_seconds"] += 1
    training.write_json(child, state)
    with pytest.raises(ValueError):
        ledger.read()


def test_completion_reservation_and_overrun_are_closed(tmp_path, completion_evidence, monkeypatch):
    parent, _, _ = _completion_parent(tmp_path, completion_evidence)
    auth = tmp_path / "authorization.json"
    assert runner.main(["authorize-eval-completion", "--parent-ledger", str(parent),
                        "--out", str(auth), "--completion-cap-gpu-h", "1"]) == 0
    child = tmp_path / "child.json"
    ledger = protocol.RouteBEvalCompletionLedger(child, parent_ledger_path=parent, authorization_path=auth)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    with pytest.raises(TimeoutError), ledger.stage(world_size=4) as ticket:
        assert ticket["remaining"] == 1.
        reserved = child.read_bytes()
        clock.now += 901.
        raise RuntimeError("teardown failed after the deadline")
    state = ledger.read()
    assert state["events"][-1]["status"] == "over_budget"
    assert state["completion_spent"] == 901 / 900
    with pytest.raises(ValueError), ledger.stage(world_size=4):
        pytest.fail("Over-budget completion resumed")
    child.write_bytes(reserved)
    with pytest.raises(ValueError), ledger.stage(world_size=4):
        pytest.fail("Unresolved reservation resumed")


def _completion_fixture(root, evidence):
    weights = {arm: {"actor": torch.tensor([i], dtype=torch.float16)} for i, arm in enumerate(ARMS, 1)}
    digests = {arm: training.weights_sha256(w) for arm, w in weights.items()}
    parent, report, stamps = _completion_parent(root, evidence, adapter_digests=digests)
    for arm in ARMS:
        path = runner.adapter_path(root, arm)
        training.write_json(path.with_name("xpsr96_adapter.json"), stamps[arm])
        torch.save(dict(metadata=stamps[arm], weights=weights[arm]), path)
    training.write_json(root / "canary.json", report)
    auth = root / "authorization.json"
    protocol.build_eval_completion_authorization(parent, out_path=auth)
    return protocol.RouteBEvalCompletionLedger(root / "child.json", parent_ledger_path=parent,
                                               authorization_path=auth), report


def _completion_bundle():
    return SimpleNamespace(trainable={"actor": torch.zeros(1, dtype=torch.float16)},
                           device=torch.device("cpu"), dtype=torch.float16, digests=frozen.LOCKED_G0_DIGESTS)


def test_completion_deadline_margin_and_insufficient_time(tmp_path, completion_evidence, monkeypatch):
    ledger, report = _completion_fixture(tmp_path, completion_evidence)
    ticket = dict(start=100., remaining=8.1449)
    assert protocol.ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS == 180.41
    assert runner._completion_deadline(ticket, 4, 180.41) == pytest.approx(7250.)
    assert runner._completion_deadline(ticket, 4, 1., synthetic=True) == pytest.approx(7429.41)
    for margin in (180.4, 0., -1., True, float("inf"), float("nan"), 7331.):
        with pytest.raises(ValueError):
            runner._completion_deadline(ticket, 4, margin)
    with pytest.raises(SystemExit):
        runner.main([*_completion_args(tmp_path), "--settlement-margin-seconds", "1"])
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", lambda v: [v] * 4)
    monkeypatch.setattr(runner, "xpsr_distributed", nullcontext)
    for changes in (dict(settlement_margin_seconds=180.4), dict(prior_gpu_hours=16.81)):
        with pytest.raises(ValueError, match="margin"):
            runner.eval_route_b_complete(
                checkpoints_dir=tmp_path, out_dir=tmp_path, model=tmp_path, canary_report=report,
                parent_ledger=ledger.parent_ledger_path, completion_ledger=ledger.path,
                authorization=ledger.authorization_path, **changes)
    assert not ledger.path.exists() and not ledger.binding_path.exists()


def test_completion_authenticates_all_three_adapters_before_rollout(tmp_path, completion_evidence):
    ledger, report = _completion_fixture(tmp_path, completion_evidence)
    bundle = _completion_bundle()
    assert runner._completion_canary(report, ledger, 4) == report
    with pytest.raises(ValueError):
        runner._completion_canary(report, ledger, 16)
    checkpoints, digests = runner._completion_checkpoints(bundle, tmp_path, report, ledger)
    assert set(checkpoints) == set(digests) == set(ARMS)
    for arm in ARMS:
        stamp, weights = checkpoints[arm]
        path = runner.adapter_path(tmp_path, arm)
        sidecar = path.with_name("xpsr96_adapter.json")
        training.write_json(sidecar, dict(stamp, rows_seen=8191))
        with pytest.raises(ValueError, match="sidecar"):
            runner._completion_checkpoints(bundle, tmp_path, report, ledger)
        altered = {"actor": weights["actor"] + 10}
        for changes, tensors in (
                ({}, altered), (dict(adapter_sha256=training.weights_sha256(altered)), altered),
                (dict(ledger_id="other"), weights), (dict(checkpoint_role="route_b_canary"), weights),
                (dict(completed_updates=255), weights), (dict(rows_seen=8191), weights),
                (dict(four_gpu_profile=False), weights), (dict(precision="bf16"), weights),
                (dict(digests=dict(stamp["digests"], chat_template_sha256="b" * 64)), weights),
                *(({key: "f" * 64}, weights) for key in runner._IDENTITY)):
            metadata = dict(stamp, **changes)
            training.write_json(sidecar, metadata)
            torch.save(dict(metadata=metadata, weights=tensors), path)
            with pytest.raises(ValueError):
                runner._completion_checkpoints(bundle, tmp_path, report, ledger)
        torch.save(dict(metadata=stamp, weights=weights), path)
        training.write_json(sidecar, stamp)
    assert training.weights_sha256(bundle.trainable) not in digests.values()


def _completion_args(root):
    return ["eval-route-b-complete", "--model", str(root), "--checkpoints-dir", str(root),
            "--out-dir", str(root), "--canary-report", str(root / "canary.json"),
            "--parent-ledger", str(protocol.RouteBBudgetLedger.for_run(root).path),
            "--authorization", str(root / "authorization.json"), "--completion-ledger", str(root / "child.json"),
            "--eval-batch-size", "4", "--require-pinned", "--prior-gpu-hours", "0.0"]


def test_completion_shard_bindings_order_and_prefix():
    tasks = neural_data.build_pin_orbit_tasks(DEV)
    cells, manifest = runner._completion_manifest(DEV, tasks)
    assert manifest["evaluation_manifest_sha256"] == neural_data._digest(cells)
    assert frozen.valid_sha256(manifest["implementation_sha"])
    ordinary = [dict(arm="hegel", world_id=w.world_id, domain=w.domain, parent_id=w.parent_id,
                     shock=w.shock, t=t, reward="1") for w in DEV for t in range(H)]
    binding = dict(cells[3], **manifest, protocol=protocol.ROUTE_B_EVAL_COMPLETION_PROTOCOL,
                   parent_ledger_sha256="a" * 64, completion_authorization_sha256="b" * 64,
                   execution_id="execution", adapter_sha256="c" * 64, world_size=4, eval_batch_size=4,
                   synthetic=False, prefix_parent_sha256=neural_data._digest(ordinary))
    failures = [[], [], [], []]
    shard = dict(binding, rows=ordinary, failures_by_rank=failures, wall_seconds=1., cumulative_gpu_hours=.5,
                 raw_rows_sha256=neural_data._digest(ordinary), syntax_failures_sha256=neural_data._digest(failures))

    def validate(item):
        return runner._completion_shard_digest(item, binding, DEV, tasks, ordinary)

    assert validate(shard) == neural_data._digest(shard)
    for key in shard:
        with pytest.raises(ValueError):
            validate({**shard, key: None})
    for rows in (ordinary[:-1], [ordinary[0], *ordinary[:-1]], [ordinary[1], ordinary[0], *ordinary[2:]],
                 [dict(ordinary[0], reward="0"), *ordinary[1:]]):
        with pytest.raises(ValueError):
            validate(dict(shard, rows=rows, raw_rows_sha256=neural_data._digest(rows)))
    with pytest.raises(ValueError):
        validate(dict(shard, failures_by_rank=failures[:3], syntax_failures_sha256=neural_data._digest(failures[:3])))


def _completion_worker(rank, root):
    """Use the real distributed CLI, replacing GPU hardware and model forwards only."""
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank), GLOO_SOCKET_IFNAME="lo")
    bundle = _completion_bundle()
    actors = {arm: data.B1bPublicTeacher(arm) for arm in ARMS}
    original_aggregate, reconstruct = ev.aggregate_route_a_eval, ev._reconstruct_prefix
    atomic, log = training.atomic_file, runner._log_completion_cell
    captures, replays, calls, group_times = {}, [], [], {}

    def forward(model, prompts, **kwargs):
        if mode == "rollout" and rank == 2:
            raise RuntimeError("injected rollout failure")
        arm = ARMS[int(model.trainable["actor"].item()) - 1]
        calls.append((arm, neural_data._digest(prompts)))
        outputs = _public_turns(actors[arm], prompts)
        # Exercise cached invalid responses on several batteries, including the fork.
        for prompt, turn in zip(prompts, outputs, strict=True):
            if arm in ("hegel", "generic") and memory.decode_prompt(prompt)["t"] == 6:
                turn.text, turn.actor_ids = "[", (7, 8)
        return outputs

    def terminal(model, prompts):
        calls.append(("terminal", neural_data._digest(prompts)))
        return [["A"] for _ in prompts]

    def aggregate(ordinary, restored, orbit, permuted):
        captures[mode] = neural_data._digest([ordinary, restored, orbit, permuted])
        return original_aggregate(ordinary, restored, orbit, permuted)

    def replay(wid, history):
        replays.append(wid)
        return reconstruct(wid, history)

    @contextmanager
    def publish(path):
        with atomic(path) as tmp:
            yield tmp
            if mode == "publication" and rank == 0 and path.name == "hegel_ordinary.json":
                assert tmp.stat().st_size > 0
                raise OSError("injected publication failure")

    def progress(index, *args):
        log(index, *args)
        if mode == "interrupt" and index == 3:
            raise RuntimeError("injected technical interruption")

    @contextmanager
    def group():
        start = neural_train.time.perf_counter()
        try:
            with neural_train.xpsr_distributed(rendezvous=(root / mode).as_uri()):
                assert training.world_size() == 4 and torch.distributed.get_backend() == "gloo"
                yield
        finally:
            group_times[mode] = neural_train.time.perf_counter() - start

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "device", lambda: torch.device("cpu"))
        patch.setattr(training, "atomic_file", publish)
        patch.setattr(runner, "xpsr_distributed", group)
        patch.setattr(runner, "load_xpsr_model", lambda *a, **kw: bundle)
        patch.setattr(runner, "production_monitor", lambda *a: nullcontext())
        patch.setattr(neural_train, "production_monitor", lambda *a: nullcontext())
        patch.setattr(runner, "_log_completion_cell", progress)
        patch.setattr(ev, "xpsr_generate_batch", forward)
        patch.setattr(ev, "xpsr_choose_terminal_sa_batch", terminal)
        patch.setattr(ev, "aggregate_route_a_eval", aggregate)
        patch.setattr(ev, "_reconstruct_prefix", replay)
        mode = "original"
        with group():
            checkpoints = {arm: runner._read_adapter(bundle, runner.adapter_path(root / "full", arm), arm)
                           for arm in ARMS}
            baseline, failures = runner._batteries(bundle, checkpoints, 4, False)
        assert {f["arm"] for f in failures} == {"hegel", "generic"}
        original_calls = Counter(calls)
        resumed = root / "resumed"
        first = resumed / "eval_shards" / "hegel_ordinary.json"
        for mode in ("full_run", "rollout", "publication", "interrupt", "tamper", "resume"):
            directory = root / "full" if mode == "full_run" else resumed
            replays.clear()
            calls.clear()
            if mode == "tamper" and rank == 0:
                saved = first.read_bytes()
                forged = json.loads(saved)
                forged["rows"][0]["reward"] = "-99"
                forged["raw_rows_sha256"] = neural_data._digest(forged["rows"])
                training.write_json(first, forged)
            if mode in ("full_run", "resume"):
                assert runner.main(_completion_args(directory)) == 0
                assert captures[mode] == captures["original"]
                if mode == "full_run":
                    assert Counter(calls) == original_calls
                    uninterrupted = list(calls)
                    original_replays = list(replays)
                else:
                    assert ordinary_calls + calls == uninterrupted
                    assert replays == [w.world_id for w in DEV[rank::4]] + original_replays
                if rank == 0:
                    result = json.loads((directory / "xpsr96_route_b_eval_report.json").read_bytes())
                    assert all(result[k] == v for k, v in baseline.items())
                    assert (directory / "syntax_failures_sample.jsonl").read_bytes() == b"".join(
                        (json.dumps(f) + "\n").encode() for f in failures)
            else:
                match = dict(rollout="injected rollout", publication="injected publication",
                             interrupt="technical interruption", tamper="differs from the settled execution")
                with pytest.raises((ValueError, RuntimeError, OSError), match=match[mode]):
                    runner.main(_completion_args(directory))
                if mode == "interrupt":
                    ordinary_calls = list(calls)
                if rank == 0:
                    committed = {p.stem for p in first.parent.glob("*.json")}
                    assert committed == (set() if mode in ("rollout", "publication")
                                         else {arm + "_ordinary" for arm in ARMS})
                    if mode == "tamper":
                        first.write_bytes(saved)
            assert not torch.distributed.is_initialized() and neural_train._DEADLINE.get() is None
            if rank == 0:
                event = json.loads((directory / "child.json").read_bytes())["events"][-1]
                assert event["wall_seconds"] >= group_times[mode]


def test_completion_four_rank_equivalence_and_exact_resume(tmp_path, completion_evidence):
    ledgers = {name: _completion_fixture(tmp_path / name, completion_evidence)[0]
               for name in ("full", "resumed")}
    torch.multiprocessing.spawn(_completion_worker, args=(tmp_path,), nprocs=4)
    expected = [(a, "ordinary") for a in ARMS] + [("hegel", "permuted")]
    expected += [(a, "restored_t6") for a in ARMS] + [(a, "pin_orbit") for a in ARMS[:2]]
    for name, ledger in ledgers.items():
        state = ledger.read()
        statuses = [e["status"] for e in state["events"]]
        assert statuses == (["completed"] if name == "full" else ["failed"] * 4 + ["completed"])
        assert all(e["gpu_hours"] > 0 for e in state["events"])
        folder = tmp_path / name
        report = json.loads((folder / "xpsr96_route_b_eval_report.json").read_bytes())
        assert report["completion_gpu_h"] == state["completion_spent"]
        assert report["cumulative_stage1_gpu_h"] == state["cumulative_stage1_spent"] < 17.
        assert report["evaluated_episodes"] == 4416 and not any(report["integrity"].values())
        assert report["permutation"]["pre_recall_matched"] and report["syntax_failure_prompts"] > 0
        assert [(c["arm"], c["battery"]) for c in report["cell_timings"]] == expected
        assert [c["reused"] for c in report["cell_timings"]] == [name == "resumed"] * 3 + [False] * 6
        shards = {p.stem: json.loads(p.read_bytes()) for p in (folder / "eval_shards").glob("*.json")}
        assert len(shards) == len(report["shard_digests"]) == 9
        assert sum(s["new_episodes"] for s in shards.values()) == 4416
        for key, shard in shards.items():
            assert report["shard_digests"][key] == neural_data._digest(shard)
            assert shard["eval_batch_size"] == shard["world_size"] == len(shard["failures_by_rank"]) == 4
            assert shard["stored_rows"] == len(shard["rows"])
            assert shard["adapter_sha256"] == report["adapter_sha256"][shard["arm"]]
            assert shard["execution_id"] == next(e["execution_id"] for e in state["events"]
                                                  if key in e["shard_digests"])
        fork = shards["hegel_permuted"]
        assert (fork["stored_rows"], fork["new_episodes"]) == (768, 288)
        assert fork["prefix_parent_sha256"] == shards["hegel_ordinary"]["raw_rows_sha256"]
