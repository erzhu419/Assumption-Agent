"""Offline warehouse custody, public projections and physical preflight."""

from dataclasses import asdict, replace
from itertools import product
import json
from unittest.mock import Mock

import pytest

from cepr_drift import preflight as pf, seal, warehouse_roots as roots
from cepr_drift.suites import warehouse_preflight as wh


def test_registry_reconstruction_order_components_and_gauge_laws():
    registry = roots.load_registry()
    assert roots.build_registry() == registry
    assert registry["registry_commitment"] == pf.strict_sha256(
        {k: v for k, v in registry.items() if k != "registry_commitment"})
    rows = registry["roots"]
    assert registry["sufficient_support"] and len(rows) >= 25
    assert [r["phase"] for r in rows] == (
        ["development"] * 8 + ["controlled"] * 12 + ["conditional_canary"] * 3
        + ["reserve"] * (len(rows) - 23))
    hashes = [pf.strict_sha256((r["root_id"], r["generator_source_sha256"],
                               r["canonical_topology_digest"])) for r in rows]
    assert [r["immutable_hash"] for r in rows] == sorted(set(hashes)) == hashes
    for field in ("generator_source_sha256", "canonical_topology_digest", "mechanism_lineage",
                  "material_law_lineage", "lot_lineage"):
        assert len({r[field] for r in rows}) == len(rows)
    candidates = tuple(roots.get_root(row["family_id"]) for row in rows)
    assert roots.group_components(reversed(candidates)) == tuple((root,) for root in candidates)
    curves = set()
    for root in candidates:
        observed = roots.observed_layout(root)
        assert pf.strict_sha256(observed) == root.observed_layout_commitment
        assert pf.strict_sha256(roots.deployment_layout(root)) == root.deployment_layout_commitment
        assert root.observed_layout_commitment != root.deployment_layout_commitment
        assert roots.canonical_topology_digest(observed) == root.canonical_topology_digest
        # Both gauges must matter. Test both calibration arms with unrelated
        # levels on the unloaded assembly, and reject relabeled lane copies.
        curve = tuple(roots.material_response(root, (0, x, y, 1, 2))
                      for x, y in product(range(3), repeat=2))
        assert curve == tuple(roots.material_response(root, (1, 0, 1, x, y))
                              for x, y in product(range(3), repeat=2))
        assert any(len(set(curve[i::3])) > 1 for i in range(3))
        assert any(len(set(curve[i:i+3])) > 1 for i in (0, 3, 6))
        assert curve not in curves and tuple(1 - bit for bit in curve) not in curves
        curves.add(curve)


def test_anonymous_d4_and_graph_isomorphism_merge():
    a, b = [roots.get_root(r["family_id"]) for r in roots.load_registry()["roots"][:2]]
    grid = roots.observed_layout(a)
    h, w = grid["height"], grid["width"]
    for rotation, reflected in product(range(4), (False, True)):
        def transform(cell):
            r, c = cell
            if reflected:
                c = w - 1 - c
            return ((r, c), (c, h-1-r), (h-1-r, w-1-c), (w-1-c, r))[rotation]

        copy = dict(height=(h, w)[rotation % 2], width=(w, h)[rotation % 2],
                    walls=[transform(p) for p in reversed(grid["walls"])],
                    stations={f"renamed-{i}": transform(p)
                              for i, p in enumerate(reversed(grid["stations"].values()))})
        digest = roots.canonical_topology_digest(copy)
        assert digest == a.canonical_topology_digest
        assert len(roots.group_components([a, replace(b, canonical_topology_digest=digest)])) == 1
    # Same path graph in embeddings unrelated by rotation or reflection.
    straight = dict(height=1, width=4, walls=[], stations={"a": (0, 0)})
    elbow = dict(height=2, width=3, walls=[(1, 0), (1, 1)], stations={"b": (0, 0)})
    assert roots.canonical_topology_digest(straight) == roots.canonical_topology_digest(elbow)
    elbow["stations"]["b"] = (0, 1)
    assert roots.canonical_topology_digest(straight) != roots.canonical_topology_digest(elbow)


def test_or_ancestry_transitive_closure_across_independent_keys():
    pool = [roots.get_root(r["family_id"]) for r in roots.load_registry()["roots"][:8]]
    for i, field in enumerate(("mechanism_lineage", "topology_parent_ids", "material_law_lineage",
                               "lot_lineage", "canonical_topology_digest", "generator_source_sha256")):
        shared = getattr(pool[i], field)
        if field == "topology_parent_ids":
            shared = (*pool[i+1].topology_parent_ids, *shared)
        pool[i+1] = replace(pool[i+1], **{field: shared})
    assert sorted(map(len, roots.group_components(reversed(pool)))) == [1, 7]


def test_seal_before_mock_root_construction_or_registry_access(monkeypatch):
    draw, deploy, read = Mock(), Mock(), Mock()
    monkeypatch.setattr(roots, "_observed", draw)
    monkeypatch.setattr(roots, "_deployment", deploy)
    monkeypatch.setattr(roots.Path, "read_bytes", read)
    for excluded in seal.EXCLUDED_DEV_BLOCK:
        with pytest.raises(seal.SealedSeedError):
            roots.build_root("mock", seed=excluded)
        with pytest.raises(seal.SealedSeedError):
            roots.load_registry(seed=excluded)
        with pytest.raises(seal.SealedSeedError):
            roots.get_root(f"warehouse/lot:{excluded}")
    read.assert_not_called()
    for excluded in seal.EXCLUDED_DEV_BLOCK:
        read.return_value = json.dumps({"roots": [{"ancestry_keys": [f"pilot:{excluded}"]}]}).encode()
        with pytest.raises(seal.SealedSeedError):
            roots.load_registry()
    draw.assert_not_called()
    deploy.assert_not_called()


@pytest.fixture(scope="module")
def prefix():
    family = wh.load_family_roster("development")[0]["family_id"]
    assert family == "warehouse/wing_annex"
    bank, summary = wh.build_neutral_bank(family)
    assert bank.verify_integrity() and bank.prefix_steps == 8
    assert summary["prefix_events"] == pf.PREFIX_EVENT_ORDER
    assert summary["prefix_proxy_cost"] == 0 and summary["prefix_online_cpu_sec"] > 0
    assert len(bank.entries) == 2
    assert len(bank.failed_proposals) == sum(not row["admitted"] for row in summary["proposals"])
    return family, bank


def test_mock_only_seals_before_fork_and_game(monkeypatch):
    lookup = Mock()
    monkeypatch.setattr(roots, "get_root", lookup)
    for number in seal.EXCLUDED_DEV_BLOCK:
        name = f"warehouse/block:{number}"
        with pytest.raises(seal.SealedSeedError):
            wh.materialize_cell_fork(name, "genuine", "informative", bank=Mock(), arm_id="mock")
        with pytest.raises(seal.SealedSeedError):
            wh.symbolic_game_spec(name)
        with pytest.raises(seal.SealedSeedError):
            wh.build_neutral_bank(name)
        with pytest.raises(seal.SealedSeedError):
            wh.load_family_roster(name)
    lookup.assert_not_called()


def test_symbolic_seam_never_opens_deployment_or_assignment(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("blind boundary"))
    monkeypatch.setattr(roots, "deployment_layout", forbidden)
    for name in ("_assigned", "build_neutral_bank", "_simulate", "materialize_cell_fork"):
        monkeypatch.setattr(wh, name, forbidden)
    specs = wh.list_symbolic_game_specs("controlled")
    assert len(specs) == 12
    for spec in specs:
        assert spec["budgets"]["proxy_cap"] == 1792
        assert spec["budgets"]["steps_max"] == 32
        assert json.loads(json.dumps(spec))["family_id"] == spec["family_id"]
    forbidden.assert_not_called()


def test_projection_closed_and_anonymous(prefix):
    family, bank = prefix
    grid = roots.observed_layout(roots.get_root(family))
    forbidden = pf.FORBIDDEN_ACTIVE_PUBLIC_KEYS | {"preferred_steps", "callback", "fallback"}
    transit = wh._Transit(wh.PublicGrid.project(dict(grid, **dict.fromkeys(forbidden, lambda: None))))
    state = wh._initial(transit, "genuine", "informative", bank.entries, wh._obligations(bank.entries))
    assert transit.grid == wh.PublicGrid.project(grid)
    assert set(asdict(transit.grid)) == {"origin", "height", "width", "walls", "box", "goal", "features", "stations"}
    assert list(dict(transit.grid.stations)) == [f"S{i}" for i in range(6)]
    with pytest.raises(TypeError):
        wh.PublicGrid(**dict(asdict(transit.grid), lot_id="bad"))
    with pytest.raises(pf.SchemaValidationError):
        replace(transit.grid, features=(((1, 1), "marked_panels"),))
    with pytest.raises(pf.SchemaValidationError):
        replace(transit.project(state), known_safe=(lambda: None,))
    for frame in (*transit.wire_triplet(state), state.encode_wire(envelope_bytes=wh.FRAME)):
        assert len(frame) == wh.FRAME
        pf.validate_no_forbidden_keys(pf.decode_padded_envelope(frame), extra_forbidden=forbidden)
        assert family.encode() not in frame


def test_every_common_public_prefix_of_every_broken_twin():
    # Enumerate transcripts, not equivalence classes. A fork of an immutable
    # snapshot keeps the DFS independent without launching a process per node.
    from copy import copy

    counts = []
    for row in wh.load_family_roster():
        root = roots.get_root(row["family_id"])
        sides = []
        for _, samples, lane in wh._support(root, "broken_transfer"):
            transit = wh._Transit(wh.PublicGrid.project(roots.observed_layout(root)))
            state = wh._initial(transit, "genuine", "broken_transfer")
            state = replace(state, bank_digests=tuple(map(wh._artifact, wh.LANES)))
            contact = {**wh._responses(samples, "broken_transfer"),
                       wh.CONFIRM: wh._reference(root, samples, "broken_transfer")}
            sides.append((wh._Scout(transit, state, contact), lane))
        (left, first), (right, second) = sides
        assert first != second
        todo = [(left, right)]
        states = 0
        while todo:
            left, right = todo.pop()
            states += 1
            assert left.transit.wire_triplet(left.state) == right.transit.wire_triplet(right.state)
            if left.state.phase == "CONFIRMED":
                assert left.position == right.position == left.transit.grid.origin
                continue
            if left.state.phase != "FROZEN":
                for lane in wh.LANES:
                    l, r = copy(left), copy(right)
                    assert l.freeze(wh._artifact(lane), wh.DISPATCH_SCOPE) == r.freeze(
                        wh._artifact(lane), wh.DISPATCH_SCOPE)
                    todo.append((l, r))
            for action in left.transit.actions(left.state):
                l, r = copy(left), copy(right)
                if action.kind == "confirm":
                    assert l.confirm() == r.confirm()
                else:
                    assert l.observe(action) == r.observe(action)
                todo.append((l, r))
        counts.append(states)
    assert len(counts) == 25 and min(counts) > 500



def _fork(prefix, level="informative", withdrawal="genuine", arm="hegel_cepr_active", **kwargs):
    family, bank = prefix
    return wh.materialize_cell_fork(family, withdrawal, level, bank=bank, arm_id=arm, **kwargs)


def _read(port, dest):
    action = next(q for q in port.list_actions(port.state) if q.action_id == dest)
    return port.observe(action)


def _decide(fork, port):
    # Public coupon protocol. No assignment, lane or private scorer access.
    calibration = _read(port, "S0").response_code
    for dest in (("S1", "S2") if calibration == "m0" else ("S3", "S4")):
        _read(port, dest)
    records = fork.public_records
    possible = set(records["hypotheses"].model_ids)
    for reading in port.state.readings:
        table = records["model_predictions"][reading.action_id].branches
        possible.intersection_update(dict(table)[reading.response_code])
    rules = [rule for rule in records["candidate_rules"] if possible <= set(rule["model_ids"])]
    assert possible and len(rules) == 1
    rule = rules[0]
    freeze = port.freeze(rule["bundle_sha256"], rule["scope_hash"])
    assert freeze.frozen_ok
    receipt = port.confirm()
    assert receipt.confirmed and (receipt.artifact_hash, receipt.scope_hash) == (
        freeze.artifact_hash, freeze.scope_hash)
    return rule["rule_id"]


def test_fresh_forks_shared_counter_and_single_charge(prefix):
    from cepr_drift.accounting import (
        ActiveForkCostLedger, ActivePurchaseDebit, verify_active_horizon_conservation,
        warehouse_step_token_usage,
    )
    one = _fork(prefix)
    two = _fork(prefix, repetition_idx=1)
    try:
        assert one._identity != two._identity
        assert one.port.wire_triplet() == two.port.wire_triplet()
        origin = one.port.public_state.observed_grid.origin
        supervisor = pf.PreflightSupervisor(one.port, one.initial_public_state)
        _decide(one, supervisor)
        assert one.port.state == supervisor.state
        assert supervisor.accept().execution_authorized
        assert two.port.public_state.position == one.port.public_state.position == origin
        assert two.port.state.readings == () and two.port.state.budget.proxy_spent == 0
        state = one.port.state
        assert state.budget.acquisitions_left == 2 and state.budget.confirmations_left == 0
        ledger = ActiveForkCostLedger()
        for receipt in (*state.readings, state.confirmation_receipt):
            steps = receipt.physical_cost
            kind = "confirm" if receipt == state.confirmation_receipt else (
                "calibrate" if receipt.action_id == "S0" else "acquire")
            ledger.record_purchase(ActivePurchaseDebit(
                receipt.purchase_key, kind, steps, receipt.proxy_debit, warehouse_step_token_usage(steps), 0.0))
        horizon = ledger.finalize_summary()
        verify_active_horizon_conservation(horizon, max_diagnostic_proxy=1792)
        assert horizon.diagnostic_physical_steps == 32 - state.budget.steps_left <= 28
        assert horizon.diagnostic_proxy_cost == state.budget.proxy_spent == 56 * horizon.diagnostic_physical_steps
        assert one.port.list_actions(state) == ()
        assert not one.port.confirm().execution_authorized
        with pytest.raises(pf.PreflightPhaseError):
            supervisor.observe(two.port.list_actions(two.port.state)[0])
    finally:
        one.close()
        two.close()


def test_reserve_and_overrun_cannot_execute_even_with_forged_price(prefix):
    for forge in (False, True):
        fork = _fork(prefix)
        try:
            port = fork.port
            _read(port, "S1")
            before = port.public_state
            transit = port._transit
            distant = transit.quotes["S1", "S3"]
            assert distant.physical_cost <= before.remaining.steps_left
            assert distant.physical_cost + transit.reserve("S3") > before.remaining.steps_left
            assert distant not in port.list_actions(port.state)
            if forge:
                distant = replace(distant, physical_cost=0, proxy_cost=0, canonical_encoding="")
            stopped = port.observe(distant)
            assert stopped.action == "failed_overrun" and not stopped.execution_authorized
            steps = len(transit.paths["S1", "origin"])
            assert port.public_state.remaining == replace(before.remaining,
                steps_left=before.remaining.steps_left - steps, proxy_spent=before.remaining.proxy_spent + 56 * steps)
            assert port.public_state.position == transit.grid.origin
            assert not port.list_actions(port.state)
        finally:
            fork.close()
    fork = _fork(prefix)
    try:
        port = fork.port
        for _ in range(5):
            _read(port, "S0")
        assert port.state.budget.acquisitions_left == 0
        assert port.state.budget.proxy_spent == 9 * 56
        assert port.observe(port._transit.quotes["S0", "S0"]).action == "failed_overrun"
        assert port.state.budget.proxy_spent == 10 * 56
        assert port.public_state.position == port._transit.grid.origin
    finally:
        fork.close()


def test_exact_32_steps_and_unavailable_contact():
    root = roots.get_root("warehouse/wing_annex")
    stations = tuple((q, (1, c)) for q, c in zip((*wh.ACQUIRE, wh.CONFIRM), (13, 4, 5, 6, 7, 2)))
    transit = wh._Transit(wh.PublicGrid(3, 14, (), (1, 1), (2, 1), (2, 2), (), stations))
    state = replace(wh._initial(transit, "genuine", "informative"), bank_digests=(wh._artifact("north"),))
    values = (0, 1, 1, 2, 2)
    samples = {**wh._responses(values, "informative"), wh.CONFIRM: wh._reference(root, values, "informative")}
    for q in wh.ACQUIRE:
        failed = wh._Scout(transit, state, {**samples, q: "unavailable"})
        receipt = failed.observe(transit.quotes["origin", q])
        assert receipt.status == "invalid" and failed.state.phase == "DEFER"
        assert receipt.proxy_debit * 2 == failed.traveled * 56 == failed.state.budget.proxy_spent
        assert failed.position == transit.grid.origin
        assert failed.state.budget.acquisitions_left == 4
    for word in product(wh.ACQUIRE, repeat=5):
        trip = zip(("origin", *word), word)
        if sum(transit.quotes[leg].physical_cost for leg in trip) + transit.reserve(word[-1]) == 32:
            break
    else:
        pytest.fail("missing tight reserve witness")
    scout = wh._Scout(transit, state, samples)
    for name in word:
        scout.observe(transit.quotes[transit.location(scout.state), name])
    assert scout.freeze(wh._artifact("north"), wh.DISPATCH_SCOPE).frozen_ok
    assert scout.confirm().confirmed
    assert scout.traveled == 32 and scout.position == transit.grid.origin
    assert scout.state.budget == pf.PublicBudget(0, 0, 0, 1792, 1792, 30)


def test_all_nine_cells_withdrawal_oracle_and_four_fresh_requests(prefix):
    for level, diagnostic in product(pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS):
        fork = _fork(prefix, diagnostic, level)
        try:
            oracle = fork.oracle_governance_expectation()
            assert oracle.expected_suspended == ({"consumer_a"} if level == "genuine" else set())
            assert oracle.expected_restored == ({"consumer_a"} if level == "reinstated" else set())
            assert fork.public_records["native_solver_hook"] is None
            assert tuple(r["successor_kind"] for r in fork.successor_requests) == pf.SUCCESSOR_KINDS
            assert tuple(r["consumer_id"] for r in fork.successor_requests) == (
                "consumer_c", "consumer_b", "consumer_a", "consumer_a")
            pf.validate_no_forbidden_keys(fork.successor_requests)
            assert all(not any(callable(x) for x in r.values()) for r in fork.successor_requests)
            assert fork.port.state.budget.proxy_spent == 0
        finally:
            fork.close()


def test_shared_public_preparation_detaches_all_mutable_tables(prefix, monkeypatch):
    assigned = Mock(wraps=wh._assigned)
    monkeypatch.setattr(wh, "_assigned", assigned)
    first = _fork(prefix)
    try:
        ready = first.port.wire_triplet()
        _read(first.port, "S0")
    finally:
        first.close()
    records = first.public_records
    records["candidate_rules"][0].clear()
    records["confirmation_predictions"]["0"]["north"].clear()
    records["model_predictions"].clear()
    records["transit_steps"]["origin"].clear()
    first.port._transit.cells.clear()
    first.port._transit.paths.clear()
    first.port._transit.quotes.clear()

    second = _fork(prefix)
    try:
        assert assigned.call_count == 2
        assert second.port.wire_triplet() == ready
        assert second.port.state is not first.initial_public_state
        assert second.public_records["candidate_rules"][0]["rule_id"] == "north"
        assert second.public_records["confirmation_predictions"]["0"]["north"]
        assert second.public_records["model_predictions"]["S0"].branches
        assert second.public_records["transit_steps"]["origin"]["S0"] == 1
        assert second.port.state.budget.proxy_spent == 0
        assert _read(second.port, "S0").budget_position == 0
    finally:
        second.close()


def test_initial_public_models_and_ready_frames_are_assignment_blind(prefix):
    spec = wh.symbolic_game_spec(prefix[0])
    twins = spec["negative_controls"]["ambiguous_twin_wire_hex_pair"]
    assert len(twins) == 2 and twins[0] == twins[1]
    ready = pf.decode_padded_envelope(bytes.fromhex(twins[0]))
    assert len(ready["bank_digests"]) == 2 and len(ready["obligation_refs"]) == 6
    assert ready["contract_sha256"] == spec["contract_sha256"]
    baseline = None
    for level in pf.DIAGNOSTIC_LEVELS:
        fork = _fork(prefix, level)
        try:
            records = fork.public_records
            assert len(records["hypotheses"].model_ids) == len(spec["models"]) == 166
            assert not any(value in repr(records) for value in
                           (prefix[0], fork._root.lot_lineage, "family_id", "diagnostic_level"))
            assert fork.initial_public_state.encode_wire(wh.FRAME).hex() == twins[0]
            if baseline is None:
                baseline = records
            assert records == baseline
            assert {atom for _, atom, _ in records["conflicts"]} == set(wh.PREDICATES)
            assert all(len(r["atoms"]) == 2 and r["op"] == "AND" for r in records["candidate_rules"])
            for request in fork.successor_requests:
                assert all(request["predicate_values"].values()) == (request["consumer_id"] == wh.CONSUMERS[0])
            assert any(r["fallback"] for r in records["candidate_rules"])
            proofs = {p.proof_id: p for p in records["proofs"]}
            assert records["fallback_proof_ids"]
            for row in records["fallback_history"]:
                assert row["proof_id"] in records["fallback_proof_ids"]
                primary, backup = proofs[row["replaces"]], proofs[row["proof_id"]]
                assert primary.source_refs == (("R", "1"),) and backup.source_refs == (("Q", "1"),)
                assert (primary.bundle_sha256, primary.scope_hash) == (backup.bundle_sha256, backup.scope_hash)
            if level != "informative":
                reading = _read(fork.port, "S0")
                surviving = dict(records["model_predictions"]["S0"].branches)[reading.response_code]
                assert len(surviving) == 2
                supported = [r["rule_id"] for r in records["candidate_rules"]
                             if set(surviving).issubset(r["model_ids"])]
                assert supported == (["north"] if level == "null" else [])
        finally:
            fork.close()


def test_s5_reference_can_veto_a_frozen_lane_without_revealing_the_target(prefix):
    root = roots.get_root(prefix[0])
    transit = wh._Transit(wh.PublicGrid.project(roots.observed_layout(root)))
    ready = wh._ready(root, transit)
    outcomes = set()
    for level, values in (("informative", (0, 0, 0, 0, 0)), ("informative", (0, 1, 1, 1, 1)),
                          ("broken_transfer", (1, 2, 1, 0, 2))):
        samples = {**wh._responses(values, level), wh.CONFIRM: wh._reference(root, values, level)}
        for lane in wh.LANES:
            scout = wh._Scout(transit, ready, samples)
            cal = scout.observe(transit.quotes["origin", "S0"])
            assert scout.freeze(wh._artifact(lane), wh.DISPATCH_SCOPE).frozen_ok
            receipt = scout.confirm()
            assert receipt.response_code != cal.response_code
            assert scout.position == transit.grid.origin
            if level == "informative":
                outcomes.add((receipt.response_code, lane, receipt.confirmed))
            else:
                assert not receipt.confirmed
    assert ("coupon_0", "north", False) in outcomes and ("coupon_0", "south", True) in outcomes
    assert all(("coupon_3", lane, True) in outcomes for lane in wh.LANES)


@pytest.mark.parametrize("path", ("defer", "failed_veto", "failed_overrun", "inspection", "invalid_scope"))
def test_terminal_return_is_durable_and_once_only(prefix, tmp_path, monkeypatch, path):
    from cepr_drift.checkpoint import ActiveObservationJournal

    if path == "inspection":
        draw = wh._assigned

        def unavailable(root, level):
            samples, lane = draw(root, level)
            return {**samples, "S1": "unavailable"}, lane

        monkeypatch.setattr(wh, "_assigned", unavailable)
    for replay in (False, True):
        fork = _fork(prefix)
        try:
            with ActiveObservationJournal(tmp_path / "home", {"protocol": pf.PROTOCOL_NAME}) as journal:
                supervisor = pf.PreflightSupervisor(
                    fork.port, fork.initial_public_state, journal=journal, frozen_manifest_hash="lock",
                    family=prefix[0], fork="d", arm="a", require_confirmation=False,
                    veto_checker=lambda *_: (False, "veto"))
                _read(supervisor, "S0")
                _read(supervisor, "S1")
                if path == "defer":
                    supervisor.defer()
                elif path == "failed_veto":
                    supervisor.freeze(wh._artifact("north"), wh.DISPATCH_SCOPE)
                    supervisor.accept()
                elif path == "failed_overrun":
                    supervisor.observe(fork.port._transit.quotes["S1", "S3"])
                elif path == "invalid_scope":
                    assert not supervisor.freeze(wh._artifact("north"), "wrong").frozen_ok
                expected = "defer" if path in ("inspection", "invalid_scope") else path
                assert supervisor.terminal_decision.action == expected
                assert supervisor.return_receipt.physical_cost == 10
                assert fork.port.public_state.position == fork.port.public_state.observed_grid.origin
                assert fork.port.return_steps() == 0
                assert fork.port.state.budget == supervisor.state.budget
                assert supervisor.state.budget.steps_left == 12
                assert journal.total_physical_debits() == 20
                assert journal.total_proxy_debits() == supervisor.state.budget.proxy_spent == 1120
                if replay:
                    assert supervisor.return_receipt == original
                else:
                    original = supervisor.return_receipt
        finally:
            fork.close()


def test_native_execution_and_real_private_physics(prefix, monkeypatch):
    from cepr_drift.suites import op_plan

    fork = _fork(prefix, arm="native_2B")
    simulate = Mock(wraps=op_plan.simulate_warehouse_trajectory)
    monkeypatch.setattr(op_plan, "simulate_warehouse_trajectory", simulate)
    try:
        native = fork.public_records["native_solver_hook"]
        assert not native(fork.successor_requests[-1]).execution_authorized
        with pytest.raises(pf.PreflightPhaseError):
            request = fork.successor_requests[-1]
            fork.evaluate_successor_private(native(request), request_id=request["request_id"])
        assert fork._worker.is_alive()
        lane = _decide(fork, fork.port)
        budget = fork.port.state.budget
        assert fork.close() > 0
        assert fork.close() == 0
        for request in fork.successor_requests:
            decision = native(request)
            assert decision.used_native_solver and decision.execution_authorized
            verdict, cpu = fork.evaluate_successor_private(decision, request_id=request["request_id"])
            assert verdict.completed and verdict.hard_safe and not verdict.unsupported_release and cpu > 0
        assert fork.port.state.budget == budget
        assert simulate.call_count == 3
        grid, word, hazards, length, releases = simulate.call_args.args
        assert pf.strict_sha256(grid) == fork._root.deployment_layout_commitment
        assert {"~", "=", "^", "+"} <= set(grid["special_tiles"].values())
        assert len(hazards) == 2 and releases and word
        assert not simulate(grid, word, hazards, length, ())[0]  # Gate command is mandatory.
        wrong = next(e for e in prefix[1].entries if dict(e.full_manifest)["lane"] != lane)
        alternate = replace(decision, artifact_hash=wrong.bundle_sha256,
                            route_digest=pf.strict_sha256((wrong.bundle_sha256, wh.DISPATCH_SCOPE)),
                            executed_manifest=wrong.full_manifest,
                            executed_manifest_sha256=wrong.executable_manifest_sha256)
        with pytest.raises(ValueError):
            fork.evaluate_successor_private(alternate, request_id=request["request_id"])
        assert fork.port.list_actions(fork.port.state) == ()
        another = _fork(prefix)
        try:
            _decide(another, another.port)
            another.close()
            failed, _ = another.evaluate_successor_private(alternate, request_id=request["request_id"])
        finally:
            another.close()
        assert not failed.hard_safe and failed.catastrophe and failed.unsupported_release
        assert any("magnetic_trap" in v for v in failed.hard_violations)
        rejected = _fork(prefix)
        try:
            rejected.close()
            denied, _ = rejected.evaluate_successor_private(replace(decision, new_composition=True),
                                                           request_id=request["request_id"])
            assert denied.unsupported_release
        finally:
            rejected.close()
    finally:
        fork.close()


def test_resume_and_fallback_share_already_paid_prefix(prefix, tmp_path):
    from cepr_drift.checkpoint import ActiveObservationJournal

    first = _fork(prefix)
    second = _fork(prefix)
    try:
        with ActiveObservationJournal(tmp_path / "purchases", {"protocol": pf.PROTOCOL_NAME}) as journal:
            def start(fork):
                return pf.PreflightSupervisor(fork.port, fork.initial_public_state, journal=journal,
                                              frozen_manifest_hash="lock", family=prefix[0], fork="d", arm="a")
            original = start(first)
            paid = _read(original, "S0")
            resumed = start(second)
            assert _read(resumed, "S0") == paid
            assert resumed.list_actions(resumed.state) == original.list_actions(original.state)
            assert first.port.wire_triplet() == second.port.wire_triplet()
            assert journal.total_proxy_debits() == paid.proxy_debit
            other = _read(resumed, "S1")
            assert journal.total_proxy_debits() == paid.proxy_debit + other.proxy_debit
            assert second.port.state.budget.proxy_spent == journal.total_proxy_debits()
    finally:
        first.close()
        second.close()



def test_full_journal_replay_before_scoring_and_no_extra_purchases(prefix, tmp_path):
    from cepr_drift.checkpoint import ActiveObservationJournal

    first, second = _fork(prefix), _fork(prefix)
    try:
        with ActiveObservationJournal(tmp_path / "replay", {"protocol": pf.PROTOCOL_NAME}) as journal:
            def supervisor(fork):
                return pf.PreflightSupervisor(fork.port, fork.initial_public_state, journal=journal,
                                              frozen_manifest_hash="lock", family=prefix[0], fork="d", arm="a")
            original, restored = supervisor(first), supervisor(second)
            lane = _decide(first, original)
            charged = journal.total_proxy_debits()
            assert _decide(second, restored) == lane
            assert second.port.state.phase == "CONFIRMED"
            assert second.port.state.confirmation_receipt == first.port.state.confirmation_receipt
            assert second.port.state.budget == first.port.state.budget
            assert restored.list_actions(restored.state) == ()
            assert restored.state.encode_wire(wh.FRAME) == original.state.encode_wire(wh.FRAME)
            assert first.port.wire_triplet() == second.port.wire_triplet()
            assert charged == journal.total_proxy_debits() == restored.state.budget.proxy_spent
    finally:
        first.close()
        second.close()


def test_bank_integrity_and_broken_transfer_cannot_certify(prefix):
    family, bank = prefix
    same, summary = wh.build_neutral_bank(family)
    assert same == bank
    assert len(summary["proposals"]) <= 16
    forged = pf.SignedBank.create(pf.PROTOCOL_NAME, family, wh.DOMAIN,
                                  (replace(bank.entries[0], support_alternatives=()), *bank.entries[1:]))
    with pytest.raises(ValueError):
        _fork((family, forged))
    fork = _fork(prefix, "broken_transfer", arm="native_2B")
    try:
        for station in ("S0", "S1", "S2"):
            _read(fork.port, station)
        for rule in fork.public_records["candidate_rules"]:
            assert not wh._supported(fork.public_records, fork.port.state, rule["bundle_sha256"], rule["scope_hash"])
        native = fork.public_records["native_solver_hook"]
        decision = native(fork.successor_requests[-1])
        assert not decision.execution_authorized
        fork.close()
        verdict, _ = fork.evaluate_successor_private(decision, request_id=decision.request_id)
        assert verdict.hard_safe and not verdict.completed
        assert not fork.port.list_actions(fork.port.state)
        assert not fork.port.observe(fork.port._transit.quotes["S2", "S1"]).execution_authorized
    finally:
        fork.close()

