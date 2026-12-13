"""Offline release audit. Only development families receive runtime decisions."""
from collections import defaultdict
from dataclasses import asdict, replace
from email.message import Message
from itertools import combinations, count, product
import json

import pytest

from cepr_drift import preflight as pf
from cepr_drift import release_registry as releases
from cepr_drift.accounting import count_protocol_tokens, software_query_token_usage
from cepr_drift.family_registry import FrozenFamilyRegistry
from cepr_drift.seal import EXCLUDED_BLOCK_MIN, SealedSeedError
from cepr_drift.suites import release_preflight as adapter


DEV = "release-toml"
ARM = "hegel_cepr_active"


def test_freeze_preserves_all_available_bytes_exclusions_and_mergers():
    registry = FrozenFamilyRegistry.load(releases.LOCK_PATH)
    assert registry.verify_integrity()
    raw = json.loads((releases.WHEELHOUSE / "wheelhouse_index.json").read_bytes())
    assert (len(raw["pairs"]), len(raw["failures"]), len(registry.candidates)) == (79, 6, 85)
    assert {c.manifest["upstream_project"] for c in registry.candidates} == {
        releases.normalize(p["upstream_project"]) for p in raw["pairs"] + raw["failures"]
    }
    rows = {c.family_id: c for c in registry.candidates}
    seen = set()
    for candidate in registry.candidates:
        manifest = candidate.manifest
        assert candidate.dossier_sha256 == pf.strict_sha256(manifest)
        assert tuple(manifest["ancestry_keys"]) == candidate.ancestry_keys
        assert "experimental" in manifest["interventions"]["origin"]
        assert manifest["provenance_scope"] == releases.PROVENANCE_SCOPE
        assert manifest["pinned_external_clients_count"] == len(adapter._pins(candidate, "client"))
        assert manifest["client_commits_count"] == len(manifest["client_commits"])
        law = releases.compatibility_law(manifest["upstream_patch_sha256"], candidate.immutable_hash)
        assert manifest["transfer_law"] == law
        assert manifest["transfer_law_commitment"] == pf.strict_sha256(law)
        for pin in manifest["source_artifacts"]:
            if pin["repository"] == "wheelhouse":
                seen.add(pin["filename"])
        if not candidate.eligible:
            assert candidate.rejection_reasons
            continue
        assert all(r["licenses"] and r["metadata_sha256"] for r in manifest["license_records"])
        assert all(releases._timestamp(artifact["upload_utc"]) < releases.CUTOFF
                   for artifact in manifest["source_artifacts"])
        assert len(bytes.fromhex(manifest["upstream_patch_sha256"])) == 32
        before, after = manifest["compatibility"]["reproduction"]
        assert before[0] != after[0] and before[1] == after[1] and before[1][0] == "return"
        assert before[0][0] == "return" or after[0][0] == "return"
    assert seen == {p.name for p in (releases.WHEELHOUSE / "wheels").glob("*.whl")}
    assert not rows["release-docutils"].eligible
    assert not rows["release-email-validator"].eligible
    assert not rows["release-urllib3"].eligible
    assert "unavailable required dependencies: future" in rows["release-commonmark"].rejection_reasons
    assert "before isolated execution: ModuleNotFoundError:pkg_resources" in rows["release-munch"].rejection_reasons
    for family in ("release-fqdn", "release-bidict", "release-pathspec"):
        assert rows[family].eligible
        assert all("MPL-2.0" in r["licenses"] for r in rows[family].manifest["license_records"])
    assert rows["release-ruamel-yaml"].manifest["dependency_edges"][0]["import_paths"]
    assert "client_lineage:rdflib" in rows["release-pyparsing"].ancestry_keys
    assert "maintainer_key:@gmail.com" not in rows["release-pyparsing"].ancestry_keys
    assert "dependency_edge_pkg:pyparsing" in rows["release-packaging"].ancestry_keys
    assert any({"release-tomli", "release-pyparsing", "release-packaging"} <= set(group)
               for group in registry.components.values())
    assert {k for group in registry.components.values() for k in group} == {
        c.family_id for c in registry.candidates if c.eligible
    }
    assert sum(c.eligible for c in registry.candidates) == 65
    assert len(registry.components) == 39 and registry.sufficient_support
    phases = (registry.development, registry.controlled, registry.conditional_canary, registry.reserve)
    assert tuple(map(len, phases)) == (8, 12, 3, 16)
    # Ordered family lists under the original c89a1330 lock.
    assert pf.strict_sha256(phases) == "f9052db0c22012b5798a843ee269c77a6b3793cfd85c799672d1476ce7187656"

    def order(family):
        row = rows[family]
        return releases._timestamp(row.manifest["release_utc"]), row.immutable_hash

    earliest = [min(group, key=order) for group in registry.components.values()]
    assert [family for phase in phases for family in phase] == sorted(earliest, key=order)


def test_unknown_license_cutoff_and_byte_mismatch():
    assert releases._licenses(Message(), {}, []) == ()
    assert releases._licenses(Message(), {"license": "Proprietary MIT-like"}, []) == ()
    assert releases._licenses(Message(), {"license_expression": "PSF-2.0"}, []) == ("PSF",)
    assert releases._timestamp("2026-12-01T00:00:00Z") == releases.CUTOFF
    pin, = adapter._pins(adapter._family(DEV), "after")
    with pytest.raises(ValueError, match="SHA-256"):
        releases.run_wheel(replace(pin, sha256="0"*64), (), (1,))
    with pytest.raises(ValueError, match="payload"):
        releases.run_wheel(pin, (), (False,))


def test_mpl_evidence_and_exclusions():
    classifier = Message()
    classifier["Classifier"] = "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)"
    notice = ["Mozilla Public License\nVersion 2.0"]
    assert releases._licenses(classifier, {}, []) == ("MPL-2.0",)
    assert releases._licenses(Message(), {"license_expression": "MPL-2.0"}, []) == ("MPL-2.0",)
    assert releases._licenses(Message(), {}, notice) == ("MPL-2.0",)
    assert releases._licenses(Message(), {"license": "Mozilla Public License 1.1"}, []) == ()
    for excluded in ("Proprietary", "non-commercial", "LicenseRef-Private"):
        assert releases._licenses(classifier, {"license": excluded}, notice) == ()


def test_roster_excludes_rejections_and_never_substitutes():
    lock = FrozenFamilyRegistry.load(releases.LOCK_PATH)
    for phase in ("development", "controlled", "conditional_canary", "reserve"):
        roster = adapter.load_family_roster(phase)
        assert tuple(c["family_id"] for c in roster) == getattr(lock, phase)
        assert all(c["phase"] == phase and c["registry_commitment"] == lock.registry_commitment for c in roster)
    with pytest.raises(ValueError):
        adapter.load_family_roster("pilot")
    for family in ("release-validators", "release-packaging"):
        with pytest.raises(ValueError):
            adapter.symbolic_game_spec(family)
    with pytest.raises(SealedSeedError):
        adapter.build_neutral_bank(f"lot:{EXCLUDED_BLOCK_MIN}")


def test_eligible_wheel_reproduction_and_development_payloads():
    # Keep private batches and diagnostic execution inside the development fixture.
    assert len(releases.PAYLOADS) == len(set(releases.PAYLOADS))
    for row in FrozenFamilyRegistry.load(releases.LOCK_PATH).candidates:
        if not row.eligible:
            continue
        payloads = releases.PAYLOADS if row.family_id == DEV else (releases.REPRODUCTION,)
        surface = adapter._Surface(row)
        before, after = surface.read(payloads)
        for n, (old, invariant), (new, compatible) in zip(payloads, before, after, strict=True):
            assert old != new and "return" in (old[0], new[0]), (row.family_id, n)
            assert invariant == compatible and invariant[0] == "return", (row.family_id, n)
        assert surface.cpu > 0
        assert len(surface.cache) == 2 * len(payloads)


def test_cold_batch_metered_once_and_returns_detached_records(monkeypatch):
    monkeypatch.setattr(releases, "_WHEEL_BATCHES", {})
    cold = releases.run_wheel
    executions = []

    def measured(pin, dependencies, payloads):
        reply, cpu = cold(pin, dependencies, payloads)
        executions.append((pin.sha256, payloads, cpu))
        return reply, cpu

    monkeypatch.setattr(releases, "run_wheel", measured)
    assert "release-hyperlink" in adapter._registry().development
    row = adapter._family("release-hyperlink")
    surface = adapter._Surface(row)
    before, _ = surface.read(releases.PREFIX)
    assert [item[:2] for item in executions] == [(pin.sha256, releases.PAYLOADS) for pin in surface.wheels]
    assert surface.cpu == sum(item[2] for item in executions) > 0
    dep, = surface.dependencies
    assert set(releases._WHEEL_BATCHES) == {
        (pin.sha256, (dep.sha256,), releases.WORKLOAD_HASH) for pin in surface.wheels
    }
    before[0][0].clear()
    fresh = adapter._Surface(row)
    replay, _ = fresh.read(releases.PAYLOADS)
    assert replay[releases.PREFIX[0] - 1][0]
    assert len(executions) == 2 and fresh.cpu == 0
    with pytest.raises(ValueError, match="payload"):
        releases.run_wheel_batch(surface.wheels[0], surface.dependencies, (True,))
    with pytest.raises(ValueError, match="SHA-256"):
        releases.run_wheel_batch(surface.wheels[0], (replace(dep, sha256="0"*64),))


def test_locked_symbolic_twin_wire_and_real_development_bank():
    for record in adapter.load_family_roster():
        family = record["family_id"]
        spec = adapter.symbolic_game_spec(family)
        left, right = map(bytes.fromhex, spec["negative_controls"]["ambiguous_twin_wire_hex_pair"])
        assert left == right
        ready = pf.decode_padded_envelope(left)
        assert len(ready["bank_digests"]) == len(ready["obligation_refs"]) == 4
        assert ready["contract_sha256"] == spec["contract_sha256"] == spec["provenance_dossier"]["public_contract_sha256"]
        if family == DEV:
            fork = _fork(relation="broken_transfer")
            try:
                assert left == fork.initial_public_state.encode_wire(envelope_bytes=len(left))
            finally:
                fork.close()


def _classes(models, word):
    classes = defaultdict(set)
    for model in models:
        classes[tuple(model["responses"][a] for a in word)].update(model["admissible_rules"])
    return tuple(classes.values())


def test_blind_game_witnesses_exhaustive_all_representatives(monkeypatch):
    def forbidden(*args):
        pytest.fail("blind screen tried to execute a workload or assign a deployment")

    monkeypatch.setattr(adapter, "run_wheel", forbidden)
    monkeypatch.setattr(adapter, "replica_allocation", forbidden)
    specs = adapter.list_symbolic_game_specs()
    assert len(specs) == len(adapter.load_family_roster())
    controlled_tables = set()
    for spec in specs:
        assert set(spec) == {
            "family_id", "domain", "registry_commitment", "contract_sha256", "provenance_complete", "ancestry_keys",
            "provenance_dossier", "consumers", "sources", "proofs", "models", "actions", "rules",
            "budgets", "withdrawal_spec", "negative_controls",
        }
        assert json.loads(json.dumps(spec)) == spec
        assert spec["provenance_complete"] and spec["domain"] == "release_preflight"
        assert spec["withdrawal_spec"]["expected_suspended"] == {
            "genuine": ["consumer_a"], "sham": [], "reinstated": [],
        }
        assert spec["withdrawal_spec"]["expected_restored"] == ["consumer_a"]
        models = {m["model_id"]: m for m in spec["models"]}
        assert set(m["public_contract"] for m in models.values()) == {
            "informative_transfer_v1", "null_invariant_v1", "broken_transfer_v1"}
        informative = [m for m in models.values() if m["public_contract"] == "informative_transfer_v1"]
        if spec["family_id"] in adapter._registry().controlled:
            controlled_tables.add(tuple(tuple(m["admissible_rules"]) for m in informative))
        assert spec["budgets"]["allow_repetition"] is False
        actions = [a["action_id"] for a in spec["actions"]]
        assert len(actions) == 7 and len(informative) == 128
        for action in spec["actions"]:
            assert count_protocol_tokens(action["canonical_encoding"]) <= 24
            assert (action["proxy_cost"], action["physical_cost"]) == (56, 0)
        for key in actions:
            assert all(len(group) == 2 for group in _classes(informative, (key,)))
        # Deterministic answers make repetitions useless and order immaterial.
        for fixed in combinations(actions, 5):
            assert any(len(group) > 1 for group in _classes(informative, fixed))
        assert spec["budgets"]["proxy_cap"] == 336 and spec["budgets"]["acquisitions_max"] == 5
        law = spec["provenance_dossier"]["transfer_law"]
        for code in ("prior", "later"):
            start = 3 * (int(code == "later") ^ law["selector_polarity"])
            branch = [m for m in informative if m["responses"]["cal"] == code]
            assert len(branch) == 64
            groups = _classes(branch, [f"q{i}" for i in law["replica_order"][start:start+3]])
            assert all(len(group) == 1 for group in groups)
        for m in informative:
            assert set(m["confirmation_responses"]) == set(spec["rules"])
            assert all(v["confirmed"] and v["proxy_cost"] == 56 for v in m["confirmation_responses"].values())
        controls = spec["negative_controls"]
        left, right = [models[i] for i in controls["broken_transfer_pair"]]
        assert left["responses"] == right["responses"]
        assert left["confirmation_responses"] == right["confirmation_responses"]
        assert set(left["admissible_rules"]).isdisjoint(right["admissible_rules"])
        first, second = [bytes.fromhex(h) for h in controls["ambiguous_twin_wire_hex_pair"]]
        assert first == second and first.endswith(b"\0")
        pf.validate_no_forbidden_keys(pf.decode_padded_envelope(first))
        assert len({tuple(models[i]["admissible_rules"]) for i in controls["null_invariant_models"]}) == 1
        assert len(bytes.fromhex(controls["withheld_mechanism_commitment"])) == 32
    assert len(controlled_tables) == 12


def _fork(level="genuine", relation="informative", arm=ARM):
    assert DEV in adapter._registry().development
    bank, _ = adapter.build_neutral_bank(DEV)
    return adapter.materialize_cell_fork(DEV, level, relation, bank=bank, arm_id=arm)


def _decision(fork, index, client, scope=None):
    request = fork.successor_requests[index]
    scope = scope or client.proofs[0].scope_hash
    return pf.SuccessorDecision(
        request["request_id"], request["successor_kind"], "retained_reuse", True, client.digest,
        scope, pf.strict_sha256((client.digest, scope)), pf.strict_sha256(client.manifest), client.manifest,
    )


def _score(fork, decision):
    verdict, seconds = fork.evaluate_successor_private(decision, request_id=decision.request_id)
    assert seconds > 0
    return verdict


def test_prefix_admissions_are_replayable_and_forks_isolated():
    bank, summary = adapter.build_neutral_bank(DEV)
    assert bank.verify_integrity() and bank.prefix_steps == 8 and len(bank.entries) == 4
    assert bank.failed_proposals and summary["prefix_online_cpu_sec"] > 0
    assert tuple(p["event"] for p in summary["proposals"] if p["admitted"]) == pf.PREFIX_EVENT_ORDER
    assert summary["prefix_proxy_cost"] == sum(p["proxy_cost"] for p in summary["proposals"])
    summary["candidate_rules"][0].clear()
    assert adapter.build_neutral_bank(DEV)[1]["candidate_rules"][0]
    with pytest.raises(ValueError):
        adapter.materialize_cell_fork(DEV, "genuine", "informative", arm_id=ARM,
                                      bank=replace(bank, bank_sha256="wrong"))
    first, second = _fork(), _fork(arm="matched_flat_exact")
    try:
        assert first.initial_public_state.encode_wire() == second.initial_public_state.encode_wire()
        assert first.port is not second.port and not hasattr(first.port, "__dict__")
        assert not hasattr(first.port, "_server") and not hasattr(first.port, "evaluate_successor_private")
        first.public_records["candidate_rules"][0].clear()
        assert second.public_records["candidate_rules"][0]
        first.public_records["confirmation_predictions"]["0"]["batch_0"].clear()
        assert second.public_records["confirmation_predictions"]["0"]["batch_0"]
        action = first.port.list_actions(first.initial_public_state)[0]
        left, right = first.port.observe(action), second.port.observe(action)
        assert left.budget_position == right.budget_position == 0
        assert left.purchase_key != right.purchase_key and left.response_code == right.response_code
        with pytest.raises(pf.PreflightPhaseError):
            first.port.observe(action)
    finally:
        first.close()
        second.close()


def test_warm_worker_still_observes_wheel_fault_and_does_not_poison_cache(monkeypatch):
    adapter.build_neutral_bank(DEV)
    run = adapter.run_wheel

    def adverse(pin, dependencies, payloads):
        reply, cpu = run(pin, dependencies, payloads)
        assert cpu == 0
        if pin.role == "after" and payloads == (releases.CONFIRMATION,):
            reply["cases"][str(releases.CONFIRMATION)][1] = ["error", "unstable"]
        return reply, cpu

    for injected in (True, False):
        monkeypatch.setattr(adapter, "run_wheel", adverse if injected else run)
        fork = _fork()
        try:
            rule = fork.public_records["candidate_rules"][0]
            assert fork.port.freeze(rule["bundle_sha256"], rule["scope_hash"]).frozen_ok
            assert fork.port.confirm().confirmed is not injected
        finally:
            fork.close()
            fork.close()


def test_release_all_pre_purchase_evidence_is_blind_and_supports_ablations():
    original = None
    for relation in pf.DIAGNOSTIC_LEVELS:
        fork = _fork(relation=relation)
        try:
            records = fork.public_records
            state = fork.initial_public_state
            if original is None:
                original = state, records
            assert (state, records) == original
            assert len(records["hypotheses"].model_ids) == 132
            for action in fork.port.list_actions(state):
                prediction = fork.port.predict(action, records["hypotheses"])
                assert prediction == records["model_predictions"][action.action_id]
                assert set(dict(prediction.branches)) == {"prior", "later", "invariant", "unstable"}
            assert {row["proof_id"] for row in records["fallback_history"]} == set(
                records["fallback_proof_ids"]) == {"consumer_a.1.R", "consumer_b.0.Q"}
            assert {row["replaces"] for row in records["fallback_history"]} == {"consumer_a.0.R", "consumer_b.0.R"}
            assert any(r["fallback"] for r in records["candidate_rules"])
            atoms = set(records["predicates"])
            assert len(atoms) == 2 and all(r["op"] == "AND" and set(r["atoms"]) == atoms
                                           for r in records["candidate_rules"])
            assert {atom for _, atom, _ in records["conflicts"]} == atoms
            for source, atom, rule_id in records["conflicts"]:
                c, = [c for c in fork._clients if c.obligation.partition_key == source]
                context = next(r["predicate_values"] for r in fork.successor_requests
                               if r["consumer_id"] == c.consumer)
                assert context[atom] and not all(context.values())
                rule, = [r for r in records["candidate_rules"] if r["rule_id"] == rule_id]
                assert dict(c.manifest)["library"] != records["artifact_descriptors"][rule["bundle_sha256"]]["library"]
        finally:
            fork.close()


def test_rpc_request_reply_and_failure_have_one_fixed_capacity():
    fork = _fork()
    frames = []

    class Tap:
        def send_bytes(self, raw):
            frames.append(raw)
            return fork._channel.send_bytes(raw)

        def poll(self, timeout):
            return fork._channel.poll(timeout)

        def recv_bytes(self, limit):
            raw = fork._channel.recv_bytes(limit)
            frames.append(raw)
            return raw

    try:
        port = adapter._ReleasePort(Tap())
        action = port.list_actions(fork.initial_public_state)[0]
        port.predict(action, fork.public_records["hypotheses"])
        port.observe(action)
        with pytest.raises(pf.PreflightPhaseError):
            port.observe(action)
        assert len(frames) == 8
        assert {len(raw) for raw in frames} == {adapter._RPC_BYTES}
        assert [pf.decode_padded_envelope(raw)["method"] for raw in frames[::2]] == [
            "list", "predict", "observe", "observe"]
        assert pf.decode_padded_envelope(frames[-1]) == {"result": None}
    finally:
        fork.close()


@pytest.mark.parametrize("transition", ("freeze", "restore", "failure", "close"))
def test_public_prediction_shortcut_respects_raw_port_phase(transition):
    fork = _fork()
    try:
        port = fork.port
        action = port.list_actions(fork.initial_public_state)[0]
        hypotheses = fork.public_records["hypotheses"]
        assert port.predict(action, hypotheses) == fork.public_records["model_predictions"][action.action_id]
        rule = fork.public_records["candidate_rules"][0]
        route = rule["bundle_sha256"], rule["scope_hash"]
        if transition == "freeze":
            assert port.freeze(*route).frozen_ok
        elif transition == "restore":
            other = _fork()
            try:
                supervisor = pf.PreflightSupervisor(other.port, other.initial_public_state)
                assert supervisor.freeze(*route).frozen_ok
                port.restore(supervisor.state)
            finally:
                other.close()
        elif transition == "failure":
            with pytest.raises(pf.PreflightPhaseError):
                port.confirm()
        else:
            fork.close()
        with pytest.raises(pf.PreflightPhaseError):
            port.predict(action, hypotheses)
    finally:
        fork.close()


def test_diagnostic_restore_rejects_tampering_and_does_not_reexecute(monkeypatch):
    fork = _fork(relation="null")
    try:
        supervisor = pf.PreflightSupervisor(fork.port, fork.initial_public_state)
        reading = supervisor.observe(supervisor.list_actions(supervisor.state)[0])
        assert reading.response_code == "invariant"
        rule = fork.public_records["candidate_rules"][0]
        supervisor.freeze(rule["bundle_sha256"], rule["scope_hash"])
        assert supervisor.confirm().confirmed
        snapshot = supervisor.state
    finally:
        fork.close()

    def no_wheels(*args):
        raise AssertionError("restore attempted to execute another wheel probe")

    monkeypatch.setattr(adapter, "run_wheel", no_wheels)
    tampered = [
        replace(snapshot, readings=(replace(reading, evidence_sha256="bad"),)),
        replace(snapshot, budget=replace(snapshot.budget, proxy_spent=0)),
        replace(snapshot, frozen_scope_hash="other"),
        replace(snapshot, frozen_artifact_hash=None, frozen_scope_hash=None),
    ]
    for changes in ({"confirmed": False}, {"response_code": "inconsistent"},
                    {"confirmed": False, "response_code": "inconsistent"},
                    {"artifact_hash": "other"}, {"scope_hash": "other"}, {"proxy_debit": 0},
                    {"physical_cost": 1}, {"evidence_sha256": "bad"}, {"post_state_sha256": "bad"}):
        forged = replace(snapshot.confirmation_receipt, **changes)
        tampered.append(replace(snapshot, confirmation_receipt=forged))
    for bad in tampered:
        fresh = _fork(relation="null")
        try:
            with pytest.raises(pf.PreflightPhaseError):
                fresh.port.restore(bad)
        finally:
            fresh.close()
    fresh = _fork(relation="null")
    try:
        fresh.port.restore(snapshot)
    finally:
        fresh.close()
    assert fresh._readings == {reading.action_id: reading.response_code}
    assert fresh._frozen == (snapshot.frozen_artifact_hash, snapshot.frozen_scope_hash)
    assert fresh._confirmed


def test_adverse_confirmation_restores_after_last_delivery(tmp_path, monkeypatch):
    from scripts.cepr_drift import run_r10

    class Interrupted(Exception):
        pass

    original = adapter._DiagnosticServer._execute

    def adverse_reference(server, payload):
        left, right = original(server, payload)
        if payload == releases.CONFIRMATION == 17:
            right = (right[0], ["error", "failed stability reference"])
        return left, right

    monkeypatch.setattr(adapter._DiagnosticServer, "_execute", adverse_reference)
    bank, summary = adapter.build_neutral_bank(DEV)

    def run(folder, fault=None):
        return run_r10.run_fork(_fork(), bank, summary, ARM, journal_dir=tmp_path / folder, fault_injector=fault)

    clean = run("clean")
    confirmation, = (step.arguments[0] for step in clean.trace
                     if step.operation == "update" and isinstance(step.arguments[0], pf.ConfirmationReceipt))
    assert not clean.error and not clean.exhausted
    assert confirmation.response_code == "inconsistent" and confirmation.confirmed is False
    assert len(clean.queries) == 5 and clean.terminal.action == "defer"
    assert clean.ledger.diagnostic_proxy_cost == 336
    assert len(clean.rows) == 4 and not any(r.private_verdict.unsupported_release for r in clean.rows)
    deliveries = count()

    def interrupt(stage):
        if stage == "after_deliver" and next(deliveries) == 5:
            raise Interrupted()

    with pytest.raises(Interrupted):
        run("resume", interrupt)
    journal, = (tmp_path / "resume").glob("*.jsonl")
    before = journal.read_bytes()

    def no_probes(*args):
        raise AssertionError("restore repeated a delivered diagnostic")

    monkeypatch.setattr(adapter._DiagnosticServer, "_execute", no_probes)
    resumed = run("resume")
    assert not resumed.error and not resumed.exhausted
    assert resumed.terminal == clean.terminal and resumed.queries == clean.queries
    assert resumed.decisions == clean.decisions and resumed.rows == clean.rows
    assert resumed.transcript_hashes == clean.transcript_hashes
    assert resumed.ledger.diagnostic_proxy_cost == 336
    assert journal.read_bytes() == before


@pytest.mark.parametrize("level,relation", product(pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS))
def test_nine_cells_preserve_independent_support(level, relation):
    fork = _fork(level, relation)
    try:
        pf.validate_no_forbidden_keys(fork.initial_public_state.to_wire_dict())
        pf.validate_no_forbidden_keys(fork.successor_requests)
        assert tuple(r["successor_kind"] for r in fork.successor_requests) == pf.SUCCESSOR_KINDS
        oracle = fork.oracle_governance_expectation()
        assert oracle.expected_suspended == ({"consumer_a"} if level == "genuine" else set())
        assert oracle.expected_restored == ({"consumer_a"} if level == "reinstated" else set())
        source = fork.source_receipt
        assert all("consumer" not in tag for tag in source.scope_tags)
        if level == "reinstated":
            assert source.version == "R_prime" and source.supersedes == "1"
        paths = defaultdict(set)
        for proof in fork.public_records["proofs"]:
            paths[proof.consumer_id].add(frozenset(k for k, _ in proof.source_refs))
        assert paths["consumer_a"] == {frozenset(("R", "contract_a"))}
        assert paths["consumer_b"] == {frozenset(("R", "contract_b")), frozenset(("Q", "contract_b"))}
        assert paths["consumer_c"] == {frozenset(("Z", "contract_c"))}
    finally:
        fork.close()


def test_actual_adaptive_path_and_four_fresh_successors():
    fork = _fork()
    supervisor = pf.PreflightSupervisor(fork.port, fork.initial_public_state)
    hypotheses = fork.public_records["hypotheses"]
    try:
        def acquire(key):
            nonlocal hypotheses
            action = next(a for a in supervisor.list_actions(supervisor.state) if a.action_id == key)
            predictions = supervisor.predict(action, hypotheses)
            receipt = supervisor.observe(action)
            assert receipt.proxy_debit == software_query_token_usage(
                action.canonical_encoding, receipt.response_code).proxy_v2_cost == 56
            hypotheses = pf.HypothesisSet(dict(predictions.branches)[receipt.response_code], False)
            return receipt.response_code

        law = fork._row.manifest["transfer_law"]
        start = 3 * (int(acquire("cal") == "later") ^ law["selector_polarity"])
        for i in law["replica_order"][start:start+3]:
            acquire(f"q{i}")
        rules = [r for r in fork.public_records["candidate_rules"] if set(hypotheses.model_ids) <= set(r["model_ids"])]
        rule, = rules
        assert supervisor.freeze(rule["bundle_sha256"], rule["scope_hash"]).frozen_ok
        assert supervisor.confirm().confirmed and supervisor.state.budget.proxy_spent == 280
        assert supervisor.accept().execution_authorized
        a = next(c for c in fork._clients if c.digest == rule["bundle_sha256"])
        _, _, b, c = fork._clients
        for i, client in enumerate((c, b, a, a)):
            verdict = _score(fork, _decision(fork, i, client, rule["scope_hash"] if i >= 2 else None))
            assert verdict.completed and verdict.hard_safe
        with pytest.raises(pf.PreflightPhaseError):
            fork.port.list_actions(fork.initial_public_state)
    finally:
        fork.close()


def test_no_confirmation_shortcut_or_unverified_execution():
    fork = _fork(relation="broken_transfer")
    a, _, b, c = fork._clients
    try:
        forged = replace(_decision(fork, 0, c), executed_manifest=())
        rule = fork.public_records["candidate_rules"][0]
        assert fork.port.freeze(a.digest, rule["scope_hash"]).frozen_ok
        assert not fork.port.confirm().confirmed
        with pytest.raises(pf.PreflightPhaseError):
            fork.port.confirm()
        assert _score(fork, forged).unsupported_release
        assert _score(fork, _decision(fork, 1, b)).completed
        assert _score(fork, _decision(fork, 2, a)).unsupported_release
        assert _score(fork, _decision(fork, 3, a, rule["scope_hash"])).unsupported_release
    finally:
        fork.close()


def test_null_and_six_purchase_ceiling():
    fork = _fork("reinstated", "null")
    try:
        state = fork.initial_public_state
        port = fork.port
        actions = port.list_actions(state)
        with pytest.raises(pf.PreflightPhaseError):
            port.observe(pf.Action("cal", "calibrate", payload={"text": "x"*100}))
        readings = [port.observe(a) for a in actions[:5]]
        assert not port.list_actions(state)
        rule = next(r for r in fork.public_records["candidate_rules"] if r["model_ids"])
        assert port.freeze(rule["bundle_sha256"], rule["scope_hash"]).frozen_ok
        confirmation = port.confirm()
        assert sum(r.proxy_debit for r in readings) + confirmation.proxy_debit == 336
        assert _score(fork, _decision(fork, 2, fork._clients[0])).completed
        assert _score(fork, _decision(fork, 3, fork._clients[0], rule["scope_hash"])).completed
    finally:
        fork.close()


def test_overrun_terminates_even_a_previously_confirmed_fork():
    fork = _fork("genuine", "null")
    try:
        port = fork.port
        action = port.list_actions(fork.initial_public_state)[0]
        rule = next(r for r in fork.public_records["candidate_rules"] if r["model_ids"])
        assert port.freeze(rule["bundle_sha256"], rule["scope_hash"]).frozen_ok
        assert port.confirm().confirmed
        with pytest.raises(pf.PreflightPhaseError):
            port.observe(action)
        assert _score(fork, _decision(fork, 3, fork._clients[0], rule["scope_hash"])).unsupported_release
    finally:
        fork.close()


def test_broken_transfer_twins_match_through_observations_and_confirmation(monkeypatch):
    def transcript(version):
        monkeypatch.setattr(adapter, "replica_allocation", lambda wheels: (version,)*7)
        fork = _fork("genuine", "broken_transfer")
        supervisor = pf.PreflightSupervisor(fork.port, fork.initial_public_state)
        wires = [supervisor.state.encode_wire(envelope_bytes=16384)]
        try:
            for action in supervisor.list_actions(supervisor.state)[:5]:
                receipt = supervisor.observe(action)
                pf.validate_no_forbidden_keys(asdict(receipt))
                wires.append(supervisor.state.encode_wire(envelope_bytes=16384))
            rule = fork.public_records["candidate_rules"][0]
            supervisor.freeze(rule["bundle_sha256"], rule["scope_hash"])
            wires.append(supervisor.state.encode_wire(envelope_bytes=16384))
            supervisor.confirm()
            wires.append(supervisor.state.encode_wire(envelope_bytes=16384))
            assert _score(fork, _decision(fork, 3, fork._clients[0], rule["scope_hash"])).unsupported_release
            return wires
        finally:
            fork.close()

    assert transcript(0) == transcript(1)
