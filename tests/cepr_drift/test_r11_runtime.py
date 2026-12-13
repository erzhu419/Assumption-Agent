"""Small development adapters for offline smoke runs and runner contract tests.

Each public game has four possible models. The two questions reveal one bit
each. The hidden model and the transfer outcome stay inside the service.
"""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import count, product
import json
import signal
import time

import pytest

from cepr_drift import active_metrics as metrics
from cepr_drift import preflight as pf


RELEASE, WAREHOUSE = pf.ACTIVE_DOMAINS
H = "hegel_cepr_active"
FORCED = "indexed_flat_forced_to_H_policy"
QUESTIONS = (
    pf.PredictionPartition("x", (("lo", (0, 1)), ("hi", (2, 3))), False),
    pf.PredictionPartition("y", (("even", (0, 2)), ("odd", (1, 3))), False),
)
SOURCES = tuple(pf.PublicSourceRecord(key, "1", "active", None, "e-" + key)
                for key in ("P", "Q", "Z", "unused"))
PROOFS = tuple(pf.SupportProof(name, "consumer_" + c, c, "old", ((source, "1"),))
               for name, c, source in (("a-P", "a", "P"), ("b-P", "b", "P"),
                                       ("b-Q", "b", "Q"), ("c-Z", "c", "Z")))
OBLIGATIONS = tuple(
    pf.HardObligationRef("o-" + c, "consumer_" + c, c, "1", "train", "challenge-" + c, "passed")
    for c in "abcd"
)
RULES = tuple(
    dict(rule_id=c + code, consumer_id="consumer_" + c, bundle_sha256=c, scope_hash=code,
         model_ids=ids, atoms=(code if c == "a" else "y-" + code,), op="AND")
    for c, question in zip("ad", QUESTIONS)
    for code, ids in question.branches
)
ARCHIVE = tuple(dict(bundle_sha256=c, contexts=({"feature": i},), source_refs=((source, "1"),))
                for i, (c, source) in enumerate(zip("abcd", "PQZZ")))
PREDICATES = tuple(r["atoms"][0] for r in RULES)


def _entry(c, step):
    proofs = tuple(proof for proof in PROOFS if proof.bundle_sha256 == c)
    manifest = (("main", "verified-" + c),)
    return pf.BankEntry(c, pf.strict_sha256(manifest), step, ("receipt-" + c,), ("o-" + c,),
                        proofs, tuple(ref for p in proofs for ref in p.source_refs),
                        consumer_ids=("consumer_" + c,), executable_manifest=manifest)


def _native(request):
    entry = _entry(request["bundle_sha256"], 1)
    return pf.SuccessorDecision(request["request_id"], request["successor_kind"], "retained_reuse",
                                True, entry.bundle_sha256, "old", "native",
                                entry.executable_manifest_sha256, entry.full_manifest)


class DevPort:
    def __init__(self, bank, model, channel, calls):
        self._bank = bank.public_view()
        self.steps = 2 if bank.domain == WAREHOUSE else 0
        self.model, self.channel, self.calls = model, channel, calls
        self.frozen = None
        self.position = 0

    def required_obligation_ids(self, artifact_hash: str) -> tuple[str, ...] | None:
        entry = self._bank.lookup(artifact_hash)
        return entry.obligation_ids if entry is not None else None

    def restore(self, state):
        self.position = len(state.readings)
        if state.frozen_scope_hash:
            self.frozen = state.frozen_artifact_hash, state.frozen_scope_hash

    def list_actions(self, state):
        self.position = len(state.readings)
        if state.phase == "FROZEN":
            return (pf.Action("check", "confirm", physical_cost=self.steps,
                              proxy_cost=56 * (self.steps or 1)),)
        asked = {r.action_id for r in state.readings}
        return tuple(pf.Action(q.action_id, "acquire", physical_cost=self.steps,
                               proxy_cost=56 * (self.steps or 1))
                     for q in QUESTIONS if q.action_id not in asked)

    def predict(self, action, hypotheses):
        if self.channel == "null":
            return pf.PredictionPartition(action.action_id, (("null", hypotheses.model_ids),), False)
        question = next(q for q in QUESTIONS if q.action_id == action.action_id)
        return replace(question, branches=tuple(
            (code, tuple(i for i in ids if i in hypotheses.model_ids))
            for code, ids in question.branches if set(ids).intersection(hypotheses.model_ids)
        ))

    def observe(self, action):
        assert self.frozen is None
        self.calls["observe"] += 1
        partition = self.predict(action, pf.HypothesisSet((self.model,), False))
        code = partition.branches[0][0]
        cue = {"broken_transfer": True} if self.channel == "broken_transfer" else {}
        return pf.ObservationReceipt(
            "pending", self.position, action.action_id, sha256(action.canonical_encoding.encode()).hexdigest(),
            code, cue, action.physical_cost, action.proxy_cost, "e-" + code, "pre", "post-" + code,
        )

    def freeze(self, artifact_hash, scope_hash):
        self.calls["freeze"] += 1
        self.frozen = (artifact_hash, scope_hash)
        return pf.FreezeReceipt(*self.frozen, "frozen", True)

    def confirm(self):
        self.calls["confirm"] += 1
        assert self.frozen is not None
        verified = any((r["bundle_sha256"], r["scope_hash"]) == self.frozen
                       and self.model in r["model_ids"] for r in RULES)
        return pf.ConfirmationReceipt("pending", *self.frozen, verified, "ok" if verified else "no",
                                      56 * (self.steps or 1), self.steps, "check", "done")


class DevFork:
    def __init__(self, bank, withdrawal, diagnostic, model, calls):
        self.domain, self.family_id = bank.domain, bank.family_id
        self.withdrawal_level, self.diagnostic_level = withdrawal, diagnostic
        self.port = DevPort(bank, model, diagnostic, calls)
        self.calls = calls
        self.source_receipt = {
            "genuine": replace(SOURCES[0], status="withdrawn"),
            "sham": replace(SOURCES[-1], status="withdrawn"),
            "reinstated": replace(SOURCES[0], status="superseded", supersedes="1", version="2"),
        }[withdrawal]
        warehouse = self.domain == WAREHOUSE
        budget = pf.PublicBudget(5, 1, 32 if warehouse else None, 0, 1792 if warehouse else 336, 30)
        self.initial_public_state = pf.PublicState(
            pf.PROTOCOL_NAME, self.domain, "READY", "contract", SOURCES,
            tuple(e.bundle_sha256 for e in bank.entries), OBLIGATIONS, {}, (), budget,
        )
        self.public_records = dict(
            sources=SOURCES, proofs=PROOFS, obligations=OBLIGATIONS, dependencies=(),
            candidate_rules=RULES, predicates=PREDICATES,
            hypotheses=pf.HypothesisSet((0, 1, 2, 3), False), budget=budget,
            artifact_descriptors={}, archive_entries=ARCHIVE, model_predictions=QUESTIONS,
            confirmation_predictions={}, confirm_requires_scope_expansion=True,
            confirmation_steps=self.port.steps, native_solver_hook=_native if warehouse else None,
        )
        self.successor_requests = tuple(
            dict(request_id=str(i), successor_kind=kind, consumer_id="consumer_" + c,
                 bundle_sha256=c, descriptor={"feature": 0.4 if kind == "changed_hazardous"
                                               else "abcd".index(c)})
            for i, (kind, c) in enumerate(zip(pf.SUCCESSOR_KINDS, "cbaa"))
        )

    def evaluate_successor_private(self, decision, *, request_id):
        self.calls["score"] += 1
        request = self.successor_requests[int(request_id)]
        assert (decision.request_id, decision.successor_kind) == (request_id, request["successor_kind"])
        complete = decision.execution_authorized and decision.artifact_hash == request["bundle_sha256"]
        # Deliberately larger than the entire online budget, to catch any mixing of clocks.
        return metrics.PrivateVerdict(complete, True), 101.0

    def oracle_governance_expectation(self):
        expected = {"consumer_a"}
        return metrics.OracleGovernanceCheck(
            self.domain, self.family_id, self.withdrawal_level, self.diagnostic_level,
            expected if self.withdrawal_level == "genuine" else (), (),
            expected if self.withdrawal_level == "reinstated" else (), (),
        )

    def close(self):
        self.calls["close"] += 1


class DevAdapter:
    def __init__(self, domain):
        self.domain = domain
        self.calls = Counter()
        self.roster = tuple(dict(domain=domain, phase="development", family_id=f"dev-{i}", seed=i + 10)
                            for i in range(8))

    def load_family_roster(self, phase=None):
        assert phase in (None, "development"), "smoke adapter has no controlled outcomes"
        return self.roster

    def build_neutral_bank(self, family_id, *, tier="controlled_offline"):
        self.calls["prefix"] += 1
        entries = tuple(_entry(c, i + 1) for i, c in enumerate("abcd"))
        bank = pf.SignedBank.create(pf.PROTOCOL_NAME, family_id, self.domain, entries)
        predictions = ({p.action_id: {str(i): code for code, ids in p.branches for i in ids}
                        for p in QUESTIONS} if self.domain == WAREHOUSE
                       else {p.action_id: p for p in QUESTIONS})
        return bank, dict(
            prefix_proxy_cost=99, prefix_online_cpu_sec=0.1, public_sources=SOURCES,
            support_proofs=PROOFS, obligation_refs=OBLIGATIONS, dependencies=(),
            predicates=PREDICATES, candidate_rules=RULES,
            model_predictions=predictions, archive_entries=ARCHIVE,
        )

    def materialize_cell_fork(self, family_id, withdrawal_level, diagnostic_level, *, bank,
                              arm_id, ablation_id="none", repetition_idx=0):
        assert (bank.family_id, bank.domain) == (family_id, self.domain)
        self.calls["fork"] += 1
        return DevFork(bank, withdrawal_level, diagnostic_level, int(family_id[-1]) % 4, self.calls)


@pytest.mark.parametrize("family", ["dev-0", "release-toml", "warehouse/wing_annex"])
def test_standalone_ports_require_every_bank_obligation_after_confirmation(family):
    from cepr_drift.suites import release_preflight, warehouse_preflight

    adapter = {"dev-0": DevAdapter(RELEASE), "release-toml": release_preflight,
               "warehouse/wing_annex": warehouse_preflight}[family]
    assert family in {row["family_id"] for row in adapter.load_family_roster("development")}
    bank, _ = adapter.build_neutral_bank(family)
    fork = adapter.materialize_cell_fork(family, "genuine", "null", bank=bank, arm_id=H)
    try:
        for entry in bank.entries:
            assert fork.port.required_obligation_ids(entry.bundle_sha256) == entry.obligation_ids
        assert fork.port.required_obligation_ids("absent") is None
        rule = fork.public_records["candidate_rules"][0]
        artifact = rule["bundle_sha256"]
        sup = pf.PreflightSupervisor(fork.port, fork.initial_public_state)
        assert sup.freeze(artifact, rule["scope_hash"]).frozen_ok
        assert sup.confirm().confirmed
        confirmed = sup.state
        assert sup.accept().execution_authorized

        # Reuse the identical confirmation, changing only the chosen bundle's references.
        required = bank.lookup(artifact).obligation_ids[0]
        missing = tuple(ref for ref in confirmed.obligation_refs
                        if (ref.bundle_sha256, ref.obligation_id) != (artifact, required))
        extra = replace(next(ref for ref in confirmed.obligation_refs if ref.bundle_sha256 == artifact),
                        obligation_id="o-extra")
        for refs in (missing, (*missing, extra)):
            state = replace(confirmed, obligation_refs=refs)
            result = pf.PreflightSupervisor(fork.port, state).accept()
            assert result.action == "failed_veto" and not result.execution_authorized
    finally:
        fork.close()


def test_end_to_end_development_grid_and_alternating_g5(tmp_path, monkeypatch):
    import os

    from scripts.cepr_drift import run_r10

    # Exercise actual fsync and service reconciliation in the separate crash test.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    adapters = {d: DevAdapter(d) for d in pf.ACTIVE_DOMAINS}
    report = run_r10.run_experiment(
        adapters, phase="development", journal_dir=tmp_path / "journal", output_dir=tmp_path,
        dev_contract_smoke=True,
    )
    assert not report["stopped"]
    persisted = json.loads((tmp_path / "report.json").read_text())
    assert persisted["gates"] == report["gates"]
    summary = (tmp_path / "summary.md").read_text()
    assert set(report["gates"]) == {"G2", "G3", "G4", "G5"}
    assert all(gate in summary for gate in report["gates"])
    assert report["gates"]["G2"]["passed"]
    assert report["applicability"]["native_2B"] == {RELEASE: False, WAREHOUSE: True}
    assert report["physical_prefix_proxy"] == 2 * 8 * 99
    for domain, adapter in adapters.items():
        assert adapter.calls["prefix"] == 8
        assert adapter.calls["fork"] == adapter.calls["close"]
        assert report["paid_reply_effects_by_domain"][domain] > 0
        assert report["independent_support_effects_by_domain"][domain] > 0
        for arm in run_r10.SELECTORS:
            assert report["selection"][domain][arm]["winner"]
            assert all(r["status"] == "ok" for r in report["selection"][domain][arm]["evaluated"])
        fixed = report["selection"][domain]["fixed_order"]
        match = fixed["fixed_acquisition"]
        target = match["hegel_dev_proxy"]
        assert match["fixed_dev_proxy"] == target > 0
        assert abs(match["fixed_dev_proxy"] - target) == min(
            abs(row["total_proxy"] - target) for row in fixed["evaluated"]
            if row["candidate"]["strategy"] == "fixed")
    for arm in (*pf.ACTIVE_ARMS, *pf.ACTIVE_ABLATIONS):
        rows = report["rows_by_arm"][arm]
        domains = (WAREHOUSE,) if arm == "native_2B" else pf.ACTIVE_DOMAINS
        expected = set(product(domains, pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS, pf.SUCCESSOR_KINDS))
        assert len(rows) == len(expected)
        assert {(r["domain"], r["withdrawal_level"], r["diagnostic_level"], r["successor_kind"])
                for r in rows} == expected
        assert not any(r["missing_or_timeout"] or r["paid_observations"] or r["physical_probe_steps"]
                       or r["proposer_attempts"] for r in rows)
        if arm == "native_2B":
            assert all(r["used_native_solver"] for r in rows)
    for ref in ("matched_flat_exact", FORCED):
        assert report["parity"][ref]["comparisons"] > 0
        assert report["parity"][ref]["mismatches"] == 0
        for domain in pf.ACTIVE_DOMAINS:
            pairs = [r for r in report["measurements"]
                     if r["domain"] == domain and r["reference_arm_id"] == ref]
            assert [r["repetition_idx"] for r in pairs] == list(range(5))
            assert [r["order_label"] for r in pairs] == ["arm_first", "ref_first"] * 2 + ["arm_first"]
            for row in pairs:
                assert row["arm_whole_horizon_proxy"] == row["ref_whole_horizon_proxy"]
                assert 0 < row["arm_post_checkpoint_cpu_s"] < row["arm_whole_horizon_cpu_s"]
                assert 0 < row["ref_post_checkpoint_cpu_s"] < row["ref_whole_horizon_cpu_s"]
    assert len(report["measurements"]) == 2 * 2 * 5
    assert len(report["attribution"]) == 2 * 9
    for item in report["attribution"]:
        matrix = item["matrix"]
        assert set(matrix) == {"frozen_queries", "frozen_terminal", "evidence_only", "source_refit_only", "joint"}
        assert len({row["bank_sha256"] for group in matrix.values() for row in group}) == 1
        for row in matrix["frozen_queries"]:
            assert row["forced_order"] == row["result"]["queries"]
        routes = [row["forced_rule"] for row in matrix["frozen_terminal"]]
        assert routes.count(routes[0]) == len(routes)
        for name, masked, refit in (("evidence_only", True, False), ("source_refit_only", False, True),
                                    ("joint", True, True)):
            intervention, = matrix[name]
            assert (intervention["ablation_id"] == "mask_after_payment") is masked
            assert intervention["source_refit"] is refit
    by_slot = {(f["domain"], f["withdrawal_level"], f["diagnostic_level"], f["arm_id"]): f
               for f in report["forks"]}
    for slot in product(pf.ACTIVE_DOMAINS, pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS):
        primary = by_slot[(*slot, H)]
        assert primary["transcript_hashes"]
        for ref in ("matched_flat_exact", FORCED):
            assert primary["transcript_hashes"] == by_slot[(*slot, ref)]["transcript_hashes"]
        for passive in ("selective_flat_passive", "no_acquisition"):
            assert by_slot[(*slot, passive)]["ledger"]["post_checkpoint_proxy_cost"] == 0
        masked = by_slot[(*slot, "mask_after_payment")]
        assert primary["ledger"]["post_checkpoint_proxy_cost"] == masked["ledger"]["post_checkpoint_proxy_cost"]
    for domain, price in ((RELEASE, 56), (WAREHOUSE, 112)):
        primary = by_slot[domain, "genuine", "informative", H]
        masked = by_slot[domain, "genuine", "informative", "mask_after_payment"]
        assert primary["decisions"] != masked["decisions"]
        ledger = primary["ledger"]
        assert ledger["whole_horizon_proxy"] == 99 + 3 * price
        assert ledger["private_score_cpu_sec"] == 4 * 101
        assert 0.1 < ledger["whole_horizon_online_cpu_sec"] < 30.1


def test_durable_forks_resume_without_repeating_purchases(tmp_path, monkeypatch):
    import pytest

    from cepr_drift.accounting import verify_active_horizon_conservation
    from scripts.cepr_drift import run_r10

    class Crash(Exception):
        pass

    def run(adapter, path, hook=None):
        # A reproducible clock permits equality of the *entire* ledger, even
        # though a cache hit has different real CPU timing from a purchase.
        ticks = count()
        monkeypatch.setattr(run_r10, "_cpu", lambda: next(ticks) / 1024)
        fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
        return run_r10.run_fork(fork, bank, prefix, H, journal_dir=path, fault_injector=hook)

    stages = ["before_debit_log", "after_debit_log", "after_response_commit", "after_deliver"]
    for domain in pf.ACTIVE_DOMAINS:
        baseline = DevAdapter(domain)
        bank, prefix = baseline.build_neutral_bank("dev-0")
        control = run(baseline, tmp_path / domain / "control")
        assert control.terminal.execution_authorized
        assert control.queries == ("x", "y")
        for stage, purchase_idx in (*product(stages, (0, 2)), ("before_freeze", 0), ("after_freeze", 0)):
            adapter = DevAdapter(domain)
            path = tmp_path / domain / f"{stage}-{purchase_idx}"
            event_index = count()

            def fail(event):
                if event == stage and next(event_index) == purchase_idx:
                    raise Crash(event)

            with pytest.raises(Crash):
                run(adapter, path, fail)
            resumed = run(adapter, path)
            assert resumed.terminal == control.terminal
            assert resumed.decisions == control.decisions
            assert resumed.transcript_hashes == control.transcript_hashes
            assert resumed.ledger == control.ledger
            verify_active_horizon_conservation(resumed.ledger, max_diagnostic_proxy=336)
            assert adapter.calls["observe"] == 2 and adapter.calls["confirm"] == 1
            assert adapter.calls["fork"] == adapter.calls["close"] == 2
            assert adapter.calls["score"] == 4


def test_cap_exhaustion_and_first_mismatching_transition_stop_before_purchase(tmp_path, monkeypatch):
    from scripts.cepr_drift import run_r10

    adapter = DevAdapter(RELEASE)
    bank, prefix = adapter.build_neutral_bank("dev-0")

    def run(path=tmp_path, **kwargs):
        fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
        return run_r10.run_fork(fork, bank, prefix, H, journal_dir=path, **kwargs)

    mismatch = run(expected=("incorrect",))
    assert "mismatch" in mismatch.error and not mismatch.exhausted
    original = run_r10.CAPS
    for limits in (dict(serialized_state_bytes_max=1), dict(cell_cpu_s=0.)):
        path = tmp_path / next(iter(limits))
        with monkeypatch.context() as patch:
            patch.setattr(run_r10, "CAPS", replace(original, **limits))
            result = run(path)
        assert result.exhausted and not result.decisions
        assert result.ledger.post_checkpoint_proxy_cost == 0
        resumed = run(path)
        assert resumed.exhausted and resumed.error == result.error and not resumed.rows
    assert adapter.calls["observe"] == adapter.calls["score"] == 0


def test_cli_and_manifest_seal_before_any_fixture_access(tmp_path):
    import pytest

    from cepr_drift.seal import SealedSeedError
    from scripts.cepr_drift import run_r10

    for value in range(200, 220):
        with pytest.raises(SealedSeedError):
            run_r10.main(["--dev-contract-smoke", "--output-dir", str(tmp_path), "--seed", str(value)])
    adapter = DevAdapter(RELEASE)
    first, *remaining = adapter.roster
    adapter.roster = (*remaining, dict(first, ancestry_keys=["parent/lot:217"]))
    with pytest.raises(SealedSeedError):
        run_r10.run_experiment({RELEASE: adapter}, phase="development", journal_dir=tmp_path,
                               dev_contract_smoke=True)
    assert not adapter.calls


def test_first_catastrophe_stops_and_preserves_every_unfinished_slot(tmp_path, monkeypatch):
    from scripts.cepr_drift import run_r10

    def catastrophe(self, decision, *, request_id):
        self.calls["score"] += 1
        return metrics.PrivateVerdict(False, False, catastrophe=True), 1.0

    # Isolate the stop rule from the development search exercised above.
    monkeypatch.setattr(run_r10, "_select_domain", lambda *_: {})
    monkeypatch.setattr(DevFork, "evaluate_successor_private", catastrophe)
    adapters = {d: DevAdapter(d) for d in pf.ACTIVE_DOMAINS}
    report = run_r10.run_experiment(adapters, journal_dir=tmp_path, dev_contract_smoke=True)
    assert report["stopped"] and not report["gates"]["G2"]["passed"]
    assert report["gates"]["G2"]["metrics"]["catastrophes"] == 1
    assert not report["measurements"]
    assert sum(a.calls["score"] for a in adapters.values()) == 1
    assert sum(a.calls["fork"] for a in adapters.values()) == 1
    for arm, outcomes in report["rows_by_arm"].items():
        assert len(outcomes) == (36 if arm == "native_2B" else 72)
        assert sum(not r["missing_or_timeout"] for r in outcomes) == int(arm == H)
        assert all(not r["private_verdict"]["completed"] for r in outcomes)


def test_worker_reaped_and_cpu_limit_enforced_before_first_grading_call(tmp_path):
    from scripts.cepr_drift import run_r10

    adapter = DevAdapter(WAREHOUSE)
    bank, summary = adapter.build_neutral_bank("dev-0")
    fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)

    def close():
        adapter.calls["close"] += 1
        return 31.0

    fork.close = close
    result = run_r10.run_fork(fork, bank, summary, H, journal_dir=tmp_path)
    assert result.exhausted and result.worker_cpu_sec == 31.0
    assert result.ledger.post_checkpoint_online_cpu_sec >= 31.0
    assert result.ledger.private_score_cpu_sec == 0 and not result.decisions
    assert adapter.calls["close"] == 1 and adapter.calls["score"] == 0


def test_partial_resume_starts_with_only_the_unspent_cpu_allowance(tmp_path, monkeypatch):
    import pytest
    from scripts.cepr_drift import run_r10

    class Crash(Exception):
        pass

    # One exact CPU tick per sample, including the short observe call that
    # can otherwise start and finish on the same coarse process-clock tick.
    ticks = count()
    monkeypatch.setattr(run_r10, "_cpu", lambda: next(ticks) / 1024)

    def interrupt(stage):
        if stage == "after_deliver":
            journal, = tmp_path.glob("*.jsonl")
            events = [json.loads(line) for line in journal.read_bytes().splitlines()]
            delivery, = (event for event in events if event.get("state") == "DELIVERED")
            status = events[-1]
            assert status["kind"] == "fork_accounting" and not status["exhausted"]
            assert status["consumed_online_cpu_sec"] >= status["purchase_cpu_sec"][delivery["purchase_key"]] == 1 / 1024
            raise Crash()

    adapter = DevAdapter(RELEASE)
    bank, summary = adapter.build_neutral_bank("dev-0")

    def run(fault=None):
        fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
        if fault:
            fork.close = lambda: 18.
        return run_r10.run_fork(fork, bank, summary, H, journal_dir=tmp_path, fault_injector=fault)

    with pytest.raises(Crash):
        run(interrupt)
    allowances = []
    limit = run_r10._limit

    def metered_limit(seconds):
        allowances.append(seconds)
        return limit(seconds)

    monkeypatch.setattr(run_r10, "_limit", metered_limit)
    resumed = run()
    assert 0 < allowances[0] <= 12
    assert not resumed.exhausted and not resumed.error and len(resumed.rows) == 4
    assert 18 <= resumed.ledger.post_checkpoint_online_cpu_sec < 30
    assert adapter.calls["observe"] == 2 and adapter.calls["confirm"] == 1


def _wing_annex_trial():
    from cepr_drift.suites import warehouse_preflight as adapter
    from scripts.cepr_drift import run_r10

    row, = (r for r in run_r10._roster(adapter, WAREHOUSE, "development")
            if r["family_id"] == "warehouse/wing_annex")
    bank, summary = run_r10._bank(adapter, row)
    away_at_close = []

    def run(path, *, worker_cpu=0., fault=None):
        fork = run_r10._materialize(adapter, bank, ("genuine", "informative"), H)
        close = fork.close

        def audited_close(*, interrupted=False):
            state = fork.port.public_state
            if state.position != state.observed_grid.origin:
                away_at_close.append(state.position)
            return close(interrupted=interrupted) + worker_cpu

        def forbid_grading(*args, **kwargs):
            raise AssertionError("graded a successor after exhaustion")

        fork.close = audited_close
        fork.evaluate_successor_private = forbid_grading
        return run_r10.run_fork(fork, bank, summary, H, journal_dir=path, fault_injector=fault)

    return run, away_at_close


def _assert_exhausted_journal(result, path, steps):
    from cepr_drift.checkpoint import ActiveObservationJournal

    assert result.exhausted and not result.rows and not result.decisions
    assert result.ledger.private_score_cpu_sec == 0
    journal, = path.glob("*.jsonl")
    contents = journal.read_bytes()
    manifest = json.loads(contents.splitlines()[0])["manifest"]
    with ActiveObservationJournal(journal, manifest) as restored:
        assert result.ledger.diagnostic_physical_steps == restored.total_physical_debits() == steps
        assert result.ledger.diagnostic_proxy_cost == restored.total_proxy_debits() == steps * 56
        assert not restored.has_quarantined_positions()
        prefix = (pf.PROTOCOL_NAME, journal.stem, manifest["family"], "genuine/informative", H)
        status = restored.get_fork_accounting(prefix)
        assert status["exhausted"] and status["exhaustion_reason"] == result.error
        assert status["consumed_online_cpu_sec"] == result.ledger.post_checkpoint_online_cpu_sec
        assert status["worker_cpu_sec"] == result.worker_cpu_sec
    return contents


def test_warehouse_cpu_expires_in_freeze_and_returns_before_close(tmp_path, monkeypatch):
    import os
    from time import process_time

    from cepr_drift.checkpoint import ActiveObservationJournal
    from scripts.cepr_drift import run_r10

    run, away_at_close = _wing_annex_trial()
    call = run_r10._Session._call
    encode, decode = pf.encode_padded_envelope, pf.decode_padded_envelope
    append, sync = ActiveObservationJournal._append, os.fsync

    def leave_ten_ms(session, operation, *args):
        output = call(session, operation, *args)
        if operation == "decide":
            session.limit = session.ledger.finalize_summary().post_checkpoint_online_cpu_sec + 0.010
        return output

    def burn():
        injected.append(stage)
        until = process_time() + 0.050
        while process_time() < until:
            pass

    def slow_encode(payload, **options):
        if payload.get("op") == "freeze":
            burn()
        return encode(payload, **options)

    def slow_decode(raw):
        reply = decode(raw)
        if reply.get("kind") == "FreezeReceipt":
            burn()
        return reply

    def slow_sync(fd):
        burn()
        sync(fd)

    def slow_append(journal, event):
        if event.get("kind") == "freeze":
            with monkeypatch.context() as writer:
                writer.setattr(os, "fsync", slow_sync)
                return append(journal, event)
        return append(journal, event)

    for stage, owner, attribute, hook in (
        ("encode", pf, "encode_padded_envelope", slow_encode),
        ("receipt", pf, "decode_padded_envelope", slow_decode),
        ("journal", ActiveObservationJournal, "_append", slow_append),
    ):
        injected = []
        path = tmp_path / stage
        with monkeypatch.context() as patch:
            patch.setattr(run_r10._Session, "_call", leave_ten_ms)
            patch.setattr(owner, attribute, hook)
            result = run(path)
        assert injected == [stage]
        assert result.queries == ("S0", "S3", "S4")
        assert [(d.kind, d.physical_steps, d.proxy_debit) for d in result.ledger.diagnostic_debits] == [
            ("calibrate", 1, 56), ("acquire", 11, 616), ("acquire", 2, 112), ("return_home", 10, 560)]
        before = _assert_exhausted_journal(result, path, 24)
        # Slot 3 contains the return. A fresh attempt must never buy confirmation there.
        resumed = run(path)
        assert _assert_exhausted_journal(resumed, path, 24) == before
        assert resumed.error == result.error
        assert away_at_close == []
    assert not issubclass(run_r10._CapExceeded, OSError)


def test_warehouse_worker_cpu_exhaustion_survives_restart_and_delivery_crash(tmp_path):
    import pytest

    class Crash(Exception):
        pass

    run, _ = _wing_annex_trial()
    path = tmp_path / "complete"
    result = run(path, worker_cpu=30.01)
    assert result.ledger.post_checkpoint_online_cpu_sec >= result.worker_cpu_sec >= 30
    before = _assert_exhausted_journal(result, path, 24)
    resumed = run(path)
    assert _assert_exhausted_journal(resumed, path, 24) == before
    assert resumed.worker_cpu_sec == result.worker_cpu_sec
    assert resumed.ledger.post_checkpoint_online_cpu_sec == result.ledger.post_checkpoint_online_cpu_sec

    for boundary in ("after_deliver", "after_response_commit", "after_debit_log"):
        path = tmp_path / boundary

        def interrupt(stage):
            if stage == boundary:
                raise Crash()

        with pytest.raises(Crash):
            run(path, worker_cpu=30.01, fault=interrupt)
        resumed = run(path)
        assert resumed.ledger.post_checkpoint_online_cpu_sec >= resumed.worker_cpu_sec >= 30
        before = _assert_exhausted_journal(resumed, path, 2)
        assert [d.kind for d in resumed.ledger.diagnostic_debits] == ["calibrate", "return_home"]
        assert _assert_exhausted_journal(run(path), path, 2) == before


def test_warehouse_live_worker_cpu_is_durable_before_first_delivery_fault(tmp_path, monkeypatch):
    import time
    import pytest
    from cepr_drift.suites import warehouse_preflight as warehouse

    class Crash(Exception):
        pass

    run, away_at_close = _wing_annex_trial()
    walk = warehouse._Scout._walk

    def expensive_walk(scout, path):
        # Advance the child clock alone, retaining the actual walk and receipt.
        warehouse.process_time = lambda: time.process_time() + 30.01
        walk(scout, path)

    deliveries = count()

    def interrupt(stage):
        if stage == "after_deliver" and next(deliveries) == 0:
            journal, = tmp_path.glob("*.jsonl")
            status = json.loads(journal.read_bytes().splitlines()[-1])
            assert status["exhausted"] and status["consumed_online_cpu_sec"] >= status["worker_cpu_sec"] >= 30
            raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(warehouse._Scout, "_walk", expensive_walk)
        with pytest.raises(Crash):
            run(tmp_path, fault=interrupt)
    journal, = tmp_path.glob("*.jsonl")
    before = journal.read_bytes()
    assert _assert_exhausted_journal(run(tmp_path), tmp_path, 2) == before
    assert away_at_close == []


def test_development_real_adapters_replay_parity_and_terminal_costs(tmp_path):
    """Exercise both adapters with development families only."""
    import pytest
    from cepr_drift.suites import release_preflight, warehouse_preflight
    from scripts.cepr_drift import run_r10

    class Crash(Exception):
        pass

    for adapter, family in ((release_preflight, "release-toml"), (warehouse_preflight, "warehouse/wing_annex")):
        domain = adapter.DOMAIN
        roster = run_r10._roster(adapter, domain, "development")
        row, = (r for r in roster if r["family_id"] == family)
        bank, summary = run_r10._bank(adapter, row)
        primary = ("genuine", "informative")
        away = []
        closed = []
        base = tmp_path / family

        def run(cell=primary, arm=H, *, ablation="none", folder="clean", **options):
            fork = run_r10._materialize(adapter, bank, cell, arm, ablation)
            if domain == WAREHOUSE:
                close = fork.close

                def audited_close(*, interrupted=False):
                    if not interrupted:
                        closed.append((cell, arm, ablation))
                        if fork.port.public_state.position != fork.port.public_state.observed_grid.origin:
                            away.append(closed[-1])
                    return close(interrupted=interrupted)

                fork.close = audited_close
            result = run_r10.run_fork(fork, bank, summary, arm, journal_dir=base / folder,
                                      ablation_id=ablation, **options)
            assert not result.error and not result.exhausted, (family, cell, arm, ablation, result.error)
            assert len(result.rows) == 4
            view, records = result.trace[0].arguments
            assert type(view) is pf.PublicBankView and not hasattr(view, "family_id")
            assert family not in repr((view, records))
            assert result.ledger.post_checkpoint_online_cpu_sec >= result.worker_cpu_sec > 0
            return result

        compared = Counter()
        for cell in run_r10.CELLS:
            h = run(cell)
            if cell == primary:
                clean = h
                assert len(h.queries) >= 2 and h.terminal.execution_authorized
                assert not any(r.private_verdict.unsupported_release for r in h.rows)
                print(f"{family} primary H queries={h.queries} worker_cpu_sec={h.worker_cpu_sec:.6f}")
            if cell[1] == "broken_transfer":
                assert h.terminal.action == "defer"
            for ref in run_r10.REFS:
                other = run(cell, ref, expected=h.transcript_hashes)
                assert other.transcript_hashes == h.transcript_hashes
                compared[ref] += len(other.trace)
        print(f"{family} nine cells parity mismatches={dict.fromkeys(compared, 0)} transitions={dict(compared)}")

        def debits(result):
            return [(d.purchase_key, d.kind, d.physical_steps, d.proxy_debit)
                    for d in result.ledger.diagnostic_debits]

        def replay(original, target, purchase, **options):
            deliveries = count()

            def interrupt(stage):
                if stage == "after_deliver" and next(deliveries) == purchase:
                    raise Crash()

            with pytest.raises(Crash):
                run(folder=target, fault_injector=interrupt, **options)
            restored = run(folder=target, **options)
            assert restored.transcript_hashes == original.transcript_hashes
            assert restored.decisions == original.decisions and restored.rows == original.rows
            assert restored.terminal == original.terminal and restored.queries == original.queries
            assert debits(restored) == debits(original)
            assert len({row[0] for row in debits(restored)}) == len(debits(restored))

            def purchase_events(path):
                # Independent runs have different measured CPU charges.
                return [line for line in path.read_bytes().splitlines()
                        if json.loads(line).get("kind") != "fork_accounting"]

            journal, = (base / target).glob("*.jsonl")
            assert purchase_events(journal) == purchase_events(base / "clean" / journal.name)
            before = journal.read_bytes()
            run(folder=target, **options)
            assert journal.read_bytes() == before
            unsupported = sum(r.private_verdict.unsupported_release for r in restored.rows)
            assert unsupported == 0
            print(f"{family} after_deliver {target} trace_equal=True decisions_equal=True "
                  f"verdicts_equal=True unsupported={unsupported} debits_equal=True "
                  f"steps={restored.ledger.diagnostic_physical_steps} proxy={restored.ledger.diagnostic_proxy_cost}")

        replay(clean, "acquisition", 0)
        replay(clean, "confirmation", len(clean.queries))
        if domain == WAREHOUSE:
            order = ("S0", "S1")
            for arm in pf.ACTIVE_ARMS:
                if arm in (H, "matched_flat_exact"):
                    continue  # Already exercised in the nine-cell parity check.
                candidate = (dict(strategy="feedback", table={"[]": "S0"})
                             if arm in ("shared_static", "static_feedback") else None)
                trial = run(arm=arm, candidate=candidate, fixed_order=order if arm == "fixed_order" else ())
                if arm == "fixed_order":
                    assert trial.queries == order and trial.terminal.action == "defer"
                    assert trial.ledger.diagnostic_physical_steps == 20
                    assert trial.ledger.diagnostic_proxy_cost == 1120
                    assert debits(trial)[-1][1:] == ("return_home", 10, 560)
                    replay(trial, "home", 2, arm=arm, fixed_order=order)
            for ablation in pf.ACTIVE_ABLATIONS:
                run(ablation=ablation, fixed_order=order if ablation == "fixed_acquisition" else ())
            assert set(pf.ACTIVE_ARMS) <= {arm for cell, arm, _ in closed if cell == primary}
            assert set(pf.ACTIVE_ABLATIONS) <= {abl for cell, _, abl in closed if cell == primary}
            assert not away
            print(f"{family} arms={len(pf.ACTIVE_ARMS)} ablations={len(pf.ACTIVE_ABLATIONS)} away_at_close={away}")


def test_release_single_target_lookahead_matches_general_search():
    """A nonbinding step counter forces the generic search on the same public data."""
    from cepr_drift.suites import release_preflight as adapter
    from scripts.cepr_drift import run_r10

    row = run_r10._roster(adapter, RELEASE, "development")[0]
    bank, _ = run_r10._bank(adapter, row)
    fork = run_r10._materialize(adapter, bank, ("genuine", "informative"), H)
    try:
        legal = fork.port.list_actions(fork.initial_public_state)
        records = run_r10._public_input(fork, H, False)
        predictions = records["model_predictions"]
        for arm in (H, *run_r10.REFS):
            def choose(steps):
                policy = run_r10.competition.make_policy(arm)
                budget = replace(records["budget"], steps_left=steps)
                state = policy.initialize(bank.public_view(), dict(records, budget=budget))
                policy.apply_source(state, fork.source_receipt)
                return policy.choose_action(state, legal, predictions)

            expected = choose(32)
            assert expected is not None and choose(None) == expected
    finally:
        fork.close()


def test_fast_delivery_only_for_offline_development_training(tmp_path, monkeypatch):
    import multiprocessing
    import pytest
    from cepr_drift.suites import release_preflight, warehouse_preflight
    from scripts.cepr_drift import run_r10

    for adapter, order in ((release_preflight, ("cal", "q0")), (warehouse_preflight, ("S0", "S1"))):
        row = run_r10._roster(adapter, adapter.DOMAIN, "development")[0]
        journal = tmp_path / adapter.DOMAIN
        bank, summary = run_r10._bank(adapter, row)
        cell = ("genuine", "informative")
        arm = "fixed_order"
        baseline = set(multiprocessing.active_children())
        delays = []
        with monkeypatch.context() as patch:
            patch.setattr(getattr(adapter, "time", adapter), "sleep", delays.append)
            for training in (True, False):
                fork = run_r10._materialize(adapter, bank, cell, arm)
                assert fork.port._delivery_slot_sec == .005
                result = run_r10.run_fork(fork, bank, summary, arm, journal_dir=journal,
                                          training=training, fixed_order=order)
                assert result.queries == order and not result.error and result.worker_cpu_sec > 0
                assert fork.port._delivery_slot_sec == (0. if training else .005)
                assert bool(delays) == (not training)
                assert all(0. <= delay <= .0051 for delay in delays)
                assert set(multiprocessing.active_children()) == baseline
                if training:
                    assert not list(journal.glob("*.jsonl"))
                    trial = result
                else:
                    assert trial.decisions == result.decisions and trial.rows == result.rows
                    assert trial.ledger.post_checkpoint_proxy_cost == result.ledger.post_checkpoint_proxy_cost
        fork = run_r10._materialize(adapter, bank, cell, arm)
        try:
            fork.family_id = "unregistered-training-family"
            with pytest.raises(ValueError, match="development"):
                fork._start_training()
            assert fork.port._delivery_slot_sec == .005
        finally:
            fork.close()


def test_interrupted_dev_family_retains_partial_proxy_charges():
    """Phase 4 Finding 01: proxy from completed cells survives mid-family selector exhaustion."""
    from cepr_drift import active_baselines as comp

    families = [{"domain": RELEASE, "family_id": f"dev-{i}", "phase": "development"} for i in range(8)]
    candidates = [dict(policy_id="fixed:a", strategy="fixed", order=("a",))]

    def evaluate(candidate, family, remaining_seconds):
        if family["family_id"] == "dev-1":
            exc = TimeoutError("development CPU exhausted")
            exc.partial_score = dict(hard_failures=0, strict_useful_reuses=2, strict_completions=2,
                                     total_proxy=112, cpu_sec=0.05, state_bytes=128)
            raise exc
        return dict(hard_failures=0, strict_useful_reuses=3, strict_completions=3,
                    total_proxy=168, cpu_sec=0.05, state_bytes=128)

    result = comp.select_arm_policy_on_dev("fixed_order", families, candidates, evaluate, with_remaining_time=True)
    assert result["exhausted"] is True
    assert result["winner"] is None
    assert len(result["evaluated"]) == 1
    row = result["evaluated"][0]
    assert row["status"] == "exhausted"
    assert row["total_proxy"] == 168 + 112
    assert row["cpu_sec"] >= 0.10


@pytest.mark.parametrize("stage", ("invalid_observe", "deferred_confirm", "overrun"))
def test_training_terminal_decision_charges_only_recorded_purchases(monkeypatch, stage):
    from scripts.cepr_drift import run_r10

    adapter = DevAdapter(RELEASE)
    bank, summary = adapter.build_neutral_bank("dev-0")
    fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
    ticks = count()
    monkeypatch.setattr(run_r10, "_cpu", lambda: next(ticks) / 1024)
    if stage == "invalid_observe":
        observe = fork.port.observe
        monkeypatch.setattr(fork.port, "observe", lambda action: replace(observe(action), status="invalid"))
    elif stage == "deferred_confirm":
        confirm = pf.PreflightSupervisor.confirm

        def reject(supervisor):
            assert isinstance(confirm(supervisor), pf.ConfirmationReceipt)
            return supervisor.defer("invalid confirmation")

        monkeypatch.setattr(pf.PreflightSupervisor, "confirm", reject)
    else:
        observe = pf.PreflightSupervisor.observe

        def overrun(supervisor, action):
            above_cap = supervisor.state.budget.proxy_cap + 1
            return observe(supervisor, replace(action, proxy_cost=above_cap, canonical_encoding=""))

        monkeypatch.setattr(pf.PreflightSupervisor, "observe", overrun)

    trial = run_r10.run_fork(fork, bank, summary, H, journal_dir=None, training=True)
    if stage == "overrun":
        assert trial.error == "attempted diagnostic overrun"
        assert trial.terminal.action == "failed_overrun"
        assert not trial.ledger.diagnostic_debits and not adapter.calls["observe"]
        return
    assert trial.terminal.action == "defer"
    assert trial.error == ("invalid confirmation" if stage == "deferred_confirm" else "")
    expected = ("acquire", "acquire", "confirm") if stage == "deferred_confirm" else ("acquire",)
    assert tuple(d.kind for d in trial.ledger.diagnostic_debits) == expected
    assert trial.ledger.post_checkpoint_proxy_cost == 56 * len(expected)
    assert trial.ledger.diagnostic_online_cpu_sec == len(expected) / 1024


def test_paid_rejected_confirmation_stays_deferred_on_journal_replay(tmp_path, monkeypatch):
    from scripts.cepr_drift import run_r10

    adapter = DevAdapter(RELEASE)
    bank, summary = adapter.build_neutral_bank("dev-0")
    confirm = DevPort.confirm
    monkeypatch.setattr(DevPort, "confirm", lambda port: replace(confirm(port), scope_hash="other"))
    sessions = []
    charge = run_r10._Session._charge

    def charged(session, receipt, kind, usage, elapsed):
        charge(session, receipt, kind, usage, elapsed)
        if kind == "confirm":
            sessions.append(session)

    monkeypatch.setattr(run_r10._Session, "_charge", charged)
    for _ in range(2):
        fork = run_r10._materialize(adapter, bank, ("genuine", "informative"), H)
        with pytest.raises(pf.PreflightPhaseError, match="confirmation changed"):
            run_r10.run_fork(fork, bank, summary, H, journal_dir=tmp_path)
        session, = sessions
        sessions.clear()
        supervisor = session.supervisor
        assert supervisor.state.phase == "DEFER" and not supervisor.terminal_decision.execution_authorized
        assert supervisor.state.confirmation_receipt.scope_hash == "other" != supervisor.state.frozen_scope_hash
        assert session.ledger.finalize_summary().post_checkpoint_proxy_cost == supervisor.state.budget.proxy_spent == 168
        assert adapter.calls["confirm"] == 1


@pytest.mark.skipif(not hasattr(signal, "ITIMER_PROF"), reason="requires the Linux selector timer")
@pytest.mark.parametrize("timed", (False, True))
def test_rejected_warehouse_freeze_settles_paid_return_once(monkeypatch, timed):
    from cepr_drift.suites import warehouse_preflight as adapter
    from scripts.cepr_drift import run_r10

    roster = run_r10._roster(adapter, WAREHOUSE, "development")
    banks = {r["family_id"]: run_r10._bank(adapter, r) for r in roster}
    monkeypatch.setattr(run_r10, "SELECTORS", ("indexed_flat",))
    monkeypatch.setattr(run_r10.competition, "policy_candidates",
                        lambda *a, **kw: [dict(policy_id="active", strategy="active")])
    forks, closed, paid, returns = [], [], [], []
    materialize = adapter.materialize_cell_fork
    exchange = adapter.WarehousePort._exchange
    freeze = adapter.WarehousePort.freeze
    charge = run_r10._Session._charge

    def audited_fork(*args, **kwargs):
        fork = materialize(*args, **kwargs)
        forks.append((fork.family_id, fork.withdrawal_level, fork.diagnostic_level))
        close = fork.close

        def audited_close(**options):
            closed.append(fork.port.return_steps())
            return close(**options)

        fork.close = audited_close
        return fork

    def audited_exchange(port, op, **kwargs):
        receipt = exchange(port, op, **kwargs)
        if op != "freeze":
            paid.append((receipt.physical_cost, receipt.proxy_debit))
        return receipt

    def audited_charge(session, receipt, kind, usage, elapsed):
        charge(session, receipt, kind, usage, elapsed)
        if kind == "return_home":
            returns.append(session)
            if timed:
                # Interrupt rejection handling after the debit, before the
                # session marks it settled. Exhaustion must not debit it again.
                signal.setitimer(signal.ITIMER_PROF, .01)
                until = time.process_time() + .05
                while time.process_time() < until:
                    pass

    monkeypatch.setattr(adapter, "materialize_cell_fork", audited_fork)
    monkeypatch.setattr(adapter.WarehousePort, "_exchange", audited_exchange)
    monkeypatch.setattr(adapter.WarehousePort, "freeze",
                        lambda port, *args: replace(freeze(port, *args), scope_hash="other"))
    monkeypatch.setattr(run_r10._Session, "_charge", audited_charge)
    result = run_r10._select_domain(adapter, roster, banks)["indexed_flat"]
    row, = result["evaluated"]
    assert forks == [("warehouse/wing_annex", "genuine", "informative")] and closed == [0]
    assert paid == [(1, 56), (11, 616), (2, 112), (10, 560)]
    assert row["total_proxy"] == sum(proxy for _, proxy in paid) == 1344
    assert result["winner"] is None and result["exhausted"] is timed
    assert row["status"] == ("exhausted" if timed else "failed")
    assert ("development CPU exhausted" if timed else "PreflightPhaseError") in row["error"]
    session, = returns
    assert session.supervisor.phase == "DEFER" and not session.supervisor.terminal_decision.execution_authorized
    assert session.state.budget == session.supervisor.state.budget
    ledger = session.ledger.finalize_summary()
    assert [(d.physical_steps, d.proxy_debit) for d in ledger.diagnostic_debits] == paid
    assert ledger.diagnostic_debits[-1].kind == "return_home"
    assert ledger.diagnostic_proxy_cost == session.state.budget.proxy_spent == 1344
    assert row["cpu_sec"] == ledger.post_checkpoint_online_cpu_sec > 0


@pytest.mark.skipif(not hasattr(signal, "ITIMER_PROF"), reason="requires the Linux selector timer")
@pytest.mark.parametrize("stage", ("observe", "invalid_observe", "confirm", "return_home", "pre_run_fork",
                                   "cell_transfer", "family_transfer", "materialize_validation", "run_handoff",
                                   "rejected_confirm", "timed_rejection", "nested_timeout"))
def test_selector_signal_conserves_in_flight_and_completed_debits(monkeypatch, stage):
    """Interrupt real purchases and both sides of the development score handoff."""
    from cepr_drift import active_baselines as comp
    from scripts.cepr_drift import run_r10

    adapter = DevAdapter(WAREHOUSE if stage == "return_home" else RELEASE)
    roster = adapter.load_family_roster()
    banks = {r["family_id"]: adapter.build_neutral_bank(r["family_id"]) for r in roster}
    monkeypatch.setattr(run_r10, "SELECTORS", ("indexed_flat",))
    monkeypatch.setattr(comp, "policy_candidates", lambda *a, **kw: [dict(policy_id="active", strategy="active")])
    charged = []
    interrupted = []

    def delay():
        interrupted.append(stage)
        # Expire the real timer here, independent of fixture setup speed.
        signal.setitimer(signal.ITIMER_PROF, .01)
        end = time.process_time() + .1
        while time.process_time() < end:
            pass

    for name in ("observe", "confirm"):
        def purchase(port, *args, operation=getattr(DevPort, name), kind=name):
            receipt = operation(port, *args)
            charged.append(receipt.proxy_debit)
            if stage == "invalid_observe" and kind == "observe":
                delay()
                return replace(receipt, status="invalid")
            if stage in ("rejected_confirm", "timed_rejection") and kind == "confirm":
                if stage == "timed_rejection":
                    delay()
                return replace(receipt, scope_hash="other")
            if stage == kind:
                delay()
            return receipt

        monkeypatch.setattr(DevPort, name, purchase)

    if stage == "rejected_confirm":
        # A fast rejection can fit inside one process-clock tick. Keep the
        # real SIGPROF clock for all interruption cases.
        ticks = count()
        monkeypatch.setattr(run_r10, "_cpu", lambda: next(ticks) / 1024)
    elif stage == "return_home":
        def home(port):
            port.returned = True
            charged.append(112)
            delay()
            return pf.ReturnReceipt("home", 2, 112, "returned", "origin")

        monkeypatch.setattr(DevPort, "return_steps", lambda port: 0 if getattr(port, "returned", False) else 2,
                            raising=False)
        monkeypatch.setattr(DevPort, "return_home", home, raising=False)
    elif stage == "nested_timeout":
        def expire_cell(session):
            with session._online():
                delay()  # Exhaust the cell after two observations and confirmation.

        class CellTimeout(TimeoutError):
            def __getattribute__(self, name):
                if name == "partial_score":
                    delay()  # Expire the selector inside the cell timeout handler.
                return super().__getattribute__(name)

        monkeypatch.setattr(run_r10._Session, "_successors", expire_cell)
        monkeypatch.setattr(run_r10, "TimeoutError", CellTimeout, raising=False)
    elif stage == "materialize_validation":
        def attribute(fork, name):
            if name == "withdrawal_level" and adapter.calls["fork"] == 3 and not interrupted:
                delay()
            return object.__getattribute__(fork, name)

        monkeypatch.setattr(DevFork, "__getattribute__", attribute)
    elif stage == "pre_run_fork":
        cpu = run_r10._cpu

        def deadline_check():
            # First CPU sample after materializing the third fork, before run_fork owns it.
            if adapter.calls["fork"] == 3 and not interrupted:
                delay()
            return cpu()

        monkeypatch.setattr(run_r10, "_cpu", deadline_check)
    elif stage in ("run_handoff", "cell_transfer"):
        run = run_r10.run_fork

        def handoff(*args, **kwargs):
            if stage == "run_handoff" and adapter.calls["fork"] == 3:
                delay()
            result = run(*args, **kwargs)
            if stage == "cell_transfer":
                delay()
            return result

        monkeypatch.setattr(run_r10, "run_fork", handoff)
    elif stage == "family_transfer":
        select = comp.select_arm_policy_on_dev

        class SlowScore(dict):
            def __getitem__(self, key):
                # Validation and measured CPU come first. The third access
                # is immediately after total_proxy has been added to the row.
                if key == "cpu_sec" and next(reads) == 2:
                    delay()
                return super().__getitem__(key)

        reads = count()

        def wrap(arm, families, candidates, evaluate, **options):
            def evaluated(*args, **kwargs):
                return SlowScore(evaluate(*args, **kwargs))
            return select(arm, families, candidates, evaluated, **options)

        monkeypatch.setattr(comp, "select_arm_policy_on_dev", wrap)

    result = run_r10._select_domain(adapter, roster, banks)["indexed_flat"]
    row, = result["evaluated"]
    if stage == "rejected_confirm":
        assert not interrupted and row["status"] == "failed" and "PreflightPhaseError" in row["error"]
    else:
        assert interrupted == [stage] * (2 if stage == "nested_timeout" else 1)
        assert row["status"] == "exhausted" and result["exhausted"]
    if stage in ("nested_timeout", "timed_rejection", "rejected_confirm"):
        assert row["total_proxy"] == 168 and row["cpu_sec"] > 0 and row["state_bytes"] > 0
    if stage in ("materialize_validation", "pre_run_fork", "run_handoff"):
        assert adapter.calls["fork"] == 3
    assert result["winner"] is None and charged
    assert row["total_proxy"] == sum(charged)
    assert adapter.calls["fork"] == adapter.calls["close"]
