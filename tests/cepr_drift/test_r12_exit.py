"""Round 12 public-contract regressions for 48fd7dc8bd479b66292f2060cafd8e0a42ef3837.

Run from the repository root with its test dependencies installed.
    python -m pytest -q /path/to/test_cepr_r12_exit.py --tb=short

All fixtures are synthetic or the labeled wing_annex development prefix.
No controlled outcomes, real pilot fixtures, live calls, selection or archive writes.
"""
from dataclasses import replace
from functools import partial
import runpy

import pytest

from cepr_drift import active_baselines as arms, preflight as pf
from cepr_drift.suites import warehouse_preflight as w
from scripts.cepr_drift import run_r10 as runner

EXACT = ("hegel_cepr_active", "matched_flat_exact", "indexed_flat_forced_to_H_policy")


@pytest.mark.parametrize("local", [False, True], ids=["exhaustive", "local"])
@pytest.mark.parametrize("reuse", ["after_admission", "after_view"])
def test_validation_row_stays_aligned_with_retained_verifier(local, reuse):
    # P0-02. The caller reuses a row. A nested partial reads that same row.
    f = runpy.run_path("tests/cepr_drift/test_r11_closure.py")
    Repair, passed, failed = f["Repair"], f["PASS"], f["UNSAFE"]
    engine = f["HegelCEPREngine"](enable_blanket_cutoff=local)
    seed = {"a": "a0", "b": "b0"}
    candidate = dict(seed, b="b1")
    row = {"input": 0, "ban": ["b1"]}

    def rule(record, bundle):
        return failed if bundle["b"] in record["ban"] else passed

    check = partial(rule, row)

    def validate(bundle):
        return check(bundle)

    view = replace(f["labeled"](0, seed=seed), public_val_slices=(row,),
                   val_slice_verifier=validate, verifier_versions=(("validation", "v1"),))
    assert not view.val_slice_verifier(candidate).safety_verified
    if reuse == "after_view":
        row["ban"][0] = "b2"
    initial = engine.run_episode(view, Repair())
    if not initial.execution_authorized:
        assert not any(o.partition == "validation" for o in engine.hard_obligations)
        return  # An unsupported binding may be declined.
    if reuse == "after_admission":
        row["ban"][0] = "b2"
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    assert receipt.view.public_val_slices[0]["ban"] == ["b1"]
    intact = receipt.intact()
    accepts = receipt.verifier(candidate).safety_verified
    result = engine.run_episode(f["repair_view"](2, seed, "b"), Repair(b="b1"))
    uses_b1 = result.execution_authorized and result.components.get("b") == "b1"
    assert not ((intact and accepts) or uses_b1), (intact, accepts, result.components, uses_b1)


@pytest.mark.parametrize("arm", EXACT)
@pytest.mark.parametrize("variant", ["covering", "other", "empty", "no_evidence"])
def test_active_replacement_covers_the_withdrawn_use(arm, variant):
    # P0-04. The production active replacement has explicit scope and evidence.
    family = "warehouse/wing_annex"
    assert family in {r["family_id"] for r in w.load_family_roster("development")}
    root = w.roots.get_root(family)
    entries = w._declared_prefix(root, "controlled_offline")
    bank = pf.SignedBank.create(pf.PROTOCOL_NAME, family, w.DOMAIN, entries)
    records = w._records(root, entries, w._survey(root))
    records["budget"] = w._public_start(root, "genuine", entries).budget
    policy = arms.make_policy(arm)
    state = policy.initialize(bank.public_view(), records)
    _, b, a, _ = w._requests()
    policy.apply_source(state, w.UPDATES["genuine"])
    assert not policy.successor(state, a).execution_authorized
    assert policy.successor(state, b).execution_authorized
    changes = {"covering": {}, "other": {"scope_tags": ("consumer_b",)},
               "empty": {"scope_tags": ()}, "no_evidence": {"evidence_sha256": ""}}
    update = replace(w.UPDATES["reinstated"], **changes[variant])
    try:
        policy.apply_source(state, update)
    except (ValueError, pf.PreflightPhaseError):
        assert variant != "covering"
    assert policy.successor(state, b).execution_authorized
    decision = policy.successor(state, a)
    assert decision.execution_authorized is (variant == "covering"), (variant, state.restored_consumers)


@pytest.mark.parametrize("obligation_id", ["o-a", "o-extra"])
def test_standalone_confirmation_covers_the_bank_ids(obligation_id):
    # P0-05. Compare the default supervisor to the frozen runner's bank check.
    dev = runpy.run_path("tests/cepr_drift/test_r11_runtime.py")
    adapter = dev["DevAdapter"](dev["RELEASE"])
    bank, _ = adapter.build_neutral_bank("dev-0")
    fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=EXACT[0])
    try:
        state = fork.initial_public_state
        assert bank.lookup("a").obligation_ids == ("o-a",)
        refs = tuple(replace(o, obligation_id=obligation_id) if o.bundle_sha256 == "a" else o
                     for o in state.obligation_refs)
        expected, _ = runner._veto(bank, refs, "a")
        assert expected is (obligation_id == "o-a")
        try:
            supervisor = pf.PreflightSupervisor(fork.port, replace(state, obligation_refs=refs))
            if not supervisor.freeze("a", "lo").frozen_ok:
                assert not expected
                return
            assert supervisor.confirm().confirmed
            decision = supervisor.accept()
        except (ValueError, pf.PreflightPhaseError):
            assert not expected
            return
        assert decision.execution_authorized is expected, (obligation_id, decision)
    finally:
        fork.close()
