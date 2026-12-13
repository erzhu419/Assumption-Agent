"""Additional public-interface controls for projected exits and retained data."""

from dataclasses import replace
from inspect import getclosurevars
import runpy

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.types import challenge_sha256


_fixtures = runpy.run_path("tests/cepr_drift/test_hard_safety_refutation_and_twin_blanket.py")
Repair, field, labeled, OLD, PASS, UNSAFE = (
    _fixtures[k] for k in ("Repair", "field", "labeled", "OLD", "PASS", "UNSAFE")
)


def test_projected_fallback_replays_obligations_even_before_the_first_veto():
    seed = {"rule": "def rule(x): return 1"}
    backup = {"rule": "def rule(x): return 0"}
    engine = HegelCEPREngine()
    view = replace(labeled(0, seed=seed), ignorable_context_keys={"note"},
                   public_val_slices=({"ban": "backup"},),
                   val_slice_verifier=lambda b: UNSAFE if b == backup else PASS)
    assert engine.run_episode(view, Repair()).components == seed
    assert not engine._refuted(view, backup)
    tagged = replace(OLD, keys=OLD.keys | {"note"})
    query = replace(field(view, 1, tagged), safe_fallback=lambda _: backup,
                    public_verifier=lambda b: UNSAFE if b == seed else PASS)
    assert not engine.run_episode(query, Repair()).execution_authorized
    assert engine._refuted(view, backup) and engine._refuted(query, backup)


def test_projection_cannot_clear_a_different_literal_challenge():
    seed = {"rule": "def rule(x): return 1"}
    engine = HegelCEPREngine()
    good = replace(labeled(0, seed=seed), ignorable_context_keys={"note"},
                   verifier_versions=(("training", "v1"),))
    assert engine.run_episode(good, Repair()).components == seed
    bad = replace(good, step_idx=1, public_verifier=lambda _: UNSAFE,
                  safe_fallback=lambda _: {"rule": "def rule(x): return 0"})
    assert not engine.run_episode(bad, Repair()).execution_authorized
    tagged = replace(OLD, keys=OLD.keys | {"note"})
    expanded = replace(good, step_idx=2, observable_contexts=(tagged,))
    assert not engine.run_episode(expanded, Repair()).execution_authorized
    assert engine._refuted(good, seed)
    assert engine.run_episode(replace(good, step_idx=3), Repair()).components == seed


@pytest.mark.parametrize("local", [False, True])
def test_detached_verifier_data_and_tamper_check_outside_public_rows(local):
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    book = {"constraints": [{"ban": ["draft"]}]}

    def validate(bundle):
        return UNSAFE if bundle["rule"] in book["constraints"][0]["ban"] else PASS

    view = replace(labeled(0), public_val_slices=({"input": 3},),
                   val_slice_verifier=validate)
    assert engine.run_episode(view, Repair()).execution_authorized
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    book["constraints"][0]["ban"].clear()
    assert receipt.intact()
    assert not receipt.verifier({"rule": "draft"}).safety_verified
    owned = getclosurevars(receipt.verifier).nonlocals["book"]
    owned["constraints"][0]["ban"].clear()
    assert not receipt.intact()
    result = engine.run_episode(field(view, 1), Repair())
    assert result.public_verdict.is_infra_error and not result.execution_authorized


def test_uninspectable_binding_declines_admission():
    engine = HegelCEPREngine()
    secret = object()
    view = replace(labeled(0), public_verifier=lambda _: PASS if secret else UNSAFE)
    result = engine.run_episode(view, Repair())
    assert not result.execution_authorized and result.public_verdict.is_infra_error
    assert not engine.hard_obligations and not engine.anchors


@pytest.mark.parametrize("key", [1, 2.0, False, None])
def test_nested_non_string_challenge_keys_are_rejected_before_serialization(key):
    with pytest.raises(TypeError):
        challenge_sha256([({"input": [{key: True}]},)])
