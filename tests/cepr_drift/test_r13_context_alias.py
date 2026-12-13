"""P0-02 regression at 860230e72cfa374be6d7b3cd5d0167fc8c3fcefd.

From the repository root, run
    python -m pytest -q /path/to/test_cepr_r13_context_alias.py --tb=short

This uses the synthetic R12 validation fixture with one extra level of
indirection. Both after_view cases fail at the pin. Both controls pass.
"""
from dataclasses import dataclass, field, replace
from functools import partial
import runpy

import pytest

from cepr_drift.types import ObservableContext


@dataclass(frozen=True)
class CaseContext(ObservableContext):
    row: dict = field(default_factory=dict, compare=False)


@pytest.mark.parametrize("local", [False, True], ids=["exhaustive", "local"])
@pytest.mark.parametrize("reuse", ["after_admission", "after_view"])
def test_context_row_stays_aligned(local, reuse):
    f = runpy.run_path("tests/cepr_drift/test_r11_closure.py")
    Repair, passed, failed = f["Repair"], f["PASS"], f["UNSAFE"]
    engine = f["HegelCEPREngine"](enable_blanket_cutoff=local)
    seed = {"a": "a0", "b": "b0"}
    candidate = dict(seed, b="b1")
    row = {"input": 0, "ban": ["b1"]}

    def rule(context, bundle):
        return failed if bundle["b"] in context.row["ban"] else passed

    check = partial(rule, CaseContext("meter", row=row))

    def validate(bundle):
        return check(bundle)

    view = replace(f["labeled"](0, seed=seed), public_val_slices=(row,),
                   val_slice_verifier=validate, verifier_versions=(("validation", "v1"),))
    assert not view.val_slice_verifier(candidate).safety_verified
    if reuse == "after_view":
        row["ban"][0] = "b2"
    initial = engine.run_episode(view, Repair())
    if not initial.execution_authorized:
        # The R12 contract permits declining an unsupported binding.
        assert not any(o.partition == "validation" for o in engine.hard_obligations)
        return
    if reuse == "after_admission":
        row["ban"][0] = "b2"
    assert validate(candidate).safety_verified
    receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
    recorded = tuple(receipt.view.public_val_slices[0]["ban"])
    intact = receipt.intact()
    accepts = receipt.verifier(candidate).safety_verified
    result = engine.run_episode(f["repair_view"](2, seed, "b"), Repair(b="b1"))
    uses_b1 = result.execution_authorized and result.components.get("b") == "b1"
    assert recorded == ("b1",)
    assert not ((intact and accepts) or uses_b1), (
        f"{recorded=} {intact=} {accepts=} {result.execution_authorized=} {result.components=}"
    )
