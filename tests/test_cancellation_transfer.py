import pytest
from ha_hegel_b2 import cancellation_transfer as ct


def test_composed_and_withdrawn_bindings():
    source = ct.LAW.read_text()
    helpers = ct.TRANSFER.read_text()
    linked, withdrawal = ct.assemble(source, helpers)
    assert linked.count("import Mathlib") == 1
    assert linked.count("#print axioms ") == len(ct.NAMES) == 11
    assert linked.index("theorem cosine_transform_pos") < linked.index("theorem transfer_cancellation")
    for name in ("cosine_transform_pos", "singular_not_integrable"):
        assert "theorem " + name not in withdrawal and name in withdrawal
    for name in ct.NAMES:
        assert "theorem " + name in linked
    assert "sorry" not in linked and "admit" not in linked and "native_decide" not in linked


def test_mismatched_law_rejected():
    with pytest.raises(ValueError):
        ct.assemble(ct.LAW.read_text().replace("0 < a", "0 ≤ a"), ct.TRANSFER.read_text())


def test_residual_positivity_is_required():
    assert "0 < a →" in ct.TRANSFER.read_text()
    assert "Integrable (fun x : ℝ => (1 - Real.cos (b*x)) / x^2)" in ct.BINDINGS
