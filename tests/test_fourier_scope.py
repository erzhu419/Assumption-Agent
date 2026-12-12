import pytest
from ha_hegel_b2 import fourier_scope as f
from ha_hegel_b2.integral_recovery import ARCHIVE


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="local validation receipt required")
def test_specialization_uses_original_statement():
    row, _ = f.historical()
    source, removed = f.bind(row, f.LAW.read_text())
    assert row["formal_statement"].removesuffix("sorry")+"by" in source
    assert source.count("#print axioms ") == len(f.NAMES) == 14
    assert f.SPECIALIZE in source and f.SPECIALIZE in removed
    assert "theorem cosine_limit_regular " not in removed
    assert "sorry" not in source and "admit" not in source


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="local validation receipt required")
def test_prohibit_source_answer_and_signature_drift():
    row, _ = f.historical()
    with pytest.raises(ValueError):
        f.bind(row, f.SOURCE.read_text())
    with pytest.raises(ValueError):
        f.bind(dict(row, formal_statement=row["formal_statement"].replace("0 < a", "0 ≤ a")),
               f.LAW.read_text())
