import pytest
from ha_hegel_b2 import integral_recovery as it


@pytest.fixture
def row():
    if not it.ARCHIVE.is_file():
        pytest.skip("local validation cache required")
    original, attempt = it.historical()
    assert not attempt["verification"]["proved"]
    return original


def test_bound_source(row):
    body = it.extract(row, it.SOURCE.read_text())
    assert "hf.fourier_inversion hFf hc" in body
    assert "exact?" not in body


@pytest.mark.parametrize("replacement", ["Real.exp a", "Real.exp (a + 1)"])
def test_changed_target_rejected(row, replacement):
    with pytest.raises(ValueError):
        it.extract(row, it.SOURCE.read_text().replace("Real.exp (-a)", replacement))


def test_header_mismatch(row):
    with pytest.raises(ValueError):
        it.extract(dict(row, header=row["header"]+"\n"), it.SOURCE.read_text())


def test_injected_or_admitted_proof_rejected(row):
    src = it.SOURCE.read_text()
    for bad in (src.replace("  exact ht\n", "  sorry\n"), src+"\n#check False\n"):
        with pytest.raises(ValueError):
            it.extract(row, bad)
