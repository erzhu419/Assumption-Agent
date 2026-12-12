import pytest

from ha_hegel_b2 import spectrum as sp


def test_frozen_import_and_scope():
    src = sp.foundation()
    assert sp.digest(src) == sp.OLD
    theory = sp.THEORY.read_text()
    assert theory.startswith("import RelayFourier\n")
    assert "Integrable (signal s a) ↔ a ≠ 0 ∨ mass s = 0" in theory
    assert "(mass s = 0 ∧ -moment s = q)" in theory
    assert theory.count("#print axioms Spectrum.") == 7
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in theory


def test_compiler_output_is_checked_by_exact_name():
    s = "'Spectrum.test' depends on axioms: [propext,\n Classical.choice, Quot.sound]\n"
    assert sp.check(s, ["Spectrum.test"]) == {"Spectrum.test": sorted(sp.STANDARD)}
    for bad in (s*2, "", s.replace("propext", "sorryAx"), s.replace("Quot.sound", "extra"),
                s.replace("test", "test1")):
        with pytest.raises(ValueError):
            sp.check(bad, ["Spectrum.test"])


def test_build_uses_local_module_names_only(tmp_path):
    with pytest.raises(ValueError):
        sp.compile_text(tmp_path, "import Mathlib", "../Escape")
