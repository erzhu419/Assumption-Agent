import pytest
from ha_hegel_b2 import radius_basis as r


def test_rare_candidate_wins_before_bulk():
    steps = r.rare_first([0b111, 0b1001, 0b110], 2)
    assert [(s['target_index'], s['probe_index']) for s in steps] == [(3, 1), (1, 0)]
    assert steps[-1]['unrefuted_invalid'] == 0
    assert r.rare_first([], 4) == []
    assert r.rare_first([15, 1], 0) == []
    with pytest.raises(ValueError):
        r.rare_first([-1], 4)


def test_changed_file_fails_closed(tmp_path):
    bad = tmp_path / "scope.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        r.frozen_table(bad)


def test_law_only_changes_radius():
    old = "(h₃ : 3 * r = 2 * ‖x - b‖)"
    row = dict(formal_statement=f"theorem exercise_1_19 {old} : ‖x - b‖ = r := sorry")
    assert r.corrected(row) == "theorem corrected_016 (h₃ : 3 * r = 2 * ‖b - a‖) : ‖x - b‖ = r := "
    with pytest.raises(ValueError):
        r.corrected(dict(formal_statement=row['formal_statement'].replace(old, "")))


@pytest.mark.skipif(not r.TABLE.exists(), reason="requires R4 local receipt")
def test_retention_and_all_ablations():
    result = r.analyze(r.frozen_table())
    assert result['selected'] == [(-1, 3), (1, 1), (1, 9), (5, 9)]
    assert result['survivors'] == result['exhaustive'] == [(0, -4), (0, 4)]
    assert [s['support'] for s in result['steps']] == [1, 1, 1, 2]
    assert [len(s['survivors']) for s in result['controls']] == [4, 36, 8, 4, 4]
    assert all(c['extra'] for c in result['controls'])


@pytest.mark.skipif(not r.TABLE.exists(), reason="requires R4 local receipt")
def test_control_proofs_bound_to_selected_set():
    result = r.analyze(r.frozen_table())
    source, names = r.bind(result, r.validation_row())
    assert "sorry" not in source and "admit" not in source
    assert "counter_greedy" in names and "selected_exact" in names
    assert len(names) == 20 and source.count("#print axioms ") == 20
    assert source.count('import Mathlib') == 1
    result['controls'][0]['extra'].clear()
    with pytest.raises(ValueError):
        r.bind(result, r.validation_row())
