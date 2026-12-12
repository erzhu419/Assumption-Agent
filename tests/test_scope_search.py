from itertools import combinations
from math import gcd
import pytest
from ha_hegel_b2 import scope_search as s


def test_domain_and_independent_coordinates():
    assert len(set(s.PROBES)) == 128
    assert len(set(s.GRID)) == 289
    for t, d in s.PROBES:
        assert (d > 0 or t == 1 and d == 0) and gcd(t, d) == 1
        for pair in s.GRID:
            assert s.reduced(pair, (t, d)) == s.original(pair, (t, d))
            assert s.reduced(pair, (t, d)) == s.reduced(pair, (-2*t, -2*d))


def test_vacuity_and_direction():
    assert s.reduced((0, 0), (1, 1)) == "inapplicable"
    assert s.reduced(s.SOURCE, (-1, 3)) == "forward"
    assert s.reduced((3, 1), (1, 9)) == "reverse"


def test_combinatorial_reference():
    masks = [0, 1, 2, 1, 3]
    for k, covers, total in s.count_covers(masks, 3, 4):
        groups = list(combinations(masks, k))
        assert total == len(groups)
        assert covers == sum(any(x & 1 for x in g) and any(x & 2 for x in g) for g in groups)


def test_greedy_failure_retained():
    run = s.search()
    assert run["exhaustive"] == [(0, -4), (0, 4)]
    assert run["vacuous"] == [(0, 0)]
    assert len(run["forward_only"]) == 8
    assert set(run["retained"]) - set(run["exhaustive"]) == {(-3, 3), (3, -3)}
    assert run["subsets_size_cover_total"][-1] == [4, 1, 10668000]
    assert [len(v["remaining"]) for v in run["withdrawals"]] == [36, 4, 6, 6]


@pytest.mark.skipif(not s.CACHE_PATH.is_file(), reason="needs exposed validation cache")
def test_original_binders_and_search_source():
    row = s.validation_row()
    source = s.certificate(row, s.search()["original_witness"]["coordinates"])
    assert s.negated(row) in source and "sorry" not in source
    assert "Refutations" not in source and "refute_exercise" not in source
