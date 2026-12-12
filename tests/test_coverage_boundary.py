from itertools import combinations
from ha_hegel_b2 import coverage_boundary as b


def test_fresh_panel():
    assert [len(g) for g in b.domains()] == [242, 160, 62, 528]
    for family, target, cal, unseen in b.panel():
        assert 0 < target < 2**32-1
        assert target not in set(cal+unseen)
        assert len(set(cal+unseen)) == len(cal)+len(unseen)


def test_reversal_even_without_duplicate_columns():
    failures = [3, 11, 5, 13, 2, 4]
    g = b.choose(failures, "greedy", 2, 4)
    r = b.choose(failures, "rare", 2, 4)
    choices, count, flag = b.switch(failures, g, r)
    assert count == 2 and flag
    assert choices["certified"] == r == (1, 2) and g == (0, 1)
    assert b.miss(failures, r) == 0 < b.miss(failures, g)
    assert b.miss([1], r) == 1 > b.miss([1], g)


def test_overload_and_no_borrowing():
    failures = [1<<i for i in range(5)] + [1 | (1 << i) for i in range(5, 10)]
    g, r = [b.choose(failures, m, width=10) for m in ("greedy", "rare")]
    strategies, n, override = b.switch(failures, g, r)
    assert n == 5 and not override and all(x == g for x in strategies.values())
    for xs in combinations(range(10), 4):
        assert b.miss(failures, xs) > 0


def test_certified_monotone_on_small_instance_space():
    for data in combinations(range(1, 16), 4):
        greedy, rare = [b.choose(data, m, 2, 4) for m in ("greedy", "rare")]
        kept = b.switch(data, greedy, rare)[0]["certified"]
        assert b.miss(data, kept) <= b.miss(data, greedy)
        assert len(set(kept)) == 2
