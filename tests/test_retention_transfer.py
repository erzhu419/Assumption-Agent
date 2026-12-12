from itertools import combinations
from statistics import mean
import pytest

from ha_hegel_b2 import kernel_transfer as kt
from ha_hegel_b2 import retention_transfer as rt


def test_rosters_are_semantically_disjoint_per_target():
    rows = list(rt.roster())
    assert len(rows) == len(set((f, t) for f, pool, t, *_ in rows)) == 64
    for _, pool, target, cal, unseen, _ in rows:
        assert set(cal).isdisjoint(unseen)
        assert set(cal+unseen) == set(pool)-{target}
        assert target not in cal+unseen
        assert len(cal) <= len(unseen) <= len(cal)+1
        assert all(rt.truth(v) == k for k, v in pool.items())


def test_uniform_expectation_and_optimum():
    failures = [3, 1, 9, 14, 24, 23]
    rates = [rt.miss(failures, xs) for xs in combinations(range(5), 2)]
    assert rt.miss(failures, None, 2, 5) == pytest.approx(mean(rates))
    assert rt.miss(failures, rt.choose(failures, "optimal", 2, 5)) == min(rates)
    for method in rt.METHODS:
        if method not in ("none", "uniform"):
            xs = rt.choose([1, 3], method)
            assert len(set(xs)) == len(xs) == 4
            assert rt.miss([0], xs) == 1


def test_column_order_can_flip_rare():
    covers = ["abcd", "aef", "bcdgh", "be", "cfh", "dfgh"]
    def sig(c):
        return sum(1 << i for i, v in enumerate(covers) if c in v)
    train = [sig(c) for c in "abcdefgh"]
    assert len(set(train)) == 8 and min(map(int.bit_count, train)) == 2
    assert rt.miss(train, rt.choose(train, "rare", 2, 6)) == .25
    assert rt.miss(train, rt.choose(train, "greedy", 2, 6)) == 0
    assert rt.miss(train, rt.choose(train[4:]+train[:4], "rare", 2, 6)) == 0


def test_fail_closed():
    with pytest.raises(ValueError):
        rt.choose([0], "rare")
    with pytest.raises(ValueError):
        kt.table([1, 1, 1, 0, 1])
    with pytest.raises(ValueError):
        kt.source([])


def test_valid_shift_required():
    row = dict(family="small", target=[0, 1, 0, 5, 1], calibration=[0, 1, 1, 5, 1],
               heldout=[0, 1, 2, 5, 1], valid=[0, 1, 5, 5, 1])
    assert "transfer_000" in kt.row_certificate(0, row)
    row["valid"] = row["target"]
    with pytest.raises(ValueError):
        kt.row_certificate(0, row)
