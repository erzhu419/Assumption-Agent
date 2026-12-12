"""Meta-data parsing and ranking without trusted benchmark answers."""
import pytest

from ha_hegel_b2 import public_index as idx


def test_select_by_exact_overlap_with_stable_ties():
    data = "P\nI\nO\nPUB 4\tEq\tZ.a\tEq\tNat\nPUB 4\tEq\tA.b\tEq\tNat\nPUB 3\tEq\tB\tEq\nEND\n"
    counts, per_head, names = idx._pool(data, ["Eq"])
    assert counts["theorems"] == 6 and per_head["Eq"]["candidates"] == 3
    q = {"index": 2, "head": "Eq", "goal_constants": ["Nat", "Eq"]}
    ans = idx._rank(q, names["Eq"])
    assert ans["name"] == "A.b" and ans["ties"] == 2
    assert ans["score"] == 1 and ans["tactic"] == "apply A.b <;> exact?"
    assert ans == idx._rank(q, dict(reversed(names["Eq"].items())))


def test_exclusions_are_counted_and_empty_pool_abstains():
    counts, heads, names = idx._pool("PUB 3\tEq\tbad-name\tEq\nPUB 3\tEq\tsorry\tEq\nEND\n", ["Eq"])
    assert counts["candidates"] == 0
    assert sum(heads["Eq"]["excluded"].values()) == 2
    q = {"index": 1, "head": "Eq", "goal_constants": ["Eq"]}
    assert idx._rank(q, names["Eq"])["name"] is None


@pytest.mark.parametrize("data", [
    "P\n", "P\nEND\nI\n", "PUB 3\tEq\tA\tEq\nPUB 3\tEq\tA\tEq\nEND\n",
    "PUB 5\tEq\tA\tEq\nEND\n", "PUB 3\tEq\tA\tNat\nEND\n",
    "PUB 3\tIff\tA\tIff\nEND\n", "skip\nEND\n", "END\n",
])
def test_incomplete_or_malformed_data(data):
    with pytest.raises(ValueError):
        idx._pool(data, ["Eq"])


def test_rejects_historical_name_before_any_scan():
    with pytest.raises(ValueError, match="Invalid query fields"):
        idx.select([{"index": 1, "head": "Eq", "goal_constants": ["Eq"], "name": "leak"}])
