import pytest
from ha_hegel_b2.continuation_cost import MODES, encode, decode, replay


@pytest.mark.parametrize("mode", MODES)
def test_unicode_roundtrip_and_parent(mode):
    prefix = "have h : ℝ := 0\n" * 10 + "have hx := h"
    old, new = prefix + "\nunknown\n", prefix + "\nexact hx\n"
    patch = encode(mode, old, new, prefix)
    assert decode(old, patch) == new
    if mode != "full":
        assert patch[0] != ord("F")
        with pytest.raises(ValueError, match="parent"):
            decode(old + "x", patch)
    assert encode(mode, old, "短", prefix)[:1] == b"F"


def test_all_saved_continuations():
    r = replay()
    assert r["trajectories"] == 60 and len(r["events"]) == 81 and len(r["paired"]) == 4
    assert all(x["sizes"][mode] <= x["sizes"]["full"] for x in r["events"] for mode in MODES)
