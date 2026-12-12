import pytest

from ha_hegel_b2 import temporal_lemma as t


@pytest.mark.parametrize("goal,positive", [
    ("∃ x : ℕ, x > 0", True),
    ("¬ ∃ x : ℕ, x > 0", False),
    ("True ∧ ∃ x : ℕ, x > 0", False),
])
def test_top_level_only(goal, positive):
    row = dict(name="demo", formal_statement=
               f"theorem demo (h : ∃ z : ℕ, z = 0) -- : ∃ ignored\n : {goal}:= sorry")
    assert t.split_target(row)[1].startswith("∃") is positive


def test_mentions_and_budget():
    assert t.symbols("exact Foo.bar\n-- exact Ignore.me\napply g\napply exists_a") == [
        "Foo.bar", "exists_a"]
    bank = [(1, "exists_card"), (2, "exists_card"), (3, "exists_bound"),
            (4, "foo_z"), (5, "foo_y"), (6, "foo_x"), (7, "foo_w")]
    p = t.plan(bank, "∃ x : G, card x = 1")
    assert p["ranked"][0] == {"name": "exists_card", "sources": [1, 2]}
    assert p["recent"][0]["name"] == "foo_w"
    assert all(not set(c["sources"]).intersection(p["removed"]) for c in p["withdrawn"])
    assert len(p["ranked"]) == len(p["recent"]) == 4
    with pytest.raises(ValueError):
        t.tactic("foo\nexact True.intro")


@pytest.mark.skipif(not t.CACHE_PATH.exists() or not t.PILOT.exists(), reason="local pilot unavailable")
def test_timeline():
    rows, plans, history, receipts = t.prepare()
    assert len(rows) == 20 and len(receipts) == 60
    assert list(plans) == [1, 2, 5, 6, 18, 19]
    for i, table in plans.items():
        for arm, methods in table.items():
            for kind in ("ranked", "recent", "withdrawn"):
                assert len(methods[kind]) <= t.CAP
                for candidate in methods[kind]:
                    assert all(j in history[arm] and j < i for j in candidate["sources"])


@pytest.mark.parametrize("bad", ["sorryAx", "timeout", "error: invalid command", "heartbeats"])
def test_lean_fails_closed(monkeypatch, bad):
    monkeypatch.setattr(t.subprocess, "run", lambda *a, **k:
                        t.subprocess.CompletedProcess([], 0, bad, ""))
    with pytest.raises(RuntimeError):
        t.lean("example : True := by trivial")


def test_spurious_hit_rejected(monkeypatch):
    outputs = iter(["'demo' depends on axioms: [untrusted]"])
    monkeypatch.setattr(t, "lean", lambda source, deadline: next(outputs))
    row = dict(name="demo", formal_statement="theorem demo : ∃ a : ℕ, a = 0 := sorry",
               header="import Mathlib\nopen Nat")
    with pytest.raises(RuntimeError, match="axiom mismatch"):
        t.certify(dict(row, id="demo"), "exact?", None)


def test_timeout_is_unknown_not_a_miss(monkeypatch):
    def expire(*_):
        raise t.subprocess.TimeoutExpired("lean", 90)

    monkeypatch.setattr(t, "lean", expire)
    row = dict(name="demo", id="demo", formal_statement="theorem demo : ∃ a : ℕ, a = 0 := sorry",
               header="import Mathlib\nopen Nat")
    part, _ = t.check_pack(row, 1, [t.NATIVE["direct"]], "screen", t.time.monotonic()+35)
    assert "error" in part
    monkeypatch.setattr(t, "CACHE_PATH", t.Path(__file__))
    result = t.summarize([row], {1: {a: t.plan([], "∃") for a in t.ARMS}}, {}, {},
                         [part, dict(index=1, tested=[t.NATIVE["normalized"]], confirmed={})],
                         t.time.monotonic())
    assert not result["complete"]
    assert result["failures"] == [1]
    assert result["targets"][0]["native"] == {"direct": None, "normalized": False}
    assert result["n_distinct_target_tactics"] == 1


@pytest.mark.skipif(not t.CACHE_PATH.exists() or not t.PILOT.exists(), reason="local pilot unavailable")
def test_resume_exact_disjoint_coverage():
    _, plans, _, _ = t.prepare()
    _, all_jobs = t.jobs_for(plans, None)
    pairs = [(i, p) for i, jobs in all_jobs.items() for p in jobs]
    assert len(pairs) == 94
    parts = [dict(index=i, tested=[p], confirmed={}) for i, p in pairs]
    for part in parts[41:]:
        part["error"] = "timeout"
    kept, pending = t.jobs_for(plans, dict(parts=parts))
    assert kept == parts[:41]
    assert [(i, p) for i, jobs in pending.items() for p in jobs] == pairs[41:]
    with pytest.raises(ValueError):
        t.jobs_for(plans, dict(parts=parts + parts[:1]))
    with pytest.raises(ValueError):
        t.jobs_for(plans, dict(parts=parts[:-1]))


def test_provisional_hit_is_not_a_success(monkeypatch):
    monkeypatch.setattr(t, "screen", lambda item: {"exact?"})
    part, hits = t.check_pack({}, 1, list(t.NATIVE.values()), "screen", t.time.monotonic()+35)
    assert hits == ["exact?"] and "exact?" not in part["tested"]
    assert not part["confirmed"]
