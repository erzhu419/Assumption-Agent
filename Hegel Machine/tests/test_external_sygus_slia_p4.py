"""Exhaustive Soundness & Integrity Tests for External SyGuS-Comp 2019 PBE_SLIA Benchmark (P4)."""

from __future__ import annotations

from hegel_machine.cognition.external_sygus_slia_p4 import (
    P4_EXTERNAL_ARMS,
    SLIA_BASE_FEAT_DIM,
    prepare_sygus_slia_corpus,
    run_p4_single_split,
    screen_slia_c0,
    verify_slia_candidate,
)


def test_external_sygus_slia_exhaustive_c0_soundness_zero_false_refutations() -> None:
    """EXHAUSTIVE SOUNDNESS AUDIT: 0 false refutations across ALL 90 canonical pure String->String SyGuS-Comp 2019 tasks!"""
    corpus = prepare_sygus_slia_corpus(max_cands=1000)
    assert len(corpus) == 90
    assert len({pt.task.family for pt in corpus}) == 90

    tot_pairs = 0
    tot_refuted = 0
    solved_tasks = 0
    for pt in corpus:
        assert pt.base_feats.shape == (len(pt.pool), SLIA_BASE_FEAT_DIM)
        t_solved = False
        for ast in pt.pool:
            tot_pairs += 1
            pk = screen_slia_c0(ast, pt.tsum)
            if pk is not None:
                tot_refuted += 1
            passed, _ = verify_slia_candidate(ast, pt.task.constraints)
            if passed:
                t_solved = True
                assert pk is None, f"SOUNDNESS VIOLATION on {pt.task.task_id}: proof={pk} refuted passing AST {ast}!"
        if t_solved:
            solved_tasks += 1

    assert tot_pairs >= 70000
    assert tot_refuted / tot_pairs >= 0.50
    assert solved_tasks >= 20


def test_external_sygus_slia_p4_split_safety_and_cost_additivity() -> None:
    """Verify 0 soundness conflicts and exact 6-component additive wall-clock across all 9 arms & 3 regimes."""
    corpus = prepare_sygus_slia_corpus(max_cands=400)
    res = run_p4_single_split(100, corpus, arms=P4_EXTERNAL_ARMS)
    assert res["soundness_conflicts"] == 0
    for reg, r_arms in res["regimes"].items():
        for arm, st in r_arms.items():
            assert 0.0 <= st["solve_rate"] <= 1.0
            comp_sum = (
                st["archive_ingest_ms"]
                + st["cert_screen_wall_ms"]
                + st["rank_train_ms"]
                + st["rank1_update_ms"]
                + st["verif_ms"]
                + st["other_overhead_ms"]
            )
            assert abs(comp_sum - st["total_wall_ms"]) <= 1.0, f"{reg}/{arm}: sum={comp_sum} vs tot={st['total_wall_ms']}"
