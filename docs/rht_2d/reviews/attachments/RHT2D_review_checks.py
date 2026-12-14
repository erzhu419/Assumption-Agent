"""Reproduce the offline checks for commit 3793ffac84dfd1680bc411184629325696e68ade.

Run from the repository root with PYTHONPATH=. python /path/to/RHT2D_review_checks.py
Use --matrix to repeat all 400 scripted episodes as well. No live model calls.
Assertions describe the reviewed snapshot, including its failures. On a fixed
version some assertions should change. The program does not edit project files.
"""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import sys

sys.path.insert(0, str(Path.cwd()))
from rht_2d.arenas import HyperProtoArena as T1, StatefulServiceArena as T2
from rht_2d.arenas.hyper_proto import HyperEpisodeSpec, HyperTask
from rht_2d.contracts import WithdrawalReceipt
from rht_2d.engine import RHT2DEngine
from rht_2d.llm import ScriptedProposer
from rht_2d.runner import run_multi_seed_suite, MODES


def run(e, n):
    return [e.run_episode(k) for k in e.arena.episode_ids()[:n]]


def bad_slot():
    class Broken(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            p = super().invent_probe_and_predicate(bundle)
            p["solver_code"] = "def solve(public,features,probe_results):\n    return features['missing']"
            return p

    # A deliberately narrow diagnostic intervention after the first failure:
    # remove only the pending slot. The original engine must request a new
    # proposal, at its normal price. This is not the proposed health protocol.
    def arm(evict):
        e = RHT2DEngine(T1.build_standard_stream(42), "full_no_diag", Broken())
        rows = []
        for i, name in enumerate(e.arena.episode_ids()[:8]):
            row = e.run_episode(name)
            rows.append(row)
            if evict and i == 0:
                e._methods[row["family_tag"]].programs.pop("solver_code")
        errors = Counter(r["code_digest"] for row in rows for r in row["receipts"]
                         if r["kind"] == "solve" and r["error_kind"] == "execution_error")
        return dict(bad_digest_counts=dict(errors), abstain=sum(x["abstained"] for x in rows),
                    calls=[x["llm_calls"] for x in rows], error_log_rows=sum("solver_errors" in x for x in rows),
                    optimal=sum(x["optimal"] for x in rows), G=round(sum(x["G_tau"] for x in rows), 4))
    base, removed = arm(False), arm(True)
    assert base["abstain"] == 8 and list(base["bad_digest_counts"].values()) == [8]
    assert removed["abstain"] < base["abstain"]
    return dict(original=base, remove_pending_solver_once=removed)


def bridge():
    tasks = [HyperTask(str(i), frozenset(p), 2) for i, p in enumerate(["ab"]*3 + ["cd"]*2)]
    stream = [HyperEpisodeSpec(str(i), i, "A", tuple("abcdef"), 2, 10., tasks,
                               [frozenset("ab")] if i else [], "shared_bus",
                               frozenset(t.task_id for t in tasks)) for i in range(2)]
    arena = T1(stream)
    rows = run(RHT2DEngine(arena, "full_no_diag"), 2)
    last = rows[-1]
    rescored = arena.check_bridge_probe("1", {"invariant": "replica_matches_production"})
    assert last["bridge_consistent"] and not rescored.payload["bridge_consistent"]
    assert last["utility"] == 1 and last["max_possible_utility"] == 2
    return dict(U=[r["utility"] for r in rows], second_max=last["max_possible_utility"],
                canaries=[sum(a["kind"] == "canary" for a in r["receipts"]) for r in rows],
                cached=last["bridge_consistent"], posthoc=rescored.payload["bridge_consistent"],
                diagnosis=last["diagnoses"][-1]["classification"],
                posterior=last["diagnoses"][-1]["posterior"])


def calibration():
    class Unverified(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            p = super().invent_probe_and_predicate(bundle)
            p["probe_code"] = """def run_probe(replica, context):
    return {'resolved':True,'calibration':{'ready':True},
            'best_actions':context['public']['available_actions'][:2]}"""
            return p
    e = RHT2DEngine(T1.build_standard_stream(42), "full_no_diag", Unverified())
    rows = run(e, 3)
    reads = sum(r["method"] == "read_channel" for row in rows
                for r in e.arena.open_replica(row["episode_id"]).inspect_state()["history"])
    assert reads == 0 and rows[0]["calibration"]["ready"] and not rows[-1]["optimal"]
    return dict(channel_reads=reads, ready=[x["calibration"] for x in rows],
                last_optimal=rows[-1]["optimal"], last_reported_regret=rows[-1]["regret"])


def credit_and_receipts():
    e = RHT2DEngine(T1.build_standard_stream(42), "full")
    rows = run(e, 20)
    def rid(i, kind):
        return next(r["receipt_id"] for r in rows[i]["receipts"] if r["kind"] == kind)
    ticket = WithdrawalReceipt("review", rows[8]["solver_id"], rid(0, "predicate"),
                               rid(1, "predicate"), rid(5, "production"), rid(2, "predicate"))
    passed = e.graph.proof.verify_withdrawal(ticket)
    assert passed and rows[5]["solver_id"] != rows[8]["solver_id"]
    assert rows[17]["baseline_action"] == rows[17]["actions"] and rows[17]["D_tau"] == 6.2
    assert rows[5]["regret"] == 0 and rows[5]["utility"] == 2 < rows[5]["max_possible_utility"]
    return dict(unrelated_withdrawal_accepted=passed,
                ep05=[rows[5][k] for k in ("regret", "utility", "max_possible_utility")],
                ep17={k: rows[17][k] for k in ("actions","baseline_action","probe_cost","llm_cost",
                                                "baseline_payoff","utility","D_tau")},
                S3_canaries=sum(a["kind"]=="canary" for r in rows[9:12] for a in r["receipts"]),
                S3_negative_rows=sum(r["bridge_consistent"] is False for r in rows[9:12]))


def order_and_information():
    obs = [dict(actions=list("ABC"), utility=0), dict(actions=list("BAC"), utility=1)]
    history = [dict(method="step_batch", ok=True, payload=dict(selected_actions=r["actions"],
                    utility=r["utility"])) for r in obs]
    w = NS(prior_observations=[], observation_receipts=[])
    merged = RHT2DEngine._merge_observations(w, dict(observations=obs),
                NS(inspect_state=lambda: dict(history=history)), NS(receipt_id="simulated"))
    assert merged["observations"] == [dict(actions=list("ABC"), utility=1)]

    def result(x, s, d, word, reverse=False):
        assert word[-1] == 'C'
        seq = word[:-1][::-1] if reverse else word[:-1]
        for op in seq:
            x = (x + s*d if op == 'A' else -x) % 3
        return int(x == 0)
    triples = []
    for x, s, d in product([1, -1], repeat=3):
        u, v = (result(x, s, d, seq) for seq in ("ABC","BAC"))
        assert u+v == 1 and u == int(d*x == -s) and result(x,s,d,"ABC",True)==v
        triples.append((s, d*x, u))
    def entropy(indices):
        total = len(triples)
        freq = Counter(tuple(t[i] for i in indices) for t in triples)
        return -sum((n/total)*math.log2(n/total) for n in freq.values())
    def info(i):
        return entropy(i)+entropy([2])-entropy(i+[2])
    bits = [info(i) for i in ([0],[1],[0,1])]
    assert bits == [0.,0.,1.]
    return dict(input_ordered=obs, merged=merged["observations"], information_bits=bits,
                x1=[result(1,1,1,k) for k in ("ABC","BAC")],
                x2=[result(-1,1,1,k) for k in ("ABC","BAC")])


def oracle_and_twins():
    data = {}
    for arena in [T1, T2]:
        for seed in [42,43]:
            a = arena.build_standard_stream(seed)
            maxima = []
            for name in a.episode_ids():
                v = a.observe_public(name)
                maxima.append(a.execute_production(name,v.available_actions[:v.action_budget]).max_possible_utility)
            idx = list(range(6,15)) if arena == T1 else [5,6,8,18,19]
            data[arena.__name__+str(seed)] = dict(total=sum(maxima), per_episode=maxima)
            if seed == 42:
                assert sum(maxima[i] for i in idx) == 21
    arena = T1.build_standard_stream(42)
    views, readings, outcomes = [], [], []
    for name in ["ep_03","ep_04"]:
        view = arena.observe_public(name)
        views.append({k:v for k,v in vars(view).items() if k not in ("step_index","episode_id")})
        rep = arena.open_replica(name)
        readings.append([rep.read_channel(c).payload["encoded_signal"] for c in view.context["channel_ids"]])
        outcomes.append(rep.step_batch(["a0","a2"]).payload["utility"])
    assert views[0] == views[1] and readings[0]==readings[1] and outcomes == [2,0]
    return dict(maxima=data, twin_channels=readings, twin_paired_payoffs=outcomes)


def matrix():
    results = {}
    for name in ("hyper_proto","stateful_service"):
        result = run_multi_seed_suite(MODES, [42,43], ScriptedProposer, None, arena_name=name)
        detail = {}
        for seed, rep in result["per_seed"].items():
            detail[str(seed)] = {}
            for arm in ("full","full_no_diag"):
                rows = rep["arms"][arm]["episodes"]
                detail[str(seed)][arm] = dict(S5=rep["arms"][arm]["phases"]["S5"],
                   clean_return=sum(x["limiting_case"] and x["optimal"] and not x["llm_calls"]
                                    and not x["probe_cost"] for x in rows[12:15]))
        results[name] = dict(aggregate=result["aggregate"], details=detail)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",action="store_true")
    args = p.parse_args()
    report = {f.__name__: f() for f in (bad_slot,bridge,calibration,credit_and_receipts,
                                      order_and_information,oracle_and_twins)}
    if args.matrix:
        report["scripted"] = matrix()
    print(json.dumps(report,indent=2,ensure_ascii=False))
