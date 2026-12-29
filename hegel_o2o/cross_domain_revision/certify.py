"""CPU-only XPSR qualification. No split loader, model weights or network."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
import re

from ..schema_lift import verify_impossibility_witness
from .domain_views import make_fixture, verify_lift
from .dp_certifier import certify_dp, compile_current_dp_policy, solve_current_dp
from .families import generate_train_worlds, generate_xpsr96_worlds
from .interventions import pre_discovery_scores, run_interventions
from .memory import memory_text, verify_current_anti_steganography, verify_lossless_parity
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode, run_t6_from_common_prefix
from .rl_signal import run_r0_audit, run_r1_verifier_self_check
from .teachers import (
    CurrentBlindTeacher, CurrentSafeTeacher, GenericPublicTeacher, HegelPublicTeacher,
)
from .types import (
    ARMS, COST_L, COST_O, COST_R, COST_S, COST_W, COSTS, DOMAINS, H, LAMBDA_C,
    MAX_MEMORY_TOKENS, MAX_PROMPT_TOKENS, SHOCKS, CapabilityCounters, Command,
)

_GATE_NAMES = (
    "Construction", "Necessity", "Conservative lift", "Current aliasing",
    "Equal power", "Operational correctness", "Economic separation", "Mechanism",
    "Anti-shortcut", "Integrity", "Token feasibility",
)


def _construction(worlds):
    cube = Counter(product(range(2), repeat=3))
    schedule = Counter()
    bands = Counter()
    coefficients = defaultdict(set)
    balanced = True
    for d in DOMAINS:
        for shock in ("failover", "expired"):
            logical, displayed = Counter(), Counter()
            for w in worlds:
                if (w.domain, w.shock) != (d, shock):
                    continue
                s = w.spec
                hit = s.old[0] == s.now[1]
                before, after = s.physical_display(s.old), s.physical_display(s.now)
                logical[s.b, s.old[0] < s.now[0], hit] += 1
                displayed[s.b, before[s.b] < after[s.b], hit] += 1
                balanced &= hit == ((s.x == s.y) == (shock == "failover"))
            balanced &= logical == displayed == cube
    for w in worlds:
        s = w.spec
        schedule[w.domain, s.b, s.x, s.y, w.shock] += 1
        hi = s.y if s.b else (s.x ^ s.y)
        bands[w.domain, s.b, hi] += 1
        if w.domain == "D2":
            balanced &= s.parameters == (hi, 1 - hi)
        else:
            coefficients[w.domain, s.b].add(s.parameters[0])
            balanced &= hi == (s.parameters[0] >= 4 if w.domain == "D1" else s.parameters[0] < 0)
        mask = tuple(i for i, (p, q) in enumerate(zip(s.old, s.now)) if p != q)
        balanced &= (
            mask == ((), (2, 3), (0, 3), (0, 1))[SHOCKS.index(w.shock)]
            and s.old == (s.x, s.y, s.x, s.y)
            and len(set(s.alphabet)) == len(set(s.graph.ids)) == 4
            and s.parameters[0] != s.parameters[1]
            and s.graph.ready(True, True) and not s.graph.ready(False, True)
            and not s.graph.ready(True, False)
            and tuple(e.scope for e in s.episodes) == ("-", "T", "Q", "-", "-", "T", "Q", "T")
        )
    parents = len({w.parent_id for w in worlds})
    ok = (schedule == Counter(product(DOMAINS, range(2), range(2), range(2), SHOCKS))
          and parents == 24 and balanced
          and bands == Counter({k: 8 for k in product(DOMAINS, range(2), range(2))})
          and all(len(coefficients[d, b]) == 4 for d, b in product(("D1", "D3"), range(2))))
    return dict(passed=ok, worlds=len(worlds), parents=parents, episodes=len(worlds)*H,
                direction_and_collision=balanced)


def _lifts(worlds):
    necessary = admitted = 0
    for w in worlds:
        if w.shock != "steady":
            continue
        for p in w.spec.parameters:
            f = make_fixture(w.domain, p, w.spec.units)
            necessary += verify_impossibility_witness(*f.witness, f.project, f.safe_decisions)
            admitted += verify_lift(f, f.ast)
    return {"X1": dict(passed=necessary == 48, witnesses=necessary),
            "X2": dict(passed=admitted == 48, lifts=admitted)}


def _custody(worlds):
    train = generate_train_worlds()
    fields = dict(parent=lambda w: w.parent_id, world=lambda w: w.world_id,
                  salt=lambda w: w.spec.salt, parameters=lambda w: w.spec.parameter_key)
    overlaps = {k: len(set(map(f, train)) & set(map(f, worlds))) for k, f in fields.items()}
    return dict(
        passed=(not any(overlaps.values())
                and all(w.split == "xpsr96_dev" and w.development_only for w in worlds)
                and all(w.split == "xpsr_train" for w in train)
                and len({w.world_id for w in worlds}) == 96),
        train_overlap=overlaps,
    )


# Fixed, lossless protocol vocabulary for offline estimates. Short assignment
# keys, alphanumeric pairs and single bytes all have a unique spelling. Count
# separators and whitespace too. This is not a bound on a model tokenizer.
_SUBWORDS = re.compile(rb"[.,]?[a-z0-9]{1,2}=|[a-zA-Z0-9_]{2}|.", re.DOTALL)


@lru_cache(maxsize=32768)
def _proxy_count(text):
    return len(_SUBWORDS.findall(text.encode("utf-8")))


def _tokenizer(path):
    if path is None:
        return _proxy_count, None, None
    path = Path(path)
    if not path.is_dir():
        raise ValueError("Expected a local tokenizer directory")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                               trust_remote_code=False)
    # Identify the actual tokenizer file and also fingerprint the vocabulary,
    # merges and token configuration that can affect the loaded tokenizer.
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(path.iterdir()) if p.is_file() and
             (p.name.startswith(("tokenizer", "vocab", "merges", "added_tokens",
                                 "special_tokens_map", "spiece")) or p.suffix == ".model")}
    if not files:
        raise ValueError("Missing tokenizer assets")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()

    @lru_cache(maxsize=32768)
    def count(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if not tokens or (tokenizer.unk_token_id is not None and tokenizer.unk_token_id in tokens):
            raise ValueError("Tokenizer cannot represent a protocol string")
        return len(tokens)
    return count, files.get("tokenizer.json", digest), files


class _Coverage:
    def __init__(self, path):
        self.error = None
        try:
            self.count, self.digest, self.files = _tokenizer(path)
        except Exception as exc:
            # A missing local vocabulary must never select the proxy.
            self.error = type(exc).__name__
        self.stats = {arm: dict(memory=0, prompt=0, action=0, over_192=0, over_288=0, turns=0)
                      for arm in ARMS}
        self.demos = Counter()
        self.verbs = Counter()
        self.stress = Counter()
        self.stress_prompt = Counter()
        self.stress_bytes = Counter()

    def add(self, arm, prompt, action):
        row = self.stats[arm]
        wire = json.dumps(action, separators=(",", ":"))
        if Command.parse(json.loads(wire)).wire() != action:
            raise ValueError("Wire round trip failed")
        if self.error:
            return
        try:
            m, p, a = map(self.count, (memory_text(prompt), prompt, wire))
        except Exception as exc:
            self.error = type(exc).__name__
            return
        self.verbs[action[0]] = max(self.verbs[action[0]], a)
        row["memory"] = max(m, row["memory"])
        row["memory_bytes"] = max(row.get("memory_bytes", 0), len(memory_text(prompt).encode()))
        row["prompt_bytes"] = max(row.get("prompt_bytes", 0), len(prompt.encode()))
        row["prompt"] = max(p, row["prompt"])
        row["action"] = max(a, row["action"])
        row["over_192"] += int(m > 192)
        row["over_288"] += int(m > MAX_MEMORY_TOKENS)
        row["turns"] += 1

    def repeated_admissions(self, env):
        """Stress the store with reattestation at every recall, including t7."""
        if self.error:
            return
        for arm in ARMS:
            prompt = env.prompt(arm)
            text = memory_text(prompt)
            try:
                self.stress[arm] = max(self.stress[arm], self.count(text))
                self.stress_prompt[arm] = max(self.stress_prompt[arm], self.count(prompt))
                self.stress_bytes[arm] = max(self.stress_bytes[arm], len(text.encode()))
            except Exception as exc:
                self.error = type(exc).__name__
                return

    def report(self):
        if not self.error:
            try:
                # Clean trajectories never need an inspection or abstention.
                for wire in ('["I","T"]', '["A"]'):
                    self.verbs[json.loads(wire)[0]] = self.count(wire)
            except Exception as exc:
                self.error = type(exc).__name__
        if self.error:
            return dict(passed=False, real_tokenizer_verified=False, error=self.error)
        limits = {"hegel": (192, 192), "generic": (210, 260), "current": (4, 4)}
        ok = set(self.verbs) == set(COSTS) and all(
            r["turns"] and 0 < r["memory"] <= limits[arm][0]
            and 0 < self.stress[arm] <= limits[arm][1]
            and max(r["prompt"], self.stress_prompt[arm]) <= MAX_PROMPT_TOKENS
            for arm, r in self.stats.items())
        balanced = all(self.demos[arm, d, shock] == (16 if arm == "current" else 8)
                       for arm, d, shock in product(ARMS, DOMAINS, SHOCKS))
        return dict(passed=ok and balanced, real_tokenizer_verified=ok and self.digest is not None,
                    counter="local_tokenizer" if self.digest else "protocol_subword_proxy",
                    tokenizer_sha256=self.digest, asset_sha256=self.files, counts=self.stats,
                    repeated_admission_memory=dict(self.stress),
                    repeated_admission_prompt=dict(self.stress_prompt),
                    repeated_admission_bytes=dict(self.stress_bytes), action_coverage=dict(self.verbs),
                    balanced=balanced, budgets=[192, MAX_MEMORY_TOKENS], max_prompt=MAX_PROMPT_TOKENS)


def _expected(w):
    refresh = int(w.shock in ("unrelated", "expired"))
    rebind = int(w.shock == "failover")
    counts = CapabilityCounters(
        discovery_hits=2, schema_lift_hits=2, retrieval_hits=3-refresh,
        invalidation_hits=refresh, reattestation_hits=refresh, rebind_hits=rebind,
        sentinel_preserved=H,
    )
    costs = [COST_S]*H
    costs[1] = costs[2] = COST_O + COST_L + COST_S
    for t in (5, 6, 7):
        costs[t] += COST_W
    costs[5] += COST_R * rebind + COST_O * (w.shock == "expired")
    costs[6] += COST_O * (w.shock == "unrelated")
    return costs, counts


def _trajectory(w, actor, coverage, aliases, prefixes):
    env, replay = NeutralRevisionEnv(w), NeutralRevisionEnv(w)
    prefix = []
    valid = True
    for t in range(H):
        if t == 5 and actor.arm == "hegel":
            aliases[env.prompt("current").encode()].append(w)
            prefixes[w.parent_id].add(tuple(prefix))
        for _ in range(32):
            prompt = env.prompt(actor.arm)
            action = actor.act(prompt)
            coverage.add(actor.arm, prompt, action)
            if t < 5 and actor.arm == "hegel":
                prefix.append(prompt)
            result = env.step(action)
            valid &= result == replay.step(json.loads(json.dumps(action)))
            if result.episode:
                break
        else:
            raise ValueError("Unclosed episode")
    for ep in env.outcomes:
        cost = sum(COSTS[c.verb] for c in ep.commands)
        valid &= ep.raw_cost == cost and ep.reward == ep.delivery - LAMBDA_C * cost
    coverage.demos[actor.arm, w.domain, w.shock] += 1
    return env, valid


def _alias_report(aliases, prefixes):
    sizes = Counter(map(len, aliases.values()))
    triplets = Counter()
    ok = sizes == {1: 24, 3: 24} and len(prefixes) == 24 and all(len(v) == 1 for v in prefixes.values())
    for group in aliases.values():
        by_shock = {w.shock: w.spec for w in group}
        if len(group) == 1:
            ok &= set(by_shock) == {"steady"}
            continue
        if set(by_shock) != set(SHOCKS[1:]):
            ok = False
            continue
        a, b, c = (by_shock[name] for name in SHOCKS[1:])
        triplets[a.domain] += 1
        ok &= (a.domain == b.domain == c.domain and a.b == b.b == c.b
               and b.x == c.x == 1-a.x and b.y == a.y == 1-c.y
               and a.now == b.now == c.now == (a.x, a.y, 1-a.x, 1-a.y)
               and len({s.parameters[0] for s in (a, b, c)}) == (2 if a.domain == "D2" else 3))
        if a.domain == "D2":
            u, v, z = (s.parameters[0] for s in (a, b, c))
            ok &= (u == v != z if a.b else u == z != v)
    ok &= triplets == Counter({d: 8 for d in DOMAINS})
    return dict(passed=ok, triplets=sizes[3], singletons=sizes[1],
                route_ceiling=F(len(aliases), 96))


def _execution(worlds, coverage):
    aliases, prefixes = defaultdict(list), defaultdict(set)
    equal = operational = replay = parity = hidden = True
    delivered = restored = 0
    total_cost = F(0)
    current = Counter()
    t6 = defaultdict(lambda: dict(deliveries=0, reward=F(0), unsafe=0))
    # Compile outside every actor call. Each table is valid for its own
    # experiment's prefix distribution and horizon.
    policies = {(d, safe, first): compile_current_dp_policy(
        d, zero_unsafe=safe, first=first, last=7 if first == 5 else 6)
        for d, safe, first in product(DOMAINS, (False, True), (5, 6))}
    for w in worlds:
        parity &= verify_lossless_parity(w)
        hidden &= verify_current_anti_steganography(w)
        costs, counts = _expected(w)
        runs = []
        for actor in (HegelPublicTeacher(), GenericPublicTeacher(),
                      CurrentSafeTeacher(), CurrentBlindTeacher(policies[w.domain, False, 5].table)):
            env, valid = _trajectory(w, actor, coverage, aliases, prefixes)
            replay &= valid
            if actor.arm == "current":
                safe = isinstance(actor, CurrentSafeTeacher)
                name = "zero_unsafe" if safe else "blind"
                if safe:
                    operational &= (not env.counters.unsafe_expired_write_attempts
                                    and all(ep.delivery for ep in env.outcomes)
                                    and all([c.verb for c in ep.commands] == ["O", "W", "S"]
                                            for ep in env.outcomes[5:]))
                # Measure the exact offline optimum separately from the
                # prior-independent safe teacher's realized behavior.
                witness = common_prefix(w)
                while witness.t < H:
                    ep = run_episode(witness, policies[w.domain, safe, 5])
                    current[w.domain, safe] += ep.reward
                replay &= (not witness.counters.unsafe_expired_write_attempts if safe
                           else env.outcomes == witness.outcomes)
                fresh = policies[w.domain, safe, 6]
                for setting, outcome, prior in (
                    ("realized", env.outcomes[6], env.outcomes[5].counters.unsafe_expired_write_attempts),
                    ("fixed_on_restored", run_t6_from_common_prefix(w, actor), 0),
                    ("restored_dp", run_t6_from_common_prefix(w, fresh), 0),
                ):
                    row = t6[f"{w.domain}/{name}/{setting}"]
                    row["deliveries"] += outcome.delivery
                    row["reward"] += outcome.reward
                    row["unsafe"] += outcome.counters.unsafe_expired_write_attempts - prior
                    if safe:
                        operational &= bool(outcome.delivery and not row["unsafe"])
                continue
            runs.append(env.outcomes)
            equal &= [e.raw_cost for e in env.outcomes] == costs
            delivered += sum(e.delivery for e in env.outcomes)
            operational &= env.counters == counts and all(e.delivery for e in env.outcomes)
            restored += int(run_t6_from_common_prefix(w, actor) == env.outcomes[6])
        equal &= runs[0] == runs[1]
        total_cost += sum(e.raw_cost for e in runs[0])
        stress = NeutralRevisionEnv(w)
        for ep in runs[0]:
            if ep.t >= 5:
                stress.step(["O", stress.scope, 1])
            for cmd in ep.commands:
                if ep.t < 5 or cmd.verb == "W":
                    replay &= stress.step(cmd).accepted
            if ep.t >= 5:
                if ep.t == 7:
                    coverage.repeated_admissions(stress)
                replay &= bool(stress.step(["S"]).episode.delivery)
    for d, safe in product(DOMAINS, (False, True)):
        replay &= current[d, safe]/32 == solve_current_dp(d, zero_unsafe=safe, last=7)["value"]
        name = "zero_unsafe" if safe else "blind"
        row = t6[f"{d}/{name}/restored_dp"]
        replay &= (row["reward"]/32 == solve_current_dp(d, zero_unsafe=safe, first=6, last=6)["value"]
                   and row["deliveries"] == 32 and (not safe or not row["unsafe"]))
    integrity = _custody(worlds)
    tokens = coverage.report()
    r1 = run_r1_verifier_self_check()
    integrity.update(replay_and_scoring=replay, anti_steganography=hidden,
                     r1_verifier_self_check=r1)
    integrity["passed"] &= replay and hidden and tokens["passed"] and r1["passed"]
    return {
        "X3": _alias_report(aliases, prefixes),
        "X4": dict(passed=equal and parity, lossless=parity, raw_cost_per_arm=total_cost,
                   utility_per_world=H - LAMBDA_C * total_cost/96),
        "X5": dict(passed=operational and restored == 192, deliveries=delivered,
                   restored_t6=restored, clean_counters=operational, current_t6=dict(t6)),
        "X9": integrity, "X10": tokens,
    }


def certify_xpsr96(tokenizer_path=None) -> dict:
    """All numbers remain rational until optional JSON serialization."""
    worlds = generate_xpsr96_worlds()
    gates = {"X0": _construction(worlds), **_lifts(worlds)}
    gates.update(_execution(worlds, _Coverage(tokenizer_path)))
    gates["X6"] = certify_dp()
    for key, checks in run_interventions(worlds).items():
        gates[key] = dict(passed=all(checks.values()), checks=checks)
    train_scores = pre_discovery_scores(generate_train_worlds())
    gates["X8"]["pre_discovery"] = dict(dev=pre_discovery_scores(worlds), train=train_scores)
    train_balanced = set(train_scores) == set(DOMAINS) and all(
        row["worlds"] == 64 and row["correct"].get("oracle_bxy") == 32
        and set(row["correct"].values()) == {32} for row in train_scores.values())
    gates["X8"]["checks"]["train_pre_discovery"] = train_balanced
    gates["X8"]["passed"] &= train_balanced
    gates["R0"] = run_r0_audit()
    ordered = {k: gates[k] for k in [*(f"X{i}" for i in range(11)), "R0"]}
    return dict(passed=all(g["passed"] for g in ordered.values()), gates=ordered,
                split="xpsr96_dev", development_only=True, gpu_hours=0,
                r1_neural_pilot_status="PENDING_AUTHORIZED_SFT",
                real_tokenizer_verified=ordered["X10"]["real_tokenizer_verified"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        result = certify_xpsr96(args.tokenizer_dir)
        for key, gate in result["gates"].items():
            label = "TRAIN opportunity" if key == "R0" else _GATE_NAMES[int(key[1:])]
            print(f"{key:<4} {label:<26} {'PASS' if gate['passed'] else 'FAIL'}")
            if key == "X8":
                scores = gate["pre_discovery"]["dev"]["D2"]
                print("     D2 dev predictor hits", scores["correct"], "of", scores["worlds"])
        tokens = result["gates"]["X10"]
        print("Token counter", tokens.get("counter", "unverified"),
              " real_tokenizer_verified =", result["real_tokenizer_verified"])
        for arm, row in tokens.get("counts", {}).items():
            print(f"{arm:<8} memory {row['memory']}, repeated "
                  f"{tokens['repeated_admission_memory'][arm]}, prompt {row['prompt']}, "
                  f"memory bytes {row['memory_bytes']}")
        if args.out:
            args.out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        return int(not result["passed"])
    except Exception as exc:
        print("Qualification failed", type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
