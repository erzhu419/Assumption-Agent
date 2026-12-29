"""Public-view teachers, TRAIN banks, rollout strata and V3 resource accounting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random
from sys import float_info

from hegel_o2o.manifest import SplitCustodyError

from .dp_certifier import GraphOptimal
from .generator import (
    ALTERNATE, EXCEPTION, EXPIRED, INVALID, SCOPE, STATIONARY, WorldRecord,
    generate_lineage_flip_v2_worlds, generate_lineage_flip_worlds, generate_lineage_stress_v2_worlds,
    generate_lineage_stress_worlds, generate_neural_worlds,
)
from .memory import HegelScopeMemory, decode_demand_record, token_count
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, LOCKED_G0_DIGESTS, MAX_MEMORY_TOKENS, MAX_PROMPT_TOKENS,
    NEURAL_ARMS, PROTOCOL, RENDERER_VERSION, G2aV3NeuralSession, _V3SyntaxMask,
    encode_g2a_prompt, tokenizer_provenance, validate_g2a_turn_tokens,
)
from .policies import (
    BlindHistoricalReuse, GenericRecordTeacher, HegelV3Teacher, command, diagnostic, from_reading,
    lift, observe,
)
from .types import H, K, Split

TRAIN_BLOCKS = 8
CUMULATIVE_GPU_HOUR_CAP = 88.0
V3_INCREMENTAL_GPU_HOUR_CAP = 30.0
DEFAULT_PRIOR_GPU_HOURS = 54.7633
TRANCHE_B1_SCOPES = ("tranche_b1_early_stop", "tranche_b1_eval")
TRANCHE_B_SCOPES = (*TRANCHE_B1_SCOPES, "tranche_b2_stage3", "tranche_b3_dev")
BUDGET_SCOPES = ("full_campaign", "tranche_a_stage2", "tranche_a2_stage2", "tranche_d_diag",
                 *TRANCHE_B_SCOPES, "tranche_c1_attr")
AMENDED_TRANCHE_A_CAPS = (90.0, 35.0)
AMENDED_TRANCHE_A2_CAPS = (100.0, 45.0)
AMENDED_TRANCHE_B_CAPS = (125.0, 70.0)
AMENDED_TRANCHE_B1_CAPS = (106.5, 51.75)
AMENDED_TRANCHE_B2_CAPS = (111.5, 56.75)
AMENDED_TRANCHE_B3_CAPS = (125.0, 70.0)
AMENDED_TRANCHE_C1_CAPS = (107.5, 52.75)
AMENDED_TRANCHE_D_CAPS = (105.0, 50.0)
TRANCHE_A_CONSERVATIVE_EVAL_RATE_CAP = 1.25
SFT_QUOTAS = {"A": 4096, "B": 3584, "C": 512}
_HEGEL, _CURRENT, _GENERIC = NEURAL_ARMS


def _budget_ok(prior, pending, *, v3_origin_gpu_hours, gpu_hour_cap, v3_incremental_cap,
               budget_amendment=None, budget_scope="full_campaign", allow_tranche_b_caps=False,
               allow_tranche_a2_caps=False, allow_tranche_d_caps=False, allow_tranche_b1_caps=False,
               allow_tranche_b2_caps=False, allow_tranche_b3_caps=False, allow_tranche_c1_caps=False):
    if budget_scope not in BUDGET_SCOPES:
        raise ValueError("Invalid V3 budget scope")
    max_cum, max_v3 = CUMULATIVE_GPU_HOUR_CAP, V3_INCREMENTAL_GPU_HOUR_CAP
    if budget_scope in (*TRANCHE_B_SCOPES, "tranche_c1_attr"):
        verified, (max_cum, max_v3) = {
            "tranche_b1_early_stop": (allow_tranche_b1_caps, AMENDED_TRANCHE_B1_CAPS),
            "tranche_b1_eval": (allow_tranche_b1_caps, AMENDED_TRANCHE_B1_CAPS),
            "tranche_b2_stage3": (allow_tranche_b2_caps, AMENDED_TRANCHE_B2_CAPS),
            "tranche_b3_dev": (allow_tranche_b3_caps, AMENDED_TRANCHE_B3_CAPS),
            "tranche_c1_attr": (allow_tranche_c1_caps, AMENDED_TRANCHE_C1_CAPS),
        }[budget_scope]
        if verified is not True or not isinstance(budget_amendment, str) or not budget_amendment.strip():
            raise ValueError(f"{budget_scope} requires verified repricing and a non-empty amendment")
    elif budget_scope == "tranche_d_diag":
        if (allow_tranche_d_caps is not True or not isinstance(budget_amendment, str)
                or not budget_amendment.strip()):
            raise ValueError("Tranche D ceilings require verified Tranche D repricing")
        max_cum, max_v3 = AMENDED_TRANCHE_D_CAPS
    elif budget_amendment is not None:
        if not isinstance(budget_amendment, str) or not budget_amendment.strip():
            raise ValueError("Expected a non-empty budget amendment")
        if budget_scope == "tranche_a_stage2":
            max_cum, max_v3 = AMENDED_TRANCHE_A_CAPS
        elif budget_scope == "tranche_a2_stage2":
            if allow_tranche_a2_caps is not True:
                raise ValueError("Tranche A2 ceilings require verified Tranche A2 repricing")
            max_cum, max_v3 = AMENDED_TRANCHE_A2_CAPS
        else:
            if allow_tranche_b_caps is not True:
                raise ValueError("Amended full-campaign ceilings require verified Tranche B repricing")
            max_cum, max_v3 = AMENDED_TRANCHE_B_CAPS
    amounts = (prior, pending, v3_origin_gpu_hours, gpu_hour_cap, v3_incremental_cap)
    if (not all(type(n) in (int, float) and 0 <= n <= float_info.max for n in amounts)
            or prior < v3_origin_gpu_hours or not 0 < gpu_hour_cap <= max_cum
            or not 0 < v3_incremental_cap <= max_v3):
        raise ValueError("Invalid V3 GPU-hour ledger, origin or caps")
    return (prior + pending <= gpu_hour_cap
            and prior - v3_origin_gpu_hours + pending <= v3_incremental_cap)


def _require_tranche_a_eval_rate_cap(eval_rate_cap):
    if type(eval_rate_cap) not in (int, float) or not 0 < eval_rate_cap <= TRANCHE_A_CONSERVATIVE_EVAL_RATE_CAP:
        raise ValueError("Tranche A requires a conservative eval_rate_cap <= 1.25")


def project_v3_gpu_hours(b0_elapsed_seconds, sft_rows_per_sec, rloo_eps_per_sec, eval_eps_per_sec,
                         *, prior_gpu_hours=DEFAULT_PRIOR_GPU_HOURS, sft_epochs=1, rloo_updates=8,
                         v3_origin_gpu_hours=DEFAULT_PRIOR_GPU_HOURS, continuation=False,
                         gpu_hour_cap=CUMULATIVE_GPU_HOUR_CAP,
                         v3_incremental_cap=V3_INCREMENTAL_GPU_HOUR_CAP,
                         budget_scope="full_campaign", budget_amendment=None, eval_rate_cap=None,
                         contingency_factor=1.0, include_lineage_v2=False, include_lineage_flip_v2=False,
                         tranche_b_post_stage2=False) -> dict:
    """Price remaining work at aggregate four-card rates against both ceilings."""
    rates = (b0_elapsed_seconds, sft_rows_per_sec, rloo_eps_per_sec, eval_eps_per_sec)
    tranche_a = budget_scope == "tranche_a_stage2"
    tranche_a2 = budget_scope == "tranche_a2_stage2"
    split_b = budget_scope in TRANCHE_B_SCOPES
    tranche_c1 = budget_scope == "tranche_c1_attr"
    tranche_d = budget_scope == "tranche_d_diag"
    if tranche_a or tranche_a2:
        _require_tranche_a_eval_rate_cap(eval_rate_cap)
    elif eval_rate_cap is not None:
        rates += (eval_rate_cap,)
    if not all(type(r) in (int, float) and 0 < r <= float_info.max for r in rates):
        raise ValueError("Expected finite positive elapsed time and rates")
    if (budget_scope not in BUDGET_SCOPES or type(contingency_factor) not in (int, float)
            or not 1.0 <= contingency_factor <= 2.0 or type(include_lineage_v2) is not bool
            or type(include_lineage_flip_v2) is not bool or type(tranche_b_post_stage2) is not bool):
        raise ValueError("Invalid budget scope, workload or contingency factor")
    if (type(sft_epochs) is not int or sft_epochs not in (1, 2)
            or type(continuation) is not bool or (continuation and sft_epochs != 2)
            or type(rloo_updates) is not int or not 1 <= rloo_updates <= 8):
        raise ValueError("Expected one or two SFT epochs and one to eight RLOO updates")
    if (tranche_a and (sft_epochs != 1 or continuation)
            or tranche_a2 and (sft_epochs != 2 or not continuation or budget_amendment is None)
            or tranche_b_post_stage2 and (budget_scope != "full_campaign" or continuation)):
        raise ValueError("Incompatible staged V3 workload")
    if tranche_d and (continuation or eval_rate_cap is None or contingency_factor < 1.15
                      or not (include_lineage_v2 or include_lineage_flip_v2)):
        raise ValueError("Tranche D requires a capped diagnostic workload and at least 15% contingency")
    if (split_b or tranche_c1) and (continuation or eval_rate_cap is None or contingency_factor < 1.15
                                  or budget_amendment is None or include_lineage_v2 or include_lineage_flip_v2):
        scope = "Tranche C1" if tranche_c1 else "Split Tranche B"
        raise ValueError(f"{scope} requires capped, amended work with at least 15% contingency")
    # The prior ledger covers epoch one on continuation and all of Stage 2 for screened workloads.
    if tranche_b_post_stage2:
        contingency_factor = max(1.15, contingency_factor)
    screened = tranche_b_post_stage2 or tranche_d or split_b or tranche_c1
    canaries = int(not (continuation or screened))
    epochs_pending = 0 if screened else sft_epochs - int(continuation)
    rows = 3 * 8192 * epochs_pending
    stage2 = 3 * 64 * H * epochs_pending
    rollout = calibration = stage3 = dev = matched = contrast = 0
    if budget_scope in ("full_campaign", "tranche_b1_early_stop"):
        # One full world and three individual episodes, each with four siblings.
        rollout = 3 * rloo_updates * (H + 3) * 4
        calibration = 3 * 2 * 8 * 4
    if budget_scope in ("full_campaign", *TRANCHE_B1_SCOPES):
        stage3, contrast = 3 * 64 * H, 64 * H
    if budget_scope in ("full_campaign", "tranche_b2_stage3"):
        # Stage 3 completion adds four controls, legacy lineage stress and matched prefixes.
        stage3 += 4 * 64 * H + 2 * 128 * H
        matched = 2 * 64 * 3
    if budget_scope in ("full_campaign", "tranche_b3_dev"):
        dev = 9 * 128 * H
        matched += 2 * 128 * 3
    if tranche_c1:
        # Reuse the signed intact reference. Only two controls and two matched prefixes are new.
        stage3, matched = 2 * 64 * H, 2 * 64 * 3
    diagnostic_episodes = 2 * 128 * H if budget_scope == "full_campaign" or tranche_d else 0
    lineage_v2 = diagnostic_episodes if include_lineage_v2 else 0
    lineage_flip_v2 = diagnostic_episodes if include_lineage_flip_v2 else 0
    effective_rate = min(eval_eps_per_sec, eval_rate_cap) if eval_rate_cap is not None else eval_eps_per_sec
    seconds = (canaries * b0_elapsed_seconds + rows / sft_rows_per_sec
               + (rollout + calibration) / rloo_eps_per_sec
               + (stage2 + stage3 + dev + matched + contrast + lineage_v2 + lineage_flip_v2) / effective_rate)
    incremental = 4 * seconds / 3600 * contingency_factor
    limits = dict(v3_origin_gpu_hours=v3_origin_gpu_hours, gpu_hour_cap=gpu_hour_cap,
                  v3_incremental_cap=v3_incremental_cap, budget_scope=budget_scope,
                  budget_amendment=budget_amendment)
    within_budget = _budget_ok(
        prior_gpu_hours, incremental, allow_tranche_b_caps=tranche_b_post_stage2,
        allow_tranche_a2_caps=tranche_a2, allow_tranche_d_caps=tranche_d,
        allow_tranche_b1_caps=budget_scope in TRANCHE_B1_SCOPES,
        allow_tranche_b2_caps=budget_scope == "tranche_b2_stage3",
        allow_tranche_b3_caps=budget_scope == "tranche_b3_dev", allow_tranche_c1_caps=tranche_c1, **limits)
    cumulative = prior_gpu_hours + incremental
    if not 0 < cumulative <= float_info.max:
        raise ValueError("Non-finite V3 projection")
    return dict(b0_canaries=canaries, sft_rows_budget=rows, rloo_episodes_budget=rollout,
                eval_rate_cap=eval_rate_cap, effective_eval_episodes_per_sec=effective_rate,
                contingency_factor=contingency_factor, lineage_v2_episodes=lineage_v2,
                lineage_flip_v2_episodes=lineage_flip_v2,
                stage2_diag_episodes=stage2, stage3_diag_episodes=stage3, dev_eval_episodes=dev,
                calibration_episodes=calibration, matched_prefix_episodes=matched,
                stage3_comparator_episodes=contrast, sft_epochs=sft_epochs, rloo_updates=rloo_updates,
                prior_gpu_hours=prior_gpu_hours, **limits, projected_incremental_gpu_hours=incremental,
                projected_v3_gpu_hours=prior_gpu_hours - v3_origin_gpu_hours + incremental,
                projected_cumulative_gpu_hours=cumulative, budget_ok=within_budget)


def train_worlds_v3(train_blocks=TRAIN_BLOCKS):
    return generate_neural_worlds(Split.TRAIN, train_blocks=train_blocks)


def train_diag_worlds_v3():
    return generate_neural_worlds("TRAIN_DIAG")


def dev_worlds_v3():
    return generate_neural_worlds(Split.DEV)


def lineage_stress_worlds_v3():
    return generate_lineage_stress_worlds()


def lineage_stress_v2_worlds_v3():
    return generate_lineage_stress_v2_worlds()


def lineage_flip_worlds_v3():
    return generate_lineage_flip_worlds()


def lineage_flip_v2_worlds_v3():
    return generate_lineage_flip_v2_worlds()


def _require_train_v3(world):
    if world.split is not Split.TRAIN or world.block not in range(TRAIN_BLOCKS) or (
            world.motif not in (SCOPE, EXPIRED, EXCEPTION, STATIONARY)):
        raise SplitCustodyError("Training requires a primary TRAIN fixture, blocks 0 through 7")


def arm_teacher(arm):
    if arm not in NEURAL_ARMS:
        raise ValueError("Unknown neural arm")
    return {_HEGEL: HegelV3Teacher, _CURRENT: GraphOptimal, _GENERIC: GenericRecordTeacher}[arm]()


def _teacher_steps(session, teacher):
    """Drive the controller from public replies and its final rendered line."""
    if session.ep is None or session.model_decisions:
        raise ValueError("Teacher requires a fresh open episode")
    memory = session.memory
    actor = teacher.episode(session.reply, memory)
    try:
        while session.ep is not None:
            prompt = session.render_prompt()
            line = prompt.splitlines()[-1]
            if isinstance(teacher, GenericRecordTeacher):
                teacher.rendered_memory_text = line
            elif isinstance(memory, HegelScopeMemory) and line != memory.render():
                raise ValueError("A teacher certificate is outside the rendered memory")
            wire = next(actor) if session.model_decisions == 0 else actor.send(session.reply)
            # GraphOptimal computes a numeric DP witness directly. Render its
            # post-diagnostic lift exactly like the other neural teachers.
            r = session.reply
            if (isinstance(teacher, GraphOptimal) and r.op == "O"
                    and not session.ep.exception and r.probe == diagnostic(session.ep)
                    and json.loads(wire)[0] == "L"):
                wire = from_reading(session.ep, r.value)
            yield prompt, wire
            result = session.apply_command(wire)
            # The blind control deliberately incurs paid verifier misses.
            miss = result.error == "Rejected write" and isinstance(teacher, BlindHistoricalReuse)
            if not result.syntax_valid or not (result.exec_valid or miss) or result.truncated:
                raise ValueError(f"Invalid teacher demonstration {wire!r} {result}")
    finally:
        actor.close()
        if isinstance(teacher, GenericRecordTeacher):
            teacher.rendered_memory_text = None


def advance_teacher_episode(session, teacher) -> None:
    for _ in _teacher_steps(session, teacher):
        pass


def teacher_prefix(record: WorldRecord, arm, t, tokenizer=None):
    """Replay to the start of t. Evaluation controls access to DEV prefixes."""
    if type(t) is not int or not 0 <= t < H:
        raise ValueError("Invalid prefix episode")
    session = G2aV3NeuralSession(record.world, arm, tokenizer)
    teacher = arm_teacher(arm)
    for _ in range(t):
        session.open_episode()
        advance_teacher_episode(session, teacher)
    session.open_episode()
    return session


@dataclass(frozen=True)
class RlooGroup:
    record: WorldRecord
    category: str
    t: int
    full_world: bool

    def restore(self, arm, tokenizer=None):
        _require_train_v3(self.record)
        return teacher_prefix(self.record, arm, self.t, tokenizer)


def _group_population(worlds):
    pools = defaultdict(list)
    for w in worlds:
        _require_train_v3(w)

        def add(category, t):
            pools[category, w.traffic].append(RlooGroup(w, category, t, category == "full_world"))

        add("full_world", 0)
        if w.motif != STATIONARY:
            add("commissioning_monitoring", 0)
            add("commissioning_monitoring", 4)
        if w.motif == SCOPE:
            for t in (5, 6, 7):
                add("valid_recall", t)
        if w.motif == EXPIRED:
            add("expired_recall", 5)
            add("expired_recall", 6)
        if w.case == ALTERNATE and 2 in w.world.episodes[5].public.quarantine:
            add("alternate_or_failover", 5)
        if w.motif == EXCEPTION:
            add("expired_x_only" if w.case == INVALID else "valid_exception", 7)
    return pools


RLOO_PREFIX_FAMILIES = ("valid_recall", "expired_recall", "alternate_or_failover",
                        "valid_exception", "expired_x_only", "commissioning_monitoring")


def stratified_rloo_schedule(updates=8, seed=0, train_blocks=TRAIN_BLOCKS) -> tuple[RlooGroup, ...]:
    """Four groups per update, with equal traffic per update and per family."""
    if type(updates) is not int or not 1 <= updates <= 8:
        raise ValueError("Expected one to eight updates")
    rng = Random(seed)
    pools = _group_population(train_worlds_v3(train_blocks))
    for pool in pools.values():
        rng.shuffle(pool)
    schedule, used = [], set()
    for u in range(updates):
        categories = ("full_world", *RLOO_PREFIX_FAMILIES[3 * (u % 2):3 * (u % 2) + 3])
        for j, category in enumerate(categories):
            traffic = ("short", "dense")[(j + u // 2) % 2]
            pool = pools[category, traffic]
            # A short CPU fixture may need to reuse one rare expired X.
            preferred_t = 4 if u >= 4 else 0
            options = [g for g in pool if category != "commissioning_monitoring" or g.t == preferred_t]
            item = next((g for g in options if g.record.world_id not in used), options[0])
            used.add(item.record.world_id)
            schedule.append(item)
    return tuple(schedule)


@dataclass(frozen=True)
class NeuralExample:
    arm: str
    prompt_text: str
    action_text: str
    category: str
    world_id: str
    t: int
    traffic: str
    bank: str
    corruption: str = ""
    corrupted_text: str = ""


@dataclass(frozen=True)
class PreferencePair:
    arm: str
    prompt_text: str
    chosen: str
    rejected: str
    category: str
    world_id: str
    t: int
    traffic: str


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _rows_sha256(rows):
    digest = sha256()
    for row in rows:
        digest.update((_json(vars(row)) + "\n").encode())
    return digest.hexdigest()


def _world_ids_sha256(worlds):
    return sha256("\n".join(sorted(w.world_id for w in worlds)).encode()).hexdigest()


@dataclass(frozen=True)
class G2aTrainingDatasets:
    arm: str
    sft_rows: tuple[NeuralExample, ...]
    preference_pairs: tuple[PreferencePair, ...]
    audit: dict
    provenance: dict

    @property
    def dataset_sha256(self):
        return _rows_sha256(self.sft_rows)

    @property
    def preference_sha256(self):
        return _rows_sha256(self.preference_pairs)


class _TeacherAudit:
    """Fail closed on conflicting labels, missing targets or resource overflow."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.mask = _V3SyntaxMask(tokenizer)
        self.seen, self.targets = {}, {}
        self.max_prompt = self.max_action = self.max_memory = self.count = 0

    def check(self, prompt, action, *, rejected=False):
        if len(prompt.splitlines()) != 9 or not prompt.splitlines()[-1].startswith("M S "):
            raise ValueError("Invalid public prompt structure")
        if not rejected and self.seen.setdefault(prompt, action) != action:
            raise ValueError("Conflicting teacher labels on an identical public prefix")
        if action not in self.targets:
            if not self.mask.accepts(action):
                raise ValueError(f"Syntax mask rejected {action!r}")
            self.targets[action] = token_count(action, self.tokenizer)
        n = len(encode_g2a_prompt(self.tokenizer, prompt)[1])
        m = self.targets[action]
        k = token_count(prompt.splitlines()[-1], self.tokenizer)
        validate_g2a_turn_tokens(range(n), range(m))
        if k > MAX_MEMORY_TOKENS or m > DEFAULT_ROLLOUT_MAX_NEW_TOKENS:
            raise ValueError("Memory or actor training budget exceeded")
        self.max_prompt = max(self.max_prompt, n)
        self.max_action = max(self.max_action, m)
        self.max_memory = max(self.max_memory, k)
        self.count += 1

    def report(self):
        return dict(teacher_inclusion=True, prefix_conflicts=0, prompt_overflows=0,
                    max_memory_tokens=self.max_memory, max_prompt_tokens=self.max_prompt,
                    max_action_tokens=self.max_action, checked_actions=self.count,
                    unique_prompts=len(self.seen))


def _recall_category(record, t):
    if record.motif == STATIONARY:
        return "stationary"
    if t < 5:
        return ("commissioning", "discovery", "discovery", "discovery", "monitoring")[t]
    if record.motif == EXCEPTION and t == 7:
        return "expired_x_only" if record.case == INVALID else "valid_exception"
    if record.motif == EXPIRED and t < 7:
        return "expired_recall"
    return "valid_recall"


def _recovery(session, record, arm, wire, corruption):
    """Inject one bad decision into a cloned prefix, then execute the recovery."""
    branch = session.clone()
    ep = branch.ep
    if corruption == "syntax":
        bad = '["S",]'
    elif corruption == "rebind":
        bad = command("R", K, 0)
    elif corruption in ("patch", "lift"):
        bad = command("P" if corruption == "patch" else "L", K, 0)
    elif corruption == "submit_budget":
        ids = [K, 2, 5, 9]
        for _ in range(7):
            branch.apply_command(command("I", *ids))
            ids = ids[1:] + ids[:1]
        bad, wire = command("S"), command("A")
    else:
        bad = observe(diagnostic(ep))
        branch.apply_command(bad)
        if wire != command("S") and json.loads(wire)[0] != "R":
            wire = from_reading(ep, branch.reply.value)
    result = branch.apply_command(bad)
    prompt = branch.render_prompt()
    if (result.exec_valid or result.truncated or "!" not in prompt.splitlines()[6]
            or " d=" not in prompt.splitlines()[0] or " c=" not in prompt.splitlines()[0]):
        raise ValueError("Missing episode-local recovery context")
    result = branch.apply_command(wire)
    if not result.syntax_valid or not result.exec_valid or result.truncated or result.error:
        raise ValueError("Recovery did not execute successfully")
    return NeuralExample(arm, prompt, wire, "recovery", record.world_id, ep.t, record.traffic,
                         "C", corruption, bad)


_CORRUPTIONS = (("syntax", 1), ("patch", 1), ("lift", 3), ("rebind", 4),
                ("submit_budget", 0), ("probe_budget", 5))


def _preference(session, row):
    """Contrast one clean decision with an alternative on exactly its prompt."""
    op = json.loads(row.action_text)[0]
    ep = session.ep
    category = row.category
    if row.t < 5:
        return None
    if op == "R":
        category, rejected = "or_failover", command("S")
    elif category == "stationary" and op == "S":
        rejected = observe(diagnostic(ep))
    elif row.arm == _CURRENT and op in ("O", "L", "P"):
        category, rejected = f"current_{op}", command("A")
    elif op in ("P", "L") and not session.reply.observed:
        rejected = observe(diagnostic(ep))
    elif op == "O" and category in ("expired_recall", "expired_x_only"):
        # Read the stale candidate exclusively from the serialized history.
        line = row.prompt_text.splitlines()[-1]
        if row.arm == _HEGEL:
            old = next(c for c in session.memory.certificates if c.regime == ep.regime
                       and (c.kind == "X") == ep.exception and c.render() in line.split())
        else:
            records = map(decode_demand_record, line[len(session.memory.base()):].split())
            old = next(r for r in records if r.k == K and r.regime == ep.regime and
                       (r.point is not None and r.x == ep.query if ep.exception else r.kind == "L"))
        rejected = lift(old.law) if old.law else command("P", K, old.point[1])
    else:
        return None
    return PreferencePair(row.arm, row.prompt_text, row.action_text, rejected, category,
                          row.world_id, row.t, row.traffic)


def _sample_rows(rows, n, rng):
    """Balance commissioning and discovery. Preserve rare recall interventions."""
    if not n:
        return []
    pool = list(rows)
    rng.shuffle(pool)
    # Cover at least one decision per episode, including monitoring banks.
    first = []
    for t in sorted({r.t for r in pool}):
        episode = [r for r in pool if r.t == t]
        first.append(next((r for r in episode if json.loads(r.action_text)[0] in ("P", "R")),
                          episode[0]))
    tail = [r for r in pool if r not in first]
    if pool[0].bank == "B":
        tail.sort(key=lambda r: json.loads(r.action_text)[0] == "S")
    pool = first + tail
    return [pool[i % len(pool)] for i in range(n)]


def _sample_pairs(candidates, n, rng):
    if not n:
        return ()
    strata = defaultdict(list)
    seen = set()
    rng.shuffle(candidates)
    for pair in candidates:
        key = (pair.prompt_text, pair.chosen, pair.rejected)
        if key not in seen:
            strata[pair.category, pair.traffic].append(pair)
            seen.add(key)
    if len(seen) < n:
        raise ValueError("Insufficient distinct matched preference prompts")
    pairs = []
    while len(pairs) < n:
        for key in sorted(strata):
            if strata[key]:
                pairs.append(strata[key].pop())
                if len(pairs) == n:
                    break
    rng.shuffle(pairs)
    return tuple(pairs)


def _allocation(n, size):
    """Distribute a quota round-robin across the selected TRAIN population."""
    return [size // n + int(i < size % n) for i in range(n)]


def _bank_sizes(n):
    return {"A": (n + 1) // 2, "C": n // 16, "B": n // 2 - n // 16}


def _collect_world(record, arm, tokenizer, corruption, audit):
    _require_train_v3(record)
    session = G2aV3NeuralSession(record.world, arm, tokenizer)
    teacher = arm_teacher(arm)
    rows = defaultdict(list)
    preferences = []
    for t in range(H):
        session.open_episode()
        for prompt, wire in _teacher_steps(session, teacher):
            audit.check(prompt, wire)
            bank = "A" if t < 5 else "B"
            label = "or_failover" if json.loads(wire)[0] == "R" else _recall_category(record, t)
            row = NeuralExample(arm, prompt, wire, label, record.world_id, t, record.traffic, bank)
            rows[bank].append(row)
            pair = _preference(session, row)
            if pair:
                preferences.append(pair)
            if t == corruption[1] and session.model_decisions == 0:
                recovered = _recovery(session, record, arm, wire, corruption[0])
                audit.check(recovered.prompt_text, recovered.action_text)
                rows["C"].append(recovered)
    if len(session.world_scores) != H or session.clean_no_rejection_episodes != H:
        raise ValueError("Incomplete native teacher trajectory")
    if arm == _GENERIC:
        reference = G2aV3NeuralSession(record.world, _HEGEL, tokenizer)
        for _ in range(H):
            reference.open_episode()
            advance_teacher_episode(reference, HegelV3Teacher())
        if (session.env.audit != reference.env.audit or session.world_scores != reference.world_scores):
            raise ValueError("Generic and structured teacher actions or scores differ")
    return rows, preferences, sum(s.task_b for s in session.world_scores)


def build_g2a_training_datasets(arm, *, train_blocks=TRAIN_BLOCKS, sft_rows=8192, pref_pairs=128,
                                seed=0, tokenizer=None) -> G2aTrainingDatasets:
    """Audit every decision, then draw eight early, seven recall and one recovery per world."""
    if (arm not in NEURAL_ARMS or type(seed) is not int or type(sft_rows) is not int
            or sft_rows <= 0 or type(pref_pairs) is not int or pref_pairs < 0):
        raise ValueError("Invalid TRAIN bank request")
    worlds = list(train_worlds_v3(train_blocks))
    rng = Random(seed)
    rng.shuffle(worlds)
    quotas = {k: _allocation(len(worlds), n) for k, n in _bank_sizes(sft_rows).items()}
    examples, candidates = [], []
    audit = _TeacherAudit(tokenizer)
    total = F()
    for i, record in enumerate(worlds):
        corruption = _CORRUPTIONS[i % len(_CORRUPTIONS)]
        rows, pairs, value = _collect_world(record, arm, tokenizer, corruption, audit)
        total += value
        for bank, counts in quotas.items():
            examples.extend(_sample_rows(rows[bank], counts[i], rng))
        candidates.extend(pairs)
    rng.shuffle(examples)
    pairs = _sample_pairs(candidates, pref_pairs, rng)
    for pair in pairs:
        audit.check(pair.prompt_text, pair.rejected, rejected=True)
    coverage = _world_ids_sha256(worlds)
    summary = audit.report()
    summary.update(worlds=len(worlds), clusters=len({w.cluster_id for w in worlds}),
                   world_ids_sha256=coverage, teacher_task_b=str(total / len(worlds)),
                   bank_counts=dict(Counter(r.bank for r in examples)),
                   recovery_counts=dict(Counter(r.corruption for r in examples if r.bank == "C")),
                   traffic_counts=dict(Counter(r.traffic for r in examples)),
                   preference_counts=dict(Counter(p.category for p in pairs)))
    if arm == _GENERIC:
        summary.update(generic_teacher_parity=True, generic_parity_worlds=len(worlds))
    # Record the required G0 profile separately from the tokenizer actually
    # measured. The model snapshot itself is verified at launch.
    provenance = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, arm=arm, seed=seed,
                      locked_g0_digests=dict(LOCKED_G0_DIGESTS),
                      split=Split.TRAIN.value, train_blocks=train_blocks, world_count=len(worlds),
                      cluster_count=summary["clusters"], world_ids_sha256=coverage,
                      max_memory_tokens=MAX_MEMORY_TOKENS, sft_rows=sft_rows, pref_pairs=pref_pairs,
                      dataset_sha256=_rows_sha256(examples), preference_sha256=_rows_sha256(pairs),
                      **tokenizer_provenance(tokenizer))
    return G2aTrainingDatasets(arm, tuple(examples), pairs, summary, provenance)


def verify_dataset_provenance(dataset, *, arm, expected_train_blocks=TRAIN_BLOCKS,
                              expected_sft_rows=8192, expected_pref_pairs=128,
                              require_hf_tokenizer=False, tokenizer=None):
    """Bind both ordered banks to a current TRAIN manifest and rendered protocol."""
    provenance, audit = dataset.provenance, dataset.audit
    if arm not in NEURAL_ARMS or dataset.arm != arm or not isinstance(provenance, dict):
        raise ValueError("Invalid TRAIN dataset arm or provenance")
    worlds = train_worlds_v3(expected_train_blocks)
    traffic = {w.world_id: w.traffic for w in worlds}
    expected = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, arm=arm,
                    locked_g0_digests=LOCKED_G0_DIGESTS,
                    split=Split.TRAIN.value, train_blocks=expected_train_blocks,
                    world_count=len(worlds), cluster_count=len(worlds),
                    world_ids_sha256=_world_ids_sha256(worlds), max_memory_tokens=MAX_MEMORY_TOKENS,
                    sft_rows=expected_sft_rows, pref_pairs=expected_pref_pairs,
                    dataset_sha256=dataset.dataset_sha256, preference_sha256=dataset.preference_sha256)
    if tokenizer is not None:
        expected.update(tokenizer_provenance(tokenizer))
    if require_hf_tokenizer:
        if tokenizer is None:
            raise ValueError("Require the locked tokenizer for production audits")
        for name in ("tokenizer_sha256", "chat_template_sha256"):
            if expected[name] != LOCKED_G0_DIGESTS[name] or expected["tokenizer_kind"] != "hf":
                raise ValueError("The production tokenizer does not match locked G0")
    for key, value in expected.items():
        if type(provenance.get(key)) is not type(value) or provenance.get(key) != value:
            raise ValueError(f"TRAIN provenance mismatch for {key}")
    if (type(provenance.get("seed")) is not int
            or provenance.get("tokenizer_kind") not in ("fallback", "hf")
            or any(len(provenance.get(k, "")) != 64 for k in ("tokenizer_sha256", "chat_template_sha256"))):
        raise ValueError("Missing TRAIN seed or tokenizer provenance")
    if (not isinstance(audit, dict) or audit.get("world_ids_sha256") != expected["world_ids_sha256"]
            or audit.get("worlds") != len(worlds) or audit.get("clusters") != len(worlds)
            or audit.get("teacher_inclusion") is not True or audit.get("prompt_overflows") != 0
            or not 0 < audit.get("max_memory_tokens", 0) <= MAX_MEMORY_TOKENS
            or not 0 < audit.get("max_prompt_tokens", 0) <= MAX_PROMPT_TOKENS
            or not 0 < audit.get("max_action_tokens", 0) <= DEFAULT_ROLLOUT_MAX_NEW_TOKENS
            or (arm == _GENERIC and (audit.get("generic_teacher_parity") is not True
                                     or audit.get("generic_parity_worlds") != len(worlds)))):
        raise ValueError("Invalid TRAIN teacher audit")
    rows, pairs = dataset.sft_rows, dataset.preference_pairs
    sizes = _bank_sizes(expected_sft_rows)
    if (len(rows) != expected_sft_rows or len(pairs) != expected_pref_pairs
            or Counter(r.bank for r in rows) != Counter(sizes)
            or len({(p.prompt_text, p.chosen, p.rejected) for p in pairs}) != expected_pref_pairs):
        raise ValueError("TRAIN bank size or pairing mismatch")
    if expected_sft_rows == sum(SFT_QUOTAS.values()) and (
            {r.world_id for r in rows} != set(traffic)
            or Counter(r.traffic for r in rows) != {"short": 4096, "dense": 4096}):
        raise ValueError("Incomplete TRAIN world or traffic coverage")
    for row in (*rows, *pairs):
        if (row.arm != arm or row.world_id not in traffic or row.traffic != traffic[row.world_id]
                or not 0 <= row.t < H or not row.prompt_text.startswith(f"t={row.t}/{H} ")):
            raise ValueError("TRAIN row metadata mismatch")
    for row in rows:
        if ((row.bank == "A" and row.t >= 5) or (row.bank == "B" and row.t < 5)
                or (row.bank == "C" and (not row.corrupted_text or not row.corruption
                                         or "!" not in row.prompt_text.splitlines()[6]))):
            raise ValueError("Invalid TRAIN bank label")
    if any(p.chosen == p.rejected for p in pairs):
        raise ValueError("Degenerate preference pair")
    # Loading an HF bank without its backend can validate its digest but
    # cannot remeasure tokens. Training always supplies the actual tokenizer.
    if tokenizer is not None or provenance["tokenizer_kind"] == "fallback":
        checks = _TeacherAudit(tokenizer)
        for row in rows:
            checks.check(row.prompt_text, row.action_text)
        for pair in pairs:
            checks.check(pair.prompt_text, pair.chosen)
            checks.check(pair.prompt_text, pair.rejected, rejected=True)
    return provenance


def save_g2a_dataset(dataset, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(dataset)
    payload["manifest_sha256"] = sha256(_json(payload).encode()).hexdigest()
    path.write_text(_json(payload) + "\n", encoding="ascii")


def load_g2a_dataset(path: str | Path) -> G2aTrainingDatasets:
    payload = json.loads(Path(path).read_text(encoding="ascii"))
    if not isinstance(payload, dict) or payload.pop("manifest_sha256", None) != sha256(
            _json(payload).encode()).hexdigest():
        raise ValueError("TRAIN dataset manifest digest mismatch")
    payload["sft_rows"] = tuple(NeuralExample(**row) for row in payload["sft_rows"])
    payload["preference_pairs"] = tuple(PreferencePair(**row) for row in payload["preference_pairs"])
    data = G2aTrainingDatasets(**payload)
    verify_dataset_provenance(data, arm=data.arm, expected_train_blocks=data.provenance["train_blocks"],
                              expected_sft_rows=len(data.sft_rows),
                              expected_pref_pairs=len(data.preference_pairs))
    return data
