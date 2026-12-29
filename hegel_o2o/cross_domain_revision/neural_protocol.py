"""Token budgets, public payload controls and bounded actor decisions for XPSR-96."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from uuid import uuid4

from .. import _g1_training as training
from ..g2a_v3.neural_protocol import LOCKED_G0_DIGESTS, tokenizer_provenance
from . import memory
from .certify import PINNED_QWEN3_4B_ASSET_SHA256
from .domain_views import make_program, observe, program_parameter, wire_to_ast
from .neutral_env import NeutralRevisionEnv
from .types import (
    DOMAINS, H, MAX_ATTEMPTS_PER_EPISODE, MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD,
    Command, EpisodeOutcome, WorldRecord, WorldSpec,
)

PROTOCOL = "xpsr96_sft_v1"
NEURAL_ARMS = ("hegel", "generic", "current")
MAX_MODEL_WINDOW = 1792
MAX_NEW_TOKENS = 128  # Includes the stop token.
MAX_TEMPLATED_PROMPT_TOKENS = MAX_MODEL_WINDOW - MAX_NEW_TOKENS
MAX_CONSECUTIVE_SYNTAX_ERRORS = 3
ROUTE_A_CAPS = {"canary": 1.0, "sft": 6.0, "eval": 5.0, "total": 12.0}
ROUTE_B_CAPS = {"canary": 1.0, "sft": 11.0, "eval": 5.0, "r1": 23.0, "total": 40.0}
PROD_LR = 1e-4
PROD_WARMUP_STEPS = 16
PROD_SFT_UPDATES = 128
PROD_SFT_ROWS = 4096
PROD_BATCH_SIZE = 32
PROD_PRECISION = "fp16"
PROD_WORLD_SIZE = 4
PROD_SCHEDULE = dict(lr=PROD_LR, warmup_steps=PROD_WARMUP_STEPS, sft_updates=PROD_SFT_UPDATES,
                     sft_rows=PROD_SFT_ROWS, batch_size=PROD_BATCH_SIZE, precision=PROD_PRECISION)


def _hours(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def check_budget(stage, prior_gpu_hours, pending=0., *, stage_spent=0.):
    if (stage not in ("canary", "sft", "eval")
            or not all(map(_hours, (prior_gpu_hours, pending, stage_spent)))
            or stage_spent + pending > ROUTE_A_CAPS[stage]
            or prior_gpu_hours + pending > ROUTE_A_CAPS["total"]):
        raise ValueError("Route A GPU-hour budget exceeded")


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def canary_metadata(report):
    """Bind all evidence to the canonical bytes published by training.write_json."""
    content = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return dict(canary_report_sha256=sha256(content.encode("utf-8")).hexdigest(),
                adapter_sha256=report["adapter_sha256"], reload_sha256=report["reload_sha256"],
                datasets=report["datasets"], passed=report["passed"])


def sft_metadata(stamp):
    return {key: stamp[key] for key in (
        "arm", "adapter_sha256", "dataset_sha256", "world_ids_sha256",
        "completed_updates", "rows_seen", "checkpoint_role")}


class XpsrBudgetLedger:
    """One rank-zero writer per campaign, including failed and interrupted launches."""

    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def for_run(cls, out_dir, ledger=None, canary_report=None):
        # A campaign can use separate output directories for each stage.
        if isinstance(ledger, cls):
            return ledger
        root = Path(canary_report).parent if isinstance(canary_report, (Path, str)) else Path(out_dir)
        return cls(ledger if ledger is not None else root / "xpsr96_gpu_hours.json")

    def read(self):
        stages = dict.fromkeys(("canary", "sft", "eval"), 0.)
        if not self.path.exists():
            return dict(ledger_id=uuid4().hex, stage_spent=stages, total_spent=0.,
                        caps=dict(ROUTE_A_CAPS), events=[])
        state = json.loads(self.path.read_text(encoding="utf-8"))
        try:
            total = 0.
            for event in state["events"]:
                charge, prior = event["gpu_hours"], event["prior_gpu_hours"]
                if (event["status"] not in ("reserved", "completed", "failed", "over_budget")
                        or not _hours(charge) or not _hours(prior) or prior < total):
                    raise ValueError("Invalid Route A ledger charge")
                if event["status"] != "reserved" and (
                        not _hours(event["wall_seconds"]) or type(event["world_size"]) is not int
                        or event["world_size"] < 1
                        or charge != event["wall_seconds"] * event["world_size"] / 3600):
                    raise ValueError("Inconsistent Route A ledger measurement")
                stages[event["stage"]] += charge
                total = prior + charge
            if (not state["ledger_id"] or state["caps"] != ROUTE_A_CAPS
                    or state["stage_spent"] != stages or state["total_spent"] != total):
                raise ValueError("Inconsistent Route A ledger totals")
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed Route A ledger") from exc
        return state

    def verify_no_overruns(self):
        """Reject the entire campaign after an overrun, including in another stage."""
        state = self.read()
        if (any(e["status"] == "over_budget" for e in state["events"])
                or any(spent > ROUTE_A_CAPS[k] for k, spent in state["stage_spent"].items())
                or state["total_spent"] > ROUTE_A_CAPS["total"]):
            raise ValueError("Route A campaign GPU-hour budget exceeded")
        return state

    @staticmethod
    def _verify_completed(state, stage, evidence, metadata):
        if evidence.get("ledger_id") != state["ledger_id"]:
            raise ValueError("Wrong Route A campaign ledger")
        for event in state["events"]:
            if (event.get("ledger_id") != state["ledger_id"]
                    or event["stage"] != stage or event["status"] != "completed"
                    or event["world_size"] != PROD_WORLD_SIZE
                    or event["wall_seconds"] <= 0 or event["gpu_hours"] <= 0
                    or event.get("metadata") != metadata):
                continue
            if stage == "canary" and (
                    event["wall_seconds"] != evidence.get("canary_wall_seconds")
                    or event["gpu_hours"] != evidence.get("canary_gpu_h")
                    or event["prior_gpu_hours"] != evidence.get("prior_gpu_hours")):
                continue
            return
        raise ValueError(f"Missing completed {stage} event in campaign ledger")

    def _check_canary_event(self, state, report):
        if (report.get("passed") is not True or not valid_sha256(report.get("adapter_sha256"))
                or report.get("reload_sha256") != report["adapter_sha256"]
                or not isinstance(report.get("datasets"), dict)):
            raise ValueError("Invalid completed canary evidence")
        self._verify_completed(state, "canary", report, canary_metadata(report))

    def verify_completed_canary(self, report):
        self._check_canary_event(self.verify_no_overruns(), report)

    def verify_completed_sft(self, arm, stamp):
        if (arm not in NEURAL_ARMS or stamp.get("arm") != arm
                or stamp.get("checkpoint_role") != "production_sft"
                or type(stamp.get("completed_updates")) is not int or stamp["completed_updates"] != PROD_SFT_UPDATES
                or type(stamp.get("rows_seen")) is not int or stamp["rows_seen"] != PROD_SFT_ROWS
                or not all(valid_sha256(stamp.get(k)) for k in (
                    "adapter_sha256", "dataset_sha256", "world_ids_sha256"))):
            raise ValueError("Invalid completed SFT evidence")
        self._verify_completed(self.verify_no_overruns(), "sft", stamp, sft_metadata(stamp))

    @contextmanager
    def stage(self, stage, *, world_size, pending=None, prior_gpu_hours=0., ledger_id=None,
              canary_report=None):
        """Reserve before work, then replace the reservation with measured expenditure."""
        check_budget(stage, prior_gpu_hours)
        if type(world_size) is not int or world_size < 1:
            raise ValueError("Invalid world size")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a stable inode. Atomic JSON replacement changes the ledger inode.
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = self.verify_no_overruns()
            if ledger_id is not None and state["ledger_id"] != ledger_id:
                raise ValueError("Use the campaign ledger that qualified this canary")
            spent = state["stage_spent"][stage]
            prior = max(prior_gpu_hours, state["total_spent"])
            remaining = min(ROUTE_A_CAPS[stage] - spent, ROUTE_A_CAPS["total"] - prior)
            if remaining <= 0:
                raise ValueError("Route A GPU-hour budget exhausted")
            # A canary has no prior throughput estimate. Its deadline is the remaining cap.
            if pending is None:
                pending = remaining
            check_budget(stage, prior, pending, stage_spent=spent)
            if canary_report is not None:
                # Bind the broadcast snapshot to the locked state before reserving.
                self._check_canary_event(state, canary_report)
            event = dict(ledger_id=state["ledger_id"], stage=stage, world_size=world_size, prior_gpu_hours=prior,
                         pending_gpu_hours=pending, status="reserved")
            state["events"].append(event)

            def persist(hours):
                event["gpu_hours"] = hours
                state["stage_spent"][stage] = spent + hours
                state["total_spent"] = prior + hours
                training.write_json(self.path, state)

            # A process killed without running finally leaves its deadline charged.
            persist(remaining)
            start = time.perf_counter()
            ticket = dict(start=start, remaining=remaining, prior_gpu_hours=prior,
                          ledger_id=state["ledger_id"])
            event["status"] = "failed"
            completed = False
            try:
                yield ticket
                completed = True
            finally:
                seconds = time.perf_counter() - start
                hours = seconds * world_size / 3600
                event["wall_seconds"] = seconds
                ticket.update(wall_seconds=seconds, gpu_hours=hours)
                metadata = ticket.pop("metadata", None)
                try:
                    if hours > remaining:
                        event["status"] = "over_budget"
                    elif completed:
                        # The canary needs settled timings to finalize its report digest.
                        if callable(metadata):
                            metadata = metadata(ticket)
                        if metadata is not None:
                            if not isinstance(metadata, dict):
                                raise ValueError("Invalid Route A completion metadata")
                            json.dumps(metadata, allow_nan=False)
                            event["metadata"] = ticket["metadata"] = metadata
                        event["status"] = "completed"
                finally:
                    # Charge elapsed work even if report finalization fails.
                    persist(hours)
            if hours > remaining:
                raise TimeoutError("Route A GPU-hour limit reached")


class PromptOverflowError(ValueError):
    """The complete public prefix does not fit with the reserved completion."""


def _check_prefix(ids):
    if not 1 <= len(ids) <= MAX_TEMPLATED_PROMPT_TOKENS:
        raise PromptOverflowError(f"Templated prompt length {len(ids)} outside 1..{MAX_TEMPLATED_PROMPT_TOKENS}")


def _check_actor(ids):
    if not 1 <= len(ids) <= MAX_NEW_TOKENS:
        raise ValueError(f"Action length {len(ids)} outside 1..{MAX_NEW_TOKENS}")


def validate_xpsr_turn_tokens(prefix_ids, actor_ids):
    _check_prefix(prefix_ids)
    _check_actor(actor_ids)
    if len(prefix_ids) + len(actor_ids) > MAX_MODEL_WINDOW:
        raise PromptOverflowError("Full turn exceeds model window")


def _ids(encoded):
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return tuple(map(int, getattr(encoded, "ids", encoded)))


def _encode(tokenizer, text):
    if tokenizer is None:
        return tuple(text.encode("utf-8"))
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        # Minimal test codecs need no special-token option.
        if hasattr(tokenizer, "backend_tokenizer"):
            raise
        encoded = tokenizer.encode(text)
    return _ids(encoded)


def encode_xpsr_prompt(tokenizer, prompt_text: str) -> tuple[str, tuple[int, ...]]:
    """Return the exact rendered generation prefix and the IDs fed to the LM."""
    template = getattr(tokenizer, "apply_chat_template", None)
    if template is None:
        text, ids = prompt_text, _encode(tokenizer, prompt_text)
    else:
        messages = [{"role": "user", "content": prompt_text}]
        try:
            ids = _ids(template(messages, tokenize=True, add_generation_prompt=True))
            text = (tokenizer.decode(list(ids)) if hasattr(tokenizer, "decode") else
                    template(messages, tokenize=False, add_generation_prompt=True))
        except ImportError:
            # The pinned one-user Qwen template has no system or tool prefix.
            text = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
            ids = _encode(tokenizer, text)
    _check_prefix(ids)
    return text, ids


def encode_xpsr_action(tokenizer, wire_text: str, stop_id: int | None = None) -> tuple[int, ...]:
    """Append one scored EOS. The byte codec reserves 256 outside the byte range."""
    if stop_id is None:
        stop_id = 256 if tokenizer is None else getattr(tokenizer, "eos_token_id", None)
    if stop_id is None:
        marker = _encode(tokenizer, "<|im_end|>")
        if len(marker) != 1 or marker[0] == getattr(tokenizer, "unk_token_id", None):
            raise ValueError("No single-token action delimiter")
        stop_id, = marker
    if type(stop_id) is not int or stop_id < 0:
        raise ValueError("Invalid stop token ID")
    ids = (*_encode(tokenizer, wire_text), stop_id)
    _check_actor(ids)
    return ids


def verify_xpsr_tokenizer(tokenizer, tokenizer_dir=None, *, require_pinned=False) -> dict:
    """Check runtime serialization and, if supplied, all six local asset files."""
    provenance = tokenizer_provenance(tokenizer)
    runtime_ok = all(provenance[k] == v for k, v in LOCKED_G0_DIGESTS.items())
    assets = {}
    if tokenizer_dir is not None:
        for name in PINNED_QWEN3_4B_ASSET_SHA256:
            path = Path(tokenizer_dir) / name
            assets[name] = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    assets_ok = assets == PINNED_QWEN3_4B_ASSET_SHA256
    pinned = runtime_ok and (tokenizer_dir is None or assets_ok)
    if require_pinned and not pinned:
        raise ValueError("Qwen3-4B tokenizer provenance or local asset SHA-256 mismatch")
    return dict(provenance, asset_sha256=assets, assets_verified=assets_ok,
                provenance_verified=runtime_ok, pinned=pinned)


def load_xpsr_tokenizer(directory):
    """Load the serialized backend directly, avoiding model-specific BPE reconstruction."""
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)
    verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True)
    return tokenizer


def _derange(spec, scope, value):
    if spec.domain == "D1":
        start = 2 if scope == "T" else 7
        if start <= value < start + 4:
            replacement = start + (value - start + 1) % 4
        else:
            replacement = value + 1 if value != 100 else 2
        while replacement in spec.parameters or replacement == value:
            replacement += 1
        return replacement
    if spec.domain == "D2":
        return 1 - value
    if spec.domain == "D3":
        return -value
    raise ValueError("Unknown XPSR domain")


def permute_hegel_prompt(prompt: str, world_spec: WorldSpec) -> tuple[str, dict]:
    """Alter only existing Hegel certificates, preserving all current evidence."""
    view = memory.decode_prompt(prompt)
    if view["fact_events"] or view["domain"] != world_spec.domain:
        raise ValueError("Expected a Hegel prompt from the requested domain")
    if view["t"] < 5:
        return prompt, {}
    domain, units = view["domain"], tuple(view["units"])
    changed = {}
    for record in view["certificates"]:
        scope = record["scope"]
        value = program_parameter(domain, record["ast"], units)
        changed[scope] = new = _derange(world_spec, scope, value)
        record.update(ast=make_program(domain, new, units),
                      observation=observe(domain, new, units, record["q"]))
    rendered = memory.encode_prompt(view, "hegel")
    if len(rendered.encode("utf-8")) > MAX_MODEL_WINDOW:
        raise PromptOverflowError("Permuted public prompt exceeds the byte bound")
    return rendered, changed


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON object member")
    return obj


def parse_neural_action(raw_text: str) -> list | None:
    """Accept exactly one complete JSON command in the frozen positional DSL."""
    if not isinstance(raw_text, str):
        return None
    try:
        wire = json.loads(raw_text.strip(), object_pairs_hook=_unique_object)
        cmd = Command.parse(wire)
        if cmd.verb in ("L", "W"):
            wire_to_ast(wire[2])
        return cmd.wire()
    except (ValueError, TypeError, LookupError, ArithmeticError, RecursionError):
        return None


class XpsrNeuralSession:
    """One neutral host with bounded neural attempts and per-episode audit deltas."""

    _COUNTERS = (
        "syntax_errors", "exec_rejections", "quota_denied_probes", "forced_abstentions",
        "attempt_cap_terminal_constraints", "prompt_overflows", "generation_truncations",
        "total_turns", "valid_terminals", "rejection_free_clean_terminals", "clean_terminals",
    )

    def __init__(self, world: WorldRecord, arm: str, *, env=None, control_mode=None):
        if (world.split not in ("xpsr_train", "xpsr96_dev") or not world.development_only
                or world.domain not in DOMAINS or world.domain != world.spec.domain):
            raise ValueError("Only XPSR TRAIN and XPSR-96 DEV worlds are allowed")
        if arm not in NEURAL_ARMS:
            raise ValueError("Unknown XPSR arm")
        if control_mode is not None and (arm != "hegel" or control_mode != "permute_hegel_payloads"):
            raise ValueError("Payload permutation requires Hegel memory")
        self.env = NeutralRevisionEnv(world) if env is None else env
        if self.env.world != world:
            raise ValueError("Prefix belongs to a different world")
        self.world, self.arm, self.control_mode = world, arm, control_mode
        self.emitted_commands: list[dict] = []
        self.episode_counts: list[dict] = []
        self.deranged_parameters = {}
        self.nonterminal_attempts = self.consecutive_syntax_errors = 0
        self._baseline = dict.fromkeys(self._COUNTERS, 0)
        for name in self._COUNTERS:
            setattr(self, name, 0)

    @property
    def world_counts(self):
        totals = {name: getattr(self, name) for name in self._COUNTERS}
        totals["nonterminal_attempts"] = self.nonterminal_attempts + sum(
            ep["nonterminal_attempts"] for ep in self.episode_counts)
        totals["consecutive_syntax_errors"] = self.consecutive_syntax_errors
        return totals

    def prompt(self) -> str:
        if self.env.t >= H:
            raise ValueError("World finished")
        text = self.env.prompt(self.arm)
        if self.control_mode:
            text, self.deranged_parameters = permute_hegel_prompt(text, self.world.spec)
        return text

    def needs_terminal_constraint(self) -> bool:
        return self.env.t < H and self.nonterminal_attempts >= MAX_ATTEMPTS_PER_EPISODE

    def _close(self, outcome, forced):
        self.forced_abstentions += int(forced)
        valid = not forced and not self.emitted_commands[-1]["constrained"]
        self.valid_terminals += int(valid)
        violations = ("syntax_errors", "exec_rejections", "forced_abstentions",
                      "attempt_cap_terminal_constraints", "generation_truncations", "prompt_overflows")
        clean = valid and all(getattr(self, key) == self._baseline[key] for key in violations)
        self.rejection_free_clean_terminals += int(clean)
        self.clean_terminals = self.rejection_free_clean_terminals
        totals = {name: getattr(self, name) for name in self._COUNTERS}
        delta = {name: value - self._baseline[name] for name, value in totals.items()}
        self.episode_counts.append(dict(delta, t=outcome.t, nonterminal_attempts=self.nonterminal_attempts,
                                        consecutive_syntax_errors=self.consecutive_syntax_errors))
        self._baseline = totals
        self.nonterminal_attempts = self.consecutive_syntax_errors = 0
        return outcome

    def force_overflow(self) -> EpisodeOutcome:
        """Settle a prompt overflow without fabricating an actor command."""
        outcome = self.env.step(["A"]).episode
        self.total_turns += 1
        self.prompt_overflows += 1
        self.emitted_commands.append(dict(t=outcome.t, raw_text="", wire=None, accepted=False,
                                          stop_reason="prompt_overflow", constrained=False, forced=True))
        return self._close(outcome, True)

    def step(self, raw_text: str, *, stop_reason="eos", constrained=False) -> EpisodeOutcome | None:
        """Debit one decision. Truncated model output is never applied to the host."""
        if self.env.t >= H or stop_reason not in ("eos", "max_new_tokens"):
            raise ValueError("No open episode or invalid stop reason")
        at_cap = self.needs_terminal_constraint()
        if constrained and not at_cap:
            raise ValueError("Early terminal constraint")
        if at_cap and isinstance(raw_text, list):
            raw_text = json.dumps(raw_text, separators=(",", ":"))
        truncated = stop_reason == "max_new_tokens"
        wire = None if truncated else parse_neural_action(raw_text)
        if at_cap and wire not in (["S"], ["A"]):
            raise ValueError("Only scored S/A terminals are allowed at the attempt cap")
        self.total_turns += 1
        self.attempt_cap_terminal_constraints += int(at_cap)
        self.generation_truncations += int(truncated)
        entry = dict(t=self.env.t, raw_text=raw_text, wire=wire, accepted=False,
                     stop_reason=stop_reason, constrained=at_cap, forced=False)
        self.emitted_commands.append(entry)
        if wire is None:
            self.nonterminal_attempts += 1
            self.syntax_errors += 1
            self.consecutive_syntax_errors += 1
            if self.consecutive_syntax_errors >= MAX_CONSECUTIVE_SYNTAX_ERRORS:
                entry["forced"] = True
                return self._close(self.env.step(["A"]).episode, True)
            return None

        self.consecutive_syntax_errors = 0
        # Test before execution, while the active scope and both quotas are unchanged.
        exhausted = (wire[0] == "O" and wire[1] == self.env.scope
                     and not (self.env.confounded and wire[2])
                     and self.env._at_limit("OBS", MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD))
        result = self.env.step(wire)
        entry["accepted"] = result.accepted
        if result.episode is not None:
            return self._close(result.episode, False)
        self.nonterminal_attempts += 1
        if not result.accepted:
            self.exec_rejections += 1
            self.quota_denied_probes += int(exhausted)
        return None
