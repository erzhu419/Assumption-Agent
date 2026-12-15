#!/usr/bin/env python3
"""Run the frozen RHT-2D matrix once. Use --seeds 101,102 for offline verification.

Only resume a trusted output directory. The Sol snapshots contain executable
Python state. A started unit is never retried, even after a process crash.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

from rht_2d.arenas import HyperProtoArena, TxRecoveryArena
from rht_2d.credit import CreditLedger2D
from rht_2d.engine import RHT2DEngine
from rht_2d.fork_eval import _snapshot, evaluate_diagonal_snapshot_fork, evaluate_kappa_reg_fork
from rht_2d.llm import DEFAULT_POOL_ACCOUNTS, CodexAccountPool, CodexCLIProposer, ScriptedProposer
from rht_2d.runner import _PHASES, _STATELESS, _s4_rates, _summarize, compute_external_reference_baselines


APPROVED_CODE_COMMIT = "823a77169fbf953c6e516f4e4332471c4dbc7e45"
APPROVED_CORE_TREE = "49b40aa7301a8c946e2f1cfae7876c22b23c78e0"
APPROVED_FREEZE_YAML_SHA256 = "24e1ea5e68d93f2287befc1ee81efd383db010acab0479d01b43226dbf218fd0"
FREEZE = ROOT / "docs/rht_2d/RHT2D_Phase2_freeze.yaml"
ARENAS = {"hyper_proto": HyperProtoArena, "tx_recovery": TxRecoveryArena}
REFERENCE_SLOTS = {"HyperProtoArena": [12, 13, 14], "TxRecoveryArena": [0, 2, 5, 6, 12, 13, 14]}
BLIND_SEEDS = range(201, 209)
MODELS = {"sol": "gpt-6.2-sol", "luna": "gpt-6-luna"}
EPISODES = [f"ep_{i:02d}" for i in range(20)]
FORK_A_CELLS = ("F_00", "F_01", "F_10", "F_11", "F_sham")
FORK_B_CELLS = ("before", "after", "without_asset")
PROMPT_FILES = ("llm.py", "engine.py", "arenas/base.py", "arenas/hyper_proto.py", "arenas/tx_recovery.py")
# Batch 008 protocol only. Review metadata can change without changing the design.
PROTOCOL_FIELDS = ("seeds", "arenas", "models", "arena_pricing", "main_stream", "statistics_review_spec",
                   "fork_A", "fork_B_review_spec", "total_episodes")
PROTOCOL_DIGEST = "7fbc719fe67c0bd0d6afb95196dbbe07b82d27e487723319a3a484e3923dc8da"


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return _sha(_canonical(value).encode("utf-8"))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(handle.name).unlink(missing_ok=True)


def write_json_atomic(path: Path, value):
    _write_atomic(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def _append_durable(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _resume_journal(path, warnings):
    """Keep the complete prefix and restore a line boundary before any new append."""
    data = path.read_bytes()
    records = []
    for line in io.BytesIO(data):
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            message = f"Ignored truncated final record in {path}"
            warnings.append(message)
            print(f"Warning: {message}", file=sys.stderr)
            _write_atomic(path, data[:-len(line)])
            break
    else:
        if data and not data.endswith(b"\n"):
            _write_atomic(path, data + b"\n")
    return records


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Frozen core verification failed: git {' '.join(args)}") from exc


def verify_frozen_core(expected_code_commit: str = APPROVED_CODE_COMMIT) -> str:
    commit = _git("rev-parse", "--verify", f"{expected_code_commit}^{{commit}}")
    _git("diff", "--exit-code", expected_code_commit, "HEAD", "--", "rht_2d/")
    _git("diff", "--exit-code", "HEAD", "--", "rht_2d/")
    if _git("status", "--porcelain", "--untracked-files=all", "--", "rht_2d/"):
        raise RuntimeError("Frozen core verification failed: dirty or untracked files under rht_2d/")
    tree = _git("rev-parse", "--verify", f"{commit}:rht_2d")
    if expected_code_commit == APPROVED_CODE_COMMIT and tree != APPROVED_CORE_TREE:
        raise RuntimeError("Frozen core verification failed: approved core tree mismatch")
    return tree


def _normalize(value):
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_normalize(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def _spec_dedup_signature(spec):
    fields = spec if isinstance(spec, dict) else asdict(spec)
    return _canonical(_normalize({k: v for k, v in fields.items() if k not in ("episode_id", "step_index")}))


def build_fork_b_world_recipe(arena_name: str, seed: int, *, with_specs=False):
    """Keep typed specs for evaluation alongside their canonical wire representations."""
    if seed <= 0:
        raise ValueError("Seed must be positive")
    arena_cls = ARENAS[arena_name]

    def specs_for(s):
        return arena_cls.build_standard_stream(s).stream_summary(include_audit=True).audit_metadata

    specs = specs_for(seed)
    if list(specs) != EPISODES:
        raise RuntimeError("Unexpected primary episode order")
    first = specs["ep_00"]
    seen = {_spec_dedup_signature(s) for s in specs.values()}
    entries, worlds = [], []
    for slot in REFERENCE_SLOTS[arena_cls.__name__]:
        for j in range(128):
            token = f"RHT2D-ForkB-v1|{arena_cls.__name__}|{seed}|{slot}|{j}"
            derived = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest(), "big", signed=False)
            cand = list(specs_for(derived).values())[slot]
            if arena_cls is HyperProtoArena:
                cand = replace(cand, channel_map=deepcopy(first.channel_map),
                               channel_offsets=deepcopy(first.channel_offsets))
            else:
                cand = replace(cand, sigma=first.sigma)
            sig = _spec_dedup_signature(cand)
            if sig in seen:
                continue
            seen.add(sig)
            eid = f"forkb_{arena_name}_s{seed}_slot{slot}_j{j}"
            cand = replace(cand, episode_id=eid)
            entries.append(dict(slot=slot, j=j, token=token, derived_seed_str=str(derived),
                                eval_episode_id=eid, signature_sha256=_sha(sig.encode()), spec=_normalize(asdict(cand))))
            worlds.append(cand)
            break
        else:
            raise RuntimeError("Fork B design failure: exhausted j=0..127 without non-duplicate world")
    return (entries, worlds) if with_specs else entries


def save_engine_snapshot(engine, path: Path):
    """Detach scheduler resources on a private copy, preserving internal aliases."""
    saved = _snapshot(engine)
    if isinstance(saved.proposer, CodexCLIProposer):
        saved.proposer._lock = saved.proposer.account_pool = None
    # The frozen credit ledger uses a local lambda as the default similarity function.
    if getattr(saved.credit.context_similarity, "__code__", None) is CreditLedger2D().context_similarity.__code__:
        saved.credit.context_similarity = None
    data = pickle.dumps(saved, protocol=pickle.HIGHEST_PROTOCOL)
    _write_atomic(path, data)
    return _sha(data)


class _SnapshotReader(pickle.Unpickler):
    def find_class(self, module, name):
        # CLI and imported runs spell the same instrumentation classes differently.
        if module in ("__main__", __name__, "scripts.run_phase2_confirmation") and name in (
                "_RecordingEngine", "_RecordingProposer"):
            return globals()[name]
        if (module == "decimal" and name == "Decimal"
                or module == "builtins" and name in {"dict", "set", "list", "tuple", "int", "float", "str", "bool"}
                or module == "collections" and name in {"Counter", "defaultdict", "deque", "OrderedDict"}):
            return super().find_class(module, name)
        cls = getattr(sys.modules.get(module), name, None)
        if isinstance(cls, type) and (module.startswith("rht_2d.") or issubclass(cls, CodexCLIProposer)):
            return cls
        raise pickle.UnpicklingError(f"Unsupported snapshot type {module}.{name}")


def load_engine_snapshot(path: Path, account_pool=None, *, expected_digest=None):
    data = path.read_bytes()
    if expected_digest is not None and _sha(data) != expected_digest:
        raise RuntimeError(f"Snapshot digest mismatch: {path}")
    engine = _SnapshotReader(io.BytesIO(data)).load()
    if not isinstance(engine, RHT2DEngine):
        raise RuntimeError("Invalid engine snapshot")
    if isinstance(engine.proposer, CodexCLIProposer):
        engine.proposer._lock = threading.Lock()
        engine.proposer.account_pool = account_pool
    if engine.credit.context_similarity is None:
        engine.credit.context_similarity = CreditLedger2D().context_similarity
    return engine


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("scripted", "live"), default="scripted")
    parser.add_argument("--stage", choices=("all", "sol_main_and_forks", "luna_contrast"), default="all")
    parser.add_argument("--seeds", default=",".join(map(str, BLIND_SEEDS)))
    parser.add_argument("--arenas", default=",".join(ARENAS))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freeze-yaml", type=Path, default=FREEZE)
    parser.add_argument("--expected-code-commit", default=APPROVED_CODE_COMMIT)
    parser.add_argument("--accounts", default=",".join(DEFAULT_POOL_ACCOUNTS))
    parser.add_argument("--accounts-root", type=Path)
    parser.add_argument("--per-account-workers", type=int, default=8)
    parser.add_argument("--max-workers", type=int)
    parser.add_argument("--timeout", type=float, default=180.0)
    for tag, model in MODELS.items():
        parser.add_argument(f"--{tag}-model", default=model)
        parser.add_argument(f"--{tag}-effort", default="low")
    parser.add_argument("--allow-blind-seeds", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds requires comma-separated integers")
    # Random(seed) aliases negative integers to their positive counterparts.
    blind = any(abs(seed) in BLIND_SEEDS for seed in args.seeds)
    if any(seed <= 0 for seed in args.seeds):
        parser.error("--seeds requires strictly positive integers")
    if blind and not args.allow_blind_seeds:
        parser.error("Blind seeds 201..208 require explicit --allow-blind-seeds")
    args.arenas = [s.strip() for s in args.arenas.split(",")]
    args.accounts = [] if args.accounts.strip().lower() in ("", "none") else [
        s.strip() for s in args.accounts.split(",")]
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arenas)) != len(args.arenas):
        parser.error("Duplicate seed or arena")
    if not set(args.arenas) <= ARENAS.keys():
        parser.error("Unknown arena")
    if args.allow_blind_seeds:
        if args.mode != "live":
            parser.error("Blind confirmation requires --mode live")
        if args.seeds != list(BLIND_SEEDS):
            parser.error("Blind confirmation requires all seeds 201..208 in order")
        if args.arenas != ["hyper_proto", "tx_recovery"]:
            parser.error("Blind confirmation requires --arenas hyper_proto,tx_recovery")
        for tag, model in MODELS.items():
            if getattr(args, f"{tag}_model") != model or getattr(args, f"{tag}_effort") != "low":
                parser.error(f"Blind confirmation requires --{tag}-model {model} --{tag}-effort low")
        if not args.accounts or any(alias.lower() in ("", "none") for alias in args.accounts):
            parser.error("Blind confirmation requires an active account pool via --accounts")
    if min(args.per_account_workers, args.max_workers if args.max_workers is not None else 1) < 1:
        parser.error("Worker limits must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be positive and finite")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(ROOT / "rht_2d"):
        parser.error("Cannot write inside the frozen core")
    return args


@contextmanager
def _exclusive_output(root):
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another driver owns this output directory") from exc
        if any(p.is_symlink() for p in root.rglob("*")):
            raise RuntimeError("Refusing symlinks in the run directory")
        yield
    finally:
        os.close(fd)


def _prepare(args, tree, freeze_digest, pool):
    root = args.output_dir
    manifest_path, recipe_path = root / "manifest.json", root / "world_recipe.json"
    if not manifest_path.exists() and any(p != recipe_path for p in root.iterdir()):
        raise RuntimeError("Refusing non-empty output directory without a manifest")
    config = dict(
        models=dict(sol=args.sol_model, luna=args.luna_model), effort=dict(sol=args.sol_effort, luna=args.luna_effort),
        seeds=args.seeds, arenas=args.arenas, mode=args.mode, accounts=args.accounts,
        accounts_root=str(pool.accounts_root) if pool else str(args.accounts_root) if args.accounts_root else None,
        per_account_workers=args.per_account_workers, max_workers=args.max_workers, timeout_sec=args.timeout,
        environment=dict(python=platform.python_version(), platform=platform.platform(),
                         yaml=yaml.__version__, python_hash_seed=os.environ.get("PYTHONHASHSEED")),
    )
    recipes, worlds = {}, {}
    for arena in args.arenas:
        recipes[arena] = {}
        for seed in args.seeds:
            recipes[arena][str(seed)], worlds[arena, seed] = build_fork_b_world_recipe(arena, seed, with_specs=True)
    manifest = dict(
        code_commit=args.expected_code_commit, core_tree_sha=tree,
        driver_digest=_sha(Path(__file__).read_bytes()),
        analyzer_digest=_sha(Path(__file__).with_name("analyze_phase2_confirmation.py").read_bytes()),
        freeze_yaml_digest=freeze_digest, world_recipe_digest=_digest(recipes),
        prompt_digest=_sha(b"".join((ROOT / "rht_2d" / name).read_bytes() for name in PROMPT_FILES)),
        execution_config_digest=_digest(config), execution_config=config, **config,
    )
    if recipe_path.exists():
        if _digest(_read(recipe_path)) != manifest["world_recipe_digest"]:
            raise RuntimeError("Fork B world recipe digest mismatch")
    elif manifest_path.exists():
        raise RuntimeError("Missing persisted world recipe")
    else:
        write_json_atomic(recipe_path, recipes)
    if manifest_path.exists():
        previous = _read(manifest_path)
        for key, value in manifest.items():
            if previous.get(key) != value:
                raise RuntimeError(f"Cannot resume: manifest mismatch for {key}")
        if args.stage != previous["stage"] and previous["stage"] != "all":
            previous["stage"] = "all"
            write_json_atomic(manifest_path, previous)
    else:
        manifest.update(started_at_utc=_utc(), driver_head_commit=_git("rev-parse", "HEAD"), stage=args.stage)
        write_json_atomic(manifest_path, manifest)
    return config, recipes, worlds


def _proposer(config, tag, pool):
    if config["mode"] == "scripted":
        return ScriptedProposer()
    return _RecordingProposer(model=config["models"][tag], effort=config["effort"][tag],
                              timeout_sec=config["timeout_sec"], account_pool=pool)


# Bind the audit destination to the worker, outside the copied object graph.
_current_unit = ContextVar("current_unit", default=None)
_current_attempt = ContextVar("current_attempt")


def _journal_attempt(unit, **event):
    with unit.lock:
        _append_durable(unit.path / "attempts.jsonl", event)


def fold_attempt_journal(events):
    """Fold interleaved worker events into one receipt per attempt in start order."""
    calls = {}
    for event in events:
        attempt_id, phase = event["attempt_id"], event["phase"]
        call = calls.get(attempt_id)
        if phase == "started" and call is None:
            calls[attempt_id] = dict(event)
        elif phase == "returned" and call and call["phase"] == "started":
            shared = (call.keys() & event.keys()) - {"phase"}
            if any(call[key] != event[key] for key in shared):
                raise ValueError(f"Invalid attempt journal identity for {attempt_id}")
            call.update(event)
        elif (phase == "released" and call and call["phase"] == "returned"
              and call["account"] == event["account"]):
            call.update(phase=phase, released_at_utc=event["released_at_utc"],
                        failovers=event["failovers"], rate_limits=event["rate_limits"])
        else:
            raise ValueError(f"Invalid attempt journal phase {phase} for {attempt_id}")

    for call in calls.values():
        phase = call.pop("phase")
        if phase == "started":
            call.update(physical=True, attempt_state="started_only", outcome_unknown=True, ok=False,
                        timeout=False, error="outcome_unknown: process interrupted during physical call",
                        elapsed_sec=None, latency_sec=None, estimated_tokens=None, failovers=0, rate_limits=0)
        else:
            call.update(attempt_state=phase, outcome_unknown=False)
    return list(calls.values())


def _attempt_counts(calls):
    return dict(physical_calls=sum(1 for call in calls if call.get("physical")),
                outcome_unknown_calls=sum(1 for call in calls if call.get("outcome_unknown")))


class _RecordingPool(CodexAccountPool):
    def release(self, alias, **outcome):
        # The frozen proposer decides whether to fail over only after _attempt returns.
        try:
            attempt_id = _current_attempt.get({}).pop("last_attempt_id", None)
            unit = _current_unit.get()
            if attempt_id is not None and unit is not None:
                _journal_attempt(unit, attempt_id=attempt_id, phase="released", released_at_utc=_utc(),
                                 account=alias, failovers=int(outcome.get("failed_over", False)),
                                 rate_limits=int(outcome.get("rate_limited", False)))
        finally:
            super().release(alias, **outcome)


class _RecordingProposer(CodexCLIProposer):
    def _attempt(self, command, prompt, alias):
        unit = _current_unit.get()
        if unit is None:
            return super()._attempt(command, prompt, alias)
        attempt = _current_attempt.get()
        attempt_id = attempt["attempt_id"] = uuid.uuid4().hex
        context = dict(attempt["context"], attempt_id=attempt_id, physical=True)
        _journal_attempt(unit, **context, phase="started", started_at_utc=_utc(), account=alias,
                         model=self.model, effort=self.effort, prompt_sha256=_sha(prompt.encode("utf-8")))
        result = super()._attempt(command, prompt, alias)
        call = result[0]
        _journal_attempt(unit, **context, phase="returned", returned_at_utc=_utc(), **asdict(call),
                         elapsed_sec=call.latency_sec, timeout=call.error.startswith("timeout after "),
                         estimated_tokens=call.estimated_tokens, failovers=0, rate_limits=0)
        if isinstance(self.account_pool, _RecordingPool):
            attempt["last_attempt_id"] = attempt_id
        return result


class _RecordingEngine(RHT2DEngine):
    """Observe the existing proposal and episode boundaries, including on fork copies."""

    def _identity(self, alias):
        unit = _current_unit.get()
        if unit.kind == "fork_b":
            # The public ID deliberately collides. Only the evaluator knows the world key.
            return dict(episode_id=self.arena.eid, eval_episode_id=self.arena.eid, public_episode_id=alias,
                        cell=FORK_B_CELLS[len(unit.rows) // len(unit.recipe)])
        if unit.kind == "fork_a":
            cell = ("F_sham" if self.template_visible and not self.template_metadata_visible
                    else f"F_{int(self.template_visible)}{int(self.transferred_priority)}")
            return dict(episode_id=alias, cell=cell)
        return dict(episode_id=alias)

    def _propose(self, w, method, **context):
        unit = _current_unit.get()
        if unit is None:
            return super()._propose(w, method, **context)
        info = dict(self._identity(w.eid), method=method)
        token = _current_attempt.set({"context": info})
        billed = w.row["llm_calls"]
        try:
            return super()._propose(w, method, **context)
        finally:
            _current_attempt.reset(token)
            # Scripted calls are economically charged but have no physical CLI receipt.
            if isinstance(self.proposer, ScriptedProposer):
                with unit.lock:
                    for _ in range(w.row["llm_calls"] - billed):
                        unit.calls.append(dict(**info, physical=False, model=unit.model, effort=unit.effort,
                                               prompt_sha256=None, account=None, timeout=False,
                                               error=w.row.get("proposal_error", ""), elapsed_sec=None))

    def run_episode(self, episode_id):
        row = super().run_episode(episode_id)
        unit = _current_unit.get()
        if unit is not None:
            unit.record({**row, **self._identity(episode_id)}, self.programs_by_digest)
        return row


class _Unit:
    """Own a single durable attempt. Stateless workers share only this audit state."""

    def __init__(self, run, kind, tag, arena, seed, arm="full"):
        self.run, self.kind, self.tag = run, kind, tag
        self.arena, self.seed, self.arm = arena, seed, arm
        self.model, self.effort = run.config["models"][tag], run.config["effort"][tag]
        self.recipe = run.recipes[arena][str(seed)]
        self.key = (f"main/{tag}/{arena}/seed_{seed}/{arm}" if kind == "main"
                    else f"{kind}/{arena}/seed_{seed}")
        self.path = run.root / self.key
        self.status_path = self.path / "status.json"
        self.lock = threading.Lock()
        self.remaining = 20 if kind == "main" and arm in _STATELESS else 1
        self.rows, self.calls, self.errors = [], [], []
        self.digests, self.programs = {}, {}
        self.result = None
        self.status = {}

    def skip_existing(self):
        if not self.path.exists() and self.key not in self.run.prior_units:
            return False
        if self.status_path.exists():
            self.status = _read(self.status_path)
        state = self.status.get("status")
        if state not in ("completed", "incomplete_error"):
            self.status = self.run.recover_provenance(self.path)
        event = "skipped_completed" if state == "completed" else "skipped_incomplete"
        self.run.event(self, event)
        return True

    def record(self, row, programs):
        with self.lock:
            _append_durable(self.path / "trace.jsonl", row)
            self.rows.append(row)
            ids = list(dict.fromkeys(r["code_digest"] for r in row["receipts"]))
            mapping = self.digests if self.kind == "main" else self.digests.setdefault(row["cell"], {})
            mapping[row["episode_id"]] = ids
            self.programs.update({d: programs[d] for d in ids if d in programs})
            if not self.run.args.quiet:
                print(f"{self.key} {row.get('cell', '')} {row['episode_id']} "
                      f"G_tau={row['G_tau']:.3f} llm_calls={row['llm_calls']}", file=sys.stderr, flush=True)

    def execute(self, task, *args):
        with self.lock:
            if not self.status:
                self.path.mkdir(parents=True, exist_ok=False)
                self.status = dict(status="running", started_at_utc=_utc(), unit=self.key)
                write_json_atomic(self.status_path, self.status)
                (self.path / "trace.jsonl").touch(exist_ok=False)
                self.run.event(self, "started")
        token = _current_unit.set(self)
        try:
            with self.run.slots:
                task(self, *args)
        except Exception:
            with self.lock:
                self.errors.append(traceback.format_exc())
        finally:
            _current_unit.reset(token)
        with self.lock:
            self.remaining -= 1
            if self.remaining == 0:
                self._finish()

    def _finish(self):
        if self.kind == "main":
            self.rows.sort(key=lambda row: row["episode_id"])
        # Read only this unit's journal. Fork proposers inherit the main ledger.
        journal = self.path / "attempts.jsonl"
        if journal.exists():
            with journal.open(encoding="utf-8") as stream:
                self.calls.extend(fold_attempt_journal(json.loads(line) for line in stream))
        counts = dict(llm_calls=sum(r["llm_calls"] for r in self.rows), **_attempt_counts(self.calls))
        provenance = dict(unit=self.key, model_version=self.model, effort=self.effort, calls=self.calls,
                          program_digests=self.digests, programs_by_digest=self.programs, **counts)
        # A failed provenance write must leave the unit running for recovery.
        write_json_atomic(self.path / "provenance.json", provenance)
        try:
            if self.kind == "main" and self.arm in _STATELESS:
                # Partial traces retain completion order until every worker stops.
                _write_atomic(self.path / "trace.jsonl", b"".join(
                    (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode() for row in self.rows))
            if not self.errors:
                expected_state = "released" if self.run.pool else "returned"
                if any(c["physical"] and c["attempt_state"] != expected_state for c in self.calls):
                    raise RuntimeError("Unfinished physical attempt")
                if counts["llm_calls"] != len(self.calls):
                    raise RuntimeError("Call provenance does not match billed attempts")
                if self.kind == "main":
                    self._summary()
                else:
                    self.result.update(program_digests=self.digests, **counts)
                    write_json_atomic(self.path / "result.json", self.result)
        except Exception:
            self.errors.append(traceback.format_exc())
        state = "incomplete_error" if self.errors else "completed"
        self.status.update(status=state, finished_at_utc=_utc(), episodes=len(self.rows), **counts)
        if self.errors:
            self.status.update(error=self.errors[0].strip().splitlines()[-1], traceback="\n".join(self.errors))
        write_json_atomic(self.status_path, self.status)
        self.run.event(self, state)
        self.rows.clear()
        self.calls.clear()
        self.programs.clear()
        self.result = None

    def _summary(self):
        if [row["episode_id"] for row in self.rows] != EPISODES:
            raise RuntimeError("Unexpected main stream episode IDs")
        summary = _summarize(self.rows)
        phases = {key: _summarize(self.rows[start:end]) for key, (start, end) in _PHASES.items()}
        rates = _s4_rates(self.rows[12:15])
        phases["S4"].update(rates)
        arena = ARENAS[self.arena].build_standard_stream(self.seed)
        summary.update(rates, C_S5=phases["S5"]["cost"],
                       external_references=compute_external_reference_baselines(arena))
        write_json_atomic(self.path / "summary.json", dict(mode=self.arm, model_tag=self.tag, arena=self.arena,
                                                         seed=self.seed, summary=summary, phases=phases))


def _fork_a(unit, after):
    arena = ARENAS[unit.arena].build_standard_stream(unit.seed)
    result = evaluate_diagonal_snapshot_fork(after, arena, EPISODES[15:])
    # The legacy cells list contains only the factorial. Sham is a separate field.
    cells = {name: result[name] for name in FORK_A_CELLS}
    if len(cells) != 5 or sum(len(c["episodes"]) for c in cells.values()) != 25:
        raise RuntimeError("Fork A requires all five cells and 25 episodes")
    if not math.isclose(result["delta_package"], result["delta_structure"] + result["delta_metadata"],
                        rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Fork A decomposition failed")
    for key in unit.run.freeze["fork_A"]["report"]:
        result[key] = any(cell[key] for cell in cells.values())
    return result


def _fork_b(unit, before, after):
    arena = ARENAS[unit.arena](unit.run.worlds[unit.arena, unit.seed])
    ids = [entry["eval_episode_id"] for entry in unit.recipe]
    without_asset = _snapshot(after)
    count = len(without_asset._passive_methods)
    without_asset._passive_methods.clear()
    result = evaluate_kappa_reg_fork(before, after, arena, ids, delta=0.05, engine_without_asset=without_asset)
    result.update(intervention_active=count > 0, passive_methods_before_clear=count, eval_world_recipe=unit.recipe)
    for name in FORK_B_CELLS:
        rows = result[name]["episodes"]
        if [row["episode_id"] for row in rows] != ids:
            raise RuntimeError("Fork B world pairing failed")
        for row in rows:
            row["eval_episode_id"] = row["episode_id"]
    return result


def _snapshot_dir(unit):
    return unit.run.root / "snapshots" / unit.arena / f"seed_{unit.seed}"


def _evaluate_fork(unit, source, before, after):
    def restored(name):
        digest = source.status.get("snapshot_digests", {}).get(name)
        if not digest:
            raise RuntimeError(f"Missing first-pass {name} digest. Main stream cannot be regenerated.")
        return load_engine_snapshot(_snapshot_dir(source) / f"{name}.pkl", unit.run.pool, expected_digest=digest)

    after = _snapshot(after) if after is not None else restored("after_ep14")
    if unit.kind == "fork_a":
        unit.result = _fork_a(unit, after)
        names = FORK_A_CELLS
    else:
        before = _snapshot(before) if before is not None else restored("before_ep00")
        unit.result = _fork_b(unit, before, after)
        names = FORK_B_CELLS
    keys = [(cell, row["episode_id"]) for cell in names for row in unit.result[cell]["episodes"]]
    if keys != [(row["cell"], row["episode_id"]) for row in unit.rows]:
        raise RuntimeError("Fork trace does not match evaluator output")


def _main_stream(unit, forks, isolated=None):
    run = unit.run
    arena = ARENAS[unit.arena].build_standard_stream(unit.seed)
    engine = _RecordingEngine(arena, mode=unit.arm, proposer=_proposer(run.config, unit.tag, run.pool), seed=unit.seed)
    if isolated is not None:
        engine.run_episode(isolated)
        return
    if forks:
        before = _snapshot(engine)
        directory = _snapshot_dir(unit)
        digests = {"before_ep00": save_engine_snapshot(before, directory / "before_ep00.pkl")}
    for eid in EPISODES:
        engine.run_episode(eid)
        if eid == "ep_14" and forks:
            after = _snapshot(engine)
            digests["after_ep14"] = save_engine_snapshot(after, directory / "after_ep14.pkl")
            unit.status["snapshot_digests"] = digests
            write_json_atomic(unit.status_path, unit.status)
            run.submit_forks(unit, forks, before, after)


class _Run:
    def __init__(self, args, pool, freeze, tree, freeze_digest):
        self.args, self.root, self.freeze, self.pool = args, args.output_dir, freeze, pool
        self.config, self.recipes, self.worlds = _prepare(args, tree, freeze_digest, pool)
        self.slots = threading.BoundedSemaphore(args.max_workers)
        self.lock = threading.Lock()
        self.counts = Counter()
        self.incomplete = []
        self.futures = []
        self.stats_path = self.root / "account_pool_stats.json"
        self.previous_stats = _read(self.stats_path) if self.stats_path.exists() else {}
        self.warnings = []
        order = self.root / "run_order.jsonl"
        # Lost unit directories must not reset an attempt recorded by the driver.
        events = _resume_journal(order, self.warnings) if order.exists() else []
        self.prior_units = {event["unit"] for event in events}
        # Recover even units outside the stage selected for this invocation.
        for directory in self._unit_directories():
            if (directory / "attempts.jsonl").exists() and not (directory / "provenance.json").exists():
                self.recover_provenance(directory)
        self._save_pool_stats()

    def _unit_directories(self):
        for pattern in ("main/*/*/seed_*/*", "fork_a/*/seed_*", "fork_b/*/seed_*"):
            yield from self.root.glob(pattern)

    def recover_provenance(self, directory):
        key = directory.relative_to(self.root)
        provenance = directory / "provenance.json"
        if not provenance.exists():
            tag = key.parts[1] if key.parts[0] == "main" else "sol"
            journal = directory / "attempts.jsonl"
            calls = fold_attempt_journal(_resume_journal(journal, self.warnings)) if journal.exists() else []
            # An interrupted episode can have physical attempts but no settled trace.
            write_json_atomic(provenance, dict(
                unit=str(key), model_version=self.config["models"][tag], effort=self.config["effort"][tag],
                recovered=True, calls=calls, llm_calls=None, **_attempt_counts(calls),
                program_digests={}, programs_by_digest={}))
        status_path = directory / "status.json"
        status = _read(status_path) if status_path.exists() else {}
        status.update(unit=str(key), status="incomplete_error", finished_at_utc=_utc(),
                      error="Interrupted or missing unit status. No retry permitted.")
        write_json_atomic(status_path, status)
        return status

    def _save_pool_stats(self, finished=None):
        # Rebuild from disk on resume and finalization. Between these boundaries
        # each newly committed unit contributes exactly once under the event lock.
        if finished is None:
            self.totals = defaultdict(Counter)
        directories = self._unit_directories() if finished is None else [finished]
        for directory in directories:
            path = directory / "provenance.json"
            if not path.exists():
                continue
            for call in _read(path)["calls"]:
                if call["physical"]:
                    self.totals[call["account"]].update(
                        calls=1, ok=int(call["ok"]), errors=int(not call["ok"]), timeouts=int(call["timeout"]),
                        failovers=call["failovers"], rate_limits=call["rate_limits"],
                        outcome_unknown=int(call.get("outcome_unknown", False)))

        # Pool acquisitions include in-flight work. Keep those observations
        # separate from the durable counts so a stale snapshot cannot erase calls.
        live = self.pool.snapshot_stats() if self.pool else {}
        stats = {}
        for account in sorted(live.keys() | self.totals.keys()):
            current = live.get(account, {})
            previous = self.previous_stats.get(account, {}).get("live", {})
            observed = {k: previous.get(k, 0) + v for k, v in current.items()}
            observed["in_flight"] = current.get("in_flight", 0)
            observed["max_in_flight"] = max(current.get("max_in_flight", 0), previous.get("max_in_flight", 0))
            stats[account] = {k: self.totals[account][k] for k in
                              ("calls", "ok", "errors", "timeouts", "failovers", "rate_limits", "outcome_unknown")}
            stats[account].update(in_flight=observed["in_flight"], max_in_flight=observed["max_in_flight"],
                                  live=observed)
        write_json_atomic(self.stats_path, stats)

    def event(self, unit, event):
        with self.lock:
            _append_durable(self.root / "run_order.jsonl", dict(unit=unit.key, event=event, timestamp_utc=_utc(),
                                                               stage=self.args.stage))
            self.counts[event] += 1
            if event in ("completed", "incomplete_error"):
                self.counts["executed_episodes"] += unit.status["episodes"]
                if self.pool:
                    self._save_pool_stats(unit.path)
            if event in ("incomplete_error", "skipped_incomplete"):
                self.incomplete.append(unit.key)

    def submit_forks(self, source, forks, before=None, after=None):
        # No worker waits on another worker. Both forks snapshot the immutable
        # S4 copies while the original engine is free to observe ep_15.
        with self.lock:
            for fork in forks:
                self.futures.append(self.executor.submit(fork.execute, _evaluate_fork, source, before, after))

    def _plan(self):
        sources, streams, stateless = [], [], []
        for tag, model in self.freeze["models"].items():
            stage = "sol_main_and_forks" if tag == "sol" else "luna_contrast"
            if self.args.stage not in ("all", stage):
                continue
            for arena in self.args.arenas:
                for seed in self.args.seeds:
                    for arm in model["arms"]:
                        unit = _Unit(self, "main", tag, arena, seed, arm)
                        skip = unit.skip_existing()
                        if tag == "sol" and arm == "full":
                            forks = [_Unit(self, name, tag, arena, seed) for name in ("fork_a", "fork_b")]
                            pending = [fork for fork in forks if not fork.skip_existing()]
                            if skip:
                                self.submit_forks(unit, pending)
                            elif len(pending) != 2 or _snapshot_dir(unit).exists():
                                raise RuntimeError("Refusing to regenerate a missing main stream for existing forks")
                            else:
                                sources.append((unit, pending))
                        elif not skip:
                            if arm in _STATELESS:
                                stateless.extend((unit, [], eid) for eid in EPISODES)
                            else:
                                streams.append((unit, []))
        return sources, streams, stateless

    def execute(self):
        with ThreadPoolExecutor(max_workers=self.args.max_workers) as self.executor:
            sources, streams, stateless = self._plan()
            # Bound the backlog so new forks go directly onto the shared pool.
            pending = set()
            for unit, *args in sources + streams + stateless:
                if len(pending) >= self.args.max_workers:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                pending.add(self.executor.submit(unit.execute, _main_stream, *args))
            for future in pending:
                future.result()
            for unit, forks in sources:
                if "snapshot_digests" not in unit.status:
                    # Retain the missing-source reason for each dependent unit.
                    self.submit_forks(unit, forks)
            for future in self.futures:
                future.result()

        self._save_pool_stats()
        summary = dict(stage=self.args.stage, finished_at_utc=_utc(), executed_episodes=self.counts["executed_episodes"],
                       completed=self.counts["completed"], skipped_completed=self.counts["skipped_completed"],
                       skipped_incomplete=self.counts["skipped_incomplete"], incomplete=len(self.incomplete),
                       incomplete_units=self.incomplete, warnings=self.warnings)
        write_json_atomic(self.root / "run_summary.json", summary)
        return summary


def main(argv=None):
    args = parse_args(argv)
    if args.allow_blind_seeds and args.expected_code_commit != APPROVED_CODE_COMMIT:
        raise RuntimeError("Blind confirmation requires the approved code commit")
    tree = verify_frozen_core(args.expected_code_commit)
    raw = args.freeze_yaml.read_bytes()
    freeze_digest = _sha(raw)
    if args.allow_blind_seeds and freeze_digest != APPROVED_FREEZE_YAML_SHA256:
        raise RuntimeError("Blind confirmation requires the approved freeze YAML SHA-256")
    freeze = yaml.safe_load(raw)
    if (args.expected_code_commit != freeze.get("code_commit")
            or _digest({k: freeze[k] for k in PROTOCOL_FIELDS}) != PROTOCOL_DIGEST):
        raise RuntimeError("Freeze YAML does not match the expected commit and Batch 008 protocol")
    pool = None
    if args.mode == "live" and args.accounts:
        pool = _RecordingPool(args.accounts, per_account_concurrency=args.per_account_workers,
                              accounts_root=args.accounts_root)
    if args.max_workers is None:
        args.max_workers = pool.max_concurrency if pool else (8 if args.mode == "scripted" else 1)
    with _exclusive_output(args.output_dir):
        return _Run(args, pool, freeze, tree, freeze_digest).execute()


if __name__ == "__main__":
    summary = main()
    print(json.dumps(summary, allow_nan=False))
    sys.exit(1 if summary["incomplete"] else 0)
