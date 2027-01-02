"""Run one scheduleurm shard from the Bench2Drive root in the VAD environment.

--schedule-json is an ordered array of {route_id, repeat_idx, arm_id,
attempt_uid, attempt_ordinal, agent_config}. Only route_id is required.
Omitting arm_id expands the route to a Latin-square triplet. Repeats and
attempt ordinals start at 1. --agent-config supplies common settings or an
{"arm_configs": {arm_id: settings}} manifest, overridden per schedule entry.
Use --dry-run --hostname huiwei to inspect a shard without GPUs or writes.

The worker pin covers the effective arm settings excluding the isolated
telemetry_dir. Renderer pins cover the common render flags, pool and GPU mode.
Artifact digests cover the exact bytes stored on disk.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid


V7_ARMS = ("VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER")
NODE007_RESERVED_GPU0_UUID = "GPU-31a0d7b1-7064-4a67-c0d3-11a920dd2e20"
_PORTS_PER_SLOT = 200
_HUIWEI = ((1, 0), "/etc/vulkan/icd.d/nvidia_icd.json")
_ERZHU = ((0, 1), "/usr/share/vulkan/icd.d/nvidia_icd.json")
_HOSTS = {"huiwei": _HUIWEI, "jtl110gpu": _HUIWEI,
          "erzhu419": _ERZHU, "jtl110gpu2": _ERZHU,
          "node007": ((0, 1, 2, 3), "/etc/vulkan/icd.d/nvidia_icd.json")}
_COLLISIONS = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")


def latin_square_order(route_index, repeat_idx):
    offset = (route_index + repeat_idx - 1) % len(V7_ARMS)
    return V7_ARMS[offset:] + V7_ARMS[:offset]


def _host_key(hostname):
    return hostname.lower().split(".")[0].split("-")[0]


def gpu_settings(hostname, gpu_mode, carla_cuda_idx, vad_cuda_idx):
    host = _host_key(hostname)
    if host not in _HOSTS:
        raise ValueError("unknown Vulkan mapping for " + hostname)
    adapters, icd = _HOSTS[host]
    indices = range(len(adapters))
    if (gpu_mode not in ("split", "single") or carla_cuda_idx not in indices
            or vad_cuda_idx not in indices
            or (gpu_mode == "single") != (carla_cuda_idx == vad_cuda_idx)):
        raise ValueError("GPU mode disagrees with CUDA indices")
    return dict(vulkan_adapter=adapters[carla_cuda_idx], VK_ICD_FILENAMES=icd,
                CUDA_VISIBLE_DEVICES=str(vad_cuda_idx), CUDA_DEVICE_ORDER="PCI_BUS_ID")


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _trace_config_digest(config):
    # Worker traces use hegel_contingency.canonical's tagged binary64 format.
    def tagged(value):
        if isinstance(value, float):
            return ["float64", value.hex()]
        if isinstance(value, list):
            return ["array", [tagged(item) for item in value]]
        if isinstance(value, dict):
            return {k: tagged(v) for k, v in value.items()}
        return value

    return sha256(json.dumps(tagged(config), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w.-]+", value) or value in (".", ".."):
        raise ValueError("invalid attempt or shard name")
    return value


def prepare_attempt(root, attempt_uid, agent_config, *, pool_size_mb=None):
    directory = Path(root).resolve() / "attempts" / _component(attempt_uid)
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("telemetry", "metrics", "carla"):
        (directory / name).mkdir()
    for name in ("result.json", "debug.txt", "runner.log"):
        (directory / name).touch()
    config = dict(agent_config, telemetry_dir=str(directory / "telemetry"))
    (directory / "agent_config.json").write_bytes(_canonical(config))
    if pool_size_mb:
        (directory / "Engine.ini").write_text(
            f"[SystemSettings]\nr.Streaming.PoolSize={pool_size_mb}\n", encoding="utf-8")
    return directory


def _artifact(path):
    """A killed child may leave an incomplete checkpoint or telemetry flush."""
    if path is None or not path.is_file() or not path.stat().st_size:
        return {}, None
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    return data if isinstance(data, dict) else {}, sha256(raw).hexdigest()


def _frame(event):
    if isinstance(event, dict):
        return event.get("frame", event.get("decision_frame"))
    if isinstance(event, str):
        match = re.search(r"\bframe\s*[=:#]?\s*(\d+)\b", event, re.I)
        if match:
            return int(match[1])


def _contacts(record, telemetry, steps):
    infractions = record.get("infractions") or {}
    collisions = [event for name in _COLLISIONS for event in infractions.get(name, [])]
    frames = [_frame(event) for event in collisions]
    for source in (record, telemetry, telemetry.get("summary") or {}):
        frames.extend([source.get("first_contact_frame"), source.get("first_collision_frame")])
        frames.extend(_frame(event) for event in source.get("collisions", []))
    for step in steps:
        if step.get("collision") or step.get("contact") or step.get("collisions"):
            frames.append(_frame(step))
        frames.append(step.get("collision_frame"))
    first = min((f for f in frames if type(f) is int and f >= 0), default=None)
    return len(collisions), first


def _failure_origin(status, diagnostic, exit_code, watchdog, cancelled, violation):
    if cancelled:
        return "cancelled", "operator cancellation"
    oom = re.search(r"CUBLAS_STATUS_ALLOC_FAILED|CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY",
                    diagnostic, re.I)
    if oom:
        return "infra_oom", oom.group()
    if watchdog:
        return "infra_timeout", watchdog + " watchdog"
    timeout = re.search(r"RuntimeError:\s*time-?out|watchdog.*time[ -]?out|RPC timed out",
                        diagnostic, re.I)
    if timeout:
        return "infra_timeout", timeout.group()[:160]
    crash = re.search(r"segmentation fault|sigsegv|(?:simulat(?:ion|or)|CARLA) crash(?:ed)?\b",
                      diagnostic, re.I)
    if crash or exit_code == -signal.SIGSEGV:
        return "infra_carla", crash.group() if crash else "SIGSEGV"
    if exit_code or violation:
        return "worker_error", violation or "nonzero evaluator exit"
    if status.lower() in ("completed", "perfect", "success"):
        return "completed", status
    if re.search(r"tick ?runtime|blocked|deviat|route (?:timed? ?out|timeout)", status, re.I):
        return "driving_failure", status
    return "worker_error", status


def classify_v7_attempt(attempt_dir, *, exit_code=0, watchdog=None, cancelled=False, route_id=None):
    """Resolve simulator and worker evidence before interpreting a driving outcome."""
    directory = Path(attempt_dir)
    result_file = directory / "result.json"
    result, result_digest = _artifact(result_file)
    checkpoint = result.get("_checkpoint") or {}
    records = checkpoint.get("records") or []
    record = records[0] if len(records) == 1 else {}
    # A failed simulator startup can produce only a terminal_status receipt.
    status = (record.get("status") or result.get("evaluator_status") or result.get("terminal_status")
              or result.get("entry_status") or "missing")
    # Bench2Drive assigns save_name at runtime. There is only one route in this
    # directory, including when a crash precludes writing the checkpoint.
    files = list((directory / "telemetry").glob("*.json"))
    trace = files[0] if len(files) == 1 else None
    telemetry, telemetry_digest = _artifact(trace)
    steps = telemetry.get("steps") or []
    config = json.loads((directory / "agent_config.json").read_bytes())
    violation = None
    if (not steps or not record or checkpoint.get("progress", [1, 1]) != [1, 1]
            or result.get("entry_status", "Finished") != "Finished"):
        violation = "missing or incomplete route evidence"
    elif route_id is not None and record.get("route_id") != f"RouteScenario_{route_id}_rep0":
        violation = "route_id mismatch"
    elif record.get("save_name") and telemetry.get("save_name") != record["save_name"]:
        violation = "telemetry save_name mismatch"
    elif telemetry.get("arm_name", config.get("arm")) != config.get("arm"):
        violation = "telemetry arm mismatch"
    elif "config_digest" in telemetry and telemetry["config_digest"] != _trace_config_digest(config):
        violation = "telemetry config_digest mismatch"
    collisions, first = _contacts(record, telemetry, steps)
    diagnostic = [status, result.get("entry_status", "")]
    for source in (result, record, telemetry):
        diagnostic.extend(source.get(k, "") for k in ("error", "exception", "failure_reason"))
    for name in ("runner.log", "debug.txt"):
        path = directory / name
        if path.exists():
            diagnostic.append(path.read_text(encoding="utf-8", errors="replace"))
    origin, reason = _failure_origin(status, "\n".join(map(str, diagnostic)),
                                     exit_code, watchdog, cancelled, violation)
    evidence = dict(runner_status="cancelled" if cancelled else watchdog or "exited",
                    evaluator_status=status, failure_origin=origin, reason=reason,
                    exit_code=exit_code, first_contact_frame=first, collision_count=collisions,
                    start_frame=_frame(steps[0]) if steps else None,
                    last_frame=_frame(steps[-1]) if steps else None,
                    result_digest=result_digest, telemetry_digest=telemetry_digest,
                    telemetry_violation=violation, unresolved_contact=bool(collisions and first is None))
    raw = _canonical(evidence)
    (directory / "evidence.json").write_bytes(raw)
    return dict(evidence, failure_evidence_digest=sha256(raw).hexdigest(),
                result_file=str(result_file), telemetry_file=str(trace) if trace else None,
                terminal_or_cancelled="cancelled" if cancelled else "terminal",
                selected=origin in ("completed", "driving_failure"))


def _free_port_block(start, size, exclude=()):
    """Probe the entire TCP block together, staying within this GPU's slot."""
    end = start + _PORTS_PER_SLOT
    for base in range(start, end - size + 1):
        ports = range(base, base + size)
        if any(port in ports for port in exclude):
            continue
        try:
            with ExitStack() as sockets:
                for port in ports:
                    sock = sockets.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                    sock.bind(("", port))
                return base
        except OSError:
            continue
    raise RuntimeError(f"No free block of {size} TCP ports in {start}-{end - 1}")


def _plans(args):
    settings = gpu_settings(args.hostname, args.gpu_mode, args.carla_cuda_idx, args.vad_cuda_idx)
    adapter = settings.pop("vulkan_adapter")
    python_bin = str(args.python_bin) if args.python_bin is not None else sys.executable
    renderer = dict(render_flags="-RenderOffScreen -nosound -quality-level=Epic",
                    gpu_mode=args.gpu_mode, pool_size_mb=args.pool_size_mb)
    renderer_digest = sha256(_canonical(renderer)).hexdigest()
    schedule = json.loads(args.schedule_json.read_bytes())
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("schedule must be a nonempty JSON array")
    common = json.loads(args.agent_config.read_bytes()) if args.agent_config else {}
    route_indices, seen = {}, set()
    for entry in schedule:
        rid, repeat = str(entry["route_id"]), entry.get("repeat_idx", 1)
        ordinal = entry.get("attempt_ordinal", 1)
        if (not rid.isdecimal() or type(repeat) is not int or repeat < 1
                or type(ordinal) is not int or ordinal < 1):
            raise ValueError("invalid route_id, repeat_idx or attempt_ordinal")
        index = route_indices.setdefault(rid, len(route_indices))
        arms = [entry["arm_id"]] if "arm_id" in entry else latin_square_order(index, repeat)
        for arm in arms:
            if arm not in V7_ARMS:
                raise ValueError("unknown V7 arm")
            uid = _component(entry.get("attempt_uid", f"{args.shard}_r{repeat}_{arm}_route{rid}_att{ordinal}"))
            if uid in seen:
                raise ValueError("duplicate attempt_uid " + uid)
            seen.add(uid)
            directory = args.output_dir / "attempts" / uid
            config = dict(common["arm_configs"][arm] if "arm_configs" in common else common)
            config.update(entry.get("agent_config", {}))
            if config.get("arm", arm) != arm:
                raise ValueError("agent_config.arm disagrees with schedule")
            config["arm"] = arm
            config.pop("telemetry_dir", None)
            flags = ["-quality-level=Epic"]
            if args.pool_size_mb:
                flags.append("-EngineIni=" + str(directory / "Engine.ini"))
            env = dict(settings, SAVE_PATH=str(directory / "metrics"),
                       CARLA_ROOT=str(directory / "carla"))
            command = [python_bin, "-u", str(args.evaluator), "--routes", str(args.routes),
                       "--routes-subset", rid, "--track", "SENSORS", "--agent", str(args.agent),
                       "--agent-config", str(directory / "agent_config.json"),
                       "--checkpoint", str(directory / "result.json"),
                       "--debug-checkpoint", str(directory / "debug.txt"),
                       "--port", str(args.port), "--traffic-manager-port", str(args.tm_port),
                       "--traffic-manager-seed", str(args.seed), "--gpu-rank", str(adapter),
                       "--timeout", str(args.timeout)]
            yield dict(route_id=rid, repeat_idx=repeat, arm_id=arm, attempt_uid=uid,
                       attempt_ordinal=ordinal, shard_id=args.shard, hostname=args.hostname,
                       vulkan_adapter=adapter, gpu_mode=args.gpu_mode, seed=args.seed,
                       renderer_digest=renderer_digest, worker_binding_digest=sha256(_canonical(config)).hexdigest(),
                       command=command, env=env, carla_flags=flags, agent_config=config)


def _install_launcher(directory, args, flags):
    # Bench2Drive starts $CARLA_ROOT/CarlaUE4.sh in its own session. Capture
    # that PGID before exec so timeouts can reap the server independently.
    # Forward its -graphicsadapter=<gpu-rank>, -RenderOffScreen and -nosound.
    launcher = directory / "carla" / "CarlaUE4.sh"
    launcher.write_text(
        '#!/bin/sh\nset -eu\n'
        'ps -o pgid= -p "$$" > "$CARLA_ROOT/carla.pgid"\n'
        f'export CARLA_ROOT={shlex.quote(str(args.carla_launcher.parent))}\n'
        f'export CUDA_VISIBLE_DEVICES={args.carla_cuda_idx}\n'
        f'exec {shlex.quote(str(args.carla_launcher))} "$@" ' + shlex.join(flags) + "\n",
        encoding="utf-8")
    launcher.chmod(0o755)


def _gpu_snapshot():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=3)
    rows = (line.split(",") for line in output.splitlines())
    return {int(index): (uid.strip(), int(mb)) for index, uid, mb in rows}


def _stop_groups(process, directory):
    groups = {process.pid} if process.poll() is None else set()
    pgid = directory / "carla" / "carla.pgid"
    if pgid.exists() and pgid.stat().st_size:
        groups.add(int(pgid.read_text()))
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for group in groups:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 2
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
    return process.wait()


def _route_started(directory, log):
    if "Running the route" in log.read() or (directory / "debug.txt").stat().st_size:
        return True
    # The worker can flush zero ticks during a failed startup.
    for trace in (directory / "telemetry").glob("*.json"):
        try:
            if json.loads(trace.read_bytes()).get("steps"):
                return True
        except ValueError:
            continue  # A live sidecar may still be flushing.
    return False


def _watch(process, directory, args, start, cancelled, peaks):
    next_sample = start + 10
    started = False
    with (directory / "runner.log").open(encoding="utf-8", errors="replace") as log:
        while process.poll() is None and not cancelled():
            now = time.monotonic()
            if not started:
                started = _route_started(directory, log)
                if not started and now - start >= args.startup_timeout_s:
                    return "startup"
            if now - start >= args.episode_timeout_s:
                return "episode"
            if now >= next_sample:
                sample = _gpu_snapshot()
                for index in peaks:
                    peaks[index] = max(peaks[index], sample[index][1])
                next_sample += 10
            time.sleep(0.5)
    return None


def _execute(plan, args, cancelled):
    sample = _gpu_snapshot()
    carla_uid = sample[args.carla_cuda_idx][0]
    vad_uid = sample[args.vad_cuda_idx][0]
    if _host_key(args.hostname) == "node007" and NODE007_RESERVED_GPU0_UUID in (carla_uid, vad_uid):
        raise RuntimeError("Refusing to run on reserved node007 physical GPU 0")
    peaks = {i: sample[i][1] for i in (args.carla_cuda_idx, args.vad_cuda_idx)}
    directory = prepare_attempt(args.output_dir, plan["attempt_uid"], plan["agent_config"],
                                pool_size_mb=args.pool_size_mb)
    _install_launcher(directory, args, plan["carla_flags"])
    record = {k: v for k, v in plan.items() if k not in ("command", "env", "carla_flags", "agent_config")}
    record.update(dispatch_uid=uuid.uuid4().hex, physical_gpu_uuid=carla_uid, gpu_uuid=carla_uid,
                  carla_gpu_uuid=carla_uid, vad_gpu_uuid=vad_uid)
    start = time.monotonic()
    watchdog, code = None, 1
    popen_kwargs = {"cwd": str(args.b2d_root.resolve())} if args.b2d_root else {}
    with (directory / "runner.log").open("a", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(plan["command"], env=dict(os.environ, **plan["env"]),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       **popen_kwargs)
            try:
                watchdog = _watch(process, directory, args, start, cancelled, peaks)
            finally:
                code = _stop_groups(process, directory)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"runner error: {exc}", file=log)
            code = 1
    record.update(elapsed_s=round(time.monotonic() - start, 3), vram_peak_mb=max(peaks.values()))
    record.update(classify_v7_attempt(directory, exit_code=code, watchdog=watchdog,
                                      cancelled=cancelled(), route_id=plan["route_id"]))
    return record


def _progress(current, total):
    target = os.environ.get("SCHEDULEURM_PROGRESS_FILE")
    if target:
        Path(target).write_bytes(_canonical(dict(current=current, total=total, unit="episode")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard", default="block_0", type=_component)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, default=Path("leaderboard/leaderboard/leaderboard_evaluator.py"))
    parser.add_argument("--python-bin", type=Path, help="Python executable or wrapper for the evaluator")
    parser.add_argument("--b2d-root", type=Path, help="Bench2Drive working directory for the evaluator")
    parser.add_argument("--carla-root", type=Path, default=os.environ.get("CARLA_ROOT"),
                        help="CARLA directory or path to the server launcher")
    parser.add_argument("--gpu-mode", choices=("single", "split"), default="split")
    parser.add_argument("--carla-cuda-idx", type=int, default=0)
    parser.add_argument("--vad-cuda-idx", type=int, default=1)
    parser.add_argument("--pool-size-mb", type=int,
                        help="Single GPU streaming pool in MB (default 600, 0 for native Epic)")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--startup-timeout-s", type=float, default=240.0)
    parser.add_argument("--episode-timeout-s", type=float, default=3600.0)
    parser.add_argument("--port", type=int)
    parser.add_argument("--tm-port", type=int)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hostname", help="simulate the named host in --dry-run")
    args = parser.parse_args(argv)
    if args.hostname and not args.dry_run:
        parser.error("--hostname applies only to --dry-run")
    args.hostname = args.hostname or socket.gethostname()
    args.output_dir = args.output_dir.resolve()
    if any(t <= 0 or not math.isfinite(t)
           for t in (args.timeout, args.startup_timeout_s, args.episode_timeout_s)):
        parser.error("timeouts must be positive and finite")
    if args.pool_size_mb and (args.pool_size_mb < 0 or args.gpu_mode != "single"):
        parser.error("--pool-size-mb must be nonnegative and can only be nonzero in single GPU mode")
    if args.gpu_mode == "single" and args.pool_size_mb is None:
        args.pool_size_mb = 600
    node007 = _host_key(args.hostname) == "node007"
    if args.dry_run:
        if args.port is None:
            args.port = 20000 + 10 * args.carla_cuda_idx
        if args.tm_port is None:
            args.tm_port = 8000 + 10 * args.carla_cuda_idx
    else:
        if args.python_bin is not None and not args.python_bin.is_file():
            parser.error(f"missing --python-bin {args.python_bin}")
        job_gpus = os.environ.get("SLURM_JOB_GPUS", "")
        slurm_gpus = [g.strip() for g in job_gpus.split(",") if g.strip()]
        # Slurm lists physical GPUs, while the cgroup exposes logical indices from zero.
        if node007 and os.environ.get("SLURM_JOB_ID") and job_gpus:
            if "0" in slurm_gpus or not slurm_gpus:
                parser.error("GPU 0 is reserved on node007. Use GPUs 1-3 for CARLA and VAD.")
            logical = range(len(slurm_gpus))
            if args.carla_cuda_idx not in logical or args.vad_cuda_idx not in logical:
                parser.error(f"Slurm lease requires logical CUDA indices 0..{len(slurm_gpus) - 1}")
        elif node007 and 0 in (args.carla_cuda_idx, args.vad_cuda_idx):
            parser.error("GPU 0 is reserved on node007. Use GPUs 1–3 for CARLA and VAD.")
        slot = next((int(g) for g in slurm_gpus if g.isdecimal()), args.carla_cuda_idx)
        if args.port is None:
            args.port = _free_port_block(21000 + _PORTS_PER_SLOT * slot, 3, (args.tm_port,))
        if args.tm_port is None:
            args.tm_port = _free_port_block(8100 + _PORTS_PER_SLOT * slot, 1,
                                            range(args.port, args.port + 3))
    plans = list(_plans(args))
    if args.dry_run:
        print(json.dumps(plans, indent=2))
        return 0
    if not args.carla_root:
        parser.error("set --carla-root or CARLA_ROOT")
    root = args.carla_root.absolute()
    if root.is_dir():
        launcher = root / "CarlaUE4_node007.sh"
        args.carla_launcher = launcher if node007 and launcher.is_file() else root / "CarlaUE4.sh"
    else:
        args.carla_launcher = root
    for path in (args.routes, args.agent, args.evaluator, args.carla_launcher):
        if args.b2d_root:
            path = args.b2d_root / path
        if not path.is_file():
            parser.error(f"missing acquisition input {path}")
    ledger = args.output_dir / "ledgers" / f"{args.shard}_attempts.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    prior = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        failed = False
        _progress(0, len(plans))
        for index, plan in enumerate(plans, 1):
            if cancelled:
                break
            row = _execute(plan, args, lambda: cancelled)
            with ledger.open("ab") as stream:
                stream.write(_canonical(row) + b"\n")
            _progress(index, len(plans))
            failed |= not row["selected"] or row["unresolved_contact"]
        return 130 if cancelled else int(failed)
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
