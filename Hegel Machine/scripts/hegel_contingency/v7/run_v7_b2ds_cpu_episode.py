"""Run one MAP episode per scheduleurm CPU task on node001 through node006.

Request 4 cores, 12288 MB RAM and 0 MB VRAM. Each infrastructure retry gets
its own attempt directory. A dry run prints the launch plan without writing it.
"""
import argparse
from contextlib import contextmanager
import errno
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_v7_campaign import _component, _stop_groups, classify_v7_attempt, prepare_attempt


HPC = Path("/home/zhengliang01/carla_bench2drive")
ARMS = ("B0_NATIVE", "B0_TRACKER_ONLY", "B0_V7_MANEUVER")


@contextmanager
def _ports(route_id, retry, dry_run):
    # Keep the fifth port bound throughout the episode. Concurrent runners
    # probing the same block cannot both select it before CARLA starts.
    start = os.getpid() + hash(int(route_id)) + retry
    for index in range(4000):
        base = 12000 + 5 * ((start + index) % 4000)
        if dry_run:
            # Show the initial candidate without requiring network access.
            yield base, base + 3
            return
        with socket.socket() as lease:
            try:
                lease.bind(("", base + 4))
                for port in range(base, base + 4):  # RPC, stream, secondary, TM
                    with socket.socket() as probe:
                        probe.bind(("", port))
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    continue
                raise
            yield base, base + 3
            return
    raise RuntimeError("no free CARLA port block")


def _plan(args, uid, port, tm_port):
    directory = args.campaign_root / "attempts" / uid
    repo, b2d = args.repo_root, args.b2d_root
    api = args.carla_root / "PythonAPI"
    leaderboard = b2d / "leaderboard"
    scenarios = b2d / "scenario_runner"
    paths = [repo / "src", repo / "scripts", api, api / "carla",
             leaderboard, leaderboard / "team_code", scenarios]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    # The evaluator interpolates CARLA_ROOT directly into a shell command.
    env = dict(CARLA_ROOT=shlex.quote(str(directory / "carla")),
               SAVE_PATH=str(directory / "metrics"), CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join(map(str, paths)),
               SCENARIO_RUNNER_ROOT=str(scenarios), LEADERBOARD_ROOT=str(leaderboard),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    evaluator = leaderboard / "leaderboard" / "leaderboard_evaluator.py"
    agent = repo / "scripts/hegel_contingency/v7/b2d_v7_state_agent.py"
    # Bench2Drive uses gpu-rank as a process selector on crash. Give each
    # evaluator its own value. The CPU shim strips the graphics adapter flag.
    command = [str(args.py38), "-u", str(evaluator),
               "--routes", str(args.route_xml), "--routes-subset", args.route_id,
               "--track", "MAP", "--agent", str(agent),
               "--agent-config", str(directory / "agent_config.json"),
               "--checkpoint", str(directory / "result.json"),
               "--debug-checkpoint", str(directory / "debug.txt"),
               "--port", str(port), "--traffic-manager-port", str(tm_port),
               "--traffic-manager-seed", "419", "--gpu-rank", str(port),
               "--timeout", str(args.timeout)]
    return dict(attempt_uid=uid, attempt_dir=str(directory), route_id=args.route_id,
                arm=args.arm, command=command, env=env, cwd=str(b2d),
                carla_root=str(args.carla_root),
                carla_flags=["-nullrhi", "-abslog=" + str(directory / "carla/CarlaUE4.log")])


def _launch(plan, directory, timeout, cancelled):
    # Bench2Drive starts the server in its own session. Save that group
    # before exec so the campaign cleanup can also reap it on a timeout.
    launcher = directory / "carla" / "CarlaUE4.sh"
    launcher.write_text(
        "#!/bin/sh\nset -eu\n"
        f"ps -o pgid= -p $$ > {shlex.quote(str(launcher.with_name('carla.pgid')))}\n"
        f"export CARLA_ROOT={shlex.quote(plan['carla_root'])}\n"
        'exec "$CARLA_ROOT/CarlaUE4.sh" "$@" ' + shlex.join(plan["carla_flags"]) + "\n",
        encoding="utf-8")
    launcher.chmod(0o755)
    watchdog = None
    with (directory / "runner.log").open("a", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(plan["command"], cwd=plan["cwd"],
                                       env=dict(os.environ, **plan["env"]), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            print(f"runner error: {exc}", file=log)
            return 1, None
        try:
            deadline = time.monotonic() + timeout
            while process.poll() is None and not cancelled():
                if time.monotonic() >= deadline:
                    watchdog = "episode"
                    break
                time.sleep(.2)
        finally:
            code = _stop_groups(process, directory)
    return code, watchdog


def _episode(args, plan, cancelled):
    uid = plan["attempt_uid"]
    directory = prepare_attempt(args.campaign_root, uid, {"arm": args.arm})
    start = time.monotonic()
    code, watchdog = _launch(plan, directory, args.episode_timeout_s, cancelled)
    evidence = classify_v7_attempt(directory, exit_code=code, watchdog=watchdog,
                                   cancelled=cancelled(), route_id=args.route_id)
    summary = dict(attempt_uid=uid, route_id=args.route_id, arm=args.arm,
                   DS=None, RC=None, IP=None, status=evidence["evaluator_status"],
                   failure_origin=evidence["failure_origin"],
                   verified_recoveries=None, p95_plan_ms=None)
    if evidence["selected"]:
        result = json.loads(Path(evidence["result_file"]).read_bytes())
        scores = result["_checkpoint"]["records"][0]["scores"]
        trace = json.loads(Path(evidence["telemetry_file"]).read_bytes())
        summary.update(DS=scores["score_composed"], RC=scores["score_route"],
                       IP=scores["score_penalty"], p95_plan_ms=trace["summary"]["p95_plan_ms"],
                       verified_recoveries=sum(s["verified_progress_recovery"] for s in trace["steps"]))
    record = dict(plan, **evidence, hostname=socket.gethostname(), summary=summary,
                  elapsed_s=round(time.monotonic() - start, 3))
    (directory / "attempt.json").write_text(json.dumps(record), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--route-xml", type=Path, required=True)
    parser.add_argument("--route-id", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--attempt-uid", type=_component, required=True)
    parser.add_argument("--repo-root", type=Path, default=HERE.parents[2])
    parser.add_argument("--carla-root", type=Path, default=HPC / "bin/carla_cpu_root_shim_nullrhi")
    parser.add_argument("--b2d-root", type=Path, default=HPC / "Bench2Drive-0.0.4")
    parser.add_argument("--py38", type=Path, default=HPC / "bin/carla_py38")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--episode-timeout-s", type=float, default=1200.)
    parser.add_argument("--max-infra-retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.route_id.isdecimal() or args.max_infra_retries < 0:
        parser.error("expected a numeric route id and nonnegative retry count")
    if any(t <= 0 or not math.isfinite(t) for t in (args.timeout, args.episode_timeout_s)):
        parser.error("timeouts must be positive and finite")
    if (args.repo_root / "Hegel Machine").is_dir():
        args.repo_root /= "Hegel Machine"
    for key in ("campaign_root", "repo_root", "carla_root", "b2d_root", "route_xml", "py38"):
        setattr(args, key, getattr(args, key).absolute())

    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    prior = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for retry in range(args.max_infra_retries + 1):
            uid = args.attempt_uid + (f"_retry{retry}" if retry else "")
            with _ports(args.route_id, retry, args.dry_run) as ports:
                plan = _plan(args, uid, *ports)
                if args.dry_run:
                    print(json.dumps(plan))
                    return 0
                summary = _episode(args, plan, lambda: cancelled)
            if cancelled or not summary["failure_origin"].startswith("infra_"):
                break
        print(json.dumps(summary))
        return 130 if cancelled else int(summary["failure_origin"] not in ("completed", "driving_failure"))
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
