"""Single-core research jobs with kernel-enforced CPU limits on native SAT calls."""

import json
import ctypes
import multiprocessing
import os
from pathlib import Path
import pickle
import resource
import signal
import sys
import tempfile
import time
import traceback


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def _run_job(function, args, kwargs, cpu_s, checkpoints, directory, supervisor):
    saved = Path(directory) / "checkpoint"

    def save(value):
        temporary = saved.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(value, stream)
        os.replace(temporary, saved)

    try:
        # Neither the command line nor any caller frames are online inputs.
        sys.argv[:] = [function.__module__]
        # Linux PR_SET_PDEATHSIG lets an outer deadline stop nested jobs.
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0):
            raise OSError("could not install worker parent-death signal")
        if os.getppid() != supervisor:
            os._exit(1)
        os.setsid()
        signal.signal(signal.SIGPROF, signal.SIG_DFL)
        remaining = cpu_s - time.process_time()
        if remaining <= 0:
            os.kill(os.getpid(), signal.SIGPROF)
        signal.setitimer(signal.ITIMER_PROF, remaining)
        if checkpoints:
            kwargs = {**kwargs, "checkpoint": save}
        save(function(*args, **kwargs))
    except BaseException:
        (Path(directory) / "error").write_text(traceback.format_exc())
        raise SystemExit(1)


def bounded_call(function, args, kwargs, cpu_s, wall_s=None, *, checkpoints=False):
    """Run a serialized call in a fresh interpreter, retaining its last checkpoint."""
    started = time.monotonic()
    if cpu_s <= 0 or (wall_s is not None and wall_s <= 0):
        cause = "WALL_CAP" if wall_s is not None and wall_s <= 0 else "CPU_CAP"
        return None, {"status": "TIMEOUT", "cause": cause, "cpu_s": 0.0, "wall_s": 0.0}
    with tempfile.TemporaryDirectory(prefix="dqbf-job-") as directory:
        process = multiprocessing.get_context("spawn").Process(
            target=_run_job, args=(function, args, kwargs, cpu_s, checkpoints, directory, os.getpid()))
        # Each single-core supervisor waits for one job at a time, including
        # any reaped native subprocesses. This also charges interpreter startup.
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        process.start()
        wall_kill = False
        try:
            remaining = None if wall_s is None else max(0., wall_s - (time.monotonic() - started))
            process.join(remaining)
            if process.exitcode is None:
                wall_kill = True
                process.kill()
                process.join()
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        exitcode = process.exitcode
        process.close()
        state = {0: "OK", -signal.SIGPROF: "TIMEOUT"}.get(exitcode, "ERR")
        if wall_kill and exitcode == -signal.SIGKILL:
            state = "TIMEOUT"
        detail = {"status": state, "wall_s": time.monotonic() - started,
                  "cpu_s": after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime}
        if state == "TIMEOUT":
            detail["cause"] = "WALL_CAP" if wall_kill else "CPU_CAP"
        if state == "ERR":
            err = Path(directory) / "error"
            detail["error"] = err.read_text() if err.exists() else f"worker exited {exitcode}"
        saved = Path(directory) / "checkpoint"
        if state == "TIMEOUT" and saved.with_suffix(".tmp").exists():
            detail["checkpoint_interrupted"] = True
        result = None
        if saved.exists():
            with saved.open("rb") as stream:
                result = pickle.load(stream)
        return result, detail
