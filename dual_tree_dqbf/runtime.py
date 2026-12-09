"""Single-core research jobs with kernel-enforced CPU limits on native SAT calls."""

import json
import ctypes
import os
from pathlib import Path
import pickle
import signal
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


def bounded_call(function, args, kwargs, cpu_s, wall_s=None, *, checkpoints=False):
    """Return (last completed result/checkpoint, usage). Child exceptions are errors.

    ITIMER_PROF's default action also interrupts a blocking C solver. wait4
    measures actual CPU, including terminated jobs. Wall limits cover native
    subprocess waits. Only locally produced process-private data is unpickled.
    """
    started = time.monotonic()
    if cpu_s <= 0 or (wall_s is not None and wall_s <= 0):
        cause = "WALL_CAP" if wall_s is not None and wall_s <= 0 else "CPU_CAP"
        return None, {"status": "TIMEOUT", "cause": cause, "cpu_s": 0.0, "wall_s": 0.0}
    with tempfile.TemporaryDirectory(prefix="dqbf-job-") as directory:
        saved = Path(directory) / "checkpoint"
        def save(value):
            temporary = saved.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                pickle.dump(value, stream)
            os.replace(temporary, saved)

        supervisor = os.getpid()
        pid = os.fork()
        if pid == 0:
            try:
                # Linux PR_SET_PDEATHSIG lets an outer stage deadline stop nested jobs.
                if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0):
                    raise OSError("could not install worker parent-death signal")
                if os.getppid() != supervisor:
                    os._exit(1)
                os.setsid()
                signal.signal(signal.SIGPROF, signal.SIG_DFL)
                signal.setitimer(signal.ITIMER_PROF, cpu_s)
                if checkpoints:
                    kwargs = {**kwargs, "checkpoint": save}
                value = function(*args, **kwargs)
                save(value)
                os._exit(0)
            except BaseException:
                (Path(directory) / "error").write_text(traceback.format_exc())
                os._exit(1)

        wall_kill = False
        try:
            if wall_s is None:
                _, status, usage = os.wait4(pid, 0)
            else:
                while True:
                    done, status, usage = os.wait4(pid, os.WNOHANG)
                    if done:
                        break
                    remaining = wall_s - (time.monotonic() - started)
                    if remaining <= 0:
                        wall_kill = True
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        _, status, usage = os.wait4(pid, 0)
                        break
                    time.sleep(min(remaining, 0.01))
        finally:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        exitcode = os.waitstatus_to_exitcode(status)
        state = {0: "OK", -signal.SIGPROF: "TIMEOUT"}.get(exitcode, "ERR")
        if wall_kill and exitcode == -signal.SIGKILL:
            state = "TIMEOUT"
        detail = {"status": state, "wall_s": time.monotonic() - started,
                  "cpu_s": usage.ru_utime + usage.ru_stime}
        if state == "TIMEOUT":
            detail["cause"] = "WALL_CAP" if wall_kill else "CPU_CAP"
        if state == "ERR":
            err = Path(directory) / "error"
            detail["error"] = err.read_text() if err.exists() else f"worker exited {exitcode}"
        result = None
        if saved.exists():
            with saved.open("rb") as stream:
                result = pickle.load(stream)
        return result, detail
