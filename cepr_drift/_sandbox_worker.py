"""Isolated interpreter entry point. The IPC protocol accepts JSON data only."""
import math
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cepr_drift.sandbox import _CPU_TIMING, SandboxError, _WorkerBundle, _compile_component, _receive_json, _send_json


def _bounded_limit(kind, requested):
    _, hard = resource.getrlimit(kind)
    return requested if hard == resource.RLIM_INFINITY else min(hard, requested)


def serve():
    reader = sys.stdin.fileno()
    writer = sys.stdout.fileno()
    memory = _bounded_limit(resource.RLIMIT_AS, 192 * 1024 * 1024)
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    descriptors = _bounded_limit(resource.RLIMIT_NOFILE, 16)
    resource.setrlimit(resource.RLIMIT_NOFILE, (descriptors, descriptors))
    lifetime_cpu = _bounded_limit(resource.RLIMIT_CPU, 3600)
    resource.setrlimit(resource.RLIMIT_CPU, (min(2, lifetime_cpu), lifetime_cpu))
    _send_json(writer, {"ready": True, "cpu_total": time.process_time()})
    bundles = {}
    trace = []

    def solve_instance(instance):
        nonlocal spent
        if spent or msg["op"] != "call" or not msg["allow_solver"]:
            raise SandboxError("Native solver capability unavailable or already used")
        spent = True
        _send_json(writer, {"request": "solve_jssp_cpsat", "instance": instance, "id": msg["id"]})
        reply = _receive_json(reader)
        if "error" in reply:
            raise SandboxError(reply["error"])
        return reply["result"]

    while True:
        start = time.process_time_ns()
        try:
            msg = _receive_json(reader)
        except EOFError:
            return
        for key in msg["retire"]:
            bundles.pop(key, None)
        trace.clear()
        spent = False
        try:
            # RLIMIT_CPU uses integer seconds since process creation. The parent
            # separately enforces the per-request subsecond wall deadline.
            soft = min(lifetime_cpu, math.ceil(start / 1e9 + msg.get("timeout", 1)))
            resource.setrlimit(resource.RLIMIT_CPU, (soft, lifetime_cpu))
            op = msg["op"]
            if op == "clear":
                _compile_component.cache_clear()
                result = {}
            else:
                key = msg["id"]
                if op == "init":
                    observer = (lambda *args: trace.append(args)) if msg["trace"] else None
                    bundles[key] = _WorkerBundle(msg["sources"], msg["ticks"], msg["timeout"], observer, solve_instance)
                    value = None
                else:
                    value = bundles[key].call(msg["component"], msg["function"], *msg["args"], deepcopy_inputs=False, **msg["kwargs"])
                result = {"value": value, "edges": sorted(bundles[key].dynamic_edges), "trace": trace}
            _send_json(writer, result)
        except BaseException as exc:
            _send_json(writer, {"error": str(exc)[:2048], "kind": type(exc).__name__})
        result = value = msg = None
        trace.clear()
        # A separate fixed-size receipt avoids timing the JSON serializer
        # before it actually runs or billing its cost on the next request.
        os.write(writer, _CPU_TIMING.pack(start, time.process_time_ns()))


if __name__ == "__main__":
    serve()
