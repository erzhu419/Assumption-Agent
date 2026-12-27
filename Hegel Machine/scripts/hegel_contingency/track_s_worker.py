"""Isolated Track S JSON-lines policy entry point (Python 3.10+)."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.modules["carla"] = None  # Also deny imports from worker site-packages.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from hegel_contingency._native_kernel import get_native_backend_seal
    from hegel_contingency.ipc_protocol import decode_msg, encode_msg
    from hegel_contingency.track_s import PolicyWorkerServer

    # Keep the Track S command handler and attest the isolated process on reset.
    server = PolicyWorkerServer()
    for line in sys.stdin:
        try:
            message = decode_msg(line)
            reply = server.handle(message)
            if message["cmd"] == "reset":
                reply["native_backend"] = get_native_backend_seal()
        except (TypeError, ValueError, OverflowError) as exc:
            reply = {"ok": False, "error": str(exc)}
        sys.stdout.write(encode_msg(reply))
        sys.stdout.flush()
        if reply["ok"] and message["cmd"] == "shutdown":
            break
