"""Only the remaining 39 cells after the first Astra client timeout."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path

from . import ab_panel as panel, ab_runner, checkpoint as cp, cli_client, lean_preflight
from . import lean_verifier, paired

# Exact original byte hashes, including the pending first call. Never alter these.
ORIGINAL = {
    "protocol.json": "b4e87bcd2943487782aa3da126fff958ec8e4cd2e21f3539a7c22a3279bf3ef9",
    "charged.json": "9902d09d6ae604078b816c9ad4c1e580e88bafddb6ec86e834bb453f831faab8",
    "001-M0R1.json": "65a5fe90239e0b802cb13385e218626344f14256ed8da5f1d8b6288f9b0346dd",
}
SUBDIR = "after_client_timeout"
TIMEOUT = 3600


@contextmanager
def _parent_lock(root):
    paired.bind_campaign(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if {p.name for p in root.iterdir()} - {SUBDIR} != set(ORIGINAL):
            raise ValueError("Unexpected campaign files")
        for name, expected in ORIGINAL.items():
            path = root/name
            if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Predecessor digest mismatch")
        out = root/SUBDIR
        if out.is_symlink() or out.resolve() != out:
            raise ValueError("Unsafe continuation path")
        yield out
    finally:
        os.close(fd)


def _amend(spec):
    if cp.digest(spec) != panel.PANEL_SHA:
        raise ValueError("Expected the full original panel")
    design = deepcopy(spec)
    first = design["targets"][0]
    if first["order"].pop(0) != "M0R1":
        raise ValueError("Unexpected unavailable cell")
    return design, dict(predecessor=ORIGINAL, carried_charge=1, unavailable=[first["id"], "M0R1"],
                        client_timeout=TIMEOUT, new_call_limit=156, router_job_size="heavy")


def run():
    with _parent_lock(paired.LIVE_DIR) as directory:
        rows, original = panel.load()
        design, amendment = _amend(original)
        names = ab_runner.catalogue()
        config = cp.protocol("live", panel.ARMS, panel.TURNS, panel.AB_EFFORT, rows, paired=design)
        for module in ("ab_runner", "ab_panel", "ab_metrics", "ab_decision", "ab_partial",
                       "ab_continue", "local_retry", "diagnostic_repair", "one_check"):
            config["code"][module] = sha256(Path(__file__).with_name(module+".py").read_bytes()).hexdigest()
        config.update(source="live", amendment=amendment, reviewed_head=paired.require_review())
        config["lean"] = lean_preflight.preflight()
        config["runtime"] = cli_client.validate_cli_pin(panel.AB_EFFORT, model=panel.AB_MODEL)
        request = partial(cli_client.live_response, model=panel.AB_MODEL, timeout=TIMEOUT)
        return ab_runner._execute(directory, config, rows, names, request, lean_verifier.verify_proof)


if __name__ == "__main__":
    result = run()
    print(json.dumps(dict(calls=result["calls"], protocol_sha256=result["protocol_sha256"])))
