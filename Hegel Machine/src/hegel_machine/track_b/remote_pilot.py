"""Offline and explicitly authorized live calibration for Track B Mk2."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import platform
import signal
import statistics
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from causalchamber import lab
from scipy import stats


PROTOCOL_ID = "HEGEL-TRACKB-PROSPECTIVE-MK2-V2"
CAPS = {"L0": 90, "L1": 110, "L2": 130, "L3": 120, "L4": 160,
        "W0": 100, "W1": 100, "W2": 90, "Reserve": 100}
QUEUE_BLOCKS = ("L0", "L1", "L2", "W0")
MODELS = {"standard": "Light Tunnel Mk2", "full": "Wind Tunnel Mk2"}
BUDGET_FILE = "pilot_budget_state.json"
HTTP_TIMEOUT_S = 60.
EPSILON_L = 0.04  # Absolute error divided by dark-corrected nominal high signal.
HEADROOM = 0.95 * 65535
NOMINAL = (1, 3)
LED_OFF = {f"led_{i}_{band}": 0 for i in (1, 2, 3) for band in ("uv", "ir")}
LIGHT_BASE = dict(LED_OFF, green=0, blue=0, diode_ir_3=2, t_ir_3=3)
# Only this subset of the version 1.1 tables may be written by the pilot.
RANGES = {
    "standard": {
        **{name: (0, 4095) for name in LED_OFF},
        **{name: (0, 255) for name in ("red", "green", "blue")},
        "pol_1": (-270, 270), "pol_2": (-270, 270),
        "diode_ir_3": (0, 2), "diode_vis_3": (0, 1),
        "t_ir_3": (0, 3), "t_vis_3": (0, 3),
    },
    "full": {"load_in": (0, 1), "load_out": (0, 1), "hatch": (-45, 45)},
}


def sets(**values):
    return [("set", key, value) for key, value in values.items()]


def wait(ms):
    return ("wait", ms)


def measure(n=1):
    return ("measure", n)


def validate(config, instructions):
    for op, *args in instructions:
        if op == "set":
            name, value = args
            lo, hi = RANGES[config].get(name, (1, 0))
            if not lo <= value <= hi:
                raise ValueError(f"Invalid {config} target or value for {name}")
            if config == "standard" and not name.startswith("pol_") and not float(value).is_integer():
                raise ValueError("Expected a discrete optical setting")
            if name in LIGHT_BASE and value != LIGHT_BASE[name]:
                raise ValueError("Fixed reference settings must be preserved")
        elif op not in ("wait", "measure") or type(args[0]) is not int or args[0] <= 0:
            raise ValueError("Invalid instruction")


class BudgetStop(Exception):
    """No more complete acquisitions fit this reservation."""


class CalibrationStop(Exception):
    """An observed engineering prerequisite failed."""


@dataclass
class CreditGuard:
    """Bound gross reservations even if a reply, stop or refund is lost."""

    max_credits: int = 1000
    cleanup_margin: float = 3.0

    def __post_init__(self):
        if type(self.max_credits) is not int or not 1 <= self.max_credits <= 1000:
            raise ValueError("Credit limit must be an integer from 1 to 1000")
        if not math.isfinite(self.cleanup_margin) or self.cleanup_margin <= 0:
            raise ValueError("Invalid cleanup margin")
        self.committed = 0
        self.by_block = defaultdict(int)
        self.redirect = 0
        self.wallet_delta = 0
        self.path = None

    @contextmanager
    def locked(self, directory, mode, light, wind):
        """Serialize reservations and checkpoints, including across CLI processes."""
        root = Path(directory)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / BUDGET_FILE
        self.dir_fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(self.dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = dict(protocol=PROTOCOL_ID, mode=mode, light=light, wind=wind)
            if self.path.exists():
                state = json.loads(self.path.read_text(encoding="utf8"))
                if (state["protocol"] != PROTOCOL_ID or state["mode"] != mode
                        or state["light"] != light or (wind and state["wind"] not in (None, wind))):
                    raise ValueError("Pilot budget belongs to another mode or chamber")
                self.state = state
                if wind:
                    state["wind"] = wind
                self.committed = state["reserved_credits"]
                self.wallet_delta = state["wallet_delta"]
                self.by_block.update(state["by_block"])
                self.redirect = state["redirected_wind_seconds"]
                if (type(self.committed) is not int or type(self.wallet_delta) is not int
                        or not 0 <= self.wallet_delta <= self.committed <= 1000
                        or self.redirect not in (0, CAPS["W1"] + CAPS["W2"])
                        or any(b not in CAPS or type(n) is not int or not 0 <= n <= self.limit(b)
                               for b, n in self.by_block.items())
                        or sum(self.by_block.values()) != self.committed):
                    raise ValueError("Inconsistent pilot budget")
            elif any(root.glob("run-*/events.jsonl")):
                raise ValueError("Existing pilot evidence has no budget state")
            elif (root / "events.jsonl").exists():
                # Preserve the pre-ledger synthetic fixture in its original
                # directory. Never reset a live or previously metered pilot.
                legacy = root / "pilot_calibration.json"
                if mode != "dry-run" or not legacy.is_file():
                    raise ValueError("Existing pilot evidence has no budget state")
                fixture = json.loads(legacy.read_text(encoding="utf8"))
                if fixture.get("mode") != "dry-run" or "cumulative_reserved_credits" in fixture:
                    raise ValueError("Missing pilot budget state")
            yield self._previous()
        finally:
            os.close(self.dir_fd)

    def _previous(self):
        """Resume only from an intact calibration sealed by this pilot."""
        if "calibration" not in self.state:
            return {}
        data = (self.path.parent / self.state["calibration"]).read_bytes()
        if _sha(data) != self.state["calibration_sha256"]:
            raise ValueError("Previous calibration does not match the budget checkpoint")
        previous = json.loads(data)
        # JSON object keys are strings, but acquisition indexes by hardware setting.
        for stage, key in (("L1", "nominal_signal"), ("L4", "carryover")):
            if key in previous.get(stage, {}):
                previous[stage][key] = {int(k): v for k, v in previous[stage][key].items()}
        return previous

    def persist(self):
        if self.path is None:
            return
        self.state.update(reserved_credits=self.committed, wallet_delta=self.wallet_delta,
                          by_block=dict(self.by_block), redirected_wind_seconds=self.redirect)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
            stream.write(_encode(self.state, 2).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, self.path)
        os.fsync(self.dir_fd)

    def limit(self, block):
        if self.redirect and block in ("W1", "W2"):
            return 0
        return CAPS[block] + (self.redirect if block == "Reserve" else 0)

    def available(self, block):
        return max(0, min(self.limit(block) - self.by_block[block], self.max_credits - self.committed))

    def commit(self, block, amount):
        if type(amount) is not int or not 0 < amount <= self.available(block):
            raise BudgetStop("Reservation or quote exceeds remaining cap")
        self.by_block[block] += amount
        self.committed += amount
        self.persist()  # Durable before a paid call, even if the reply is lost.

    def fits(self, remaining, estimate):
        return 0 <= estimate and remaining >= estimate + self.cleanup_margin


class ChamberSessionAdapter(Protocol):
    """The paid boundary. All methods have an offline equivalent."""

    deadline_ts: float
    cleanup_ts: float
    def call(self, operation, *args, **kwargs): ...
    def clock(self) -> float: ...
    def wallet(self) -> int: ...
    def transactions(self) -> list: ...
    def inspect(self, chamber_id: str, config: str, queue: bool) -> dict: ...
    def session(self, chamber_id: str, config: str, duration: int): ...
    def protocol(self, chamber_id: str, config: str) -> lab.Protocol: ...
    def download(self, experiment_id: str) -> tuple[pd.DataFrame, dict]: ...


class LiveChamberAdapter:
    clock = staticmethod(time.monotonic)
    deadline_ts = cleanup_ts = math.inf

    def call(self, operation, *args, cleanup=False, **kwargs):
        """Bound the whole SDK call, including login, redirects and streamed reads.

        SDK 1.0.0 uses two different requests entry points with no timeout
        option. Use a POSIX main-thread watchdog scoped to each call.
        """
        remaining = (self.cleanup_ts if cleanup else self.deadline_ts) - self.clock()
        if cleanup and remaining <= 0:
            # Even a late response must trigger a bounded attempt to release
            # hardware. The caller records the actual overrun and stops.
            remaining = 1.
        if remaining <= 0:
            raise BudgetStop("Block deadline reached")
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError("Remote Lab requires an available watchdog timer")

        def expired(*_):
            if remaining <= HTTP_TIMEOUT_S and not cleanup:
                raise BudgetStop("Block deadline reached during SDK request")
            raise TimeoutError("Remote Lab request timeout")

        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, min(HTTP_TIMEOUT_S, remaining))
            return operation(*args, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def __init__(self, credentials_file=None):
        credentials = None
        if credentials_file is None:
            user = os.getenv("CAUSALCHAMBER_USER")
            password = os.getenv("CAUSALCHAMBER_PASSWORD")
            if user or password:
                if not user or not password:
                    raise ValueError("Both Remote Lab environment variables are required")
                credentials = (user, password)
            else:
                credentials_file = "~/.config/causalchamber/credentials.ini"
        path = str(Path(credentials_file).expanduser()) if credentials_file else None
        try:
            self.rlab = self.call(lab.login, credentials_file=path, credentials=credentials, verbose=False)
        except Exception:
            raise RuntimeError("Remote Lab login failed") from None

    def wallet(self):
        return self.call(self.rlab.get_account)["wallet"]["credits"]

    def transactions(self):
        return self.call(self.rlab.get_transactions, verbose=False)

    def inspect(self, chamber_id, config, queue):
        data = self.call(self.rlab.get_chamber, chamber_id, verbose=False)
        mode = "queue" if queue else "interactive"
        valid = any(c["chamber_config"] == config and str(c["config_version"]) == "1.1"
                    for c in data["configs"])
        if (data["chamber_id"] != chamber_id or data["chamber_model"] != MODELS[config]
                or data["mode"] != mode or not valid or data["chamber_state"] == "unavailable"
                or (not queue and data.get("session") is not None)):
            raise CalibrationStop("Chamber, availability, configuration or mode mismatch")
        return {"chamber_id": chamber_id, "model": data["chamber_model"], "mode": mode,
                "config": config, "config_version": "1.1",
                "codebase_version": data.get("codebase_version")}

    @contextmanager
    def session(self, chamber_id, config, duration):
        # Session.__exit__ calls stop once, including on exceptions. SDK warnings
        # on a second failure may include unfiltered provider error text.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", module=r"causalchamber\.lab\.lab")
            session = self.call(self.rlab.new_session, chamber_id, config, duration, verbose=False)
            # V1 opens in new_session. __enter__ only returns the chamber.
            chamber = session.__enter__()
            try:
                yield chamber
            finally:
                self.call(session.__exit__, *sys.exc_info(), cleanup=True)

    def protocol(self, chamber_id, config):
        return self.call(self.rlab.new_experiment, chamber_id, config)

    def download(self, experiment_id):
        deadline = self.deadline_ts if math.isfinite(self.deadline_ts) else self.clock() + HTTP_TIMEOUT_S
        status = None
        try:
            while True:
                if self.clock() >= deadline:
                    raise BudgetStop("Queue deadline reached")
                job = self.call(self.rlab.get_experiment, experiment_id)
                status = job["status"]
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise BudgetStop("Queue deadline reached during polling")
                if status == "DONE":
                    break
                if status in ("CANCELED", "FAILED", "STOPPING"):
                    raise RuntimeError("Queue experiment did not complete")
                time.sleep(min(2., remaining))
        finally:
            if status not in ("DONE", "CANCELED", "FAILED", "STOPPING"):
                self.call(self.rlab.cancel_experiment, experiment_id, cleanup=True)
        with tempfile.TemporaryDirectory() as root:
            data = self.call(self.rlab.download_data, experiment_id, root=root, verbose=False).dataframe
        if self.clock() >= deadline:
            raise BudgetStop("Queue deadline reached during download")
        return data, {k: job[k] for k in ("config_version", "codebase_version", "chamber_id",
                                         "chamber_config") if job.get(k) is not None}


class MockChamberAdapter:
    """Virtual clock and wallet. No Lab instance or credential lookup."""

    def __init__(self, *, seed=20261218, ir_drift=False, wind_mismatch=False,
                 switch_transient=False, slowdown=1.0):
        # The optional image decoder announces missing torch on package import.
        with redirect_stdout(io.StringIO()):
            from causalchamber.simulators.lt.sensors.main import Deterministic
        if not math.isfinite(slowdown) or slowdown < 1:
            raise ValueError("Slowdown must be finite and at least one")
        self.slowdown = slowdown
        self.ir_drift = ir_drift
        self.wind_mismatch = wind_mismatch
        self.switch_transient = switch_transient
        self.rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        self.now = 0.0
        self.balance = 1000
        self.history = []
        self.counter = 0
        self.data = {}
        # Synthetic spectral responsivity, finite crossed transmission and
        # distances. Only the red column contributes to pilot measurements.
        self.optics = Deterministic(
            S=np.array([[7., 2., 1.], [16., 9., 6.]]), d1=100, d2=120, d3=140,
            Ts=np.full(3, .76), Tp=np.full(3, .60), Tc=np.full(3, .012),
            Q=np.array([[.0012, .001, .001]]), C0=.006, A=1., a1=0., a2=0.)

    def clock(self):
        return self.now

    @staticmethod
    def call(operation, *args, **kwargs):
        return operation(*args, **kwargs)

    def wallet(self):
        return self.balance

    def transactions(self):
        return self.history.copy()

    def inspect(self, chamber_id, config, queue):
        return dict(chamber_id=chamber_id, model=MODELS[config], config=config,
                    config_version="1.1", codebase_version="offline-mk2",
                    mode="queue" if queue else "interactive")

    @contextmanager
    def session(self, chamber_id, config, duration):
        self.counter += 1
        chamber = _MockSession(self, chamber_id, config, duration)
        try:
            yield chamber
        finally:
            chamber.stop()

    def protocol(self, chamber_id, config):
        return _MockProtocol(chamber_id, config, self)

    def download(self, experiment_id):
        return self.data.pop(experiment_id), {"codebase_version": "offline-mk2"}


class _MockSession(lab.Chamber):
    """Reuse v1's actual Chamber command builder and Batch serialization."""

    def __init__(self, owner, chamber_id, config, duration):
        self.owner = owner
        self._config, self._chamber_id = config, chamber_id
        self._session_id = f"mock-{owner.counter}"
        self._chamber_model = MODELS[config]
        self._config_version, self._codebase_version = "1.1", "offline-mk2"
        self.start = owner.now
        self.end = owner.now + duration
        owner.balance -= duration
        owner.now += min(duration, 1.8 * owner.slowdown)
        self.values = (dict(LIGHT_BASE, red=0, pol_1=0, pol_2=0, diode_vis_3=1, t_vis_3=3)
                       if config == "standard" else dict(load_in=.01, load_out=.01, hatch=0))
        self.direction = {"pol_1": 0, "pol_2": 0}
        self.changed = False
        self.transient = self.count = 0
        self.pressure = 0.
        self.fans = np.zeros(2)

    def stop(self):
        self.owner.now = max(self.owner.now, min(self.end, self.owner.now + .1))
        refund = max(0, math.floor(self.end - self.owner.now))
        self.owner.balance += refund
        self.owner.history.append(dict(session_id=self.session_id,
                                       amount=-round(self.end - self.start) + refund))

    def _advance(self, seconds):
        if self.owner.now + seconds > self.end:
            self.owner.now = max(self.owner.now, self.end)
            raise BudgetStop("Mock reservation expired")
        self.owner.now += seconds
        if self.config == "full":
            opening = abs(self.values["hatch"]) / 45
            loads = np.array([self.values["load_in"], self.values["load_out"]])
            self.fans += (loads - self.fans) * (1 - math.exp(-seconds / .14))
            vent = 1 + (.55 if self.owner.wind_mismatch else -.55) * opening
            goal = 100 * (loads[0] ** 2 - loads[1] ** 2) * vent
            self.pressure += (goal - self.pressure) * (1 - math.exp(-seconds / (.2 + .2 * opening)))

    def _submit_instructions(self, instructions):
        self._advance(.06 * self.owner.slowdown)
        rows = []
        for command in instructions:
            op, *args = command.split(",")
            if op == "SET":
                name, value = args[0], float(args[1])
                delta = value - self.values[name]
                if delta and name.startswith("pol_"):
                    self.direction[name] = np.sign(delta)
                if delta and name in ("diode_vis_3", "t_vis_3"):
                    self.transient = 2
                self.values[name] = value
                self.changed = True
                travel = .004 * abs(delta) if name in ("pol_1", "pol_2", "hatch") else 0
                self._advance((.002 + travel) * self.owner.slowdown)
            elif op == "WAIT":
                self._advance(int(args[0]) / 1000)
            else:
                for _ in range(int(args[0])):
                    self._advance((.101 if self.config == "standard" else .085) * self.owner.slowdown)
                    self.count += 1
                    row = dict(self.values, timestamp=1_800_000_000 + self.owner.now,
                               counter=self.count, intervention=int(self.changed))
                    if self.config == "standard":
                        row.update(transient=self.transient, dir1=self.direction["pol_1"],
                                   dir2=self.direction["pol_2"])
                        self.transient = max(0, self.transient - 1)
                    else:
                        ambient = 101325 + .4 * math.sin(self.owner.now / 6)
                        row.update(pressure_ambient=ambient, rpm_in=4500*self.fans[0],
                                   rpm_out=4500*self.fans[1], hatch_angle=self.values["hatch"],
                                   pressure_downwind=ambient+self.pressure+self.owner.rng.normal(0, .09))
                    rows.append(row)
                    self.changed = False
        if rows:
            frame = pd.DataFrame(rows)
            if self.config == "standard":
                self._light(frame)
            return frame

    def _light(self, frame):
        inp = frame.copy()
        for i in (1, 2):
            inp[f"diode_ir_{i}"], inp[f"diode_vis_{i}"] = 2, 1
            inp[f"t_ir_{i}"] = inp[f"t_vis_{i}"] = 3
            inp[f"pol_{i}"] += .09 * frame.pop(f"dir{i}")
        inp["v_c"] = inp["v_angle_1"] = inp["v_angle_2"] = 5
        sim = self.owner.optics
        raw = dict(zip(sim.outputs_names, sim.simulate_from_inputs(inp), strict=True))
        transient = frame.pop("transient").to_numpy()
        for name, values in raw.items():
            signal = np.asarray(values).reshape(-1)
            if name == "current":
                frame["current_ls"] = signal + self.owner.rng.normal(0, .0002, len(frame))
            elif name.startswith("angle"):
                frame[name] = signal + self.owner.rng.normal(0, .025, len(frame))
                frame[name + "_digital"] = np.rint(signal).astype(int)
            else:
                if name == "ir_3" and self.owner.ir_drift:
                    signal *= np.where(frame.diode_vis_3 == 0, 1.12, 1.)
                if name == "vis_3" and self.owner.switch_transient:
                    signal *= 1 + transient * .05
                noise = self.owner.rng.normal(0, 1.5 + .00035 * signal)
                frame[name] = np.clip(np.rint(signal + 17 + noise), 0, 65535).astype(int)


class _MockProtocol(lab.Protocol):
    def cost(self, verbose=True):
        return math.ceil(2 + sum(_wire_seconds(s, self.config) for s in self.instructions)
                         * self._API.slowdown)

    def submit(self, tag=None):
        with self._API.session(self.chamber_id, self.config, self.cost(False)) as chamber:
            self._API.data[chamber.session_id] = chamber._submit_instructions(self.instructions)
            return chamber.session_id


def _wire_seconds(command, config):
    op, *args = command.split(",")
    if op == "MSR":
        return int(args[0]) * (.12 if config == "standard" else .10)
    if op == "WAIT":
        return int(args[0]) / 1000
    return .3 if args[0] == "hatch" else .5 if args[0].startswith("pol_") else .004

# Shared acquisition

def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _encode(data, indent=None):
    return json.dumps(data, indent=indent, default=_json, allow_nan=False) + "\n"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Custody:
    """Create each evidence file once. Repeated CLI runs get separate directories."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            self.root = Path(tempfile.mkdtemp(prefix="run-", dir=self.root))
        self.events = self.root / "events.jsonl"
        self.events.touch(mode=0o600, exist_ok=False)
        self.files = {}
        self.count = 0

    def log(self, kind, **fields):
        with self.events.open("a", encoding="utf8") as stream:
            stream.write(_encode(dict(utc=datetime.now(UTC).isoformat(),
                                      monotonic=time.monotonic(), event=kind, **fields)))
            stream.flush()
            os.fsync(stream.fileno())

    def save(self, name, contents):
        data = contents.encode()
        fd = os.open(self.root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.files[name] = _sha(data)

    def seal(self, result, report):
        self.save("pilot_calibration.json", _encode(result, 2))
        self.save("pilot_report.md", report)
        self.files[self.events.name] = _sha(self.events.read_bytes())
        manifest = dict(protocol=PROTOCOL_ID, mode=result["mode"], sha256=self.files,
                        raw_frames=self.count, status=result["status"])
        self.save("pilot_custody_manifest.json", _encode(manifest, 2))


class Pilot:
    def __init__(self, adapter: ChamberSessionAdapter, guard, custody, result, seed, queue,
                 budget_ceiling_usd=None):
        self.adapter = adapter
        self.guard = guard
        self.custody = custody
        self.results = result
        self.rng = np.random.default_rng(seed)
        self.queue = queue
        self.budget_ceiling_usd = budget_ceiling_usd
        self.chamber = None
        self.last_wall = 0.

    def _estimate(self, instructions):
        positions = self.positions.copy()
        seconds = .25
        for op, *args in instructions:
            if op == "measure":
                seconds += args[0] * (.12 if self.config == "standard" else .10)
            elif op == "wait":
                seconds += args[0] / 1000
            elif args[0] in positions:
                name, value = args
                seconds += .005 * abs(value - positions[name]) + .012
                positions[name] = value
            else:
                seconds += .3 if args[0] == "hatch" else .004
        return seconds * self.factor, positions

    def remaining(self):
        seconds = self.adapter.cleanup_ts - self.adapter.clock()
        if self.queue:
            return min(self.guard.available(self.block), seconds - self.queue_delay)
        return seconds

    def check_deadline(self):
        if self.adapter.clock() >= self.adapter.deadline_ts:
            raise BudgetStop("Block deadline reached, stopping for cleanup")

    def can_fit(self, instructions):
        return self.guard.fits(self.remaining(), self._estimate(instructions)[0])

    def acquire(self, label, instructions):
        """Log intent before dispatch and seal even malformed or partial replies."""
        self.check_deadline()
        validate(self.config, instructions)
        estimate, positions = self._estimate(instructions)
        if not self.guard.fits(self.remaining(), estimate):
            raise BudgetStop(f"Insufficient time for {label} plus cleanup")
        batch = (self.adapter.protocol(self.chamber_id, self.config) if self.queue
                 else self.chamber.new_batch())
        for op, *args in instructions:
            if op == "measure":
                batch.measure(args[0], delay=0)
            elif op == "wait":
                batch.wait(args[0])
            else:
                batch.set(*args)
        quote = None
        if self.queue:
            quote = self.adapter.call(batch.cost, verbose=False)
            self.check_deadline()
            if (type(quote) is not int or quote <= 0 or quote > self.adapter.wallet()
                    or not self.guard.fits(self.remaining(), max(quote, estimate))):
                self.custody.log("quote_refused", block=self.block, label=label, quote=quote)
                raise BudgetStop("Queue quote exceeds remaining credits or margin")
        context = dict(block=self.block, label=label, session_id=self.session_id)
        self.custody.log("dispatch", **context, instructions=batch.instructions,
                         retries=0, quote=quote, estimate_s=estimate, remaining_s=self.remaining())
        start = self.adapter.clock()
        metadata = {}
        if not self.guard.fits(self.remaining(), max(estimate, quote or 0)):
            raise BudgetStop("Cleanup margin reached during logging")
        if self.queue:
            self.guard.commit(self.block, quote)
            self.check_deadline()
            job_id = self.adapter.call(batch.submit)
            context["experiment_id"] = job_id
            self.custody.log("queued", **context)
            data, metadata = self.adapter.download(job_id)
        elif len(instructions) == 1 and instructions[0][0] == "measure":
            data = self.adapter.call(self.chamber.measure, instructions[0][1], delay=0)
        elif len(instructions) == 1 and instructions[0][0] == "set":
            data = self.adapter.call(self.chamber.set, *instructions[0][1:])
        else:
            data = self.adapter.call(batch.submit)
        self.last_wall = self.adapter.clock() - start
        if self.queue:
            self.queue_delay = max(self.queue_delay, self.last_wall - quote)
        else:
            self.positions = positions
            self.factor = max(self.factor, self.last_wall / estimate * self.factor)
        expected = sum(op[1] for op in instructions if op[0] == "measure")
        if data is None:
            if expected:
                raise CalibrationStop("No measurements returned")
            self.custody.log("acknowledged", **context, elapsed_s=self.last_wall)
            self.check_deadline()
            return None
        if isinstance(data, tuple):
            data = data[0]
        self.custody.count += 1
        name = f"{self.custody.count:04d}_{self.block}.csv"
        self.custody.save(name, data.to_csv(index=False))
        self.custody.log("received", **context, raw=name, sha256=self.custody.files[name],
                         rows=len(data), elapsed_s=self.last_wall, metadata=metadata)
        self.check_deadline()
        if (metadata.get("chamber_id", self.chamber_id) != self.chamber_id
                or metadata.get("chamber_config", self.config) != self.config
                or str(metadata.get("config_version", "1.1")) != "1.1"):
            raise CalibrationStop("Queue hardware metadata mismatch")
        required = (["vis_3", "ir_3", "angle_1", "angle_1_digital", "vis_1", "current_ls"]
                    if self.config == "standard" else ["pressure_ambient", "pressure_downwind"])
        required.append("timestamp")
        if (len(data) != expected or not set(required).issubset(data)
                or not np.isfinite(data[required]).all().all()
                or not np.all(np.diff(data.timestamp) > 0)):
            raise CalibrationStop("Incomplete or invalid measurement frame")
        if not self.queue:
            if data.timestamp.iloc[0] <= self.last_device_time:
                raise CalibrationStop("Device time reversed between batches")
            self.last_device_time = float(data.timestamp.iloc[-1])
        return data.reset_index(drop=True)

    def execute(self, block, chamber_id, config, action):
        """One fresh reservation. The SDK stops the chamber before wallet inspection."""
        self.block, self.chamber_id, self.config = block, chamber_id, config
        start = self.adapter.clock()
        self.queue_delay = 0.
        self.positions = {"pol_1": 0., "pol_2": 0.}
        self.factor = getattr(self.adapter, "slowdown", 1.)
        self.last_device_time = -math.inf
        self.session_id = None
        record = self.results["blocks"].setdefault(block, {"attempts": []})
        attempt = {"action": action.__name__, "chamber_id": chamber_id, "status": "interrupted"}
        record["attempts"].append(attempt)
        self.custody.log("attempt", block=block, **attempt)
        before = None
        previous = self.guard.committed
        cap = self.guard.available(block)
        self.adapter.cleanup_ts = start + cap
        self.adapter.deadline_ts = self.adapter.cleanup_ts - self.guard.cleanup_margin
        try:
            if cap <= self.guard.cleanup_margin:
                raise BudgetStop("No remaining block or pilot budget for acquisition and cleanup")
            self.check_deadline()
            before = self.adapter.wallet()
            duration = min(cap, int(before))
            self.adapter.cleanup_ts = start + duration
            self.adapter.deadline_ts = self.adapter.cleanup_ts - self.guard.cleanup_margin
            self.check_deadline()
            info = self.adapter.inspect(chamber_id, config, self.queue)
            self.custody.log("inspection", block=block, **info)
            self.check_deadline()
            if self.queue:
                action(self)
                self.check_deadline()
            else:
                if duration < 60:
                    raise BudgetStop("Fewer than 60 reservable seconds")
                self.guard.commit(block, duration)
                self.custody.log("opening", block=block, duration=duration, **info)
                self.check_deadline()
                with self.adapter.session(chamber_id, config, duration) as chamber:
                    self.chamber = chamber
                    self.session_id = chamber.session_id
                    attempt["session_id"] = self.session_id
                    actual = {k: getattr(chamber, k) for k in
                              ("chamber_id", "session_id", "config", "config_version",
                               "model", "codebase_version")}
                    self.custody.log("session", block=block, **actual)
                    if (chamber.config != config or chamber.chamber_id != chamber_id
                            or str(chamber.config_version) != "1.1" or chamber.model != MODELS[config]):
                        raise CalibrationStop("Session metadata mismatch")
                    self.check_deadline()
                    action(self)
                    self.check_deadline()
            attempt["status"] = "complete"
        except (BudgetStop, CalibrationStop) as exc:
            attempt.update(status="partial", reason=str(exc))
        finally:
            self.chamber = None
            attempt["reserved"] = self.guard.committed - previous
            # The session is closed. Reconcile within the remaining cleanup
            # window and retain the gross debit if no response is available.
            self.adapter.deadline_ts = self.adapter.cleanup_ts
            try:
                delta = before - self.adapter.wallet() if before is not None else 0
            except Exception:
                attempt.update(status="interrupted", reason="Wallet reconciliation failed")
                raise
            finally:
                attempt["elapsed_s"] = self.adapter.clock() - start
                if cap and self.adapter.clock() > self.adapter.cleanup_ts:
                    attempt.update(status="partial", reason="Block cap exceeded during acquisition or cleanup")
                self.adapter.deadline_ts = self.adapter.cleanup_ts = math.inf
                record.update(status=attempt["status"], reserved=attempt["reserved"])
                self.custody.log("closed", block=block, **attempt)
            attempt["wallet_delta"] = delta
            self.guard.wallet_delta += delta
            self.guard.persist()
            self.custody.log("wallet", block=block, delta=delta)
            if not 0 <= delta <= attempt["reserved"]:
                raise RuntimeError("Unreconciled wallet change")

# Optical calibration

def _mode(mode):
    return sets(diode_vis_3=mode[0], t_vis_3=mode[1])


def _optical(red, p=0, theta=0, mode=NOMINAL):
    return sets(**LIGHT_BASE, red=red, pol_1=p, pol_2=theta) + _mode(mode)


def _clipped(data):
    return bool((data[["vis_3", "ir_3"]] >= HEADROOM).any().any())


def _duration(data):
    return float(data.timestamp.iloc[-1] - data.timestamp.iloc[0])


def optical_range(r: Pilot):
    out = r.results["L0"] = {"clock_valid": False, "levels": [], "linearity": {}}
    if not r.queue:
        r.acquire("source_off", sets(red=0))
    dark = r.acquire("dark", _optical(0) + [measure(10)])
    channels = ["vis_3", "ir_3"]
    offsets = dark[channels].mean()
    out["dark"] = offsets.to_dict()
    slopes = []
    for red in (32, 64, 128, 192, 224):
        rows = r.acquire(f"red_{red}", _optical(red) + [measure(5)])
        if _clipped(rows):
            out["headroom_stop"] = red
            break
        slope = (rows[channels].mean() - offsets).to_numpy() / red
        if np.any(slope <= 0) or (slopes and np.any(abs(slope / np.median(slopes, axis=0) - 1) > .08)):
            out["linearity_stop"] = red
            break
        slopes.append(slope)
        out["linearity"][red] = slope.tolist()
        out["levels"].append(red)
    if len(out["levels"]) < 3:
        raise CalibrationStop("Fewer than three safe linear levels, recalibration required")
    out["levels"] = out["levels"][-3:]
    mid = out["mid_anchor"] = out["levels"][1]
    waits = {}
    for ms in (100, 500):
        plan = _optical(mid) + [measure(), wait(ms), measure()] * 3
        timing = r.acquire(f"clock_{ms}", plan)
        waits[ms] = np.diff(timing.timestamp.to_numpy())[::2].tolist()
    motion = {}
    for angle in (0, 45):
        runs = []
        for trial in range(3):
            plan = (_optical(mid) + [measure()] + sets(pol_1=angle) + [measure()]
                    + sets(pol_1=0) + [measure()])
            runs.append(_duration(r.acquire(f"motion_{angle}_{trial}", plan)))
        motion[angle] = runs
    cadence = float(np.median(motion[0])) / 2
    valid = all(abs(t - cadence - ms/1000) <= .035 for ms, samples in waits.items() for t in samples)
    out.update(clock_valid=valid, waits_s=waits, round_trip_s=motion, cadence_s=cadence,
               motion_overhead_s=statistics.median(motion[45]) - statistics.median(motion[0]))
    if not valid:
        raise CalibrationStop("Device clock did not reproduce bracketed waits")


def _key(mode):
    return f"{mode[0]}/{mode[1]}"


def optical_grid(r: Pilot):
    levels = r.results["L0"]["levels"]
    mid = levels[1]
    modes = [(diode, t) for diode in (0, 1) for t in range(4)]
    plan = _optical(mid) + [measure(4)]
    cells = []
    for i, red in enumerate([0, *levels]):
        order = modes[2*i:] + modes[:2*i]
        for mode in order[::-1] if i % 2 else order:
            cells.append((mode, red))
            plan += sets(red=red) + _mode(mode) + [measure(4)]
    plan += sets(red=mid) + _mode(NOMINAL) + [measure(4)]
    data = r.acquire("sensitivity_grid", plan)
    means, noises = {}, []
    for i, cell in enumerate(cells, 1):
        # Keep first-switch rows in custody and use settled rows for the step ratio.
        tail = data.iloc[4*i+2:4*i+4].vis_3
        means[cell] = float(tail.mean())
        noises.append(float(tail.std()))
    dark = {m: means[m, 0] for m in modes}
    nominal = {red: means[NOMINAL, red] - dark[NOMINAL] for red in levels}
    out = r.results["L1"] = dict(
        dark_offsets={_key(m): v for m, v in dark.items()},
        noise_sd=statistics.median(noises), nominal=NOMINAL,
        anchor_means=[float(data.vis_3.iloc[a:a+4].mean()) for a in (0, 132)],
        nominal_signal=nominal, dark_ir=float(data.loc[data.red == 0, "ir_3"].mean()))
    if _clipped(data) or min(nominal.values()) <= 0:
        raise CalibrationStop("Unsafe detector grid")
    ratios = {_key(m): [(means[m, red] - dark[m]) / nominal[red] for red in levels]
              for m in modes}
    out["sensitivity_ratios"] = ratios
    angles = [0, 35, -35, 45, -45, 50, -50, 90]
    response, residual, encoder = {}, {}, {}
    for direction in (-1, 1):
        plan = _optical(mid)
        for angle in angles:
            plan += sets(pol_1=angle - direction * 5) + sets(pol_1=angle) + [measure(4)]
        rows = r.acquire(f"malus_{direction}", plan)
        curve = rows.vis_3.to_numpy().reshape(-1, 4).mean(axis=1) - dark[NOMINAL]
        response[direction] = dict(zip(angles, curve.tolist(), strict=True))
        residual[direction] = float(np.mean(rows.angle_1.to_numpy() - np.repeat(angles, 4)))
        encoder[direction] = float(np.mean(rows.angle_1_digital.to_numpy() - np.repeat(angles, 4)))
    tp, tc = (statistics.mean(y[a] for y in response.values()) for a in (0, 90))
    if not 0 <= tc < tp:
        raise CalibrationStop("Invalid crossed or parallel transmission")
    k = tc / tp
    out.update(T_p=tp, T_c=tc, k=k, angle_response=response, analog_error_deg=residual,
               backlash_deg=abs(residual[1] - residual[-1]), encoder_error_deg=encoder,
               encoder_backlash_deg=abs(encoder[1] - encoder[-1]))
    # Equal-exposure diode decrement first, then equal-diode exposure decrement.
    for mode in ((0, 3), (1, 2)):
        values = ratios[_key(mode)]
        alpha = statistics.median(values)
        if k < alpha < 1 and max(values) - min(values) < .05:
            d = math.degrees(math.acos(math.sqrt((alpha - k) / (1 - k))))
            # Provider motor default is 3200 steps per revolution.
            command = round(d * 3200 / 360) * 360 / 3200
            bound = 90 - max(d, command)
            if bound >= 35:
                out.update(b_mode=mode, alpha_hw=alpha, d_match_deg=d,
                           signed_offsets_deg=[-d, d], imposed_deg=command,
                           d_max_deg=max(d, command), command_bound_deg=bound)
                return
    raise CalibrationStop("No feasible one-step sensitivity match")


def _audit(mode):
    """Symmetric nominal reference, including identical sham writes and flushes."""
    return (_mode(NOMINAL) + [wait(150), measure(2), measure()]
            + _mode(mode) + [wait(150), measure(2)])


def _delivery(red, p, theta):
    return sets(red=red, pol_1=p, pol_2=theta) + [measure()]


def _audit_challenge(r, levels, mode, scale, vis_floor):
    # Each resumed row is compared with the corresponding no-switch row at
    # the same operating gain. The nominal sham receives the same writes.
    trials, plan, layout = [], _optical(levels[0]), []
    for red in levels:
        for operating in (mode, NOMINAL):
            paths = {}
            trials.append(dict(red=red, paths=paths))
            for audit in r.rng.permutation([True, False]):
                # Condition the gain before the delivery. The public read is
                # the first post-actuation row, immediately followed by the audit.
                plan += _mode(operating) + [measure(2)] + _delivery(red, 0, 0)
                if audit:
                    plan += _audit(operating)
                plan += [measure(5)]
                path = "real" if audit and operating == mode else "sham" if audit else "control"
                layout.append((paths, path, 13 if audit else 8))
    data = r.acquire("randomized_switch_and_sham", plan)
    start = 0
    for paths, path, count in layout:
        rows = data.iloc[start:start+count]
        start += count
        # A failed IR channel must not disqualify an independent visible audit.
        visible = rows.vis_3
        paths[path] = dict(resumed=visible.iloc[-5:].tolist(), seconds=_duration(rows),
                           public=float(visible.iloc[2]),
                           clipped=bool(visible.min() <= vis_floor or visible.max() >= HEADROOM))
        if path != "control":
            paths[path]["reference"] = _visible_reference(rows.iloc[2:])
    for trial in trials:
        paths = trial["paths"]
        audit_path = paths["real" if "real" in paths else "sham"]
        delta = np.subtract(audit_path["resumed"], paths["control"]["resumed"]) / scale
        grid = r.results["L1"]
        expected = grid["nominal_signal"][trial["red"]] + grid["dark_offsets"]["1/3"]
        trial.update(resumed_deltas=delta.tolist(),
                     reference_error=(audit_path["reference"] - expected) / scale)
    clean = all(max(map(abs, trial["resumed_deltas"])) < EPSILON_L/4
                and abs(trial["reference_error"]) < EPSILON_L/4
                and not any(p["clipped"] for p in trial["paths"].values()) for trial in trials)
    return trials, clean


def _visible_reference(rows):
    return float(rows.vis_3.iloc[3])  # public, two flush rows, nominal read


def _first_ir_reference(rows, knots):
    ir = float(rows.ir_3.iloc[0])
    x = knots["ir_3"]
    return float(np.interp(ir, x, knots["nominal_vis_3"])), x[0] <= ir <= x[-1]


def optical_reference(r: Pilot):
    levels = r.results["L0"]["levels"]
    grid = r.results["L1"]
    mode = grid["b_mode"]
    scale = grid["nominal_signal"][levels[-1]]
    out = r.results["L2"] = {"qualified_reference": None, "epsilon_L": EPSILON_L,
                             "bias_threshold": EPSILON_L/4, "prediction_bound": EPSILON_L,
                             "flush_rows": 2, "wait_ms": 150, "cycles": []}
    # Train on earlier physical cycles only. Endpoint replicates bound the
    # observed support. No validation rows are used to move the knots.
    endpoints = r.acquire("range_train", _optical(0) + [measure(12)]
                          + sets(red=levels[-1]) + [measure(48)])
    dark, bright = endpoints.iloc[2:12], endpoints.iloc[14:]
    points = [(float(rows.ir_3.mean()), float(rows.vis_3.mean())) for rows in (dark, bright)]
    geometry = [(red, angle) for red in levels for angle in (0, 45, 90)]
    # Every illuminated cell, even crossed polarization, must clear the
    # measured dark range. Exempt deliberate source-off rows from this test.
    ir_floor = max(0., grid["dark_ir"], float(dark.ir_3.max()))
    vis_floor = max(0., float(dark.vis_3.max()), grid["dark_offsets"][_key(mode)],
                    grid["dark_offsets"][_key(NOMINAL)])
    high_clipped = _clipped(endpoints)
    low_clipped = bool(endpoints.ir_3.iloc[12:].min() <= ir_floor
                       or endpoints.vis_3.iloc[12:].min() <= vis_floor)
    first_order = {red: int(r.rng.integers(2)) for red in levels}
    first_sign = {cell: int(r.rng.choice([-1, 1])) for cell in geometry}
    checks = []
    for split in ("train", "held_out"):
        # Both orders occur at each brightness across the two mechanical passes.
        order = list(r.rng.permutation(len(geometry)))
        plan = _optical(0)
        assignments = []
        for index in order:
            red, angle = geometry[index]
            direction = first_sign[red, angle] * (1 if split == "train" else -1)
            pattern = ("ABBA", "BAAB")[(first_order[red] + angle//45 + (split == "held_out")) % 2]
            assignments.append((red, angle, direction, pattern))
            if split == "train":
                plan += sets(red=red, pol_1=direction * angle)
            for j, key in enumerate(pattern):
                plan += _mode(NOMINAL if key == "A" else mode)
                # Challenge both a delivery and subsequent gain changes/shams.
                # Issue the scored single read before collecting settled controls.
                delivery = j == 0 and split == "held_out"
                plan += _delivery(red, direction * angle, 0) if delivery else [measure()]
                plan += [measure(6)]
        rows = r.acquire(f"reference_{split}", plan)
        high_clipped |= _clipped(rows)
        low_clipped |= bool(rows.ir_3.min() <= ir_floor or rows.vis_3.min() <= vis_floor)
        for i, (red, angle, direction, pattern) in enumerate(assignments):
            cycle = rows.iloc[i*28:(i+1)*28]
            groups = {key: [cycle.iloc[j*7:j*7+7] for j, code in enumerate(pattern) if code == key]
                      for key in "AB"}
            nominal = pd.concat([run.iloc[2:] for run in groups["A"]])
            target = float(nominal.vis_3.mean())
            if split == "train":
                points.append((float(nominal.ir_3.mean()), target))
            else:
                # Held-out nominal rows at this same delivered level supply
                # the target for *both* visible modes, even under IR drift.
                for key, group in groups.items():
                    scored, supported = zip(*(_first_ir_reference(run, out["f_cal"]) for run in group))
                    residual = (np.asarray(scored) - target) / scale
                    tails = np.array([run.ir_3.iloc[2:].to_numpy() for run in group])
                    settled = (np.interp(tails, x, y) - target) / scale
                    transient = residual - settled.mean(axis=1)
                    checks.append(dict(red=red, angle=direction*angle, mode=key,
                                       first_row_errors=residual.tolist(), bias=float(residual.mean()),
                                       settled_bias=float(settled.mean()),
                                       max_switch_transient=float(abs(transient).max()),
                                       max_error=float(max(abs(residual).max(), abs(settled).max())),
                                       supported=bool(all(supported) and x[0] <= tails.min()
                                                      and tails.max() <= x[-1])))
            out["cycles"].append(dict(split=split, red=red, angle=direction*angle, order=pattern))
        if split == "train":
            xs, ys = np.array(sorted(points)).T
            x = np.unique(xs)
            y = np.maximum.accumulate([ys[xs == v].mean() for v in x])
            x[0], x[-1] = min(x[0], dark.ir_3.min()), max(x[-1], bright.ir_3.max())
            out["f_cal"] = dict(ir_3=x.tolist(), nominal_vis_3=y.tolist(), extrapolate=False)
    audits, clean = _audit_challenge(r, levels, mode, scale, vis_floor)
    biases = {key: statistics.mean(c["bias"] for c in checks if c["mode"] == key) for key in "AB"}
    worst = max(max(abs(c["bias"]), abs(c["settled_bias"])) for c in checks)
    first_error = max(abs(e) for c in checks for e in c["first_row_errors"])
    switch_error = max(c["max_switch_transient"] for c in checks)
    max_error = max(c["max_error"] for c in checks)
    # Conservative engineering screen on cycle means, never on pooled frames.
    bias_bounds = {}
    for key in "AB":
        values = [c["bias"] for c in checks if c["mode"] == key]
        bias_bounds[key] = float(abs(biases[key]) + stats.t.ppf(.975, len(values)-1) * stats.sem(values))
    clipped = high_clipped or low_clipped
    qualified = (not clipped and all(c["supported"] for c in checks)
                 and max(bias_bounds.values()) < EPSILON_L/4
                 and max(worst, switch_error) < EPSILON_L/4 and max_error < EPSILON_L)
    reference = "ir_3_fixed" if qualified else "vis_3_symmetric_fallback" if clean else None
    out.update(held_out=checks, mode_bias=biases, cycle_bias_upper95=bias_bounds, max_conditional_bias=worst,
               max_first_row_error=first_error, max_switch_transient=switch_error,
               max_prediction_error=max_error, clipped=clipped, high_clipped=high_clipped,
               low_clipped=low_clipped, dark_floor=dict(ir_3=ir_floor, vis_3=vis_floor), audits=audits,
               fallback_validated=clean, qualified_reference=reference)
    if reference is None:
        raise CalibrationStop("Neither physical reference passed")


def _reference(rows, fit):
    if fit["qualified_reference"] == "vis_3_symmetric_fallback":
        return _visible_reference(rows)
    reference, supported = _first_ir_reference(rows, fit["f_cal"])
    if not supported:
        raise CalibrationStop("Reference outside calibrated support")
    return reference


def _projection(rows):
    # Only visible readings are eligible. Encoder, time, reference and source
    # channels remain in the private custody files.
    return rows.vis_3.tolist()


def _separation(trials, feature):
    """First-pass centroids tested on fresh opposite-approach realizations."""
    centers = {t["state"]: np.atleast_1d(t[feature]) for t in trials if t["pass"] == 0}
    hits = {}
    for t in trials:
        if t["pass"] == 1:
            distances = {s: np.linalg.norm(x - t[feature]) for s, x in centers.items()}
            guess = min(distances, key=distances.get)
            # Reversing the known operating move exchanges the two angular
            # hypotheses. Neither the test label nor private telemetry enters.
            if feature in ("ordinary", "micro"):
                guess = {"A+": "A-", "A-": "A+"}.get(guess, guess)
            hits[t["state"]] = guess
    gaps = [np.linalg.norm(centers[a] - centers[b]) for a in centers for b in centers if a != b]
    return dict(min_gap=float(min(gaps)), predictions=hits,
                accuracy=sum(s == guess for s, guess in hits.items()) / len(hits))


def optical_diagnostics(r: Pilot):
    grid, fit = r.results["L1"], r.results["L2"]
    mid = r.results["L0"]["mid_anchor"]
    signal, dark = grid["T_p"], grid["dark_offsets"]["1/3"]
    d = grid["imposed_deg"]
    bound = min(d, grid["command_bound_deg"])
    offsets = {"A+": d, "A-": -d, "B": 0, "sham": 0}
    trials = []
    out = r.results["L3"] = {"trials": trials}
    fallback = fit["qualified_reference"] == "vis_3_symmetric_fallback"
    for repeat, direction in enumerate((1, -1)):
        for state in r.rng.permutation(list(offsets)).tolist():
            offset = offsets[state]
            mode = grid["b_mode"] if state == "B" else NOMINAL
            reset = sets(pol_1=offset - direction*5, pol_2=0) + sets(pol_1=offset)
            plan = _optical(mid, mode=mode) + reset + [measure(4)]
            plan += reset + sets(pol_2=35*direction) + [measure()]
            plan += reset + sets(pol_1=offset + 2*direction) + [measure()]
            data = r.acquire(f"histories_{repeat}_{state}", plan)
            public = (data.vis_3.to_numpy() - dark) / signal
            trial = {"pass": repeat, "state": state, "approach": direction,
                     "first_row": public[0], "aligned": public[-3],
                     "aligned_history": public[:4].tolist(), "ordinary": public[4],
                     "micro": public[5], "macro_seconds": {}, "remedy_losses": {}}
            trials.append(trial)
            for name, angles in (("one_sided", [45]), ("two_sided", [45, -45])):
                plan = reset + [measure()]
                for angle in angles:
                    plan += sets(pol_2=angle) + [measure()]
                plan += sets(pol_2=0) + [measure()]
                rows = r.acquire(f"{name}_{repeat}_{state}", plan)
                trial[name] = ((rows.vis_3.iloc[1:-1].to_numpy() - dark) / signal).tolist()
                trial["macro_seconds"][name] = _duration(rows)
            # Hold the remedy target at peak mid-level transmission. Each
            # candidate action belongs to the same feasible domain in all states.
            actions = {"A+": -bound, "A-": bound, "B": 0}
            plan = []
            for p in actions.values():
                plan += reset + sets(pol_1=p + offset) + [measure()]
                if fallback:
                    plan += _audit(mode)
            data = r.acquire(f"remedies_{repeat}_{state}", plan)
            size = 6 if fallback else 1
            for i, label in enumerate(actions):
                flux = _reference(data.iloc[i*size:(i+1)*size], fit)
                trial["remedy_losses"][label] = abs((flux - dark) / signal - 1)
            correct = "B" if state == "sham" else state
            losses = trial["remedy_losses"]
            trial["wrong_minus_correct"] = min(v for k, v in losses.items() if k != correct) - losses[correct]
    metrics = {key: _separation(trials, key) for key in
               ("first_row", "aligned", "ordinary", "micro", "one_sided", "two_sided")}
    # Compare like-signed operating moves within each pass, since their signs
    # reverse between passes. Only diagnostics have identical fixed commands.
    for key in ("ordinary", "micro"):
        metrics[key]["within_pass_min_gap"] = min(
            abs(a[key] - b[key]) for a in trials for b in trials
            if a["pass"] == b["pass"] and a["state"] != b["state"])
    costs = {name: statistics.median(t["macro_seconds"][name] for t in trials)
             for name in ("one_sided", "two_sided")}
    valid = [name for name in costs if metrics[name]["accuracy"] == 1
             and metrics[name]["min_gap"] > max(EPSILON_L, 6 * grid["noise_sd"] / signal)]
    aligned = [t["aligned"] for t in trials if t["state"] != "sham"]
    out.update(metrics=metrics, ambiguity_span=max(aligned) - min(aligned),
               dual_control_separation=metrics["micro"]["within_pass_min_gap"],
               diagnostic_seconds=costs, cheapest_primitive=min(valid, key=costs.get) if valid else None,
               remedy_loss_separation=min(t["wrong_minus_correct"] for t in trials))


# Each quarter contains two aligned and two off-axis targets. Red indices
# select low, mid, high from L0. The order is fixed before any timing data.
WORKLOAD = ((0, 1), (35, 2), (0, 0), (-35, 1),
            (0, 2), (-35, 0), (0, 1), (35, 1),
            (0, 0), (35, 1), (0, 2), (-35, 1),
            (0, 1), (-35, 2), (0, 1), (35, 0))


def _service(levels, task):
    theta, level = task
    return _delivery(levels[level], theta, theta)


def routine(r: Pilot):
    levels = r.results["L0"]["levels"]
    out = r.results.setdefault("L4", dict(workload=WORKLOAD, routine_seconds=[], q_0=1.,
                                          s_0=None, gamma_star=None, washout_s=None))
    durations = out["routine_seconds"]
    while len(durations) < 3:
        i = len(durations)
        # Initial approach and conditioning are outside the two device stamps.
        plan = _optical(levels[2 if i % 2 else 0], 5 if i % 2 else -5)
        plan += sets(pol_1=0) + [measure()]
        for task in WORKLOAD:
            plan += _service(levels, task)
        rows = r.acquire(f"routine_{i}", plan)
        if _clipped(rows):
            raise CalibrationStop("Saturated routine trace")
        durations.append(_duration(rows))
    out["s_0"] = statistics.median(durations) / len(WORKLOAD)
    out["gamma_star"] = out["q_0"] / out["s_0"]


def carryover(r: Pilot):
    out = r.results["L4"]
    levels = r.results["L0"]["levels"]
    mid = levels[1]
    challenges = out.setdefault("carryover", {})
    scale = r.results["L1"]["nominal_signal"][mid]
    fit = r.results.get("L2", {})
    fixed_ir = fit.get("qualified_reference") == "ir_3_fixed"
    out["carryover_channel"] = "ir_3_fixed" if fixed_ir else "nominal_vis_3"
    histories = {"hot": sets(red=levels[-1]) + [wait(500), measure()]}
    for direction in (-1, 1):
        probe = []
        for angle in (45, -45, 45, -45):
            probe += sets(pol_2=angle * direction) + [measure()]
        histories[f"probe_{direction}"] = probe + sets(pol_2=0)
        histories[f"motion_{direction}"] = sets(pol_1=direction*45) + [measure()]
    for seconds in (1, 3, 6):
        biases = challenges.setdefault(seconds, {})
        for name, history in histories.items():
            if name in biases:
                continue
            plan = _optical(mid, -5) + sets(pol_1=0) + [measure(4)]
            plan += history + sets(pol_1=-5) + sets(pol_1=0, red=mid)
            rows = r.acquire(f"reset_{seconds}_{name}", plan + [wait(seconds*1000), measure(3)])
            if fixed_ir:
                anchor = statistics.mean(_reference(rows.iloc[i:i+1], fit) for i in range(4))
                next_delivery = _reference(rows.iloc[-3:], fit)
            else:
                # The full washout challenge is fault-free at nominal gain.
                anchor, next_delivery = rows.vis_3.iloc[:4].mean(), rows.vis_3.iloc[-3]
            biases[name] = float((next_delivery - anchor) / scale)
    out["washout_s"] = next((s for s in (1, 3, 6)
                             if max(map(abs, challenges[s].values())) < EPSILON_L/4), None)
    out["reset_design"] = "within_session" if out["washout_s"] else "matched_sessions"


def paired_timing(r: Pilot):
    """Compare identical deliveries under real K=1 and K=4 feedback boundaries."""
    levels = r.results["L0"]["levels"]
    fit, out = r.results["L2"], r.results["L4"]
    fallback = fit["qualified_reference"] == "vis_3_symmetric_fallback"
    paired = out["paired_trial"] = {}
    start = r.adapter.clock()
    for k in r.rng.permutation([1, 4]).tolist():
        begin = r.adapter.clock()
        r.acquire(f"paired_setup_{k}", _optical(levels[1]) + [wait(1000*(out["washout_s"] or 6)), measure()])
        public, private = [], []
        for i in range(0, 4, k):
            plan = []
            for task in WORKLOAD[i:i+k]:
                plan += _service(levels, task)
                if fallback:
                    plan += _audit(NOMINAL)
            rows = r.acquire(f"paired_K{k}_{i}", plan)
            stride = 6 if fallback else 1
            public.append(_projection(rows.iloc[::stride]))
            for j in range(k):
                private.append(_reference(rows.iloc[j*stride:(j+1)*stride], fit))
        r.acquire(f"paired_restore_{k}", _optical(levels[1]) + [measure()])
        paired[k] = dict(wall_s=r.adapter.clock() - begin, public_batches=public,
                         private_reference=private)
    out["paired_wall_s"] = r.adapter.clock() - start
    out["p1_planning"] = dict(options={"A": 12000, "B": 13200, "C": 9600},
                              light_seconds_per_session=240, joint_power_lcb_required=.80,
                              selection="pending independent power and high-quantile billing review")


def optical_timing(r: Pilot):
    routine(r)
    carryover(r)
    if r.results.get("L2", {}).get("qualified_reference"):
        paired_timing(r)

# Wind calibration

_WIND_STEPS = {"full": 0.80, "ordinary": 0.55}
_MATCH_PA = 0.5
_RECOVERY_CAP_S = 4.5
_WIND_EVIDENCE = ("Two pilot rounds provide feasibility engineering evidence only. "
                  "Independent Stage P1/P2 confirmation is required.")


def _pressure(frame):
    return (frame.pressure_downwind - frame.pressure_ambient).to_numpy(dtype=float)


def _steady(frame, target=None):
    """Require two consecutive six-row windows within level and trend limits."""
    p = _pressure(frame)[-12:]
    t = frame.timestamp.to_numpy(dtype=float)[-12:]
    if len(t) != 12 or not np.all(np.diff(t) > 0):
        return False
    reference = p.mean() if target is None else target
    for window in (slice(0, 6), slice(6, 12)):
        y, x = p[window], t[window]
        slope = np.polyfit(x - x[0], y, 1)[0]
        if abs(y.mean() - reference) > _MATCH_PA or abs(slope) > 1.25:
            return False
    return abs(p[:6].mean() - p[6:].mean()) <= _MATCH_PA


def _wind_level(r, label, load_in, load_out, hatch, n=24):
    # Repeat the complete setpoint so a queued protocol can start from reset.
    for size in (n, n + 12, n + 24):
        data = r.acquire(label, sets(load_in=load_in, load_out=load_out, hatch=hatch)
                         + [measure(size)])
        if _steady(data):
            return float(_pressure(data)[-12:].mean())
    return None


def wind_match(r: Pilot) -> None:
    """Select the first signed, bracketed drop and verify it on fresh readings."""
    w = r.results["W0"] = {"matched": False, "reason": "incomplete"}
    w["fan_off_pa"] = _wind_level(r, "off", 0, 0, 0, 12)
    w["baseline_pa"] = _wind_level(r, "baseline", 0.50, 0.20, 0)
    base = w["baseline_pa"]
    if base is None or w["fan_off_pa"] is None or base - w["fan_off_pa"] < 1.0:
        w["reason"] = "unstable or insufficient positive baseline"
        return
    hatch, exhaust = {}, {0.20: base}
    w.update(hatch_pa=hatch, exhaust_pa=exhaust)
    for angle in (30, 45):
        hatch[angle] = _wind_level(r, f"hatch_{angle}", 0.50, 0.20, angle)
    for load in (0.25, 0.35, 0.45):
        exhaust[load] = _wind_level(r, f"exhaust_{load}", 0.50, load, 0)
    if None in (*hatch.values(), *exhaust.values()) or not np.all(np.diff(list(exhaust.values())) < 0):
        w["reason"] = "unstable or nonmonotone sweep"
        return
    for angle, pressure in hatch.items():
        if not exhaust[0.45] <= pressure <= base - _MATCH_PA:
            continue
        load = float(np.interp(pressure, list(exhaust.values())[::-1], list(exhaust)[::-1]))
        a = _wind_level(r, "verify_hatch", 0.50, 0.20, angle)
        b = _wind_level(r, "verify_exhaust", 0.50, load, 0)
        w.update(hatch=angle, load_out=load, verified_hatch_pa=a, verified_exhaust_pa=b)
        if a is not None and b is not None:
            w.update(signed_changes_pa=[a - base, b - base], mismatch_pa=abs(a - b))
            if max(a, b) <= base - _MATCH_PA and abs(a - b) <= _MATCH_PA:
                w.update(matched=True, reason="verified")
                return
        break
    w["reason"] = "no verified signed pressure match"


def _wind_step(r, label, path, setup):
    """Use the last pre-step device timestamp in the same batch as time zero."""
    plan = (setup + [measure(12)] + sets(load_in=_WIND_STEPS[path]) + [measure(24)]
            + sets(load_in=0.50) + [measure(24)])
    data = r.acquire(label, plan).iloc[-60:]
    pre, pulse, recovery = data.iloc[:12], data.iloc[12:36], data.iloc[36:]
    anchor = float(_pressure(pre).mean())
    for _ in range(3):
        if _steady(recovery, anchor):
            break
        extra = r.acquire(label + "_recovery", [measure(6)])
        recovery = pd.concat([recovery, extra], ignore_index=True)
    zero = pre.timestamp.iloc[-1]
    t = pulse.timestamp.to_numpy(dtype=float) - zero
    delta = _pressure(pulse) - anchor
    window = (t >= 0.5) & (t <= 1.0)
    if (not _steady(pre) or not _steady(recovery, anchor) or window.sum() < 2
            or not np.all(np.diff(np.r_[0, t, recovery.timestamp - zero]) > 0)):
        return None
    return dict(prefix_pa=anchor, feature_pa=float(delta[window].mean()),
                slope_pa_s=float(np.polyfit(t[window], delta[window], 1)[0]),
                peak_pa=float(delta.max()), area_pa_s=float(np.trapezoid(delta, t)),
                plateau_pa=float(_pressure(pulse)[-6:].mean()),
                recovery_s=float(recovery.timestamp.iloc[-1] - pulse.timestamp.iloc[-1]),
                complete_s=float(recovery.timestamp.iloc[-1] - zero))


def _wind_states(r):
    w = r.results["W0"]
    return {"exhaust": (w["load_out"], 0), "hatch": (0.20, w["hatch"])}


def _wind_setup(load, angle):
    return sets(load_in=0.50, load_out=load, hatch=angle) + [measure(24)]


def wind_dynamics(r: Pilot) -> None:
    """Train features and interpolate actions on measured common support only."""
    states = _wind_states(r)
    trials = []
    w = r.results["W1"] = dict(ready=False, trials=trials)
    base = w["baseline_pa"] = _wind_level(r, "baseline", 0.50, 0.20, 0)
    if base is None:
        return
    order = list(states)
    for pair in range(3):
        if pair and not r.can_fit((_wind_setup(*states["hatch"]) + [measure(144)]) * 2):
            break
        for name in (order[::-1] if pair % 2 else order):
            load, angle = states[name]
            trial = {"state": name}
            trials.append(trial)
            trial["full"] = _wind_step(r, name + "_full", "full", _wind_setup(load, angle))
            if trial["full"] is None:
                w.update(ready=False, reason="invalid full probe or recovery")
                return
            trial["ordinary"] = _wind_step(r, name + "_ordinary", "ordinary", [])
            trial["low_pa"] = _wind_level(r, name + "_low", 0.40, load, angle)
            if trial["ordinary"] is None or trial["low_pa"] is None:
                w.update(ready=False, reason="invalid ordinary step or low plateau")
                return
        # Freeze a usable fit after every complete pair in case the next is interrupted.
        profiles, curves = {}, {}
        for state in states:
            runs = [v for v in trials if v["state"] == state]
            profiles[state] = {path: statistics.mean(v[path]["feature_pa"] for v in runs)
                               for path in ("ordinary", "full")}
            profiles[state]["no_change"] = statistics.mean(v["full"]["prefix_pa"] for v in runs)
            curves[state] = [statistics.mean(v["low_pa"] for v in runs),
                             profiles[state]["no_change"],
                             statistics.mean(v["ordinary"]["plateau_pa"] for v in runs),
                             statistics.mean(v["full"]["plateau_pa"] for v in runs)]
        low = max(curve[2] for curve in curves.values())
        high = min(curve[3] for curve in curves.values())
        if low >= high or any(min(np.diff(c)) <= 0 for c in curves.values()):
            w.update(ready=False, reason="no monotone common high target")
            return
        target = (low + high) / 2
        remedies = {s: float(np.interp(target, c, [0.40, 0.50, 0.55, 0.80]))
                    for s, c in curves.items()}
        w.update(ready=True, profiles=profiles, target_pa=target, remedies=remedies,
                 curves_pa=curves, complete_pairs=pair + 1)


def _wind_predict(fit, path, prefix, change):
    """Blinded classifier. Its inputs contain only public differential pressures."""
    profiles = fit["profiles"]
    if prefix > (fit["baseline_pa"] + max(v["no_change"] for v in profiles.values())) / 2:
        return "sham"
    value = prefix if path == "no_change" else change
    return min(profiles, key=lambda s: abs(profiles[s][path] - value))


def _wind_screen():
    checks = dict(signed_pressure_match=False, incremental_discrimination=False,
                  distinct_remedies=False, complete_recovery=False, budget_compatible=False)
    return dict(passed=False, checks=checks, rounds_completed=0, evidence=_WIND_EVIDENCE,
                reason="Challenge unavailable")


def _option_b(timing, ceiling):
    """Scale the L4 paired trial to five arms, retaining the §4.1 planning floor."""
    seconds = timing.get("paired_wall_s")
    plan = dict(budget_ceiling_usd=ceiling, measured_paired_wall_s=seconds, projected_usd=None,
                light_sessions=40, wind_sessions=20, wind_seconds_per_session=180,
                usd_per_credit=.016, contingency_fraction=.15, compatible=False)
    if not seconds or not timing.get("washout_s"):
        plan["reason"] = "L4 paired timing and a validated within-session reset required"
        return plan
    # Each K path delivers four units and includes setup, washout and restoration.
    scaled = math.ceil(seconds * 5 * len(WORKLOAD) / 8)
    light = max(240, scaled)
    credits = plan["light_sessions"] * light + plan["wind_sessions"] * plan["wind_seconds_per_session"]
    cost = credits * plan["usd_per_credit"] / (1 - plan["contingency_fraction"])
    plan.update(scaled_light_seconds=scaled, light_seconds_per_session=light,
                projected_credits=credits, projected_usd=cost,
                compatible=ceiling is not None and cost <= ceiling)
    if ceiling is None:
        plan["reason"] = "No budget ceiling supplied"
    elif cost > ceiling:
        plan["reason"] = "Projected Option B cost exceeds the ceiling"
    return plan


def _wind_round(r, index, order):
    """Alternate the two measured actions. A steady pre-step hold scores no change."""
    fit = r.results["W1"]
    challenge = r.results["W2"]
    current = {"trials": [], "remedy_losses_pa": {}, "complete": False}
    challenge["rounds"].append(current)
    states = _wind_states(r)
    for i, state in enumerate(order):
        load, angle = states.get(state, (0.20, 0))
        setup = _wind_setup(load, angle)
        paths = list(_WIND_STEPS)
        # Reverse action order within each matched state regardless of sham position.
        if (state == "hatch") != bool(index):
            paths.reverse()
        for path in paths:
            result = _wind_step(r, f"held_out_{index}_{i}_{path}", path, setup)
            if result is None:
                challenge["reason"] = "Invalid time window or recovery"
                return False
            if setup:
                # The no-change rule sees only the first 12 steady baseline readings.
                # Reuse that exact pre-step window, never a post-probe measurement.
                prefix = result["prefix_pa"]
                guess = _wind_predict(fit, "no_change", prefix, None)
                current["trials"].append(dict(state=state, path="no_change", prefix_pa=prefix,
                                              guess=guess, shared_prefix_with=path))
                setup = []
            guess = _wind_predict(fit, path, result["prefix_pa"], result["feature_pa"])
            current["trials"].append(dict(state=state, path=path, guess=guess, **result))
        if state != "sham":
            losses = current["remedy_losses_pa"][state] = {}
            for j, (name, action) in enumerate(fit["remedies"].items()):
                value = _wind_level(r, f"remedy_{index}_{i}_{j}", action, load, angle)
                if value is None:
                    challenge["reason"] = "Unstable remedy pressure"
                    return False
                losses[name] = abs(value - fit["target_pa"])
    current["complete"] = True
    return True


def wind_challenge(r: Pilot) -> None:
    """Two held-out matched pairs and one randomized sham within W2 alone."""
    states = list(_wind_states(r))
    r.results["W2"] = {"rounds": []}
    first = states[::-1]
    first.insert(int(r.rng.integers(3)), "sham")
    if _wind_round(r, 0, first):
        _wind_round(r, 1, states)


def wind_feasibility_screen(results, budget_ceiling_usd=None):
    """Evaluate the held-out rounds without spending credits, including after resume."""
    screen = _wind_screen()
    checks = screen["checks"]
    screen["option_b"] = _option_b(results.get("L4", {}), budget_ceiling_usd)
    checks["budget_compatible"] = screen["option_b"]["compatible"]
    match = results.get("W0", {})
    checks["signed_pressure_match"] = (match.get("matched", False)
                                       and max(match["signed_changes_pa"]) <= -_MATCH_PA
                                       and match["mismatch_pa"] <= _MATCH_PA)
    if not checks["signed_pressure_match"]:
        screen["reason"] = match.get("reason", "W0 signed match unavailable")
        return screen
    fit = results.get("W1", {})
    if not fit.get("ready"):
        screen["reason"] = "W1 did not establish a usable calibration"
        return screen
    challenge = results.get("W2", {})
    rounds = challenge.get("rounds", [])
    screen["rounds_completed"] = sum(v["complete"] for v in rounds)
    if len(rounds) != 2 or screen["rounds_completed"] != 2:
        screen["reason"] = challenge.get("reason", "Incomplete held-out rounds")
        return screen
    del screen["reason"]
    states = list(fit["remedies"])
    trials = [trial for v in rounds for trial in v["trials"]]
    counts, accuracy = {}, {}
    for path in (*_WIND_STEPS, "no_change"):
        sample = [t for t in trials if t["path"] == path]
        counts[path] = {}
        for state in (*states, "sham"):
            cases = [t for t in sample if t["state"] == state]
            hits = sum(t["guess"] == state for t in cases)
            counts[path][state] = dict(correct=hits, n=len(cases))
        accuracy[path] = statistics.mean(counts[path][s]["correct"] / counts[path][s]["n"] for s in states)
    prefixes = [statistics.mean(t["prefix_pa"] for t in trials
                                if t["state"] == s and t["path"] == "no_change") for s in states]
    improvements = [losses[other] - losses[state] for v in rounds
                    for state, losses in v["remedy_losses_pa"].items() for other in states if other != state]
    durations = [t["complete_s"] for t in trials if t["path"] == "full"]
    p95 = float(np.quantile(durations, 0.95, method="higher"))
    checks["signed_pressure_match"] = abs(prefixes[0] - prefixes[1]) <= _MATCH_PA
    gain = accuracy["full"] - accuracy["ordinary"]
    checks["incremental_discrimination"] = gain > 0
    checks["distinct_remedies"] = (abs(fit["remedies"]["exhaust"] - fit["remedies"]["hatch"]) >= 0.01
                                    and min(improvements) > _MATCH_PA)
    checks["complete_recovery"] = p95 <= _RECOVERY_CAP_S
    screen.update(passed=all(checks.values()), counts=counts, matched_accuracy=accuracy,
                  accuracy_gain_over_ordinary=gain, prefix_gap_pa=abs(prefixes[0] - prefixes[1]),
                  min_remedy_gain_pa=min(improvements), complete_p95_s=p95, recovery_cap_s=_RECOVERY_CAP_S,
                  failed_checks=[name for name, passed in checks.items() if not passed])
    return screen


# Orchestration


ACTIONS = dict(L0=optical_range, L1=optical_grid, L2=optical_reference,
               L3=optical_diagnostics, L4=optical_timing,
               W0=wind_match, W1=wind_dynamics, W2=wind_challenge)
REQUIRES = {"L1": "L0", "L2": "L1", "L3": "L2", "L4": "L1", "W1": "W0", "W2": "W1"}


def _ready(results, block):
    if block is None:
        return True
    key = {"L0": "clock_valid", "L1": "b_mode", "L2": "qualified_reference",
           "W0": "matched", "W1": "ready"}[block]
    return bool(results.get(block, {}).get(key))


def _optical_rescue(r):
    for task in r.rescue_tasks:
        r.custody.log("rescue", task=task.__name__)
        if task == optical_reference:
            r.results["L2_initial"] = r.results.get("L2", {})
        if task == carryover:
            timing = r.results["L4"]
            if timing.get("reset_design") == "matched_sessions":
                timing["initial_carryover"] = timing.pop("carryover")
        task(r)


def _reserve(r, light, selected):
    result = r.results
    timing = result.get("L4", {})
    tasks = []
    if _ready(result, "L1"):
        check_timing = "L4" in selected or "L4" in result
        if check_timing and len(timing.get("routine_seconds", [])) < 3:
            tasks.append(routine)
        if ("L2" in selected or "L2" in result) and not _ready(result, "L2"):
            tasks.append(optical_reference)
        if check_timing and not timing.get("washout_s"):
            tasks.append(carryover)
    reserve = result["reserve"]
    reserve.update(available=r.guard.available("Reserve"),
                   priorities=[task.__name__ for task in tasks])
    if tasks:
        r.rescue_tasks = tasks
        r.execute("Reserve", light, "standard", _optical_rescue)
        record = result["blocks"]["Reserve"]
        reserve.update(status=record["status"], reserved=record["reserved"],
                       wallet_delta=record["attempts"][-1]["wallet_delta"])
    else:
        reserve.update(status="skipped_not_needed", reserved=0, wallet_delta=0, credits_spent=0)
        result["blocks"]["Reserve"] = dict(status=reserve["status"], reserved=0, attempts=[])
        r.custody.log("skipped", block="Reserve", reason=reserve["status"], credits_spent=0)


def _run_blocks(r, light, wind, selected):
    result = r.results
    for block in selected:
        if block == "Reserve":
            _reserve(r, light, selected)
            continue
        prereq = REQUIRES.get(block)
        if not _ready(result, prereq):
            result["skipped"][block] = f"{prereq} did not qualify"
            r.custody.log("skipped", block=block, reason=result["skipped"][block])
            continue
        optical = block.startswith("L")
        r.execute(block, light if optical else wind, "standard" if optical else "full", ACTIONS[block])
        if block == "W0" and "W0" in result and not _ready(result, "W0"):
            # Quarantine all unlaunched downstream wind reservations for optics.
            r.guard.redirect = CAPS["W1"] + CAPS["W2"]
            result["reserve"]["redirected_wind_seconds"] = r.guard.redirect
            r.custody.log("wind_stop", redirected=r.guard.redirect,
                          reason=result.get("W0", {}).get("reason", "incomplete W0"))
    if "W0" in result:
        result["wind_feasibility_screen"] = wind_feasibility_screen(result, r.budget_ceiling_usd)
    partial = bool(result["skipped"]) or any(
        b["status"] not in ("complete", "skipped_not_needed") for b in result["blocks"].values())
    result["status"] = "partial" if partial else "complete"


def _report(result):
    lines = ["# Track B Mk2 P0 calibration", "", PROTOCOL_ID, "",
             f"Mode **{result['mode']}**. Acquisition **{result['status']}**.",
             f"Real credits spent **{result['credits_spent']}**. "
             f"Gross reservations this run {result['reserved_credits']}. "
             f"Cumulative reservations {result['cumulative_reserved_credits']} of {result['max_credits']}.",
             "", "Dry-run readings are synthetic. P1 requires independent power and cost review.",
             "", "| Block | Outcome | Reserved | Wallet delta | Elapsed seconds |",
             "|---|---|---:|---:|---:|"]
    for block, record in result["blocks"].items():
        if record["status"] == "skipped_not_needed":
            lines.append("| Reserve | skipped_not_needed | 0 | 0 | 0 |")
        for item in record["attempts"]:
            outcome = item.get("reason", item["status"])
            lines.append(f"| {block} | {outcome} | {item.get('reserved', 0)} | "
                         f"{item.get('wallet_delta', 'unknown')} | {item.get('elapsed_s', 0):.3f} |")
    for block, reason in result["skipped"].items():
        lines.append(f"| {block} | Skipped because {reason} | 0 | 0 | 0 |")
    if result["reserve"].get("status") == "skipped_not_needed":
        lines += ["", "Reserve: skipped_not_needed (0 credits spent)"]
    lines += ["", "## Calibration results", ""]
    for block, keys in (("L0", ("levels", "clock_valid")), ("L1", ("k", "alpha_hw", "d_match_deg",
                         "command_bound_deg")), ("L2", ("qualified_reference", "max_conditional_bias")),
                        ("L3", ("cheapest_primitive", "dual_control_separation", "remedy_loss_separation")),
                        ("L4", ("s_0", "gamma_star", "washout_s", "paired_wall_s")),
                        ("W0", ("matched", "reason")), ("W1", ("complete_pairs",))):
        if block in result:
            lines.append(f"- {block} " + ", ".join(f"{k} = {result[block].get(k)}" for k in keys))
    screen = result["wind_feasibility_screen"]
    lines += [f"- Wind seconds redirected to optical reserve = {result['reserve']['redirected_wind_seconds']}.",
              "", "The focal rate uses complete routine traces only. The paired trial includes "
              "setup, feedback, private reference acquisition and restoration.",
              "", "## Pilot wind feasibility screen", "", screen["evidence"], "",
              f"- Completed held-out rounds = {screen['rounds_completed']}. Screen passed = {screen['passed']}."]
    if "reason" in screen:
        lines.append(f"- {screen['reason']}.")
    else:
        lines += [f"- {name} = {passed}" for name, passed in screen["checks"].items()]
        lines += ["- Each round tests both matched faults. The first includes one randomized sham. "
                  "No-change predictions reuse the first steady pre-step window.",
                  f"- Matched accuracy gain over ordinary = {screen['accuracy_gain_over_ordinary']:.3f}.",
                  f"- Full probe and recovery p95 = {screen['complete_p95_s']:.3f} s "
                  f"against {screen['recovery_cap_s']} s."]
    plan = screen.get("option_b", {})
    if plan.get("projected_usd") is not None:
        ceiling = plan["budget_ceiling_usd"]
        lines += [f"- Option B projects ${plan['projected_usd']:.2f} pre-VAT, including 15% contingency. "
                  f"Ceiling in USD = {ceiling if ceiling is not None else 'unspecified'}.",
                  f"- 40 optical sessions at {plan['light_seconds_per_session']} s "
                  f"(L4 scaled to 5 × 16 deliveries, minimum 240 s), plus 20 wind sessions at 180 s. "
                  "The forced substudy needs a separate budget."]
    if "reason" in plan:
        lines.append(f"- {plan['reason']}.")
    lines += ["", "Raw CSV files and the event ledger are private evaluator data. "
              "Verify their SHA-256 hashes against the custody manifest.", ""]
    if result.get("interruption"):
        lines.append("Interrupted by " + result["interruption"])
    return "\n".join(lines) + "\n"


def run_pilot(out_dir, *, mode="dry-run", light_chamber_id=None, wind_chamber_id=None,
              credentials_file=None, blocks=None, max_credits=1000, queue=False,
              confirm_live=False, seed=20261218, adapter=None, budget_ceiling_usd=None):
    """Run one capped pilot. A live account is accessed only after explicit opt-in."""
    guard = CreditGuard(max_credits)
    if mode not in ("live", "dry-run") or type(seed) is not int or seed < 0:
        raise ValueError("Invalid mode or seed")
    if budget_ceiling_usd is not None and (
            not math.isfinite(budget_ceiling_usd) or budget_ceiling_usd < 0):
        raise ValueError("Invalid Option B planning ceiling")
    live = mode == "live"
    if live and (confirm_live is not True or not light_chamber_id or adapter is not None):
        raise ValueError("Live execution requires confirmation and a light chamber ID")
    if not live and adapter is not None and not isinstance(adapter, MockChamberAdapter):
        raise ValueError("Dry-run requires an offline mock adapter")
    light = light_chamber_id or "mock-light-mk2"
    wind = wind_chamber_id if live else wind_chamber_id or "mock-wind-mk2"
    allowed = QUEUE_BLOCKS if queue else tuple(CAPS)
    if blocks is None:
        blocks = [b for b in allowed if wind or not b.startswith("W")]
    if (not blocks or len(set(blocks)) != len(blocks) or set(blocks) - set(allowed)
            or (not wind and any(b.startswith("W") for b in blocks))):
        raise ValueError("Invalid blocks, missing prerequisite or missing wind chamber")
    selected = [name for name in allowed if name in blocks]
    if version("causalchamber") != "1.0.0":
        raise RuntimeError("This runner requires causalchamber 1.0.0")
    # mkdtemp returns an absolute custody directory on Python 3.12, even
    # when the CLI supplies a relative budget directory.
    out_dir = Path(out_dir).resolve()
    with guard.locked(out_dir, mode, light, wind) as previous:
        for name in selected:
            prereq = REQUIRES.get(name)
            if prereq and prereq not in selected and not _ready(previous, prereq):
                raise ValueError(f"Missing qualified prerequisite {prereq} for {name}")
        prior_reserved, prior_delta = guard.committed, guard.wallet_delta
        custody = Custody(out_dir)
        result = dict(protocol=PROTOCOL_ID, mode=mode, status="interrupted", queue=queue,
                      output_dir=str(custody.root), selected=selected, max_credits=max_credits,
                      reserved_credits=0, credits_spent=None if live else 0, blocks={}, skipped={},
                      reserve={"redirected_wind_seconds": guard.redirect}, caps=CAPS,
                      wind_feasibility_screen=_wind_screen(), budget_ceiling_usd=budget_ceiling_usd,
                      seed_commitment=_sha(str(seed).encode()), epsilon_L=EPSILON_L,
                      design=dict(workload=[list(task) for task in WORKLOAD],
                                  headroom=HEADROOM, reference_bias=EPSILON_L/4,
                                  washout_bias=EPSILON_L/4, pressure_match_pa=_MATCH_PA,
                                  cleanup_margin_s=guard.cleanup_margin),
                      software=dict(python=platform.python_version(), causalchamber=version("causalchamber"),
                                    numpy=np.__version__, pandas=pd.__version__, scipy=version("scipy"),
                                    runner_sha256=_sha(Path(__file__).read_bytes())))
        if not live:
            if adapter is None:
                adapter = MockChamberAdapter(seed=seed)
            result["mock"] = {k: getattr(adapter, k) for k in
                              ("slowdown", "ir_drift", "switch_transient", "wind_mismatch")}
        custody.log("plan", **result)
        if previous:
            # Reuse only measurements from this same budget and hardware. Never
            # carry over the previous run's accounting, status or attempt ledger.
            result.update({b: previous[b] for b in ACTIONS if b in previous})
            result["resumed_from"] = guard.state["calibration"]
            custody.log("resume", calibration=result["resumed_from"],
                        sha256=guard.state["calibration_sha256"], reserved=prior_reserved)
        before = None
        try:
            if live:
                adapter = LiveChamberAdapter(credentials_file)
            before = adapter.wallet()
            custody.log("preflight", credits=before, recent_transactions=len(adapter.transactions()))
            runner = Pilot(adapter, guard, custody, result, seed, queue, budget_ceiling_usd)
            _run_blocks(runner, light, wind, selected)
        except (Exception, KeyboardInterrupt) as exc:
            # Raw provider exceptions may contain authentication or download data.
            result.update(status="interrupted", interruption=type(exc).__name__)
            custody.log("interrupted", reason=result["interruption"])
            if not live and not isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            result["reserved_credits"] = guard.committed - prior_reserved
            result["cumulative_reserved_credits"] = guard.committed
            if before is not None:
                try:
                    delta = before - adapter.wallet()
                    result["wallet_delta"] = delta
                    guard.wallet_delta = prior_delta + delta
                    result["credits_spent"] = delta if live else 0
                    result["wallet_reconciled"] = delta == sum(
                        entry.get("wallet_delta", 0) for b in result["blocks"].values()
                        for entry in b["attempts"])
                    custody.log("reconciled", delta=delta, matched=result["wallet_reconciled"],
                                recent_transactions=len(adapter.transactions()))
                except Exception:
                    result["wallet_reconciled"] = False
                    custody.log("wallet_unavailable")
            result["cumulative_wallet_delta"] = guard.wallet_delta
            guard.persist()
            custody.log("finished", status=result["status"], reserved=guard.committed)
            custody.seal(result, _report(result))
            if result["status"] != "interrupted":
                guard.state.update(calibration=str((custody.root / "pilot_calibration.json").relative_to(out_dir)),
                                   calibration_sha256=custody.files["pilot_calibration.json"])
                guard.persist()
        return result
