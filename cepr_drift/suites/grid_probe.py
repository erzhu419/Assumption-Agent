"""Metered, reversible floor inspection by an agent-only warehouse scout."""

from collections import deque
from multiprocessing import get_context
from threading import Lock
import time

from cepr_drift.accounting import charge_probe_step, charge_subprocess_cpu
from cepr_drift.types import TokenUsage


def _sensor_server(connection):
    worlds = {}
    while True:
        try:
            connection.poll(None)
            started = time.process_time_ns()
            command, payload = connection.recv()
        except EOFError:
            return
        if command == "register":
            grid, hazards, cap = payload
            session = len(worlds)
            tiles = dict(grid["special_tiles"])
            for r, c in hazards:
                tiles[f"{r},{c}"] = "!"
            grid["walls"] = set(map(tuple, grid["walls"]))
            worlds[session] = [tuple(grid["agent"]), 0, cap, grid, tiles]
            result = session
        else:
            session, destination = payload
            result = _read_cell(worlds[session], destination)
        # Send the result first so its serialization belongs to this request.
        connection.send(result)
        connection.send((time.process_time_ns() - started) / 1e9)


def _read_cell(world, destination):
    position, spent, limit, grid, tiles = world
    r, c = destination
    if abs(position[0]-r) + abs(position[1]-c) != 1:
        return "non_adjacent", position, spent
    if spent >= limit:
        return "exhausted", position, spent
    world[1] += 1
    if not (0 <= r < grid["height"] and 0 <= c < grid["width"]) or destination in grid["walls"] or destination == tuple(grid["box"]):
        result = "wall"
    else:
        tile = tiles.get(f"{r},{c}", ".")
        result = {"!": "hazard", "~": "ice"}.get(tile, "safe")
        if result != "hazard":
            world[0] = destination
    return result, world[0], world[1]


_sensor = None
_sensor_lock = Lock()


def _exchange(command, value):
    global _sensor
    with _sensor_lock:
        if _sensor is None:
            ctx = get_context("fork")
            _sensor, server = ctx.Pipe()
            process = ctx.Process(target=_sensor_server, args=(server,), daemon=True)
            process.start()
            server.close()
        _sensor.send((command, value))
        result = _sensor.recv()
        charge_subprocess_cpu(_sensor.recv())
        return result


class ReversibleGridProbeInterface:
    """One paid observation per adjacent query. Scout movement never pushes the box."""

    def __init__(self, grid, materials, max_probe_steps=32):
        self.position = tuple(grid["agent"])
        self.origin = self.position
        self.max_probe_steps = max_probe_steps
        self.probes_used = 0
        self._walls = set(map(tuple, grid["walls"])) | {tuple(grid["box"])}
        self._shape = (grid["height"], grid["width"])
        self._materials = {tuple(map(int, key.split(","))): tile
                           for key, tile in grid["special_tiles"].items() if tile.startswith("?")}
        self._frontier = tuple(sorted(self._materials))
        self._seen = {}
        self._session = _exchange("register", (grid, materials, max_probe_steps))

    def probe_cell(self, r, c):
        if type(r) is not int or type(c) is not int:
            raise ValueError("probe coordinates must be integers")
        label, pos, spent = _exchange("probe", (self._session, (r, c)))
        self.position, self.probes_used = pos, spent
        if label in ("exhausted", "non_adjacent"):
            raise ValueError(label)
        self._seen[(r, c)] = label
        charge_probe_step(TokenUsage(uncached_input=24, output=8))
        return label

    def _path(self, goal, *, start=None, known_only=False):
        h, w = self._shape
        start = self.position if start is None else start
        paths = deque([(start, [])])
        visited = {start}
        while paths:
            cell, path = paths.popleft()
            if cell == goal:
                return path
            r, c = cell
            for nxt in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
                if known_only and nxt != self.origin and self._seen.get(nxt) not in ("safe", "ice"):
                    continue
                if (nxt in visited or nxt in self._walls or self._seen.get(nxt) in ("hazard", "wall")
                        or not (0 <= nxt[0] < h and 0 <= nxt[1] < w)):
                    continue
                visited.add(nxt)
                paths.append((nxt, path + [nxt]))
        return None

    def run_reversible_probes(self):
        before = self.probes_used
        # Ambiguous floor tiles are visible. Which of them can jam a box is sensed.
        for target in self._frontier:
            while self.position != target and self.probes_used < self.max_probe_steps:
                path = self._path(target)
                if not path:
                    break
                # Reserve a physically known return route even if the next
                # sensor action consumes the last available outward step.
                home = self._path(self.origin, start=path[0], known_only=True)
                remaining = self.max_probe_steps - self.probes_used
                if home is None or 1 + len(home) > remaining:
                    break
                self.probe_cell(*path[0])
        home = self._path(self.origin, known_only=True)
        for cell in (home or ())[:self.max_probe_steps - self.probes_used]:
            self.probe_cell(*cell)
        # A tagged material transfers across layouts. Untagged readings apply
        # only to the explicitly probed cell on this public grid.
        hazards = tuple(dict.fromkeys(
            self._materials[cell] if self._materials.get(cell, "?") != "?" else cell
            for cell, reading in self._seen.items() if reading == "hazard"
        ))
        spent = self.probes_used - before
        return hazards, TokenUsage(uncached_input=24 * spent, output=8 * spent)
