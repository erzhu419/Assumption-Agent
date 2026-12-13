"""Custodian specifications for the active warehouse simulation.

The generators use local survey coordinates relative to the scout's origin.
Calibration selects the loaded assembly (S1/S2 or S3/S4). Each assembly
has two three-level gauges. The transfer curves below describe which of
the two dock lanes is serviceable under that load. S5 is a separate
reference coupon. Neither the oriented survey nor the delivery drawing
is selected using gauge values, route quality or screening results.

Rebuild the lock with build_registry() off the screening path. Loading
only validates the pinned content digest, ancestry and generator sources.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256, shake_256
from inspect import getsource
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping

from .preflight import PROTOCOL_NAME, canonical_json_bytes, strict_sha256
from .seal import assert_ancestry_allowed, assert_not_sealed_manifest, assert_seed_allowed

Cell = tuple[int, int]
REGISTRY_PATH = Path(__file__).with_name("data") / "warehouse_roots_v1.json"
REGISTRY_COMMITMENT = "5d42f2af37086e009cee914c515fe66f4775caaf476769bb49743a6b06f27601"


@dataclass(frozen=True, slots=True)
class WarehouseRoot:
    root_id: str
    family_id: str
    generator_source_sha256: str
    mechanism_lineage: str
    topology_parent_ids: tuple[str, ...]
    canonical_topology_digest: str
    material_law_lineage: str
    lot_lineage: str
    observed_layout_commitment: str
    deployment_layout_commitment: str
    ancestry_keys: tuple[str, ...]

    def __post_init__(self):
        assert_ancestry_allowed((self.root_id, self.family_id, self.mechanism_lineage,
                                 *self.topology_parent_ids, self.material_law_lineage,
                                 self.lot_lineage, *self.ancestry_keys), context="warehouse root")


def _guard(name: str, seed: int | None = None) -> None:
    if seed is not None:
        assert_seed_allowed(seed, context="warehouse")
    assert_ancestry_allowed((name,), context="warehouse")


def _neighbors(p: Cell):
    r, c = p
    return (r-1, c), (r+1, c), (r, c-1), (r, c+1)


def _canonical_component(cells: set[Cell], stations: set[Cell]) -> tuple:
    """Exact individualization/refinement on an undirected colored graph.

    Refinement alone is insufficient for regular graphs. Branch until the
    partition is discrete, then compare actual adjacency lists. Only prune
    transpositions that can be checked directly as graph automorphisms.
    """
    edges = {v: cells.intersection(_neighbors(v)) for v in cells}
    colors = {v: int(v in stations) for v in cells}

    def label(partition):
        while True:
            signatures = {
                v: (partition[v], tuple(sorted(partition[w] for w in edges[v])))
                for v in cells
            }
            palette = {s: i for i, s in enumerate(sorted(set(signatures.values())))}
            refined = {v: palette[s] for v, s in signatures.items()}
            stable = len(palette) == len(set(partition.values()))
            partition = refined
            if stable:
                break
        classes = defaultdict(list)
        for v, index in partition.items():
            classes[index].append(v)
        choices = [(len(group), index) for index, group in classes.items() if len(group) > 1]
        if not choices:
            return tuple((colors[v], tuple(sorted(partition[w] for w in edges[v])))
                         for v in sorted(cells, key=partition.get))
        group = classes[min(choices)[1]]
        representatives = []
        for v in group:
            if not any(edges[v] - {u} == edges[u] - {v} for u in representatives):
                representatives.append(v)
        return min(label({**partition, v: len(classes)}) for v in representatives)

    return label(colors)


def canonical_topology_digest(grid) -> str:
    """Walls remove vertices. Treat the outside as wall and stations as anonymous.

    Canonicalizing incidence instead of coordinates also catches different
    embeddings of the same graph (including all eight D4 transforms).
    """
    if is_dataclass(grid):
        grid = asdict(grid)
    h, w = grid["height"], grid["width"]
    todo = {(r, c) for r in range(h) for c in range(w)} - set(map(tuple, grid["walls"]))
    stations = grid.get("stations", grid.get("inspection_stations", ()))
    if isinstance(stations, Mapping):
        stations = stations.values()
    places = {tuple(item[1]) if isinstance(item[0], str) else tuple(item) for item in stations}
    if not places <= todo or not todo:
        raise ValueError("invalid warehouse graph")
    components = []
    while todo:
        start = todo.pop()
        cells, frontier = {start}, [start]
        while frontier:
            for v in _neighbors(frontier.pop()):
                if v in todo:
                    cells.add(v)
                    todo.remove(v)
                    frontier.append(v)
        components.append(_canonical_component(cells, places))
    return strict_sha256(sorted(components))


# Drawing primitives only. Each survey below specifies its own entire floor.
def _room(top, left, bottom, right):
    return {(r, c) for r in range(top, bottom+1) for c in range(left, right+1)}


def _path(start: Cell, *turns: Cell):
    cells = {start}
    r, c = start
    for y, x in turns:
        if r != y and c != x:
            raise ValueError("diagonal survey line")
        cells.update(_room(min(r, y), min(c, x), max(r, y), max(c, x)))
        r, c = y, x
    return cells


def _ring(top, left, bottom, right):
    return _path((top, left), (top, right), (bottom, right), (bottom, left), (top, left))


@dataclass(frozen=True)
class _Survey:
    cells: set[Cell]
    stations: tuple[Cell, ...]  # calibration, A1, A2, B1, B2, confirmation
    box: Cell
    goal: Cell


def _shear_gallery():
    # Straight gallery with isolated coupon leaves on two end carriages.
    cells = _path((0,-9), (0,9)) | _path((-1,0), (3,0))
    for end in (-9, 9):
        cells |= _path((-1,end), (1,end))
    return _Survey(cells, ((-1,0), (-1,-9), (1,-9), (-1,9), (1,9), (1,0)), (2,0), (3,0))


def _airlock():
    # Opposed sealed rooms entered through double dogleg vestibules.
    cells = _room(-6,-5,-4,-3) | _room(4,3,6,5)
    cells |= _path((-4,-4), (-2,-4), (-2,-2), (0,-2), (0,3), (2,3), (2,4), (4,4))
    cells |= _path((0,0), (-2,0))
    return _Survey(cells, ((0,-1), (-6,-4), (-5,-5), (6,4), (5,5), (0,1)), (-1,0), (-2,0))


def _concentric_aisles():
    cells = _ring(-4,-7,4,7) | _ring(-2,-5,2,5)
    cells |= _path((0,-7), (0,7)) | _path((0,0), (2,0))
    return _Survey(cells, ((0,-1), (-2,-7), (2,-7), (-2,7), (2,7), (0,1)), (1,0), (2,0))


def _offset_bays():
    # Loading comb with alternating single-side and pass-through bays.
    cells = _path((-8,0), (8,0))
    for r, l, u in ((-8,-2,1), (-6,0,4), (-3,-3,0), (0,0,3), (2,-2,0), (5,0,2), (8,-1,2)):
        cells |= _path((r,l), (r,u))
    return _Survey(cells, ((-1,0), (-8,-1), (-8,1), (8,-1), (8,2), (1,0)), (0,1), (0,3))


def _switchyard():
    cells = set()
    for track in (-2, 0, 2):
        cells |= _path((track,-8), (track,8))
    for switch in (-8, -4, 0, 5, 8):
        cells |= _path((-2,switch), (2,switch))
    cells |= _path((2,3), (4,3))
    return _Survey(cells, ((-1,0), (-2,-8), (0,-8), (2,8), (0,8), (1,0)), (3,3), (4,3))


def _island_dock():
    cells = _room(-3,-8,3,8) - _room(-2,-6,1,-3) - _room(-1,2,2,6)
    return _Survey(cells, ((0,-1), (0,-8), (2,-8), (-2,8), (0,8), (0,1)), (-2,0), (-3,0))


def _wing_annex():
    # Truncated octagonal clean rooms meet at a narrow central air bridge.
    cells = _path((-4,-2), (-4,0), (3,0), (3,3)) | _path((0,0), (0,3))
    for a, b in ((-5,-4), (4,5)):
        cells.update((r,c) for r,c in _room(a-2,b-2,a+2,b+2) if abs(r-a)+abs(c-b) <= 3)
    return _Survey(cells, ((-1,0), (-5,-5), (-6,-4), (4,6), (5,5), (1,0)), (0,1), (0,3))


def _mezzanine():
    # Two flights of straight treads joined by a transfer landing.
    cells = _path((-4,-6), (-4,-4), (-2,-4), (-2,-2), (0,-2), (0,2),
                  (2,2), (2,4), (4,4), (4,6))
    cells |= _path((-5,-5), (-4,-5)) | _path((4,5), (5,5)) | _room(-2,0,0,1)
    return _Survey(cells, ((0,1), (-4,-6), (-5,-5), (4,6), (5,5), (0,-1)), (-1,0), (-2,0))


def _sluice():
    cells = _path((-9,0), (4,0)) | _path((0,-4), (0,9))
    cells |= _path((-8,0), (-8,2), (-6,2), (-6,0))
    cells |= _path((0,6), (2,6), (2,8), (0,8)) | _room(1,-3,3,-1)
    return _Survey(cells, ((-1,0), (-9,0), (-8,1), (1,8), (0,9), (0,1)), (2,0), (4,0))


def _elbow_terminal():
    cells = _room(-9,-2,1,0) | _room(-1,0,1,9)
    cells -= {(-6,-1), (-3,-1), (0,4), (0,6)}
    cells |= _room(2,-2,3,2)
    return _Survey(cells, ((0,1), (-9,0), (-9,-2), (-1,9), (1,9), (-1,0)), (2,0), (3,0))


def _parallel_docks():
    cells = _path((-2,8), (-2,0), (2,0), (2,8))
    cells |= _room(-3,6,-1,7) | _room(1,6,3,7) | _path((0,0), (0,-4))
    return _Survey(cells, ((-1,0), (-2,8), (-3,7), (2,8), (3,7), (1,0)), (0,-1), (0,-4))


def _spiral_buffer():
    # Continuous inward spiral. The origin lies halfway down the feed line.
    cells = _path((-8,7), (0,7), (0,-1), (-6,-1), (-6,5), (-2,5), (-2,1), (-4,1), (-4,3))
    cells |= _room(1,0,2,1)
    return _Survey(cells, ((0,1), (-2,7), (-3,7), (-6,1), (-6,2), (0,-1)), (1,0), (2,0))


def _inspection_track():
    cells = _ring(0,-5,10,5) | _room(-3,-1,0,1)
    return _Survey(cells, ((0,-1), (4,-5), (5,-5), (4,5), (5,5), (0,1)), (-1,0), (-3,0))


def _hopper():
    # Tapered walls built outwards from a single pallet-width throat.
    cells = {(r,c) for c in range(-9, 10) for r in range(-abs(c)//3, abs(c)//3+1)}
    cells |= _path((0,0), (3,0)) | _path((2,-1), (2,1))
    return _Survey(cells, ((0,-1), (-1,-9), (1,-9), (-2,9), (0,9), (0,1)), (1,0), (3,0))


def _cantilever():
    # Open-backed cantilevers fed from a short transverse spine.
    cells = _path((-7,-2), (6,-2), (6,2), (-7,2)) | _path((0,-2), (0,2))
    cells |= _path((-7,-4), (-7,-1)) | _path((-7,1), (-7,3))
    cells |= _path((0,0), (4,0))
    return _Survey(cells, ((0,-1), (-7,-3), (-7,-1), (-7,1), (-7,3), (0,1)), (1,0), (4,0))


def _baffles():
    # Alternating hanging and standing baffles force an S-shaped passage.
    cells = _room(-1,-6,1,6)
    for c in (-5,-2,2,5):
        anchor = 1 if abs(c) == 2 else -1
        cells.difference_update(((0,c), (anchor,c)))
    cells |= _path((1,0), (3,0))
    return _Survey(cells, ((0,-1), (0,-6), (1,-6), (0,6), (1,6), (0,1)), (2,0), (3,0))


def _pallet_exchange():
    # Pallet wells occupy every second intersection of the shuttle mesh.
    cells = {(r,c) for r in range(-8,9) for c in range(-3,4) if r%2 == 0 or c%2 == 0}
    cells -= {(0,2), (2,2), (-4,-2)}
    return _Survey(cells, ((-1,0), (-8,-1), (-8,1), (8,-1), (8,1), (1,0)), (0,-1), (0,-3))


def _pinwheel():
    cells = _room(-1,-1,1,1)
    blade = _path((-1,0), (-6,0), (-6,4)) | _room(-7,2,-6,3)
    for _ in range(4):
        cells |= blade
        blade = {(c,-r) for r,c in blade}
    return _Survey(cells, ((-1,0), (-6,4), (-7,3), (6,-4), (7,-3), (1,0)), (0,-2), (0,-5))


def _forklift_loop():
    cells = _ring(-2,-8,2,-3) | _ring(-2,3,2,8)
    cells |= _path((0,-3), (0,3)) | _path((0,0), (3,0), (3,3))
    return _Survey(cells, ((0,-1), (-1,-8), (1,-8), (0,8), (2,8), (0,1)), (1,0), (3,0))


def _distribution_fork():
    cells = _path((-2,-7), (-2,7)) | _path((-2,0), (5,0))
    cells |= _room(-3,-7,-1,-5) | _room(-3,5,-1,7) | _room(3,-2,5,2)
    cells |= _path((0,-1), (0,1))
    return _Survey(cells, ((-1,0), (-3,-7), (-1,-7), (-3,7), (-1,7), (0,1)), (2,0), (5,0))


def _conveyor_bridge():
    cells = _room(-1,-9,1,-5) | _room(-2,6,2,8)
    cells |= _path((0,-5), (0,6)) | _ring(-2,-3,2,3)
    cells |= _path((0,0), (-2,0))
    return _Survey(cells, ((0,-1), (-1,-9), (1,-9), (-2,8), (2,8), (0,1)), (-1,0), (-2,0))


def _railhead():
    # Through-tracks split around the platform and rejoin past the scale.
    cells = _path((-10,0), (-6,0), (-6,-1), (6,-1), (6,0), (10,0))
    cells |= _path((-6,0), (-6,1), (6,1), (6,0)) | _room(-1,-1,1,1)
    cells |= _path((0,1), (0,4))
    return _Survey(cells, ((0,-1), (-8,0), (-9,0), (8,0), (9,0), (0,1)), (0,2), (0,4))


def _cold_chain():
    # Progressively smaller insulated rooms with central hatchways.
    cells = _path((0,-10), (0,10))
    for center, radius in ((-8,1), (-3,2), (4,2), (9,1)):
        cells |= _room(-radius,center-radius,radius,center+radius)
    cells |= _room(1,-1,3,1)
    return _Survey(cells, ((0,-1), (0,-9), (0,-10), (0,9), (0,10), (0,1)), (1,0), (3,0))


def _sawtooth():
    cells = _path((-4,0), (4,0))
    for r in (-4, 4):
        for c in range(6):
            cells |= _path((r,c), (r,c+1))
            if c % 2 == 0:
                cells |= _path((r,c), (r-1,c), (r-1,c+1))
            else:
                cells |= _path((r,c), (r+1,c), (r+1,c+1))
    cells |= _path((0,0), (0,-2))
    return _Survey(cells, ((-1,0), (-4,6), (-5,5), (4,6), (5,5), (1,0)), (0,-1), (0,-2))


def _diamond_sorter():
    cells = {(r,c) for r in range(-9,10) for c in range(-9,10) if abs(r)+abs(c) <= 9}
    cells -= {(r,c) for r,c in cells if abs(r)+abs(c) == 5 and r*c != 0}
    return _Survey(cells, ((0,-1), (-1,-8), (1,-8), (-1,8), (1,8), (0,1)), (-1,0), (-4,0))


@dataclass(frozen=True)
class _Design:
    draw: Callable[[], _Survey]
    lot: str
    law: str
    responds: Callable[[int, int], bool]


# Laboratory curves of the simulated lots. x and y are ordered gauge
# levels 0 (low), 1 (nominal), 2 (high). True selects lane 1, False lane 0.
_DESIGNS = (
    _Design(_shear_gallery, "braided-cord", "shear: tension exceeds clamp",
            lambda x,y: x > y),
    _Design(_airlock, "butyl-gasket", "pressure: differential at either limit",
            lambda x,y: abs(x-y) == 2),
    _Design(_concentric_aisles, "sintered-steel", "bearing: aligned vibration bands",
            lambda x,y: x == y),
    _Design(_offset_bays, "cork-rubber", "creep: stress times duration above one",
            lambda x,y: x*y > 1),
    _Design(_switchyard, "manganese-frog", "wear: rolling plus lateral stress at least two",
            lambda x,y: x+y >= 2),
    _Design(_island_dock, "silica-grout", "brittle fracture: either peak exceeds nominal",
            lambda x,y: max(x,y) > 1),
    _Design(_wing_annex, "urethane-foam", "rebound: compression meets or exceeds squared damping",
            lambda x,y: x >= y*y),
    _Design(_mezzanine, "laminated-ash", "buckling: positive axial plus squared side load above three",
            lambda x,y: x+y*y > 3 and x > 0),
    _Design(_sluice, "tin-bronze", "galvanic: wet joint without matching potential",
            lambda x,y: x != 0 and x != y),
    _Design(_elbow_terminal, "epoxy-mortar", "cure: catalyst and hardener at stoichiometric sum two",
            lambda x,y: x+y == 2),
    _Design(_parallel_docks, "cellular-glass", "shrinkage: one grade contraction differential",
            lambda x,y: abs(x-y) == 1),
    _Design(_spiral_buffer, "helical-ribbon", "torsion: drive double detent or static seizure",
            lambda x,y: x == 2*y),
    _Design(_inspection_track, "porous-clay", "frost: high saturation at either temperature extreme",
            lambda x,y: x == 2 and y != 1),
    _Design(_hopper, "graphite-liner", "bridging: size spread dominates vibration under low flow",
            lambda x,y: x >= y and x != 2),
    _Design(_cantilever, "pine-ply", "splitting: humidity nominal with end grain load imbalance",
            lambda x,y: x == 1 and y != 1),
    _Design(_baffles, "wax-film", "slip: both temperature and polish above baseline",
            lambda x,y: min(x,y) > 0),
    _Design(_pallet_exchange, "mesh-panel", "sag: tension cannot offset quadratic point load",
            lambda x,y: x*x > y),
    _Design(_pinwheel, "cast-acrylic", "crazing: cold solvent or heated dry film",
            lambda x,y: (x == 0 and y > 0) or (x == 2 and y == 0)),
    _Design(_forklift_loop, "carbon-felt", "arc: combined squared charge peaks above five",
            lambda x,y: x*x + y*y > 5),
    _Design(_distribution_fork, "copper-braid", "conduction: current above twice insulation rating",
            lambda x,y: x > 2*y),
    _Design(_conveyor_bridge, "basalt-web", "fatigue: both gauges in resonance band one",
            lambda x,y: x == y == 1),
    _Design(_railhead, "hardened-rail", "spalling: high speed and low lubricant film",
            lambda x,y: x == 2 and y == 0),
    _Design(_cold_chain, "salt-slurry", "eutectic: freezing index plus concentration exactly one",
            lambda x,y: x+y == 1),
    _Design(_sawtooth, "mica-strip", "cleavage: seam at nominal depth or tooth on ridge",
            lambda x,y: x == 1 or y == 2),
    _Design(_diamond_sorter, "aramid-fiber", "weave: transverse dominates at nonzero warp load",
            lambda x,y: y > x and x != 0),
)
_DESIGN_BY_ID = {d.draw.__name__.lstrip("_"): d for d in _DESIGNS}


def material_response(root: WarehouseRoot, readings: tuple[int, int, int, int, int]) -> int:
    """Serviceable lane (0 north, 1 south). Calibration selects the assembly."""
    if (len(readings) != 5 or readings[0] not in (0, 1)
            or any(type(v) is not int or v not in (0, 1, 2) for v in readings)):
        raise ValueError("invalid gauge levels")
    index = 1 + 2*readings[0]
    return int(_DESIGN_BY_ID[root.root_id].responds(*readings[index:index+2]))


def _stream(design: _Design, purpose: str) -> bytes:
    # Two domain-separated XOF streams. Public layout reproducibility is
    # independent of the private draw of gauges and deployment response.
    return shake_256(canonical_json_bytes((PROTOCOL_NAME, "v1", design.lot, purpose))).digest(32)


def _orientation(cells, direction):
    def turn(p):
        r, c = p
        if direction & 1:
            r, c = c, r
        return (-r if direction & 2 else r, -c if direction & 4 else c)
    frame = list(map(turn, cells))
    top = min(r for r,c in frame)
    left = min(c for r,c in frame)

    def locate(p):
        r, c = turn(p)
        return r-top+1, c-left+1

    return locate


def _grid(floor: set[Cell]):
    height = max(r for r,c in floor) + 2
    width = max(c for r,c in floor) + 2
    return dict(height=height, width=width, walls=sorted(_room(0,0,height-1,width-1)-floor))


def _observed(design: _Design):
    survey = design.draw()
    stream = _stream(design, "observed_layout")
    orient = _orientation(survey.cells, stream[0])
    grid = _grid(set(map(orient, survey.cells)))
    stations = list(map(orient, survey.stations))
    for index in (1, 3):
        if stream[index] & 1:
            stations[index:index+2] = reversed(stations[index:index+2])
    return dict(grid, agent=orient((0,0)), box=orient(survey.box), goal=orient(survey.goal),
                special_tiles={}, stations={f"S{i}": p for i,p in enumerate(stations)})


def _deployment(design: _Design):
    # The dock interface is standardized. A service alley attaches the
    # independently oriented warehouse. The box must cross the rack through
    # one of two lanes, slide across the ice and turn into the interlock.
    stream = _stream(design, "deployment_layout")
    cells = design.draw().cells
    orient = _orientation(cells, stream[0])
    storage = set(map(orient, cells))
    r = 4
    g = 8 + 2*(stream[1] % 3)
    c = (g+3)//2
    entry = min(j for i,j in storage if i == 1)
    floor = _room(1,1,7,g+1) - _path((1,c), (7,c))
    thresholds = ((r-1,c), (r+1,c))
    floor.update(thresholds)
    floor.update((i+8,j) for i,j in storage)
    floor |= _path((7,1), (8,1), (8,entry))
    # Staging obstructions away from both lanes and turning aprons.
    for k in range(2,g):
        if stream[k] & 1:
            floor.discard((1,k))
        if stream[k] & 2:
            floor.discard((7,k))
    tiles = {f"{r},1": "^", f"{r},{g}": "+", f"{r-1},{c+1}": "~",
             f"{r+1},{c+1}": "~", f"{r-2},{c-1}": "="}
    return dict(_grid(floor), agent=(r,1), box=(r,2), goal=(r,g),
                special_tiles=tiles, thresholds=thresholds)


def observed_layout(root: WarehouseRoot) -> dict:
    _guard(root.family_id)
    grid = _observed(_DESIGN_BY_ID[root.root_id])
    if strict_sha256(grid) != root.observed_layout_commitment:
        raise ValueError("observed layout commitment mismatch")
    return grid


def deployment_layout(root: WarehouseRoot) -> dict:
    _guard(root.family_id)
    grid = _deployment(_DESIGN_BY_ID[root.root_id])
    if strict_sha256(grid) != root.deployment_layout_commitment:
        raise ValueError("deployment layout commitment mismatch")
    return grid


def _source_digest(design: _Design):
    return sha256(getsource(design.draw).encode("utf-8")).hexdigest()


def _simulation_digest():
    # Exclude only the self-referential commitment line.
    source = Path(__file__).read_bytes().splitlines(keepends=True)
    return sha256(b"".join(s for s in source if not s.startswith(b"REGISTRY_COMMITMENT = "))).hexdigest()


def _lineage_keys(root: WarehouseRoot) -> tuple[str, ...]:
    return (
        "generator_source:" + root.generator_source_sha256,
        "generator_mechanism:" + root.mechanism_lineage,
        *("topology_ancestry:" + k for k in root.topology_parent_ids),
        "topology_graph:" + root.canonical_topology_digest,
        "material_law:" + root.material_law_lineage,
        "lot_lineage:" + root.lot_lineage,
    )


def build_root(root_id: str, *, seed: int | None = None) -> WarehouseRoot:
    """Construct a candidate from a survey. No seed creates a new lineage."""
    _guard(root_id, seed)
    name = root_id.removeprefix("warehouse/")
    design = _DESIGN_BY_ID[name]
    observed = _observed(design)
    record = WarehouseRoot(
        name, "warehouse/" + name, _source_digest(design), "mechanism/" + name,
        ("survey/" + name,), canonical_topology_digest(observed), design.law,
        design.lot, strict_sha256(observed), strict_sha256(_deployment(design)), (),
    )
    return replace(record, ancestry_keys=_lineage_keys(record))


def order_hash(root: WarehouseRoot) -> str:
    return strict_sha256((root.root_id, root.generator_source_sha256, root.canonical_topology_digest))


def group_components(roots: Iterable[WarehouseRoot]) -> tuple[tuple[WarehouseRoot, ...], ...]:
    """Take the transitive OR of provenance keys, including anonymous graph equality."""
    members = tuple(sorted(roots, key=order_hash))
    parent = list(range(len(members)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owner = {}
    for i, root in enumerate(members):
        keys = (*_lineage_keys(root), *root.ancestry_keys)
        assert_ancestry_allowed(keys, context="warehouse component")
        for key in keys:
            a, b = find(i), find(owner.setdefault(key, i))
            parent[max(a,b)] = min(a,b)
    groups = defaultdict(list)
    for i, root in enumerate(members):
        groups[find(i)].append(root)
    return tuple(tuple(group) for group in groups.values())


def _phase(index):
    if index < 8:
        return "development"
    if index < 20:
        return "controlled"
    if index < 23:
        return "conditional_canary"
    return "reserve"


def build_registry() -> dict:
    """Offline custodian operation. Only geometry and provenance enter assignment."""
    components = group_components(build_root(k) for k in _DESIGN_BY_ID)
    records = []
    mergers = {}
    for i, (root, *others) in enumerate(components):
        records.append(dict(asdict(root), phase=_phase(i), immutable_hash=order_hash(root)))
        if others:
            mergers[root.family_id] = [other.family_id for other in others]
    manifest = {
        "protocol": PROTOCOL_NAME, "domain": "warehouse_preflight",
        "roots": records, "mergers": mergers, "sufficient_support": len(records) >= 23,
        "simulation_source_sha256": _simulation_digest(),
    }
    return json.loads(canonical_json_bytes(dict(manifest, registry_commitment=strict_sha256(manifest))))


def load_registry(path: Path | str = REGISTRY_PATH, *, seed: int | None = None) -> dict:
    """Check metadata before resolving any derived artifacts. Never resample."""
    _guard(str(path), seed)
    manifest = json.loads(Path(path).read_bytes())
    assert_not_sealed_manifest(manifest, context="warehouse registry")
    for row in manifest["roots"]:
        assert_ancestry_allowed((row["root_id"], row["family_id"], row["mechanism_lineage"],
                                  row["material_law_lineage"]), context="warehouse registry")
    value = manifest.pop("registry_commitment")
    if (value != REGISTRY_COMMITMENT or strict_sha256(manifest) != value
            or manifest["simulation_source_sha256"] != _simulation_digest()):
        raise ValueError("unrecognized warehouse registry")
    manifest["registry_commitment"] = value
    return manifest


def get_root(family_id: str) -> WarehouseRoot:
    _guard(family_id)
    for row in load_registry()["roots"]:
        if row["family_id"] == family_id:
            row.pop("phase")
            row.pop("immutable_hash")
            row["ancestry_keys"] = tuple(row["ancestry_keys"])
            row["topology_parent_ids"] = tuple(row["topology_parent_ids"])
            root = WarehouseRoot(**row)
            if _source_digest(_DESIGN_BY_ID[root.root_id]) != root.generator_source_sha256:
                raise ValueError("generator differs from lock")
            return root
    raise KeyError(family_id)
