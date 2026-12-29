"""Private factorial construction. Only physical slots and live symbols are public."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
from types import MappingProxyType

from .types import DOMAINS, SHOCKS, DependencyGraph, EpisodeSpec, WorldRecord, WorldSpec

# Metadata only. The half-open ranges and unit prefixes are reserved for
# confirmation. Independent pin diagnostics do not add primary worlds.
CONFIRMATION_PROTOCOL_SPEC = MappingProxyType({
    "split": "xpsr_confirm",
    "seed": 2027,
    "parents_per_domain": 64,
    "worlds": 768,
    "shocks": SHOCKS,
    "salt_range": (2**60, 2**61),
    "unit_prefixes": ("CL", "CM"),
    "layout_namespace": "xpsr_confirm",
    "graph_id_range": (100, 1000),
    "pin_slots": ("T0", "T1", "Q0", "Q1"),
    "diagnostic_masks": tuple(product(range(2), repeat=4)),
})

FLIPS = {"steady": (), "unrelated": (2, 3), "failover": (0, 3), "expired": (0, 1)}
EPISODES = tuple(EpisodeSpec(t, *pair) for t, pair in enumerate((
    ("-", "commission"), ("T", "discovery"), ("Q", "discovery"),
    ("-", "legacy"), ("-", "monitor"), ("T", "recall"), ("Q", "recall"),
    ("T", "fresh"),
)))
_PATHS = {"D1": ("subtotal", "tax", "invoice"), "D2": ("order", "inverse", "proof"),
          "D3": ("forecast", "control", "trajectory")}


def _layout(domain, b, salt):
    rng = Random(f"layout-{salt}-{domain}-{b}")
    ids = tuple(map(str, rng.sample(range(10, 99), 4)))
    letters = sorted(rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 4))
    if b:
        letters = [letters[1], letters[0], letters[3], letters[2]]
    left, right, merge = _PATHS[domain]
    graph = DependencyGraph(ids, (
        ("source", left), (left, right), (left, merge), (right, merge),
        (merge, "client"), ("backup", "audit"),
    ))
    return graph, tuple(letters)


def _dev_parameters(domain, b, x, y):
    # The two restrictions have disjoint Walsh support (x ^ y and y).
    # The four nonzero coefficients have magnitude 4, hence distance 2
    # from the closest affine function on the eight-parent cube.
    hi = y if b else (x ^ y)
    if domain == "D2":
        return hi, 1 - hi
    lo = (x ^ y) if b else x
    n = 2 * hi + lo
    if domain == "D1":
        return 2 + n, 7 + n
    return F(3 - 2*n, 8), F((5, 7, -7, -5)[n], 8)


def _family(domain, b, x, y, *, salt, parameters, train_id=None, block=0):
    train = train_id is not None
    parent = train_id if train else f"{domain}-{b}{x}{y}"
    graph, alphabet = _layout(domain, b, salt)
    units = (f"L{block}_{b}", f"M{block}_{b}") if train else (("J", "Z") if b else ("N", "K"))
    old = (x, y, x, y)
    spec = WorldSpec(domain, b, x, y, salt, old, old, alphabet, units,
                     parameters, graph, EPISODES)
    for name, mask in FLIPS.items():
        now = tuple(v ^ int(i in mask) for i, v in enumerate(old))
        yield WorldRecord(domain, parent, name, f"{parent}-{name}", replace(spec, now=now),
                          split="xpsr_train" if train else "xpsr96_dev")


def generate_xpsr96_worlds() -> tuple[WorldRecord, ...]:
    return tuple(world for d in DOMAINS for b, x, y in product(range(2), repeat=3)
                 for world in _family(d, b, x, y, salt=b, parameters=_dev_parameters(d, b, x, y)))


def generate_train_worlds(n_parents_per_domain=32, seed=1001) -> tuple[WorldRecord, ...]:
    if (type(n_parents_per_domain) is not int or n_parents_per_domain < 16
            or n_parents_per_domain % 16):
        raise ValueError("Expected complete 16-parent TRAIN blocks")
    rng = Random(seed)
    worlds = []
    for d in DOMAINS:
        # Cross an independent scale band, source or sign with the parent cube.
        # Every full block has both values for each (b, x, y), hence also
        # for every equality or order comparison of the displayed symbols.
        factors = list(product(range(2), repeat=4))
        size = max(64, n_parents_per_domain)
        if d != "D2":
            target = rng.sample(range(32, 32 + size), n_parents_per_domain)
            peer = rng.sample(range(32 + 2*size, 32 + 3*size), n_parents_per_domain)
        for block in range(n_parents_per_domain // len(factors)):
            rng.shuffle(factors)
            # Neither layout nor units may identify (x, y, src) within a binding.
            layout_salts = tuple(rng.randrange(100, 2**60) for _ in range(2))
            for i, (b, x, y, src) in enumerate(factors, start=block * len(factors)):
                if d == "D1":
                    parameters = target[i] + src * size, peer[i]
                elif d == "D2":
                    parameters = src, 1 - src
                else:
                    parameters = (F((-1)**src * (2*target[i] + 1), 8),
                                  F(rng.choice((-1, 1)) * (2*peer[i] + 1), 8))
                worlds.extend(_family(d, b, x, y, salt=layout_salts[b], block=block,
                                      parameters=parameters, train_id=f"train-{seed}-{d}-{i}"))
    return tuple(worlds)
