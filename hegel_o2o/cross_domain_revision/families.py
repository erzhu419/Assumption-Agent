"""Private factorial construction. Only physical slots and live symbols are public."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from .types import DOMAINS, DependencyGraph, EpisodeSpec, WorldRecord, WorldSpec

FLIPS = {"steady": (), "unrelated": (2, 3), "failover": (0, 3), "expired": (0, 1)}
EPISODES = tuple(EpisodeSpec(t, *pair) for t, pair in enumerate((
    ("-", "commission"), ("T", "discovery"), ("Q", "discovery"),
    ("-", "legacy"), ("-", "monitor"), ("T", "recall"), ("Q", "recall"),
    ("T", "fresh"),
)))
_PATHS = {"D1": ("subtotal", "tax", "invoice"), "D2": ("order", "inverse", "proof"),
          "D3": ("forecast", "control", "trajectory")}


def _layout(domain, b, salt, alphabet_seed=None):
    rng = Random(f"layout-{salt}-{domain}-{b}")
    ids = tuple(map(str, rng.sample(range(10, 99), 4)))
    if alphabet_seed is not None:
        rng = Random(alphabet_seed)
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


def _family(domain, b, x, y, *, salt, parameters, train_id=None, index=0, alphabet_seed=None):
    train = train_id is not None
    parent = train_id if train else f"{domain}-{b}{x}{y}"
    graph, alphabet = _layout(domain, b, salt, alphabet_seed)
    units = (f"L{index}", f"M{index}") if train else (("J", "Z") if b else ("N", "K"))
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


def generate_train_worlds(n_parents_per_domain=16, seed=1001) -> tuple[WorldRecord, ...]:
    if type(n_parents_per_domain) is not int or n_parents_per_domain < 1:
        raise ValueError("Expected a positive parent count")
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
        for i in range(n_parents_per_domain):
            if i % len(factors) == 0:
                rng.shuffle(factors)
            b, x, y, src = factors[i % len(factors)]
            if d == "D1":
                parameters = target[i] + src * size, peer[i]
            elif d == "D2":
                parameters = src, 1 - src
            else:
                parameters = (F((-1)**src * (2*target[i] + 1), 8),
                              F(rng.choice((-1, 1)) * (2*peer[i] + 1), 8))
            salt = rng.randrange(100, 2**60)
            # Match visible symbols across the two source bits in every block.
            # Sampling a separate alphabet per parent leaks the bit via lookup.
            alphabet_seed = f"symbols-{seed}-{d}-{i // len(factors)}-{b}{x}{y}"
            worlds.extend(_family(d, b, x, y, salt=salt, index=i, parameters=parameters,
                                  alphabet_seed=alphabet_seed,
                                  train_id=f"train-{seed}-{d}-{i}"))
    return tuple(worlds)
