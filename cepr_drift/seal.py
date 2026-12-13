"""Check seed and ancestry metadata before constructing or loading any fixture."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import re
from typing import Any


SEALED_PILOT_SEEDS: frozenset[int] = frozenset({204, 205, 206})
EXCLUDED_BLOCK_MIN: int = 200
EXCLUDED_BLOCK_MAX: int = 219
EXCLUDED_DEV_BLOCK: frozenset[int] = frozenset(range(200, 220))


class SealedSeedError(ValueError):
    """A requested seed or its provenance failed the seal check."""


def assert_seed_allowed(
    seed: int, *, protocol: str = "active_revocation_v1", context: str = "",
    strict_block: bool | None = None,
) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise SealedSeedError(f"{context} expected an integer seed, got {seed!r}")
    if strict_block is not None and not isinstance(strict_block, bool):
        raise SealedSeedError(f"{context} strict_block must be a bool or None")
    if strict_block is None:
        strict_block = protocol == "active_revocation_v1"
    if seed in SEALED_PILOT_SEEDS or (strict_block and seed in EXCLUDED_DEV_BLOCK):
        raise SealedSeedError(f"{context} seed {seed} is sealed for {protocol}")


def assert_seeds_allowed(
    seeds: Iterable[int], *, protocol: str = "active_revocation_v1", context: str = "",
    strict_block: bool | None = None,
) -> None:
    if not isinstance(seeds, Iterable) or isinstance(seeds, (str, bytes, bytearray, Mapping)):
        raise SealedSeedError(f"{context} expected an iterable of integer seeds")
    for seed in seeds:
        assert_seed_allowed(seed, protocol=protocol, context=context, strict_block=strict_block)


# Underscores may separate a marker from either its namespace or its number.
# Consume the entire decimal token so a year or a longer digest cannot match by prefix.
_ANCESTRY_REF = re.compile(
    r"(?<![a-z0-9])(?:seed|lot|pilot|block)[\s:._/#=-]*(\d+)(?![a-z0-9])", re.IGNORECASE
)


def assert_ancestry_allowed(
    ancestry_keys: Iterable[str], *, protocol: str = "active_revocation_v1", context: str = "",
) -> None:
    if isinstance(ancestry_keys, str):
        ancestry_keys = (ancestry_keys,)
    if not isinstance(ancestry_keys, Iterable):
        raise SealedSeedError(f"{context} expected an iterable of ancestry keys")
    for key in ancestry_keys:
        if not isinstance(key, str):
            raise SealedSeedError(f"{context} expected a string ancestry key")
        for match in _ANCESTRY_REF.finditer(key):
            assert_seed_allowed(int(match[1]), protocol=protocol, context=f"{context} {key}")


_SEED_FIELDS = {"seed", "lot_seed", "pilot_seed"}
_SEED_LIST_FIELDS = {"seeds", "lot_seeds", "source_seeds", "parent_seeds", "pilot_seeds"}
_ANCESTRY_FIELDS = {"ancestry_keys", "ancestry", "topology_parent_ids", "lot_lineage"}


def assert_not_sealed_manifest(
    manifest: Mapping[str, Any], *, protocol: str = "active_revocation_v1", context: str = "",
) -> None:
    """Walk metadata only. Ancestry may use strings, lists, or keyed parent records."""
    if not isinstance(manifest, Mapping):
        raise SealedSeedError(f"{context} expected a manifest mapping")

    def visit(value: Any, in_ancestry: bool = False) -> None:
        if isinstance(value, Mapping):
            if in_ancestry:
                assert_ancestry_allowed(value.keys(), protocol=protocol, context=context)
            for key, child in value.items():
                if key in _SEED_FIELDS:
                    assert_seed_allowed(child, protocol=protocol, context=context)
                elif key in _SEED_LIST_FIELDS:
                    assert_seeds_allowed(child, protocol=protocol, context=context)
                else:
                    visit(child, in_ancestry or key in _ANCESTRY_FIELDS)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for child in value:
                visit(child, in_ancestry)
        elif in_ancestry:
            assert_ancestry_allowed((value,), protocol=protocol, context=context)

    visit(manifest)
