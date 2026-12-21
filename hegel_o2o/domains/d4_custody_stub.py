"""D4 interface declaration only. This module has no environment dependencies."""

from dataclasses import dataclass

from .base import SplitCustodyError


class SealedDomainError(SplitCustodyError):
    """The G0/G1 build has no unsealing capability."""


@dataclass(frozen=True)
class InterfaceSchema:
    primary: str = "Symbolic Alchemy"
    protocols: tuple[str, ...] = ("R3-E", "R3-A", "R3-S", "R3-G", "R3-N")
    replication: str = "XLand-MiniGrid"
    methods: tuple[str, ...] = ("observe", "probe", "verify")


SCHEMA = InterfaceSchema()


def mock_conformance(method_names: tuple[str, ...]) -> bool:
    """Compare signatures by name only, without accessing an environment."""
    return set(method_names) == set(SCHEMA.methods)


def unseal(*args, **kwargs):
    raise SealedDomainError("D4 remains sealed until Gate G2")


class D4CustodyStub:
    schema = SCHEMA
    unseal = scored_fixtures = training_data = evaluation_episodes = staticmethod(unseal)
    observe = probe = verify = evaluate = load = unseal
