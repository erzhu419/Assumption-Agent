"""Upstream price oracle and host operations for the D1 call graph."""


def primary(amount: int, unit: str) -> int:
    """The external upstream quote, observed independently of the local contract."""
    return amount * {"cent": 1, "dollar": 100}[unit]


def backup(amount: int, unit: str, call) -> int:
    return amount


def valid(amount: int, unit: str, call) -> bool:
    return unit in ("cent", "dollar")


def default_route(amount: int, unit: str, call) -> bool:
    return call("units.valid")


def quote(amount: int, unit: str, call) -> int:
    if not call("dispatch.default"):
        raise ValueError("Unavailable default route")
    return call("units.primary")


def discount(amount: int, unit: str, call) -> int:
    return call("cart.quote") // 10


def subtotal(amount: int, unit: str, call) -> int:
    return call("cart.quote") - call("cart.discount")


def tax(amount: int, unit: str, call) -> int:
    return call("cart.subtotal") // 5


def total(amount: int, unit: str, call) -> int:
    return call("cart.subtotal") + call("tax.amount")
