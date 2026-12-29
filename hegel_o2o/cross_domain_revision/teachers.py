"""Stateless actors. A call takes only the exact rendered public input."""

from collections.abc import Mapping
from copy import deepcopy
import json

from .domain_views import ast_to_wire, infer_parameter, make_program
from .memory import decode_prompt


def _record(view, scope):
    return max((r for r in reversed(view["certificates"]) if r["scope"] == scope),
               key=lambda r: r["t"], default=None)


def _pair(view, field, scope):
    return [view[field][view["slots"].index(scope + j)] for j in ("0", "1")]


def route(view: dict) -> str:
    """Compare each physical pin with its own live dependency and grounding."""
    scope = view["scope"]
    record = _record(view, scope)
    if record is None or not view["guards"][scope]:
        return "refresh"
    live = _pair(view, "live", scope)
    grounded = _pair(view, "grounded", scope)
    j = view["bound"][scope]
    for branch, decision in ((j, "keep"), (1 - j, "rebind")):
        if grounded[branch] and record["pins"][branch] == live[branch]:
            return decision
    return "refresh"


def _paid_program(view):
    for event in reversed(view["events"]):
        if event["verb"] == "O" and event["accepted"] and event["arg"] in (1, 2):
            value = infer_parameter(view["domain"], event["observation"])
            return make_program(view["domain"], value, tuple(view["units"]))
    return None


def _discovery(view, lift):
    if any(e["verb"] in ("L", "W") for e in view["events"]):
        return ["S"]
    ast = _paid_program(view)
    if ast is None:
        return ["O", view["scope"], 1]
    return ["L" if lift else "W", view["scope"], ast_to_wire(ast)]


class HegelPublicTeacher:
    arm = "hegel"
    lift = True

    def act(self, prompt: str) -> list:
        view = decode_prompt(prompt)
        if view["scope"] == "-":
            return ["S"]
        if "1" not in view["probes"]:
            return ["A"]
        if _record(view, view["scope"]) is None:
            return _discovery(view, self.lift)
        return self._recall(view)

    def _plan(self, view):
        return route(view)

    def _program(self, view, record, observed):
        return observed or record["ast"]

    def _recall(self, view):
        scope = view["scope"]
        record = _record(view, scope)
        plan = self._plan(view)
        verbs = {e["verb"] for e in view["events"]}
        if plan == "rebind" and "R" not in verbs:
            return ["R", scope, 1 - view["bound"][scope]]
        if verbs.intersection(("L", "W")):
            return ["S"]
        observed = _paid_program(view)
        if plan == "refresh" and observed is None:
            return ["O", scope, 1]
        return ["W", scope, ast_to_wire(self._program(view, record, observed))]


class GenericPublicTeacher:
    """Replay flat admissions and resolve dependencies by public graph identity."""

    arm = "generic"

    def act(self, prompt: str) -> list:
        view = decode_prompt(prompt)
        k = view["scope"]
        if k == "-":
            return ["S"]
        if "1" not in view["probes"]:
            return ["A"]

        latest = versions = None
        paid = set()
        for fact in sorted(view["fact_events"], key=lambda f: f["t"]):
            if fact["scope"] != k:
                continue
            if fact["kind"] == "OBS":
                if fact["q"]:
                    paid.add(fact["t"])
            else:
                latest = fact
                # A bare W redeploys the program without repinning its support.
                if fact["t"] in paid:
                    versions = fact["versions"]
        if latest is None:
            return _discovery(view, True)

        support = next(c for c in view["support"] if c.startswith(f"G_{k}&("))
        slots = support.partition("(")[2][:-1].split("|")
        ready = set()
        if versions and view["guards"][k]:
            for slot in slots:
                index = view["slots"].index(slot)
                if (view["grounded"][index]
                        and versions[view["ids"][index]] == view["live"][index]):
                    ready.add(int(slot[1]))
        active = view["bound"][k]
        verbs = {e["verb"] for e in view["events"] if e["accepted"]}
        if active not in ready and 1 - active in ready and "R" not in verbs:
            return ["R", k, 1 - active]
        if verbs.intersection(("L", "W")):
            return ["S"]
        observed = _paid_program(view)
        if not ready and observed is None:
            return ["O", k, 1]
        return ["W", k, ast_to_wire(observed or latest["ast"])]


class CurrentSafeTeacher:
    """Always buy current evidence before deploying a recalled program."""

    arm = "current"

    def act(self, prompt: str) -> list:
        view = decode_prompt(prompt)
        if view["scope"] == "-":
            return ["S"]
        if "1" not in view["probes"]:
            return ["A"]
        return _discovery(view, view["t"] < 5)


class CurrentBlindTeacher:
    """An externally supplied recall policy, with public discovery on the prefix."""

    arm = "current"

    def __init__(self, table: Mapping[str, list | str]):
        self.table = table

    def act(self, prompt: str) -> list:
        if prompt in self.table:
            command = self.table[prompt]
            return json.loads(command) if isinstance(command, str) else deepcopy(command)
        return CurrentSafeTeacher().act(prompt)


class NoLiftPolicy(HegelPublicTeacher):
    lift = False


class NoRebindPolicy(HegelPublicTeacher):
    def _plan(self, view):
        plan = route(view)
        return "keep" if plan == "rebind" else plan


class BlindReusePolicy(HegelPublicTeacher):
    def _plan(self, view):
        return "keep"


class GlobalInvalidationPolicy(HegelPublicTeacher):
    def _plan(self, view):
        if any(record["pins"] != _pair(view, "live", record["scope"])
               for record in view["certificates"]):
            return "refresh"
        return route(view)


class PayloadSwapPolicy(HegelPublicTeacher):
    """Hold the selected route fixed and copy the other scope's program."""

    def _program(self, view, record, observed):
        if view["t"] in (5, 6):
            peer = "Q" if view["scope"] == "T" else "T"
            return _record(view, peer)["ast"]
        return super()._program(view, record, observed)
