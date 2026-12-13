"""Which parts of an established rule still follow after raw evidence is withdrawn?"""
from .identification import TABLE, WORLDS
from .types import canonical_sha256


def _pack(flags):
    return sum(int(v) << k for k, v in enumerate(flags))


ALL = (1 << len(WORLDS)) - 1
OBSERVABLE = {(a, v): _pack(x == v for x in column)
              for a, column in TABLE.items() for v in set(column)}
ON = tuple(_pack((r >> m) & 1 for r, _ in WORLDS) for m in range(8))


class FlatEvidence:
    """Direct recomputation with pre-indexed world masks, no support graph."""
    def __init__(self, trace):
        evidence = {}
        for e in trace["physical"]:
            action = e["action"]
            # Never consult posterior, logical input, survivors, action rank or confirmation.
            if action < 8:
                value = trace["body_predictions"].index(canonical_sha256(e["invoice"]))
            else:
                value = e["observed"]
            if e["id"] in evidence or value != e["value"]:
                raise ValueError("invalid or duplicate receipt")
            evidence[e["id"]] = OBSERVABLE[action, value]
        self.keys = tuple(evidence)
        self.filters = tuple(evidence.values())
        self.full = (1 << len(self.keys)) - 1
        if len(evidence) > 5 or self.identified(self.full) != 255:
            raise ValueError("incomplete scope proof")

    def identified(self, kept):
        state = ALL
        for i, possible in enumerate(self.filters):
            if kept & (1 << i):
                state &= possible
        if not state:
            raise ValueError("inconsistent physical evidence")
        return _pack((state & yes) in (0, state) for yes in ON)

    def after(self, withdrawn):
        kept = _pack(key not in withdrawn for key in self.keys)
        return 0 if "confirmation" in withdrawn else self.identified(kept)


class SupportPaths:
    """Minimal AND alternatives per claim. Never serve a partially identified invoice."""
    def __init__(self, flat):
        self.keys = flat.keys
        self.paths = {m: [] for m in range(9)}  # 8 is the whole program
        for mask in range(flat.full + 1):
            resolved = flat.identified(mask)
            for m, paths in self.paths.items():
                applies = resolved == 255 if m == 8 else bool(resolved & (1 << m))
                if applies and not any(mask & p == p for p in paths):
                    paths.append(mask)

    def refs(self, decision):
        return [[dict(node_id=k, version=1) for i, k in enumerate(self.keys) if path & (1 << i)]
                for path in self.paths[decision]]

    def after(self, withdrawn):
        if "confirmation" in withdrawn:
            return 0
        gone = _pack(key in withdrawn for key in self.keys)
        return _pack(any(not gone & p for p in self.paths[m]) for m in range(8))
