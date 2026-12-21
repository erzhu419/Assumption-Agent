"""Token-level, paired navtest accounting shared by the overview and Fig. 3."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

DATA = Path(__file__).resolve().parent.parent / "data"


def read(relative):
    return json.loads((DATA / relative).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Events:
    edits: int
    rescues: int
    harms: int


@dataclass(frozen=True)
class Nested:
    discovery: Events
    certified: Events
    intersection: int

    @property
    def share(self):
        return self.certified.edits / self.discovery.edits

    def expected(self, kind):
        return self.share * getattr(self.discovery, kind)

    def enrichment(self, kind):
        return getattr(self.certified, kind) / self.expected(kind)

    @property
    def p(self):
        # One-sided exact test conditioned on the number of retained edits.
        return hypergeom.sf(self.certified.rescues - 1, self.discovery.edits,
                            self.discovery.rescues, self.certified.edits)


def nested_events():
    audit = read("addons/b1_navtest_figure5_and_audit.json")
    fixed = audit["p1_3_fixed_activation_accounting"]["navtest"]
    with np.load(DATA / "addons/b1_navtest_per_token.npz", allow_pickle=False) as archive:
        idx = dict(zip(archive["arms"], archive["indices"]))
        nc = dict(zip(archive["arms"], archive["nc"]))
        trips, active, tokens = (archive[k] for k in ("parent_trips", "child_active", "tokens"))
    edited = {k: idx[k] != idx["M_00"] for k in ("M_10", "D")}
    take = edited["D"]
    if not (np.all(edited["M_10"][take]) and np.all(idx["D"][take] == idx["M_10"][take])):
        raise ValueError("Certified edits must select the same actions as discovery.")
    np.testing.assert_array_equal(idx["M_00"], idx["M_01"])
    sizes = {"n_tokens": len(tokens), "D_child_active_count": active.sum(),
             "D_child_active_trips_count": len(np.unique(trips[active])),
             "D_diff_M_00_count": take.sum(),
             "D_diff_M_00_trips_count": len(np.unique(trips[take]))}
    for key, count in sizes.items():
        if count != fixed[key]:
            raise ValueError(f"Token and activation audits disagree on {key}")

    def events(arm):
        # A child rescue restores NC to 1, including a partial 0.5 -> 1.
        # Restricting to edits removes the shared shield's own rescue.
        rescue = edited[arm] & (nc["A"] < 1) & (nc[arm] == 1)
        harm = (nc["A"] == 1) & (nc[arm] == 0)
        if not np.all(edited[arm][harm]):
            raise ValueError("Severe harms outside the child edits")
        if arm == "D":
            for tag, mask in (("confirmed_nc_rescue", rescue), ("new_at_fault_collision", harm)):
                cases = {row["token"] for row in audit["figure5_cases"]
                         if row["attribution"] == "released_child_only" and tag in row["tags"]}
                if cases != set(tokens[mask]):
                    raise ValueError(f"BEV cases disagree with token masks for {tag}")
        return Events(*(int(m.sum()) for m in (edited[arm], rescue, harm)))

    return Nested(events("M_10"), events("D"), int((take & edited["M_10"]).sum()))


def p_label(value, decimals):
    coefficient, power = f"{value:.{decimals}e}".split("e")
    return rf"$p = {coefficient}\times 10^{{{int(power)}}}$"
