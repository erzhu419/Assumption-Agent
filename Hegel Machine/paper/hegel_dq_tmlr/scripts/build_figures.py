"""Build the four paper figures and an anonymous table extract from frozen JSON.

Run with Python and Matplotlib. Defaults are relative to this script. The table
extract keeps original field names and precision, removing per-event payloads
and identifying custody metadata. Added summaries are computed before plotting.
"""

import argparse
from collections import Counter
import hashlib
import json
from math import atan2, degrees, fsum, isclose, isfinite, log10
import os
from pathlib import Path
import re
from statistics import median, mode
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DEV = HERE / "../../../../workflow/03_diagnosis/batch_003_phase1_v2_diagnostic_transfer/phase1_v2_dev_report.json"
DATA = HERE / "../../../../../../data/hegel_dq"
REPORT = "phase2_external_confirmation_report.json"
HEGEL = "HegelDQDetV2"
JOINT = "IndependentJointBayesV2"
LIVE = "LiveDepBlanket"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-ledger", type=Path, default=DEV)
    parser.add_argument("--ext-ledger", type=Path, default=DATA / "phase2_custody_fc1" / REPORT)
    parser.add_argument("--init-ledger", type=Path, default=DATA / "phase2_custody" / REPORT)
    parser.add_argument("--out-dir", type=Path, default=HERE.parent / "figures")
    return parser.parse_args()


def read_ledger(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def omit(record, *keys):
    return {k: v for k, v in record.items() if k not in keys}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(*values):
    """Only collapse policy labels or strata after verifying their equality."""
    check(all(isclose(x, values[0], abs_tol=1e-12) for x in values), f"Disagreement: {values}")
    return values[0]


def net_benefit(gate, q):
    # G, F and C already include the deployment-root denominator.
    return gate["G"] * q - gate["F"] * (1 - q) - gate["C"]


def avoided(audit):
    workloads = audit["workloads"]
    ordered = sorted(workloads, key=lambda k: -float(k[:-1]) if k.endswith("%") else 0)
    return {k: workloads[k]["controllers"][LIVE]["nonlinear_solves_avoided_vs_lazy"]
            for k in ordered}


def development(dev):
    exact, gate = dev["g1a_v2"], dev["g1d_v2"]
    first = exact["boundary1"]
    rows = exact["boundary2"]["rows"]
    horizon = mode(r["H"] for r in rows)
    same(first["straddling_cases"], sum(r["straddles"] for r in first["adaptive"]))
    same(first["max_adaptive_error"], max(r["abs_error"] for r in first["adaptive"]))

    arms = {}
    totals = dev["twin_v2"]["end_to_end"]["totals"]
    # One common menu-unit conversion applies to the controlled benchmark.
    # Check it independently against each arm's full objective below.
    menu_per_loss = dev["battery_v2"]["error_price"]
    for name, r in sorted(totals.items(), key=lambda item: item[1]["objective"]):
        action = r["loss"] + r["continuation_loss"]
        fee = r["cost"] / menu_per_loss
        same(action + fee, r["objective"])
        arms[name] = dict(action_loss=action, acquisition_fee=fee,
                          J=r["objective"], correct=r["correct"], eligible=r["eligible"])

    n = gate["deployment_roots"]
    same(n, len(gate["roots"]))
    same(gate["structural_headroom"], n * gate["G"])
    same(gate["triggers"], sum(r["trigger"] for r in gate["roots"]))
    verification = gate["triggers"] * gate["verification_cost"]
    proposal = gate["triggers"] * gate["proposal_cost"]
    same(verification + proposal, gate["C"] * n)
    for key in ("G", "F", "C"):
        same(fsum(r[key] for r in gate["roots"]), n * gate[key])
    for point in gate["curve"]:
        same(net_benefit(gate, point["q"]), point["NB"])
    same(net_benefit(gate, gate["q_star"]), 0)
    reuse = dev["g1b_v2"]
    shadow = sum(reuse[k] for k in ("forced_shadow_solves", "rebuilt_shadow_solves",
                                    "anchor_shadow_solves"))
    return {
        "tariff_cases": len(first["adaptive"]), "pivotal_checks": len(rows),
        "horizon_counts": dict(Counter(r["H"] for r in rows)),
        "primary_horizon": horizon, "controlled_arms": arms, "menu_per_loss": menu_per_loss,
        "proposal_units": proposal, "verification_units": verification,
        "failure_units": fsum(r["F"] for r in gate["roots"]),
        "NB_perfect": net_benefit(gate, 1),
        "NB_free_perfect": (gate["structural_headroom"] - verification) / n,
        "shadow_audits": shadow,
        "solves_avoided_vs_lazy": {k: avoided(reuse[k]) for k in ("randles_cpe", "pybamm_dfn")},
    }


def wind_summary(w):
    # The null (reference) setting is kept in the export but excluded from W.
    keys = w["support"]["counts"]
    records = [r for r in w["campaigns"] if str(tuple(r["setting"])) in keys]
    buys = [r for r in records if r["buy"]]
    same(len(records), w["n"])
    same(len(buys), w["buys"])
    same(sum(len(r["targets"]) for r in records), w["policies"]["adaptive_predictive"]["n"])
    sessions = len({r["session"] for r in records})
    settings = sorted({(r["family"], tuple(r["setting"])) for r in records})
    check(set(keys) == set(w["leave_one_setting_out"]), "Primary wind setting mismatch")
    branches = [r["branches"] for r in records]
    saved = fsum(b["never"]["loss"] - b["adaptive_predictive"]["loss"] for b in branches)
    fees = fsum(b["adaptive_predictive"]["fee"] for b in branches)
    net = fsum(r["branches"]["never"]["J"] - r["branches"]["adaptive_predictive"]["J"]
               for r in buys)
    same(net, saved - fees)
    same(w["gamma"], min(w["savings"].values()))
    same((saved - fees) / len(records), w["savings"]["never"])
    for r in w["policies"].values():
        same(r["loss"] + r["fee"], r["J"])
    correct = [r for r in records if r["stratum"] == "correct"]
    by_fam = {}
    for r in correct:
        by_fam.setdefault(r["family"], {}).setdefault(tuple(r["setting"]), []).append(r)
    corr_pred = fsum(
        fsum(fsum(x["predicted_benefit"] for x in rs) / len(rs) for rs in sets.values()) / len(sets)
        for sets in by_fam.values()
    ) / len(by_fam)
    corr_obs = fsum(
        fsum(fsum(x["D"] for x in rs) / len(rs) for rs in sets.values()) / len(sets)
        for sets in by_fam.values()
    ) / len(by_fam)
    same(corr_obs, w["by_pilot"]["correct"]["D"])
    return {
        "primary_sessions": sessions, "primary_settings": [s for _, s in settings],
        "decisions": sum(len(r["targets"]) for r in records),
        "action_loss_saved": saved, "fees_paid": fees,
        "mean_predicted_benefit": fsum(r["predicted_benefit"] for r in records) / len(records),
        "mean_observed_D": fsum(r["D"] for r in records) / len(records),
        "correct_mean_predicted_benefit": corr_pred,
        "correct_mean_observed_D": corr_obs,
        "purchase_weighted_buy_mean": net / len(buys),
        "setting_weighted_buy_mean": w["mean_net"]["buy"],
        "setting_weighted_skip_mean": w["mean_net"]["skip"],
    }


def light_summary(l1):
    cases = [r for r in l1["rows"] if r["concealment"]]
    same(len(cases), l1["concealments"])
    same(len(l1["rows"]), l1["split_counts"]["test"])
    same(sum(r["recovery"] for r in l1["rows"]), l1["recoveries"])
    same(sum(r["induced_error"] for r in l1["rows"]), l1["induced_errors"])
    slopes = [v[1] for v in l1["affine"].values()]
    return {
        "errors": {k: r["false_negatives"] + r["false_positives"]
                   for k, r in l1["metrics"].items()},
        "warnings_on_concealments": sum(r["warning"] for r in cases),
        "concealments_by_setting": dict(Counter(str(tuple(r["setting"])) for r in cases)),
        "true_low": l1["true_low"],
        "true_high": l1["true_high"],
        "raw_correct_low": l1["raw_correct_low"],
        "slope_min": min(slopes),
        "slope_max": max(slopes),
    }


def tariff_grid(light):
    focal = light["focal"]

    def cell(r):
        is_focal = (r["K"], r["rho"]) == (focal["K"], focal["rho"])
        mark = ("–" if not r["support"] else "F" if not r["passed"]
                else "P" if is_focal else "E")
        tails = {split: sum(t["count"] for t in rows) for split, rows in r["tails"].items()}
        count = len(r["panels"])
        same(count * r["K"] + tails["test"], light["split_counts"]["test"])
        same(r["calibration_panels"] * r["K"] + tails["cal"], light["split_counts"]["cal"])
        return dict(omit(r, "panels"), panel_count=count, tail_counts=tails, mark=mark)

    cells = [cell(r) for r in light["cells"]]
    picked = cell(focal)
    check(cells.count(picked) == 1, "Focal record differs from tariff grid")
    reference = picked["metrics"]["adaptive"]["J"]
    gains = {k: v["J"] - reference for k, v in picked["metrics"].items()}
    return dict(omit(light, "ledger", "cells", "focal"), cells=cells, focal=picked,
                focal_savings=gains, counts=dict(Counter(r["mark"] for r in cells)))


def scope_summary(ext):
    cells = ext["cambridge"]["cells"]
    diagnostics = ext["tracks"]["C"]["diagnostics"]
    check(set(cells) == {r.split(":")[0] for r in diagnostics}, "Incomplete Cambridge diagnostics")
    sequential = headerless = 0
    for cell in cells.values():
        eis = cell["eis"]
        ids = eis["cycle_ids"]
        if ids:
            check(all(b == a + 1 for a, b in zip(ids, ids[1:])), "Nonsequential EIS IDs")
            sequential += 1
        else:
            # A numeric first row was parsed as a header.
            check(all(isfinite(float(v)) for v in eis["header"]), "Invalid EIS row")
            headerless += 1
    s = ext["tracks"]["S"]
    native = s["native_replay"]
    issues = sum(native["events_by_track"][k]["issue"] for k in ("W", "L"))
    same(issues, native["receipts"])
    same(native["receipt_violations"], len(native["failures"]))
    check(all(r["scope"] in cells for r in native["failures"]), "Non-Cambridge receipt failure")
    dfn = s["dfn_portability"]
    cutoff = re.search(r"terminated at ([\d.]+) s", dfn["Marquis2019"]["reason"])
    check(cutoff, "Missing DFN cutoff time")
    return {
        "sequential_eis_files": sequential, "headerless_eis_files": headerless,
        "wind_light_receipts": issues, "cutoff_seconds": float(cutoff.group(1)),
        "chen_solves_avoided_vs_lazy": avoided(dfn["Chen2020"]["audit"]),
    }


def guards(ancillary):
    wind, light = ancillary["W"], ancillary["L"]
    experiments = wind["experiments"]
    delays = [v for r in experiments.values() for v in r["detection_delays"]]
    observed = [v for v in delays if v is not None]
    sessions = {name: dict(omit(r, "citations"), citation_count=len(r["citations"]))
                for name, r in experiments.items()}
    return {
        "W": dict(wind, experiments=sessions, sessions=len(sessions),
                  sessions_passed=sum(r["passed"] for r in sessions.values()),
                  cross_boundary_citations=sum(r["cross_boundary_citations"] for r in sessions.values()),
                  detected=len(observed), changes=len(delays),
                  median_delay=median(observed) if observed else None),
        "L": dict(omit(light, "decisions"), rows=len(light["decisions"]),
                  transfers=sum(r["transfer"] for r in light["decisions"])) if "decisions" in light else light,
    }


def extract(args):
    dev, dev_sha = read_ledger(args.dev_ledger)
    init, init_sha = read_ledger(args.init_ledger)
    ext, ext_sha = read_ledger(args.ext_ledger)
    tracks = ext["tracks"]
    w, l1, l2 = (tracks[k] for k in ("W", "L1", "L2"))

    def systems(s):
        return dict(s, native_replay=omit(s["native_replay"], "events"))

    # Explicit allowlist at the report level. Never serialize registration
    # receipts, machine configuration, access paths or contact details.
    return {
        "sha256": dict(dev=dev_sha, ext=ext_sha, init=init_sha),
        "initial_disposition_sha256": ext["initial_disposition_sha256"],
        "registered_dev_sha256": ext["registration"]["v2_report_sha256"],
        "registered_policies": ext["registration"]["policies"],
        "phase1_v2": omit(dev, "external_seal"),
        "development_summary": development(dev),
        "initial": {"tracks": dict(init["tracks"], S=systems(init["tracks"]["S"])),
                    "ancillary": guards(init["ancillary"]),
                    "live_llm_calls_spent": init["live_llm_calls_spent"]},
        "tracks": {
            "W": dict(omit(w, "ledger", "campaigns"), summary=wind_summary(w)),
            "L1": dict(omit(l1, "ledger", "rows"), summary=light_summary(l1)),
            "L2": tariff_grid(l2), "C": tracks["C"], "S": systems(tracks["S"]),
        },
        "cambridge": {k: ext["cambridge"][k] for k in ("cells", "status")},
        "scope_summary": scope_summary(ext),
        "ancillary": guards(ext["ancillary"]),
        "live_llm_calls_spent": ext["live_llm_calls_spent"],
    }


# Physical coordinates in points, measured from each panel's upper left.
# Keeping the canvas at its original size gives identical PDF and PNG layouts.
TEAL, RED, AMBER = "#0F766E", "#C2410C", "#D97706"
INK, SLATE, GRID, LIGHT = "#334155", "#64748B", "#E2E8F0", "#F8FAFC"
MINT, PEACH, WHITE = "#DDF1ED", "#FCE9E1", "#FFFFFF"
WIDTH, GAP, MARGIN, DPI = 6.5, 20, 8, 200
PW = (WIDTH * 72 - 2 * MARGIN - GAP) / 2


def signed(x, digits):
    return format(x, f"+.{digits}f").replace("-", "−") if x else "0"


def status(passed):
    return "Passed" if passed else "Failed"


class Panel:
    """Small vector primitives shared by charts, tables and schematics."""

    def __init__(self, fig, x, y, h, letter, title):
        fw, fh = fig.get_size_inches() * 72
        self.ax = fig.add_axes([x / fw, 1 - (y + h) / fh, PW / fw, h / fh])
        self.ax.set(xlim=(0, PW), ylim=(h, 0))
        self.ax.set_axis_off()
        self.label(0, 6, letter, 11.5, TEAL, bold=True)
        self.label(15, 6, title, 9.7, bold=True)

    def label(self, x, y, text, size=8, color=INK, align="left", bold=False, **kw):
        spacing = kw.pop("linespacing", 1.34 if "\n" in str(text) else 1.22)
        return self.ax.text(x, y, str(text), fontsize=size, color=color, ha=align,
                            va="center", fontweight="bold" if bold else "normal",
                            linespacing=spacing, zorder=6, **kw)

    def center(self, x, y, text, *args, **kw):
        return self.label(x, y, text, *args, align="center", **kw)

    def right(self, x, y, text, *args, **kw):
        return self.label(x, y, text, *args, align="right", **kw)

    def line(self, x, y, u, v, color=GRID, width=.6, style="-", z=2):
        self.ax.plot([x, u], [y, v], color=color, lw=width, ls=style,
                     solid_capstyle="butt", zorder=z)

    def box(self, x, y, w, h, color, z=1):
        self.ax.fill([x, x+w, x+w, x], [y, y, y+h, y+h], color=color,
                     linewidth=0, zorder=z)

    def dot(self, x, y, color=TEAL, size=4, edge=WHITE, marker="o"):
        self.ax.plot(x, y, marker=marker, ms=size, mfc=color, mec=edge, mew=.55,
                     zorder=5, clip_on=False)

    def arrow(self, x, y, u, v, color=SLATE):
        self.ax.annotate("", (u, v), (x, y), zorder=4,
                         arrowprops=dict(arrowstyle="-|>", color=color, lw=.8,
                                         mutation_scale=7, shrinkA=0, shrinkB=0))

    def key(self, x, y, color, text):
        self.box(x, y - 3.2, 6.4, 6.4, color)
        self.label(x + 10, y, text, 7.7)

    def stack(self, x, y, scale, height, loss, fee):
        self.box(x, y - height/2, scale * loss, height, SLATE, 3)
        self.box(x + scale * loss, y - height/2, scale * fee, height, AMBER, 3)


def panel_grid(fig, rows, titles):
    height = fig.get_figheight() * 72
    gutter = 18
    h = (height - 2 * MARGIN - (rows - 1) * gutter) / rows
    for i, title in enumerate(titles):
        row, col = divmod(i, 2)
        x = MARGIN + col * (PW + GAP)
        panel = Panel(fig, x, MARGIN + row * (h + gutter), h, chr(ord("A") + i), title)
        if row:
            panel.ax.axhline(-gutter / 2, lw=.7, color=GRID, clip_on=False)
        yield panel


def timeline(p):
    # This arrow orders disclosures in time. There is no link to the apparatus.
    p.arrow(6, 46, 215, 46)
    nodes = [(18, "Pilot\npressure", r"$X_0$", INK),
             (63, "Action " + r"$\hat{a}_0$" + "\n+ forecast", r"$\widehat{B}(X_0)$", INK),
             (111, "Optional\nRPM", r"$Z_0$ · fee $c$", AMBER)]
    for x, name, symbol, color in nodes:
        p.center(x, 27, name, 8, linespacing=1.42)
        p.dot(x, 46, color, 6)
        p.center(x, 59, symbol, 8.5, color)
    p.center(164, 27, "Pressure\nrequests", 8)
    for i in range(4):
        p.dot(146 + i*12, 46, TEAL, 5)
    p.center(164, 59, r"$X_1 \ldots X_4$", 8.5, TEAL)
    p.line(201, 33, 201, 66, RED, .9, "--")
    p.center(201, 25, "Reset", 7.5, RED, bold=True)
    p.box(0, 72, PW, 29, LIGHT)
    p.center(PW/2, 86, "Reveal each hidden hatch command only\nafter the corresponding action is committed.", 8)
    p.label(0, 113, "Campaign reuse", 8, TEAL, bold=True)
    p.line(96, 113, 181, 113, TEAL, 3)
    p.line(181, 107, 181, 119, TEAL, 1.2)
    p.right(PW, 113, "Expiry", 7.6, RED)
    p.label(0, 135, "Continuous session", 8, bold=True)
    p.line(96, 135, 210, 135, SLATE, 3)
    p.arrow(207, 135, 216, 135)
    p.right(PW, 147, "Reuse across campaigns", 7.5, SLATE)


def continuation(p):
    p.label(0, 23, r"Both explanations give $a_0=1$ at $p>0.75$.", 8.4)
    for j in range(4):
        p.center(29 + j*21, 40, rf"$X_{j+1}$", 8, SLATE)
    p.label(115, 40, "Diagnostic value", 8, SLATE)
    for case, y in enumerate((53, 97)):
        for state in range(2):
            cy = y + state*15
            p.label(0, cy, rf"$s_{state+1}$", 8.6)
            for j in range(4):
                pivotal = case and j in (1, 3)
                action = int(j != 2) ^ int(pivotal and state)
                x = 29 + j*21
                p.box(x-9, cy-6.6, 18, 13.2, MINT if pivotal else LIGHT)
                p.center(x, cy, action, 8.3, TEAL if pivotal else INK, bold=bool(pivotal))
        p.label(115, y+1, "Pivotal requests" if case else "All actions agree",
                8.2, TEAL if case else INK, bold=True)
        p.label(115, y+16, r"$B(Z)>0$" if case else r"$B(Z)=0$", 9)
    p.line(0, 83, PW, 83)
    p.box(0, 128, PW, 22, PEACH)
    p.center(PW/2, 139, "A forecast error can make a change harmful.", 8, RED)


def amortization(p):
    p.label(0, 23, r"Panel sum $S=\sum_i\,\Delta_i$ ($K=4$)  ·  Myopic value $M=\mathrm{max}_i\,\Delta_i$", 7.8)
    # The feasible S >= M half-plane, with both axes expressed in units of M.
    x0, x1, top, base = 35, 214, 36, 117
    boundary = base - (base-top)/4
    p.box(x0, top, x1-x0, boundary-top, LIGHT)
    p.ax.fill([x0, x1, x1], [boundary, top, boundary], MINT, linewidth=0)
    p.box(x0, boundary, x1-x0, base-boundary, GRID)
    p.line(x0, boundary, x1, top, TEAL, 1)
    p.line(x0, boundary, x1, boundary, SLATE, .8, "--")
    p.line(x0, base, x1, base, SLATE)
    p.line(x0, top, x0, base, SLATE)
    p.center(7, 76, r"Fee ratio $\rho$", 8.2, rotation=90)
    for y, label in [(top, "$4M$"), (boundary, "$M$"), (base, "0")]:
        p.right(30, y, label, 7.6)
    for x, label in [(x0, "$M$"), (x1-5, "$4M$")]:
        p.center(x, 126, label, 7.7)
    p.center(123, 127, r"Panel sum $S$", 8)
    p.label(44, 50, r"Skip  $\rho>S$", 8.3, SLATE, bold=True)
    p.right(207, 73, "Shared purchase", 8.2, TEAL, bold=True)
    p.right(207, 86, r"$M\leq\rho<S$", 8.4, TEAL)
    p.center(124, 107, r"Myopic purchase  $\rho<M$", 8.3, bold=True)
    p.center(PW/2, 145, "Matched whole-panel estimates give the same choice.", 7.5)


def risk(p, dev, summary):
    rows = dev["g1a_v2"]["boundary2"]["rows"]
    horizon = summary["primary_horizon"]
    d, cd = max(r["d"] for r in rows), min(r["c_d"] for r in rows)
    points = sorted((r["H_pivot"], r["value"]) for r in rows
                    if (r["H"], r["d"], r["c_d"]) == (horizon, d, cd))
    delta = same(*(value / k for k, value in points if k))
    p.label(0, 23, rf"$H={horizon}$ · defer $d={cd:g}$ · $\delta={delta:g}$/pivot · Buy if $B(Z)>c$", 8)
    x0, x1, top, base = 37, 162, 38, 98
    upper = max(b for _, b in points)
    p.center(6, 68, r"Value $B(Z)$", 8, rotation=90)
    p.line(x0, top-2, x0, base, SLATE)
    # Break the diagonal around the label without masking the horizontal lines.
    dx, dy = x1-x0, base-top
    p.line(x0, base, x0 + .61*dx, base - .61*dy, SLATE, .8, "--")
    p.line(x0 + .89*dx, base - .89*dy, x1, top, SLATE, .8, "--")
    p.center(x0 + .75*dx, base - .75*dy, r"$B(Z)=c$", 8, SLATE,
             rotation=degrees(atan2(dy, dx)))
    for k, value in points:
        fraction = value / upper
        y = base - (base-top)*fraction
        cross = x0 + (x1-x0)*fraction
        p.line(x0, y, cross, y, TEAL, 1.6)
        p.line(cross, y, x1, y, SLATE, .8)
        p.dot(cross, y, TEAL, 4.8)
        p.right(x0-5, y, f"{value:g}", 7.6)
        p.label(x1+6, y, f"{k} pivot" + ("" if k == 1 else "s"), 7.7)
    for frac in (0, .5, 1):
        p.center(x0 + frac*(x1-x0), 107, f"{frac * upper:g}", 7.5)
    p.center(100, 118.5, r"Diagnostic fee $c$", 8.1)
    p.box(0, 124.5, PW, 27.5, MINT)
    p.center(PW/2, 130.3, "Post-confirmation static comparison", 7.5, TEAL, bold=True)
    p.center(PW/2, 145, r"$\Gamma=\min\{\mathbb{E}[A(D-c)],\,\mathbb{E}[(1-A)(c-D)]\}$", 8.6)


def framework(fig, tables):
    a, b, c, d = panel_grid(fig, 2, (
        "Wind tunnel and reuse lifetime", "Same pilot, different continuations",
        "Shared-reference amortization", "Fixed-horizon diagnostic value"))
    timeline(a)
    continuation(b)
    amortization(c)
    risk(d, tables["phase1_v2"], tables["development_summary"])


def exact_checks(p, first, summary):
    h = summary["primary_horizon"]
    for x, count, name in [(30, first["exhaustive_cases"], "DP checks"),
                            (106, summary["tariff_cases"], "Tariff cases"),
                            (182, summary["pivotal_checks"], "Pivotal checks")]:
        p.center(x, 26, f"{count:,}", 11, TEAL, bold=True)
        p.center(x, 38, name, 7.7)
    p.center(PW/2, 52, f"Max |error| {first['max_adaptive_error']}   ·   "
             f"{summary['horizon_counts'][h]} pivotal checks at H = {h}", 7.7)
    p.line(0, 61, PW, 61)
    p.center(PW/2, 70, f"Adaptive gain vs. fixed (menu units) · {first['straddling_cases']} straddling cases",
             7.3)
    cases = first["adaptive"]
    ks, fees = (sorted({r[key] for r in cases}) for key in ("K", "rho"))
    peak = max(r["gain"] for r in cases)
    step = (PW - 25) / len(fees)
    p.center(11, 84, r"$K\backslash\rho$", 7.6, SLATE)
    for i, fee in enumerate(fees):
        p.center(25 + step*(i+.5), 84, f"{fee:g}", 7.5, SLATE)
    for j, k in enumerate(ks):
        p.right(20, 96 + j*12, k, 7.5)
    for r in cases:
        x = 25 + step*(fees.index(r["rho"])+.5)
        y = 96 + ks.index(r["K"])*12
        gain = r["gain"]
        strength = (gain/peak) ** .65
        fill = tuple((1-strength)*a + strength*b
                     for a, b in zip((.91, .97, .96), (.059, .463, .431)))
        p.box(x-step/2+.4, y-5.5, step-.8, 11, fill if r["straddles"] else LIGHT)
        p.center(x, y, f"{gain:.3g}".lstrip("0") if gain else str(int(gain)), 7.5,
                 WHITE if strength > .8 else INK if gain else SLATE)


def witnesses(p, boundary):
    pairs = boundary["witnesses"]
    low, high = (min(r["pre_diagnosis_hf_snr"] for r in pairs),
                 max(r["post_pulse_snr"] for r in pairs))

    def sx(snr):
        return 82 + 87 * log10(snr/low) / log10(high/low)

    p.label(0, 23, "Pair", 7.8, bold=True)
    p.right(72, 23, "HF EIS", 7.8, bold=True)
    p.center(125, 23, "SNR (log scale)", 7.6, SLATE)
    p.right(PW, 23, "Pulse", 7.8, TEAL, bold=True)
    for j, r in enumerate(pairs):
        y = 38 + j*16
        weak, strong = r["pre_diagnosis_hf_snr"], r["post_pulse_snr"]
        p.label(0, y, " / ".join(r["models"]), 8)
        p.right(72, y, f"{weak:.3f}", 8)
        p.line(sx(weak), y, sx(strong), y, GRID, 2.2)
        p.dot(sx(weak), y, SLATE, 5)
        p.dot(sx(strong), y, TEAL, 5)
        p.right(PW, y, f"{strong:.2f}", 8, TEAL, bold=True)
    p.line(0, 82, PW, 82)
    valid = [r for r in boundary["rows"] if r["session"] == "valid"]
    h, fee = (same(*(r[k] for r in valid)) for k in ("H", "price"))
    p.label(0, 94, f"Optimal net gain  ·  H = {h}  ·  fee {fee:g}", 8.1, bold=True)
    costs = sorted({r["c_d"] for r in valid})
    pivots = sorted({r["H_pivot"] for r in valid})
    peak = max(r["net_value"] for r in valid)
    p.box(0, 103, PW, 14, LIGHT)
    p.label(3, 110, "Pivots", 7.7, SLATE)
    columns = {k: 81 + 39*i for i, k in enumerate(pivots)}
    for k, x in columns.items():
        p.center(x, 110, k, 7.8, bold=True)
    for j, cost in enumerate(costs):
        y = 127 + j*21
        policy = "no defer" if cost == 1 else "defer"
        p.label(3, y, rf"$d={cost:g}$ ({policy})", 8)
        for r in valid:
            if r["c_d"] == cost:
                x, gain = columns[r["H_pivot"]], r["net_value"]
                p.center(x, y, f"{gain:g}", 7.8)
                p.line(x-15, y+7, x+15, y+7, GRID, 1.7)
                p.line(x-15, y+7, x-15 + 30*gain/peak, y+7, TEAL, 1.7, z=3)


def benchmark(p, twin, arms):
    labels = {
        "OptimalFixedDesignV2": "Optimal fixed design",
        JOINT: "Joint Bayes",
        "MyopicJointV2": "Myopic joint",
        "TemplateBaselineV2": "Template baseline",
        HEGEL: "Hegel-DQ (det.)",
        "AblationVertOnlyV2": "Vertical-only",
        "ReferenceFirstV2": "Reference-first",
        "DeterministicGrammarSearchV2": "Deterministic grammar",
        "AblationHorizOnlyV2": "Horizontal-only",
        "AblationNeitherV2": "Neither ablation",
    }
    totals = twin["end_to_end"]["totals"]
    p.key(0, 22, SLATE, "Action loss")
    p.key(66, 22, AMBER, "Fee")
    p.right(181, 22, r"Total $J$", 7.5, bold=True)
    p.right(PW, 22, "Correct", 7.5, bold=True)
    scale = 49/max(r["J"] for r in arms.values())
    for i, (name, r) in enumerate(arms.items()):
        y = 36 + 11.5*i
        if name == HEGEL:
            p.box(0, y-5.5, PW, 11, MINT)
        p.label(0, y, labels[name], 7.5, TEAL if name == HEGEL else INK, bold=name == HEGEL)
        p.stack(101, y, scale, 6.8, r["action_loss"], r["acquisition_fee"])
        p.right(181, y, f"{r['J']:.2f}", 7.5)
        p.right(PW, y, r["correct"] + totals[name]["continuation_correct"], 7.5)
    n = same(*(r["eligible"] for r in arms.values()))
    p.line(0, 148, PW, 148)
    p.label(0, 157, "Trailed fixed & joint Bayes", 6.3, RED, bold=True)
    p.right(PW, 157, f"Correct / {2*n} ({n} imm. + {n} cont.)", 6.3)


def verification(p, gate, summary):
    p.label(0, 22, f"{gate['deployment_roots']} roots   ·   {gate['triggers']} triggers   ·   "
            f"{gate['live_llm_calls_spent']} live LLM calls", 8)
    left, right, zero, base = 40, 211, 43, 107
    minimum = net_benefit(gate, 0)

    def by(nb):
        return zero + (base-zero)*nb/minimum

    p.box(left, zero, right-left, base-zero, PEACH)
    p.center(7, 75, r"$NB(q)$", 8.1, rotation=90)
    for frac in (0, .5, 1):
        y = by(frac*minimum)
        p.right(left-4, y, f"{frac*minimum:.2f}".replace("-", "−") if frac else "0", 7.5)
        p.line(left, y, right, y, SLATE if not frac else GRID, .9 if not frac else .6)
    p.line(left, zero, left, base, SLATE)
    p.line(left, base, right, base, SLATE)
    # NB is affine. Only evaluate the two feasible endpoints and ledger samples.
    p.line(left, base, right, by(summary["NB_perfect"]), RED, 1.5, z=3)
    for r in gate["curve"]:
        p.dot(left + r["q"]*(right-left), by(r["NB"]), RED, 4)
    p.right(204, 33, rf"Break-even $q^*={gate['q_star']:.4f}>1$", 7.8, RED)
    p.arrow(205, 33, 216, 33, RED)
    p.label(48, 55, f"NB(1) = {signed(summary['NB_perfect'], 5)}", 8, RED, bold=True)
    p.center(left, 116, "0", 7.6)
    p.center(right, 116, "1", 7.6)
    p.center(121, 116, r"Proposal accuracy $q$", 8)
    p.box(0, 127, PW, 34, LIGHT)
    verification_per_root = summary["verification_units"] / gate["deployment_roots"]
    q_free = (gate["F"] + verification_per_root) / (gate["G"] + gate["F"])
    p.center(PW/2, 137, rf"Free proposals · $NB_{{\rm free}}(1) = {summary['NB_free_perfect']:.5f}$"
             rf" · $q^*_{{\rm free}} = {q_free:.4f} > 1$", 7.3, RED)
    p.center(PW/2, 151, f"{summary['verification_units']:g} verification units vs. "
             f"{gate['structural_headroom']:g} recoverable", 8)


def controlled(fig, tables):
    dev, summary = tables["phase1_v2"], tables["development_summary"]
    twin = dev["twin_v2"]
    a, b, c, d = panel_grid(fig, 2, (
        "Exact finite-model checks", "PyBaMM witness pairs",
        f"Controlled benchmark  ·  {len(summary['controlled_arms'])} arms", "Verification-cost barrier"))
    exact_checks(a, dev["g1a_v2"]["boundary1"], summary)
    witnesses(b, twin["boundary2"])
    benchmark(c, twin, summary["controlled_arms"])
    verification(d, dev["g1d_v2"], summary)


def renewal(p):
    for i, (y, h, title, body) in enumerate((
        (17, 24, "Parameter revision", r"Move from anchor $\theta_0$ to $\theta$ inside $\mathcal{B}$."),
        (48, 28, "Group Lipschitz test",
         r"$r < \min_i (|\hat{g}_{i0}|-\varepsilon_i)/L_i \;\rightarrow\; O(1)$ group renewal"),
        (83, 30, "Fallback: sign-preserving Taylor check",
         r"$s_i\,\hat{\ell}_i(\theta)>\frac{1}{2}M_{i,\mathcal{B}}\|\theta-\theta_0\|^2+\varepsilon_i$"),
    )):
        p.box(0, y, PW, h, LIGHT)
        p.box(0, y, 2, h, SLATE)
        p.center(PW/2, y+6.5, title, 8.2, bold=True)
        p.center(PW/2, y+h-(6.6 if i == 0 else 8.5), body, 8.4 if i < 2 else 8.7)
        p.arrow(PW/2, y+h, PW/2, y+h+7)
    p.box(0, 121, 105, 22, MINT)
    p.box(111, 121, 105, 22, PEACH)
    p.center(52, 132, r"Pass  ·  $O(1)$ reuse", 8.1, TEAL, bold=True)
    p.center(163, 132, "Fail  ·  rebuild", 8.1, RED, bold=True)
    p.center(PW/2, 155, "Mandatory shadow audit on both paths", 8, bold=True)


def solve_comparison(p, reuse, summary):
    series = summary["solves_avoided_vs_lazy"]
    p.key(0, 23, TEAL, reuse["randles_cpe"]["family"])
    p.key(100, 23, SLATE, " ".join(reuse["pybamm_dfn"]["family"].split()[:2]))
    first, second = series.values()
    check(list(first) == list(second), "Demand schedules differ")
    base = 104
    scale = 61/max(max(first.values()), max(second.values()))
    for i, demand in enumerate(first):
        x = 22 + i*43
        for dx, row, color in [(-8, first, TEAL), (8, second, SLATE)]:
            value = row[demand]
            y = base - value * scale
            p.box(x+dx-6.5, y, 13, base-y, color)
            label_y = y-7 if value >= 0 else y+7
            p.center(x+dx, label_y, str(value).replace("-", "−"), 7.5,
                     RED if value < 0 else color, bold=value < 0)
        p.center(x, 128, demand, 7.7)
    p.line(0, base, PW, base, INK, 1.2)
    p.line(0, 136, PW, 136)
    p.center(PW/2, 145, f"{summary['shadow_audits']:,} shadow audits  ·  "
             f"{reuse['forced_shadow_solves']:,} renewal checks", 7.7)
    p.center(PW/2, 157, f"{reuse['wrong_actions']} wrong actions · {reuse['stale_reads']} stale reads"
             f" · {reuse['matched_indexed_clone_mismatches']} indexed mismatches", 7.5, TEAL)


def portability(p, dfn, summary):
    chen, cutoff = dfn["Chen2020"], dfn["Marquis2019"]
    audit, leg = chen["audit"], cutoff["failed_leg"]
    p.label(0, 23, f"{chen['parameter_set']}  ·  portability set", 8, TEAL, bold=True)
    p.label(0, 36, "Solves avoided vs. lazy", 7.8)
    saves = summary["chen_solves_avoided_vs_lazy"]
    for i, (demand, value) in enumerate(saves.items()):
        y = 52 + i*15
        p.right(29, y, demand, 7.5)
        p.box(34, y-4, 69 * value/max(saves.values()), 8, TEAL)
        p.right(124, y, value, 7.7)
    p.box(133, 17, 83, 105, PEACH)
    p.center(174.5, 30, cutoff["parameter_set"], 8.2, bold=True)
    p.center(174.5, 49, "Voltage " + cutoff["status"], 7.6, RED, bold=True)
    p.center(174.5, 67, f"{summary['cutoff_seconds']:.3f} s", 10, RED, bold=True)
    p.center(174.5, 82, f"of {leg['duration_s']:g} s", 8)
    p.center(174.5, 107, f"Leg {leg['index']}", 8, SLATE)
    p.line(0, 130, PW, 130)
    p.center(PW/2, 140, f"{chen['dfn_calls']:,} DFN calls   ·   {audit['group_renewals']:,} group renewals", 8)
    p.center(PW/2, 155, f"{audit['leaf_renewals']} leaf renewals   ·   Compound gate "
             + status(chen["passed"]).lower(), 8, RED if not chen["passed"] else TEAL, bold=True)


def metrology(p, battery, optical):
    row = next(r for r in battery["rows"] if r["rho"] == 10)
    p.label(0, 22, rf"LiBforSecUse  ·  chronological  ·  $\rho={row['rho']:g}$", 8.1, bold=True)
    p.box(0, 31, PW, 13, LIGHT)
    p.label(2, 37.5, "Policy", 7.5, SLATE)
    p.right(166, 37.5, "Capacity MAE (mAh)", 7.5, SLATE)
    p.right(PW-2, 37.5, "Correct", 7.5, SLATE)
    for i, (arm, label) in enumerate(((HEGEL, "Hegel-DQ"), (JOINT, "Joint Bayes"))):
        y = 52 + 14*i
        result = row["totals"][arm]
        mae = result["capacity_mAh"]["mae"]
        p.label(2, y, label, 7.7, INK)
        p.right(166, y, f"{mae:.2f}", 8, TEAL if not i else INK)
        p.right(PW-2, y, f"{result['correct']}/{result['eligible']}", 7.8)
    selected = [row["totals"][k] for k in (HEGEL, JOINT)]
    fa, neg = (same(*(v[k] for v in selected)) for k in ("serious", "negatives"))
    p.label(2, 80, f"Both policies   ·   {fa}/{neg} false accepts", 7.8, SLATE)
    p.line(0, 89, PW, 89)
    p.label(0, 99, "Semi-synthetic optical stress", 8.2, bold=True)
    mixed = optical["mixed"]
    n = mixed["held_out_failures"]
    vertical = "AblationVertOnlyV2"
    polar = optical["fixed_transcript"]["by_stratum"]["polarizer"][vertical]
    for i, (label, value, total, color) in enumerate((
        ("Gain-only concealments", mixed["gain_only_concealed"], n, RED),
        ("Pre-remeasurement warnings", mixed["results"][HEGEL]["predicted_failure"], n, TEAL),
        ("Mixed  ·  vertical-only FA", mixed["results"][vertical]["false_accept"], n, RED),
        ("Polarizer  ·  vertical-only FA", polar["serious"], polar["negatives"], SLATE),
    )):
        y = 114 + 14*i
        p.label(0, y, label, 7.6)
        p.box(125, y-3, 55, 6, GRID)
        p.box(125, y-3, 55*value/total, 6, color, 2)
        p.right(PW, y, f"{value}/{total}", 7.7, color)


def certified(fig, tables):
    a, b, c, d = panel_grid(fig, 2, (
        "Certified upstream renewal", "Nonlinear solves avoided vs. lazy",
        "DFN portability", "Development and optical stress"))
    dev = tables["phase1_v2"]
    renewal(a)
    solve_comparison(b, dev["g1b_v2"], tables["development_summary"])
    portability(c, tables["tracks"]["S"]["dfn_portability"], tables["scope_summary"])
    metrology(d, dev["battery_v2"], dev["optical_v2"])


def wind_cost(p, w):
    s, policies = w["summary"], w["policies"]
    same(policies["never"]["J"], policies["calibration_selected_static"]["J"])
    p.label(0, 20, f"{w['n']:,} campaigns   ·   {s['decisions']:,} decisions   ·   "
            f"{s['primary_sessions']} sessions", 7.8)
    p.key(0, 34, SLATE, "Action loss")
    p.key(70, 34, AMBER, "Information fee")
    p.right(PW, 34, r"Total $J$", 7.7, bold=True)
    labels = {"never": "Never / Static", "adaptive_predictive": "Adaptive",
              "always": "Always", "continuous_session": "Continuous session"}
    scale = 89/max(policies[k]["J"] for k in labels)
    for i, (key, name) in enumerate(labels.items()):
        y, r = 47 + 13.5*i, policies[key]
        p.label(0, y, name, 7.7, bold=key == "adaptive_predictive")
        p.stack(80, y, scale, 7.6, r["loss"], r["fee"])
        p.right(PW, y, f"{r['J']:.6f}", 7.8, bold=key == "adaptive_predictive")
    p.line(0, 96, PW, 96)
    pilot = w["by_pilot"]["correct"]
    p.label(0, 105, f"$Γ_W$ = {signed(w['gamma'], 6)}  ·  correct (n={pilot['n']}): {signed(pilot['gamma'], 6)}",
            7.6, RED, bold=True)
    p.label(0, 117, f"Pred vs. obs D: {s['mean_predicted_benefit']:.4f} vs. {s['mean_observed_D']:.4f} (all)", 7.5)
    p.label(0, 129, f"Correct pilots: {s['correct_mean_predicted_benefit']:.4f} vs. {s['correct_mean_observed_D']:.4f}", 7.5)
    p.label(0, 141, f"{s['action_loss_saved']:.1f} action-loss saved vs. {s['fees_paid']:.3f} in fees", 7.5)


def settings(p, w):
    summary = w["summary"]
    pairs = [(s, w["by_setting"][str(tuple(s))]) for s in summary["primary_settings"]]
    p.label(0, 22, "Load, OSR", 7.6, SLATE)
    p.center(102, 22, "Gain vs. never", 7.7, SLATE)
    p.right(PW, 22, "Buys", 7.6, SLATE)
    zero = 107
    scale = 51 / max(abs(r["savings"]["never"]) for _, r in pairs)
    p.line(zero, 31, zero, 91, SLATE, .8)
    for j, ((load, osr), r) in enumerate(pairs):
        gain = r["savings"]["never"]
        y = 39 + j*15
        color = TEAL if gain > 0 else RED if gain < 0 else SLATE
        p.label(0, y, f"({round(load, 3)}, {osr})", 7.9)
        if gain:
            p.box(zero, y-4, scale*gain, 8, color, 3)
        else:
            p.dot(zero, y, SLATE, 4)
        p.right(187, y, signed(gain, 4), 7.8, color)
        p.right(PW, y, r["buys"], 7.8)
    p.line(0, 97, PW, 97)
    p.label(0, 107, f"Setting mean   ·   buy {signed(w['mean_net']['buy'], 5)}"
            f"   ·   skip {signed(w['mean_net']['skip'], 5)}", 7.7)
    p.label(0, 121, f"Purchase-weighted buy mean   {signed(summary['purchase_weighted_buy_mean'], 5)}", 7.7)
    fam = w["by_family"]
    load, osr = (fam[k]["D"] for k in ("load", "osr"))
    direction = "Reversed" if load < osr else "As predicted"
    sign = "<" if load < osr else ">" if load > osr else "="
    p.label(0, 136, f"{direction}   ·   load {load:.3f} {sign} OSR {osr:.3f}", 7.9,
            RED if load < osr else INK, bold=True)


def light_grid(p, l2):
    cells = l2["cells"]
    sizes, fees = (sorted({r[k] for r in cells}) for k in ("K", "rho"))
    check(len({(r["K"], r["rho"]) for r in cells}) == len(sizes)*len(fees) == len(cells),
          "Incomplete tariff grid")
    colors = {"P": (TEAL, WHITE), "E": (MINT, TEAL), "F": (PEACH, RED), "–": (LIGHT, SLATE)}
    dx = (PW-28)/len(fees)
    p.center(11, 25, r"$K\backslash\rho$", 8.4)
    for i, fee in enumerate(fees):
        p.center(28 + dx*(i+.5), 25, f"{fee:g}", 8.1)
    for j, k in enumerate(sizes):
        p.center(12, 41 + 18*j, k, 8.3)
    for r in cells:
        x, y = 28 + dx*(fees.index(r["rho"])+.5), 41 + 18*sizes.index(r["K"])
        mark = r["mark"]
        bg, fg = colors[mark]
        p.box(x-dx/2+.6, y-8.4, dx-1.2, 16.8, bg)
        p.center(x, y, mark, 9.4, fg, bold=True)
    legend = (("P", "Focal pass"), ("E", "Exploratory pass"),
              ("F", "Supported failure"), ("–", "Unsupported"))
    for i, (mark, name) in enumerate(legend):
        x, y = 109*(i%2), 118 + (i//2)*17
        bg, fg = colors[mark]
        p.box(x, y-6, 14, 12, bg)
        p.center(x+7, y, mark, 8, fg, bold=True)
        p.label(x+18, y, f"{name} ({l2['counts'][mark]})", 7.6)


def focal_cost(p, l2):
    focal = l2["focal"]
    metrics = focal["metrics"]
    adaptive = metrics["adaptive"]
    p.label(0, 21, rf"$K={focal['K']},\ \rho={focal['rho']:g}$   ·   {adaptive['panels']} panels"
            f"   ·   {len(adaptive['by_setting'])} settings", 8)
    groups = (
        ("Never / Static / Myopic", ("never", "calibration_optimized_fixed", "myopic_with_free_reuse")),
        ("Adaptive / Matched", ("adaptive", "matched_numerical_selector")),
        ("Always", ("always",)),
        ("Fixed local masks", ("enumerated_best_fixed_local_masks",)),
        ("Whole-panel joint", ("empirical_whole_panel_joint_selector",)),
        ("Episode-valid cache", ("full_session_cache",)),
    )
    points = {label: same(*(metrics[k]["J"] for k in keys)) for label, keys in groups}
    left, right = min(points.values()), max(points.values())

    def cx(value):
        return 99 + 68*(value-left)/(right-left)

    ref = cx(adaptive["J"])
    p.line(ref, 31, ref, 115, TEAL, .8, "--")
    for i, (name, value) in enumerate(points.items()):
        y, x = 37 + 14.3*i, cx(value)
        main = value == adaptive["J"]
        color = TEAL if main else INK
        p.label(0, y, name, 7.7, color, bold=main)
        p.line(min(ref, x), y, max(ref, x), y, GRID, 1.6)
        p.dot(x, y, color, 5.4 if main else 4.6)
        p.right(PW, y, f"{value:.6f}", 7.8, color, bold=main)
    p.box(0, 122, PW, 21, MINT)
    p.center(PW/2, 132.5, f"Adaptive gain vs. never   {signed(l2['focal_savings']['never'], 6)}",
             8, TEAL, bold=True)


def gain_rules(p, light):
    s, n = light["summary"], light["concealments"]
    p.label(0, 20, f"{s['true_low']} low / {s['true_high']} high cmds · IR gain {s['slope_min']:.0f}–{s['slope_max']:.0f}/cmd", 7.4)
    for x, name in [(109, "Errors"), (165, "Coverage"), (PW, "Loss")]:
        p.right(x, 34, name, 7.5, SLATE)
    p.label(0, 34, "Rule", 7.5, SLATE)
    rules = {"raw": "Raw reference", "gain": "Gain only", "guarded_gain": "Guarded gain",
             "setting_logistic": "Setting logistic", "current_augmented": "Current augmented"}
    for i, (key, label) in enumerate(rules.items()):
        r = light["metrics"][key]
        y = 46 + 11.7*i
        if i % 2 == 0:
            p.box(0, y-5.5, PW, 11, LIGHT)
        p.label(0, y, label, 7.6)
        p.right(109, y, s["errors"][key], 7.6)
        p.right(165, y, f"{r['coverage']:.2%}", 7.6)
        p.right(PW, y, f"{r['loss']:.6f}", 7.6)
    count = len(s["concealments_by_setting"])
    noun = "setting" if count == 1 else "settings"
    support = "supported" if light["support"] else "insufficient support"
    p.label(0, 105, f"{n} concealments in {count} {noun}  ·  {support}", 7.5,
            TEAL if light["support"] else RED, bold=True)
    # The study design specifies the support rule. The ledger records the
    # observed support flag, not separate numeric fields for its thresholds.
    p.label(0, 116, f"{s['raw_correct_low']}/{s['true_low']} raw-correct lows · floor ≥5 in ≥2 settings", 7.4)
    p.label(0, 127, f"{light['recoveries']} recoveries   ·   {light['induced_errors']} induced errors", 7.6)
    p.label(0, 138, f"{s['warnings_on_concealments']}/{n} descriptive warnings   ·   "
            f"{light['false_warning_rate']:.2%} false-warning rate", 7.6)


def physical_scope(p, tables):
    tracks, s = tables["tracks"], tables["scope_summary"]
    w, light = (tables["ancillary"][k] for k in ("W", "L"))
    native = tracks["S"]["native_replay"]
    p.box(0, 16, PW, 54, LIGHT)
    p.label(5, 24, "Cambridge EIS", 8.2, bold=True)
    p.right(PW-5, 24, tracks["C"]["status"].capitalize(), 8, RED, bold=True)
    p.label(5, 37, f"{s['sequential_eis_files']} ambient  ·  sequential IDs, capacity header conflicts", 7.5)
    p.label(5, 49, f"{s['headerless_eis_files']} elevated-temperature EIS files lack headers", 7.5)
    p.label(5, 61, "No capacity or nonlinear transfer scores", 7.5)
    passed = w["passed"] and light["passed"]
    p.box(0, 75, PW, 70, LIGHT)
    p.label(5, 84, "Invalidation guards", 8.2, bold=True)
    p.right(PW-5, 84, status(passed), 8, TEAL if passed else RED, bold=True)
    p.label(5, 96, f"W {w['sessions_passed']}/{w['sessions']} sessions   ·   L {light['rows']:,} rows", 7.6)
    citations = w["cross_boundary_citations"] + light["post_invalidation_citations"]
    p.label(5, 106.5, f"{citations} post-invalidation citations", 7.6)
    p.label(5, 117, f"{s['wind_light_receipts']:,} clean W/L receipts", 7.6)
    missing = ", ".join(native["missing_tracks"])
    p.label(5, 127.5, f"Native S {native['status']}   ·   missing {missing}", 7.6, RED)
    p.label(5, 138, f"Autonomous W {w['detected']}/{w['changes']}  ·  median delay {w['median_delay']:g} samples", 7.6)


def confirmation(fig, tables):
    tracks = tables["tracks"]
    a, b, c, d, e, f = panel_grid(fig, 3, (
        "Wind tunnel  ·  cost per campaign", "Wind tunnel  ·  gain by setting",
        f"Light tunnel L2  ·  {len(tracks['L2']['cells'])}-cell tariff grid", "Light tunnel L2  ·  focal objective J",
        "Light tunnel L1  ·  gain correction", "Scope of physical evidence"))
    wind_cost(a, tracks["W"])
    settings(b, tracks["W"])
    light_grid(c, tracks["L2"])
    focal_cost(d, tracks["L2"])
    gain_rules(e, tracks["L1"])
    physical_scope(f, tables)


def inspect_text(fig):
    """Measure the actual typeset labels at preview resolution, before saving."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = []
    boxes = []
    for ax in fig.axes:
        for text in ax.texts:
            label = text.get_text()
            if not label:
                continue
            bounds = text.get_window_extent(renderer)
            if not (fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max)):
                problems.append(f"Outside page: {label!r}")
            for other, rect in boxes:
                if bounds.fully_overlaps(rect):
                    problems.append(f"Overlap: {label!r} and {other!r}")
            boxes.append((label, bounds))
    check(not problems, "\n".join(problems))


def render(out, tables):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "pdf.use14corefonts": False, "font.size": 8,
        "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    for name, height, draw in (
        ("fig1_framework", 4.7, framework),
        ("fig2_controlled_validation", 5.0, controlled),
        ("fig3_certified_reuse", 5.0, certified),
        ("fig4_external_confirmation", 6.8, confirmation),
    ):
        fig = Figure(figsize=(WIDTH, height), dpi=DPI)
        FigureCanvasAgg(fig)
        draw(fig, tables)
        inspect_text(fig)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08,
                    metadata={"CreationDate": None})
        fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.08, dpi=DPI)
        fig.clear()


def main():
    args = arguments()
    tables = extract(args)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # Keep Matplotlib's transient font cache local even in read-only environments.
    with TemporaryDirectory(dir=out) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        render(out, tables)
    with (out / "verified_tables.json").open("w", encoding="utf-8") as f:
        json.dump(tables, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

