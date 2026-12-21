"""Figure 5. Real navtest scenes and post hoc separation of predicted heads."""
import json
from pathlib import Path

import numpy as np

from style import AMBER, CORAL, INK, NAVY, SLATE, TEAL, save, setup

setup()
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as VectorPath
from matplotlib.ticker import LogLocator, NullLocator

DATA = Path(__file__).resolve().parent.parent / "data"
WIDTH, HEIGHT = 7 * 72, 4.6 * 72   # print points
ROAD, LAND, CENTER = "#F6F9FC", "#D9E2E9", "#89A2B7"
RESCUE, HARM = "#E9F4F0", "#FCF0ED"
DASH = (0, (2.5, 1.7))


def predicted_delta(case, head):
    key = "pred_" + head.lower()
    arms = case["arms"]
    return arms["D"][key] - arms["A"][key]


def realized(case, arm, key="no_at_fault_collisions"):
    return case["arms"][arm]["realized"][key]


def max_displacement(case):
    trajectories = case["bev"]["ego_sim_ego"]
    a, d = (np.asarray(trajectories[key])[:, :2] for key in "AD")
    return np.linalg.norm(d - a, axis=1).max()


def view(points):
    """Rotate forward/left to up/left, preserving distances and handedness."""
    x, y = np.asarray(points)[..., :2].T
    return np.column_stack((-y, x))


def box(x, y, heading, front, rear, width):
    """A vehicle uses the rear-axle origin. Actor boxes use their centers."""
    c, s = np.cos(heading), np.sin(heading)
    dx, dy = np.array([front, front, -rear, -rear]), width * np.array([.5, -.5, -.5, .5])
    return view(np.column_stack((x + c * dx - s * dy, y + s * dx + c * dy)))


def drivable_path(bev):
    # Despite the field name, the exported grid is already decoded, with
    # rows going from y_min to y_max. Draw exact cell runs as one PDF path.
    grid = bev["grid_extent"]
    mask = np.asarray(bev["drivable_rle"])
    if list(mask.shape) != grid["shape"] or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a dense binary drivable grid")
    x, y = (np.linspace(grid[k + "_min"], grid[k + "_max"], n + 1)
            for k, n in zip("xy", mask.shape[::-1]))
    if not np.allclose([x[1] - x[0], y[1] - y[0]], grid["res"]):
        raise ValueError("Inconsistent BEV extent")
    edges = np.diff(np.pad(mask.astype(int), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.where(edges == 1)
    _, stops = np.where(edges == -1)
    runs = np.array([[-y[rows], x[starts]], [-y[rows], x[stops]],
                     [-y[rows+1], x[stops]], [-y[rows+1], x[starts]]])
    return VectorPath.make_compound_path_from_polys(runs.transpose(2, 0, 1))


def scene(ax, bev, color):
    ax.set_aspect("equal")
    ax.set_facecolor(LAND)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(PathPatch(drivable_path(bev), fc=ROAD, ec="none"))
    ax.plot(*view(bev["centerline_xy"]).T, color=CENTER, lw=.85, ls=":", zorder=1)

    # Sample future polygons at one-second intervals, omitting time zero.
    ghosts = [view(actor["poly"]) for step, actors in bev["actors_future"].items()
              if int(step.split("_")[1]) in range(10, len(bev["ego_sim_ego"]["A"]), 10)
              for actor in actors]
    ax.add_collection(PolyCollection(ghosts, facecolor=AMBER, edgecolor=AMBER,
                                     linewidth=.45, alpha=.23))
    actors = [box(o["x"], o["y"], o["heading"], o["length"]/2, o["length"]/2, o["width"])
              for o in bev["actors_t0"]]
    ax.add_collection(PolyCollection(actors, fc="#DEAA62", ec="#9C682B", linewidth=.5))

    ego = bev["ego_box"]
    dims = ego["front"], ego["rear"], ego["width"]
    start = box(0, 0, 0, *dims)
    ax.add_patch(Polygon(start, fc="#B7CADF", ec=NAVY, lw=.85))
    bounds = [start]
    for key, ink, ls, marker in (("D", color, "-", "o"), ("A", SLATE, DASH, "s")):
        path = np.asarray(bev["ego_sim_ego"][key])
        xy = view(path)
        end = box(*path[-1], *dims)
        bounds.extend((xy, end))
        ax.add_patch(Polygon(end, fc="none", ec=ink, ls=ls, lw=.9))
        # A white keyline separates the two trajectories at shared positions.
        line, = ax.plot(*xy.T, lw=2.25 if key == "D" else 1.1, ls=ls, color=ink, zorder=3)
        if key == "A":
            line.set_path_effects([effects.withStroke(linewidth=1.9, foreground="white")])
        ax.plot(*xy[-1], marker, ms=3.7, mec="white", mew=.5, color=ink, zorder=4)

    # Fit both complete paths, including initial and terminal footprints,
    # and retain equal scale within each panel.
    xy = np.vstack(bounds)
    span = max(np.ptp(xy, axis=0) + 9)
    cx, cy = (xy.max(axis=0) + xy.min(axis=0)) / 2
    grid = bev["grid_extent"]
    cx = np.clip(cx, -grid["y_max"] + span/2, -grid["y_min"] - span/2)
    cy = np.clip(cy, grid["x_min"] + span/2, grid["x_max"] - span/2)
    ax.set(xlim=(cx - span/2, cx + span/2), ylim=(cy - span/2, cy + span/2))
    x0, y0 = cx - .45*span, cy - .44*span
    ax.plot([x0, x0+5], [y0, y0], lw=1.6, c=INK)
    ax.text(x0+2.5, y0+.025*span, "5 m", ha="center", va="bottom", fontsize=8)


def text(fig, x, y, s, **kwargs):
    fig.text(x/WIDTH, 1-y/HEIGHT, s, ha="center", va="center", **kwargs)


def compact(value):
    if abs(value) >= .001:
        return f"{value:+.3f}".replace("-", "−")
    mantissa, exponent = f"{value:.1e}".split("e")
    return "$" + rf"{mantissa}\times 10^{{{int(exponent)}}}$"


def example(fig, index, case, label, rescue):
    w = 119
    left = 5 + index * (w + 6)
    color, tint = (TEAL, RESCUE) if rescue else (CORAL, HARM)
    fig.add_artist(Rectangle((left/WIDTH, 1-182/HEIGHT), w/WIDTH, 163/HEIGHT,
                             transform=fig.transFigure, color=tint, lw=0, zorder=-1))
    text(fig, left+31, 27, label, color=color, fontsize=9, weight="bold")
    nc = [realized(case, k) for k in "AD"]
    text(fig, left+89, 27, f"NC {nc[0]:g} → {nc[1]:g}", color=color, fontsize=8.5)
    scene(fig.add_axes([left/WIDTH, 1-154/HEIGHT, w/WIDTH, w/HEIGHT]), case["bev"], color)
    values = case["delta_score_D_vs_A"], predicted_delta(case, "NC"), predicted_delta(case, "DAC")
    for dx, name, value in zip((16, 56, 101), (r"$\Delta S$", r"$\Delta\hat p_{\rm NC}$",
                                              r"$\Delta\hat p_{\rm DAC}$"), values):
        text(fig, left+dx, 161, name, fontsize=8.2)
        text(fig, left+dx, 174, compact(value), color=color, fontsize=7.5 if abs(value) < .001 else 8)


def swarm(ax, values, y, marker, color):
    """Separate close markers only vertically, preserving exact horizontal values."""
    pixels = ax.transData.transform(np.column_stack((values, np.full(len(values), y))))
    x = pixels[:, 0] * 72 / ax.figure.dpi
    levels = []
    for i, point in enumerate(x):
        used = {levels[j] for j in range(i) if abs(point - x[j]) < 7}
        levels.append(next(k for k in (0, 1, -1, 2, -2) if k not in used))
    ax.scatter(values, y + 6.5*np.array(levels), marker=marker, s=31, facecolors=color,
               edgecolors="white", lw=.55, zorder=3)


def strip(fig, index, head, rescues, harms):
    width, height = 145, 67
    left = 11 + index * 168
    ax = fig.add_axes([left/WIDTH, 1-308/HEIGHT, width/WIDTH, height/HEIGHT])
    r, h = [np.sort([predicted_delta(c, head) for c in group]) for group in (rescues, harms)]
    if head == "DAC":
        lo, hi = r.max(), h.min()
        ax.set_xlim(-.012, .148)
        ax.set_xticks(np.arange(0, .15, .04))
        dac = {realized(c, k, "drivable_area_compliance") for c in harms for k in "AD"}
        if len(dac) != 1:
            raise ValueError("The harm cases do not share a single realized DAC")
        note = f"True DAC in harms = {dac.pop():.1f}"
    else:
        lo, hi = h.max(), r.min()
        ax.set_xscale("log")
        ax.set_xlim(h.min() / 1.65, r.max() * 1.85)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_locator(NullLocator())
        note = f"Rescue/harm {hi/lo:,.0f}×–{r.max()/h.min():,.0f}×"
    pooled = np.concatenate([r, h])
    overlap = np.mean((pooled >= hi) & (pooled <= lo))
    if overlap:
        raise ValueError(f"Overlapping {head} ranges")
    text(fig, left+width/2, 229, rf"$\Delta\hat p_{{\rm {head}}}$    {note}", fontsize=9)
    ax.set_ylim(0, height)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvspan(lo, hi, color="#F9E8C9", lw=0)
    ax.grid(axis="x")
    for y in (.29*height, .71*height):
        ax.axhline(y, color=SLATE, lw=.5, alpha=.25)
    swarm(ax, r, .71*height, "o", TEAL)
    swarm(ax, h, .29*height, "D", CORAL)
    return overlap


def main():
    ledger = json.loads((DATA / "addons/b1_navtest_figure5_and_audit.json").read_text())
    cases = [c for c in ledger["figure5_cases"] if c["attribution"] == "released_child_only"]
    rescues = [c for c in cases if "confirmed_nc_rescue" in c["tags"]]
    harms = [c for c in cases if "new_at_fault_collision" in c["tags"]]
    # Show the largest synchronized path displacements among full NC recoveries.
    # Keep partial recoveries in the complete post hoc head analysis.
    full = [c for c in rescues if realized(c, "A") == 0 and realized(c, "D") == 1]
    chosen = sorted(full, key=max_displacement, reverse=True)[:2]
    if len(chosen) != 2 or len(harms) != 2:
        raise ValueError("Expected two map examples in each outcome group")
    fig = plt.figure(figsize=(7, 4.6))
    handles = [Line2D([], [], c=SLATE, ls=DASH, marker="s", ms=3, label="Frozen WoTE ($A$)"),
               Line2D([], [], c=TEAL, marker="o", ms=3, label="HegelDrive-2D ($D$) rescue"),
               Line2D([], [], c=CORAL, marker="o", ms=3, label="$D$ harm"),
               Line2D([], [], c=CENTER, ls=":", label="Centerline"),
               Patch(fc="#B7CADF", ec=NAVY, label="Ego"),
               Patch(fc="#DEAA62", ec="#9C682B", label="Actor"),
               Patch(fc=AMBER, alpha=.25, label="Future")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), columnspacing=.95,
               handlelength=1.55, handletextpad=.52, borderaxespad=0)
    for i, case in enumerate(chosen + harms):
        rescue = i < len(chosen)
        label = ("Rescue" if rescue else "Harm") + f" {i % 2 + 1}"
        example(fig, i, case, label, rescue)
    heads = ("NC", "TTC", "DAC")
    overlap = [strip(fig, i, head, rescues, harms) for i, head in enumerate(heads)]
    text(fig, WIDTH/2, 195,
         f"Post hoc head separation on navtest  ·  {max(overlap):.0%} overlap on all three axes",
         fontsize=9.5, weight="bold", color=NAVY)
    fig.legend(handles=[
        Line2D([], [], c=TEAL, marker="o", ls="", ms=5, label=f"Child rescues ({len(rescues)})"),
        Line2D([], [], c=CORAL, marker="D", ls="", ms=5, label=f"Collision harms ({len(harms)})"),
        Patch(facecolor="#F9E8C9", label="Gap between groups")],
        loc="center", bbox_to_anchor=(.5, 1-211/HEIGHT), ncol=3, handletextpad=.45)
    save(fig, "fig5_bev_forensics")


if __name__ == "__main__":
    main()
