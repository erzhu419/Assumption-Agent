"""Counterfactual safety regions on fixed physical charts."""

from dataclasses import replace
from math import fsum

from ..arena.behaviors import mandatory_cells
from .arms import Arm, simulate
from .scenarios import CHARTS, phase_root


LINES = ("M_00", "M_10", "M_01", "M_11")
FACETS = ("B0-Intent", "B1/0.4", "B1/0.8", "B1/1.2", "B2-H", "Joint Robust")
LABELS = {"occluded_crossing": "Occluded crossing", "occluded_intersection": "Occluded intersection",
          "lateral_cut_in": "Lateral cut-in", "coupled_lead_rear": "Lead and rear braking"}


def _responses(root, arm, eligible):
    """Evaluate all mandatory cells, sharing C5 with the middle delay when equal."""
    cells = {c.cell_id: simulate(c.apply(root), arm).outcome.status for c in mandatory_cells(root)}
    middle = cells["C5"]
    if eligible:
        intents = tuple(replace(z, mode="B1", tau=.8) for z in root.latent)
        middle = simulate(replace(root, latent=intents), arm).outcome.status
    # Keep the underlying statuses. A censored point and a collision both
    # fail the joint test but have different physical interpretations.
    joint = "CLEAR" if set((*cells.values(), middle)) == {"CLEAR"} else "NOT_ROBUST"
    return (cells["C2"], cells["C3"], middle, cells["C4"], cells["C5"], joint, cells["C1"])


def _volume(statuses, physical, reference):
    safe = [s == "CLEAR" for s in statuses]
    length = fsum(w for w, s in zip(physical, safe) if s)
    mass = fsum(w for w, s in zip(reference, safe) if s)
    return {"safe": safe, "statuses": list(statuses), "safe_length": length, "SafeVol_physical": length / fsum(physical),
            "SafeVol_ref": mass / fsum(reference)}


def run_phase_diagrams(arms: dict[str, Arm], seed=42, mode="smoke") -> dict:
    """Integrate midpoint safety indicators on common roots for all four arms."""
    count = {"smoke": 5, "full": 81}[mode]
    charts = {}
    for mechanism, chart in CHARTS.items():
        points, masses = zip(*chart.samples(count))
        total = fsum(masses)
        reference = [m / total for m in masses]
        edges = [chart.transform(chart.lower + i * (chart.upper - chart.lower) / count)
                 for i in range(count + 1)]
        physical = [abs(b - a) for a, b in zip(edges, edges[1:])]
        roots = [phase_root(mechanism, x, seed) for x in points]
        eligible = [any(z.eligible_h for z in root.latent) for root in roots]
        facets = {k: {} for k in (*FACETS, "B0-Log")}
        for name in LINES:
            grid = [_responses(r, arms[name], e) for r, e in zip(roots, eligible)]
            for key, values in zip(facets, zip(*grid)):
                facets[key][name] = _volume(values, physical, reference)
        charts[mechanism] = {
            "axis": chart.name, "edges": edges, "x": list(points),
            "reference_mass": reference, "quadrature_mass": total,
            "eligible_h": eligible, "N_eligible": sum(eligible),
            "B0-Log": facets.pop("B0-Log"), "facets": facets,
        }
    return {
        "mode": mode, "seed": seed, "regime": arms["M_11"].regime,
        "SafeVol_physical": "Fraction of the physical interval. safe_length uses chart units.",
        "SafeVol_ref": "Fraction of reference mass using midpoint quadrature.",
        "B2-H": "C5 uses B1 at 0.8 s wherever eligible_h is false.",
        "Joint Robust": "Clear in C1 through C5 and B1 at 0.8 s, including the B0-Log control.",
        "charts": charts,
    }


def plot_phase_diagrams(data, path) -> bool:
    """Render a single headless PNG. Draw coincident traces a few points apart."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.transforms import ScaledTranslation
    except ModuleNotFoundError as exc:
        if exc.name == "matplotlib":
            return False
        raise

    ink, muted = "#172839", "#496175"
    colors = ("#425369", "#bf5414", "#7446ad", "#007c78")
    figure = Figure(figsize=(15.5, 8.3), dpi=145)
    axes = figure.subplots(len(data["charts"]), len(FACETS), squeeze=False)
    figure.subplots_adjust(left=.185, right=.98, top=.82, bottom=.105, hspace=.44, wspace=.28)
    figure.text(.025, .93, f"Counterfactual safety regions    /    {data['regime']}",
                size=18, color=ink, weight="bold")
    figure.text(.025, .888, "Each step shows one sampled interval. Clear requires a resolved, "
                "collision-free rollout without deadlock.", color=muted, size=10)
    handles = [Line2D([], [], color=color, lw=2.5, label=name) for color, name in zip(colors, LINES)]
    figure.legend(handles=handles, ncol=len(LINES), frameon=False, loc="upper right",
                  bbox_to_anchor=(.986, .972))
    titles = ("B0-Intent", "B1   0.4 s", "B1   0.8 s", "B1   1.2 s", "B2-H", "Joint robust")
    for row_index, (mechanism, chart) in enumerate(data["charts"].items()):
        row = axes[row_index]
        edges, points = chart["edges"], chart["x"]
        y = row[0].get_position().y0 + row[0].get_position().height / 2
        figure.text(.025, y + .012, LABELS[mechanism], color=ink, weight="bold", size=10)
        figure.text(.025, y - .02, chart["axis"], color=muted, size=9)
        for i, (ax, facet) in enumerate(zip(row, FACETS)):
            if row_index == 0:
                ax.set_title(titles[i], color=ink, weight="bold", fontsize=10, pad=10)
            if facet == "B2-H":
                for lo, hi, eligible in zip(edges, edges[1:], chart["eligible_h"]):
                    if not eligible:
                        ax.axvspan(lo, hi, color="#e4e9ee", lw=0)
            ax.set(xlim=(edges[0], edges[-1]), ylim=(-.25, 1.25), facecolor="#f6f8fb")
            ax.set_yticks([0, 1], ["Other", "Clear"] if i == 0 else ["", ""])
            ticks = [points[0], points[len(points) // 2], points[-1]]
            ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks])
            ax.tick_params(length=0, labelsize=8, colors=muted, pad=5)
            ax.spines[:].set_visible(False)
            for j, (name, color) in enumerate(zip(LINES, colors)):
                values = chart["facets"][facet][name]["safe"]
                # Separate coincident binary traces in display space only.
                shift = (1.5 - j) * 3 / 72
                offset = ScaledTranslation(0., shift, figure.dpi_scale_trans)
                ax.stairs([int(v) for v in values], edges, baseline=None, color=color,
                          lw=1.8, transform=ax.transData + offset)
    figure.text(.025, .032, "Line offsets separate overlapping outcomes. Shaded B2-H intervals "
                "use B1 at 0.8 s because hesitation is ineligible. Joint robust includes B0-Log.",
                size=9, color=muted)
    FigureCanvasAgg(figure).print_png(path)
    return True
