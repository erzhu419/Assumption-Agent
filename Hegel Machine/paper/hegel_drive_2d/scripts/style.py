"""Print defaults and exact-size PDF export for the HegelDrive-2D plates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os

FIGURES = Path(__file__).resolve().parent.parent / "figures"
NAVY, CORAL, TEAL = "#1E3A5F", "#C0392B", "#2B6E63"
SLATE, AMBER, INK = "#5A6B7D", "#C87D20", "#172D43"

_cache = None


def setup():
    """Configure before importing pyplot. Keep even the font cache local."""
    global _cache
    if "MPLCONFIGDIR" not in os.environ:
        _cache = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        os.environ["MPLCONFIGDIR"] = _cache.name
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcdefaults()
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
        "font.size": 8.5, "mathtext.fontset": "dejavusans", "text.color": INK,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A5B1BE", "axes.linewidth": .65, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "grid.alpha": .25, "grid.color": "#8395A6", "grid.linewidth": .55,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.solid_capstyle": "round", "savefig.facecolor": "white",
    })


def panel(ax, label, title):
    ax.set_title(f"({label})  {title}", loc="left", weight="bold", fontsize=9.5, pad=8)


def save(fig, stem):
    """Do not crop to a new bounding box or stamp the build date into the PDF."""
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    # Keep the previous complete page available to concurrent readers.
    try:
        with TemporaryDirectory(dir=FIGURES) as staging:
            page = Path(staging) / f"{stem}.pdf"
            fig.savefig(page, metadata={"CreationDate": None, "ModDate": None})
            page.replace(FIGURES / page.name)
    finally:
        plt.close(fig)
