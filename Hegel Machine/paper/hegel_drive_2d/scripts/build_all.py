#!/usr/bin/env python3
"""Rebuild all six print plates, ten tabulars and 150 dpi inspection copies.

Requires NumPy, SciPy, Matplotlib and Poppler. Run verify_stage2_assets.py
afterwards for PDF, preview and LaTeX checks.
"""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FIGURES = ROOT / "figures"
PREVIEWS = FIGURES / "previews"
TABLES = ROOT / "tables"
# Canvas heights in inches, in manuscript order. All canvases are 7 inches wide.
PLATES = {
    "fig1_overview": 2.7,
    "fig2_layer1_synergy": 2.6,
    "fig3_navtest_navhard": 2.6,
    "fig4_track_b_online": 2.55,
    "fig5_bev_forensics": 4.6,
    "figA1_b3b_gtrs": 2.6,
}
FRAGMENTS = (
    "tab_main_navtest", "tab_main_trackb", "tab_app_layer1", "tab_app_e8_lockbox",
    "tab_app_navhard", "tab_app_latency", "tab_app_forensics_9", "tab_app_bridge_ablation",
    "tab_app_b3b_factorial", "tab_app_equal_edit", "tab_app_gtrs_dev", "tab_app_boundaries",
)
DPI = 150


def main():
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=SCRIPTS) as cache:
        env = dict(os.environ, MPLCONFIGDIR=cache, TMPDIR=cache,
                   PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
        for name in (*PLATES, "tables"):
            builder = SCRIPTS / f"build_{name}.py"
            print(f"Building with {builder.name}", flush=True)
            subprocess.run([sys.executable, "-B", builder], cwd=ROOT, env=env, check=True)
        with TemporaryDirectory(dir=PREVIEWS) as staging:
            for name in PLATES:
                pdf = FIGURES / f"{name}.pdf"
                prefix = Path(staging) / name
                subprocess.run(["pdftoppm", "-jpeg", "-r", str(DPI), "-singlefile",
                                "-jpegopt", "quality=95", pdf, prefix],
                               cwd=ROOT, env=env, check=True)
                prefix.with_suffix(".jpg").replace(PREVIEWS / f"{name}.jpg")
                print(f"Rendered {name}.jpg at {DPI} dpi")


if __name__ == "__main__":
    main()
