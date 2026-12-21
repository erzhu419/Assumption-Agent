"""Isolated Track S JSON-lines policy entry point (Python 3.10+)."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.modules["carla"] = None  # Also deny imports from worker site-packages.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from hegel_contingency.track_s import serve_stdio

    serve_stdio(sys.stdin, sys.stdout)
