"""End-to-end engine, world, and 14/14 G0 verification pytest suite for Hegel Machine U6
(`U6_FROZEN_SPEC_v5`). Uses strictly disjoint public seeds 30450000+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_u6_g0_receipts as g0


@pytest.mark.parametrize("check_name,check_fn", g0.CHECKS)
def test_u6_g0_check(check_name: str, check_fn) -> None:
    """Every single one of the 14 frozen G0 verification checks must pass deterministically."""
    detail = check_fn()
    assert detail.get("passed") is True, f"G0 check {check_name} failed: {detail}"
