"""End-to-end engine, world, and 16/16 G0 verification pytest suite for Hegel Machine U6
(`U6_FROZEN_SPEC_v6`). Uses strictly disjoint `u6_v6_public_fixtures` and legacy public calibration seeds.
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
    """Every single one of the 16 frozen V6 G0 verification checks must pass deterministically."""
    detail = check_fn()
    assert detail.get("passed") is True, f"G0 check {check_name} failed: {detail}"
