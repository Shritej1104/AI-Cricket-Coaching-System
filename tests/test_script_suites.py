"""Runs the two original script-style suites (ball tracking, calibration, sync, timing, fusion maths) under pytest."""
import subprocess
import sys
from pathlib import Path

import pytest

SUITES = Path(__file__).resolve().parent / "unit_scripts"


@pytest.mark.parametrize("script", ["synthetic_suite.py", "prob_fusion_suite.py"])
def test_script_suite_passes(script):
    r = subprocess.run([sys.executable, "-B", str(SUITES / script)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
