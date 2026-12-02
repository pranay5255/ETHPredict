"""Each pipeline module must run as `python -m` (run_daily.sh calls them that way)."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", ["common", "refresh_data", "build_report", "format_telegram"])
def test_module_cli_runs(module):
    result = subprocess.run([sys.executable, "-m", f"scripts.daily_report.{module}", "--help"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_run_daily_script_is_valid_bash():
    for script in ("run_daily.sh", "pin.sh", "install_schedule.sh"):
        result = subprocess.run(["bash", "-n", f"scripts/daily_report/{script}"], capture_output=True, text=True)
        assert result.returncode == 0, (script, result.stderr)
