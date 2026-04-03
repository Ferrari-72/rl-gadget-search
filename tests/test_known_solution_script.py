from pathlib import Path
import subprocess
import sys


def test_known_solution_script_runs_successfully():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "validate_known_solution.py"
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=root)
    assert result.returncode == 0
    assert "is_valid=True" in result.stdout
