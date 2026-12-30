"""The example scripts run and print what examples/output/ (and with it the documentation) shows."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NUMBER = re.compile(r"^[-+]?\d*\.?\d+(?:e[-+]?\d+)?$")

pytestmark = pytest.mark.slow


def words(text):
    text = "\n".join(s for s in text.split("\n") if not s.startswith(("  multi-start", "  step round")))     # timings
    return re.sub(r"[\[\](),:]", " ", text).split()


def agree(a, b):
    """The same word, or numbers equal to four digits; anything below 1e-10 is rounding error and may differ."""
    if a == b:
        return True
    if not (NUMBER.match(a) and NUMBER.match(b)):
        return False
    x, y = float(a), float(b)
    return abs(x - y) <= 2e-4 * abs(y) or max(abs(x), abs(y)) < 1e-10


def run(name, *args, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, str(ROOT / "examples" / name), *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("name", ["su2_tower", "su3_search", "own_model", "coupling_branch"])
def test_example(name, tmp_path):
    new = words(run(name + ".py", cwd=tmp_path))
    old = words((ROOT / "examples" / "output" / f"{name}.txt").read_text(encoding="utf-8"))
    assert len(new) == len(old)
    assert [(a, b) for a, b in zip(new, old) if not agree(a, b)] == []


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    run("plot_solutions.py", "figure.png", cwd=tmp_path)
    assert (tmp_path / "figure.png").stat().st_size > 10_000
