"""pytest entry points for the check scripts of this folder: each fails if any of its checks fails."""
import runpy
import warnings
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["checks_fem.py"])
def test_checks(script):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ns = runpy.run_path(str(Path(__file__).with_name(script)), run_name="checks")
    assert ns["bad"] == 0, f"{ns['bad']} checks failed (run python tests/unit/{script} to see them)"
