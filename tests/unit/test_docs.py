"""The code of the guide runs and prints what the guide shows, every public name is documented, and the version is the
same everywhere."""
import contextlib
import io
import re

from pathlib import Path

import pytest

import eym_index_solver

ROOT = Path(__file__).resolve().parents[2]


def test_getting_started(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib").use("Agg")
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```(python|text)\n(.*?)```", text, re.S)
    assert sum(kind == "python" for kind, _ in blocks) >= 6
    space, printed = {}, ""
    for kind, body in blocks:
        if kind == "python":
            assert printed == "", f"the guide does not show this output:\n{printed}"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(body, "getting-started.md", "exec"), space)
            printed = out.getvalue()
        else:
            assert printed.split() == body.split(), f"printed:\n{printed}\nshown in the guide:\n{body}"
            printed = ""
    assert printed == "" and (tmp_path / "su3.png").exists()


def test_every_public_name_is_documented(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import docs_api
    pages = docs_api.pages()                      # stops on a name without docstring and on a module missing in mkdocs.yml
    assert all(f"[`{n}`]" in pages["index.md"] for n in eym_index_solver.__all__)
    assert "## `System`" in pages["system.md"] and "### `ef_search`" in pages["system.md"]


def test_one_version_number():
    v = eym_index_solver.__version__
    assert f'version = "{v}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f"version: {v}\n" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"## {v}\n" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_links_between_the_files_of_the_documentation():
    files = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    for f in files:
        for target in re.findall(r"\]\(([^)#\s]+)", f.read_text(encoding="utf-8")):
            if "://" not in target and not target.startswith("api/"):
                assert (f.parent / target).exists(), f"{f.name}: {target}"


