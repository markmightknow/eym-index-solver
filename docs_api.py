"""Writes the API pages docs/api/*.md from the code: one page per module, with every public function, class and method,
its signature and its full docstring.  MkDocs runs it before each build (`hooks` in mkdocs.yml); by hand:

    python docs_api.py

The code is parsed, not imported.  A public name without a docstring stops the build."""
import ast
import inspect
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "eym_index_solver"
OUT = ROOT / "docs" / "api"


def escape(text):
    """Plain text as Markdown that shows the same text; `code` in back-quotes stays code."""
    parts = re.split(r"(`[^`\n]+`)", text)
    return "".join(p if k % 2 else re.sub(r"[\\*_<>\[\]#|~$^`]", lambda m: f"&#{ord(m[0])};", p) for k, p in enumerate(parts))


def render(doc):
    """A docstring as Markdown: paragraphs as prose, everything indented (formulas, lists, tables) as it was typed."""
    out = []
    for block in re.split(r"\n\s*\n", inspect.cleandoc(doc)):
        lines = block.split("\n")
        k = next((i for i, s in enumerate(lines) if s.startswith(" ")), len(lines))
        if len(lines) == 2 and re.fullmatch(r"[=-]{4,}", lines[1].strip()):
            out.append("**" + escape(lines[0]) + "**")
            continue
        if any(re.match(r"\S.*\S {3,}\S", s) for s in lines[:k]) and len(lines) > 1:      # a table typed with spaces
            k = 0
        if lines[:k]:
            out.append(escape("\n".join(lines[:k])))
        if lines[k:]:
            out.append("```text\n" + textwrap.dedent("\n".join(lines[k:])) + "\n```")
    return "\n\n".join(out) + "\n"


def signature(node, name):
    a = node.args
    if a.args and a.args[0].arg in ("self", "cls"):
        a = ast.arguments(posonlyargs=a.posonlyargs, args=a.args[1:], vararg=a.vararg, kwonlyargs=a.kwonlyargs,
                          kw_defaults=a.kw_defaults, kwarg=a.kwarg, defaults=a.defaults)
    one = f"{name}({ast.unparse(a)})"
    if len(one) <= 100:
        return one
    parts, depth, cur = [], 0, ""
    for ch in ast.unparse(a) + ",":
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return f"{name}(\n    " + ",\n    ".join(parts) + ",\n)"


def is_property(node):
    return any(getattr(d, "id", getattr(d, "attr", "")) in ("property", "cached_property") for d in node.decorator_list)


def entry(node, where, level, name=None):
    name, doc, H = name or node.name, ast.get_docstring(node, clean=False), "#" * level
    heading = f"{H} `{name}`\n\n"
    if isinstance(node, ast.ClassDef):
        init = next((x for x in node.body if isinstance(x, ast.FunctionDef) and x.name == "__init__"), None)
        fields = [x for x in node.body if isinstance(x, ast.AnnAssign)]
        doc = doc or (init and ast.get_docstring(init, clean=False))
        bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
        if init:
            code = "class " + signature(init, name)
        elif fields:
            code = f"class {name}({', '.join(x.target.id + (' = ...' if x.value else '') for x in fields)})"
        else:
            code = f"class {name}{bases}"
    else:
        code = name if is_property(node) else signature(node, name)
    if not doc:
        raise SystemExit(f"{where}.{name} has no docstring")
    out = f"{heading}```python\n{code}\n```\n\n{render(doc)}\n"
    if isinstance(node, ast.ClassDef):
        for x in node.body:
            if isinstance(x, ast.FunctionDef) and not x.name.startswith("_"):
                out += entry(x, f"{where}.{name}", level + 1)
    return out


def first_sentence(doc):
    text = " ".join(inspect.cleandoc(doc).split("\n\n")[0].split())
    return re.split(r"(?<=[.:]) ", text)[0].rstrip(":")


def pages():
    init = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    home = {a.name: x.module for x in init.body if isinstance(x, ast.ImportFrom) for a in x.names}
    out, rows, order = {}, [], []
    for f in sorted(PACKAGE.glob("*.py")):
        if f.stem == "__init__":
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree, clean=False)
        nodes = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and not x.name.startswith("_")]
        top = sorted(n for n, m in home.items() if m == f.stem)
        text = f"# eym_index_solver.{f.stem}\n\n{render(doc)}\n"
        if top:
            text += "Also importable from the package itself: " + ", ".join(f"[`{n}`](#{n.lower()})" for n in top) + ".\n\n"
        text += "".join(entry(x, f.stem, 2) for x in nodes)
        functions = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)}
        for x in tree.body:                                                      # public second names: name = _function
            if isinstance(x, ast.Assign) and isinstance(x.value, ast.Name) and x.value.id in functions:
                text += "".join(entry(functions[x.value.id], f.stem, 2, t.id) for t in x.targets if not t.id.startswith("_"))
        out[f"{f.stem}.md"] = text
        order.append(f.stem)
        rows.append(f"| [`{f.stem}`]({f.stem}.md) | {escape(first_sentence(doc))} |")
    names = "\n".join(f"| [`{n}`]({m}.md#{n.lower()}) | `{m}` |" for n, m in sorted(home.items(), key=lambda t: t[0].lower()))
    out["index.md"] = ("# API\n\nEvery public function, class and method, with its docstring. The pages are generated from the "
                       "code.\n\n## Modules\n\n| Module | What it is |\n|---|---|\n" + "\n".join(rows) + "\n\n## Names of the "
                       "package\n\nThese can be imported directly, for example `from eym_index_solver import System`. "
                       "Everything else is imported from its module.\n\n| Name | Module |\n|---|---|\n" + names + "\n")
    nav = set(re.findall(r"api/(\w+)\.md", (ROOT / "mkdocs.yml").read_text(encoding="utf-8")))
    if nav != set(order) | {"index"}:
        raise SystemExit(f"mkdocs.yml: the API pages in `nav` differ from the modules: {sorted(nav ^ (set(order) | {'index'}))}")
    return out


def on_pre_build(config=None, **kwargs):
    OUT.mkdir(parents=True, exist_ok=True)
    new = pages()
    for old in OUT.glob("*.md"):
        if old.name not in new:
            old.unlink()
    for name, text in new.items():
        f = OUT / name
        if not f.exists() or f.read_text(encoding="utf-8") != text:             # unchanged pages keep their date
            f.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    on_pre_build()
    print(f"wrote {len(list(OUT.glob('*.md')))} pages to {OUT}")
