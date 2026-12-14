"""Guards against a Streamlit gotcha: a bare `a() if cond else b()` line is printed as a raw
object (a wall of Streamlit documentation) instead of just running."""
import ast
import glob

import pytest

FILES = sorted(glob.glob("pages/*.py") + ["app.py"] + glob.glob("src/**/*.py", recursive=True))


@pytest.mark.parametrize("path", FILES)
def test_no_bare_conditional_expressions(path):
    with open(path, encoding="utf-8") as f:
        bad = [n.lineno for n in ast.walk(ast.parse(f.read()))
               if isinstance(n, ast.Expr) and isinstance(n.value, (ast.IfExp, ast.BoolOp))]
    assert not bad, f"{path}: bare conditional expression on line(s) {bad}; use a normal if/else"
