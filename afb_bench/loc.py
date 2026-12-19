"""Count the lines of code each implementation needs.

Counted: logical source lines of the implementation module (plus shared helper
modules it imports from ``afb_impls``), excluding blank lines, comments,
docstrings, the offline fake model (everything after the
``# ---- offline fake`` marker) and ``build_scripted``. The shared core
(``afb_core``: tools, prompts, schema, gateway) is the same for all six and is
not counted.
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

IMPLS_DIR = Path(__file__).resolve().parent.parent / "afb_impls"
FAKE_MARKER = "# ---------------------------------------------------------------" + " offline fake"

FILES: dict[str, list[str]] = {
    "raw": ["raw_sdk.py"],
    "langgraph": ["langgraph_impl.py", "_langchain_common.py"],
    "langchain": ["langchain_impl.py", "_langchain_common.py"],
    "crewai": ["crewai_impl.py"],
    "google_adk": ["google_adk_impl.py"],
    "ms_agent_framework": ["ms_agent_framework_impl.py"],
}


def _excluded_lines(source: str) -> set[int]:
    lines = source.splitlines()
    out: set[int] = set()
    cut = next((i + 1 for i, line in enumerate(lines) if line.strip() == FAKE_MARKER), None)
    if cut is not None:
        out.update(range(cut, len(lines) + 1))
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_scripted" and node.end_lineno:
            out.update(range(node.lineno - len(node.decorator_list), node.end_lineno + 1))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str) and first.end_lineno):
                out.update(range(first.lineno, first.end_lineno + 1))
    return out


def count_source(source: str) -> int:
    excluded = _excluded_lines(source)
    code_lines: set[int] = set()
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in skip:
            continue
        code_lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(code_lines - excluded)


def count_impl(name: str) -> int:
    return sum(count_source((IMPLS_DIR / f).read_text(encoding="utf-8")) for f in FILES[name])


def count_all() -> dict[str, int]:
    return {name: count_impl(name) for name in FILES}
