"""Small, dependency-free pseudocode highlighter used by the code-flow scenes."""
from __future__ import annotations

import builtins
import keyword
import re

VSCODE_ARROW = "#7DCFFF"
VSCODE_LINE_BORDER = "#3B4261"
VSCODE_LINE_HL = "#243559"

_DEFAULT = "#C0CAF5"
_KEYWORD = "#BB9AF7"
_FUNCTION = "#7AA2F7"
_NUMBER = "#FF9E64"
_STRING = "#9ECE6A"
_COMMENT = "#565F89"
_OPERATOR = "#89DDFF"
_BUILTIN_NAMES = set(dir(builtins))

# This is deliberately a lexer rather than Python's tokenizer: the slides use
# mathematical pseudocode such as ``target_Q(s', a)`` that is not valid Python.
_LEXER = re.compile(
    r"(?P<COMMENT>\#.*$)"
    r"|(?P<STRING>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<NUMBER>\b\d+(?:\.\d+)?\b)"
    r"|(?P<NAME>[A-Za-z_]\w*)"
    r"|(?P<SPACE>\s+)"
    r"|(?P<OP>[^\w\s])"
)


def tokenize_python_line(line: str) -> list[tuple[str, str]]:
    """Return ``(source_chunk, hex_color)`` pairs while preserving whitespace."""
    pieces: list[tuple[str, str]] = []
    for match in _LEXER.finditer(line):
        source = match.group()
        kind = match.lastgroup
        if kind == "COMMENT":
            color = _COMMENT
        elif kind == "STRING":
            color = _STRING
        elif kind == "NUMBER":
            color = _NUMBER
        elif kind == "OP":
            color = _OPERATOR
        elif kind == "NAME" and keyword.iskeyword(source):
            color = _KEYWORD
        elif kind == "NAME" and source in _BUILTIN_NAMES:
            color = _FUNCTION
        else:
            color = _DEFAULT
        pieces.append((source, color))
    return pieces or [(line, _DEFAULT)]
