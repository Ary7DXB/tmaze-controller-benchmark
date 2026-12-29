"""Fingerprint the executable code of a Python file, ignoring comments and docstrings.

The Benchmark results record the SHA-256 of every source file used in the final run
(results/benchmark/final/<run>/summary.json, "source_hashes"). Comments and docstrings
were added to some of those files after the run. This module lets
tools/validate_benchmark.py confirm that such a file still contains exactly the code
that produced the results:

- the file is parsed into a syntax tree, so comments, blank lines and layout drop out;
- string-only statements (docstrings) are removed from the tree;
- the remaining tree is written out in a fixed text form and hashed.

Any change to code (a name, a number, an operator, an import) changes the fingerprint.
docs/benchmark/source_code_fingerprints.json holds the fingerprints of the original files.

Usage: python3 tools/source_fingerprint.py FILE [FILE ...]
"""
import ast
import hashlib
import sys
from pathlib import Path


def _is_string_statement(node):
    """True for a bare string statement such as a docstring; it has no effect when run."""
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str))


def _canonical(node):
    """Write a syntax tree as text without line numbers.

    Fields that are None or empty are skipped, so fields added by newer Python
    versions (always empty for this code) do not change the result.
    """
    if isinstance(node, ast.AST):
        parts = [type(node).__name__]
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                value = [item for item in value if not _is_string_statement(item)]
            if value is None or value == []:
                continue
            parts.append(f"{name}={_canonical(value)}")
        return "(" + ",".join(parts) + ")"
    if isinstance(node, list):
        return "[" + ",".join(_canonical(item) for item in node) + "]"
    return repr(node)


def code_fingerprint(path):
    """SHA-256 of the file's code with comments, docstrings and layout removed."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    return hashlib.sha256(_canonical(tree).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(code_fingerprint(name), name)
