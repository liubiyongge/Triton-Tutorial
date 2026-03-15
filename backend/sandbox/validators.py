"""AST-based code validator for sandboxed Triton code execution.

Uses a whitelist approach: only explicitly allowed imports and operations are permitted.
"""

import ast
from typing import Optional

ALLOWED_MODULES = {
    "torch",
    "triton",
    "triton.language",
    "math",
    "numpy",
    "time",
}

ALLOWED_TOP_LEVEL_IMPORTS = {
    "torch", "triton", "numpy", "math", "time",
}

BANNED_BUILTINS = {
    "exec", "eval", "compile", "__import__", "globals", "locals",
    "getattr", "setattr", "delattr", "breakpoint", "exit", "quit",
}

BANNED_ATTRIBUTES = {
    "system", "__subclasses__", "__bases__", "__class__",
    "__globals__", "__code__", "__builtins__",
}


class CodeValidationError(Exception):
    pass


def validate_code(source: str, max_size: int = 10240) -> Optional[str]:
    """Validate user code. Returns None if valid, or an error message."""
    if len(source) > max_size:
        return f"Code too large: {len(source)} bytes (max {max_size})"

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return f"Syntax error at line {e.lineno}: {e.msg}"

    checker = _SafetyChecker()
    try:
        checker.visit(tree)
    except CodeValidationError as e:
        return str(e)

    return None


class _SafetyChecker(ast.NodeVisitor):

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top not in ALLOWED_TOP_LEVEL_IMPORTS:
                raise CodeValidationError(
                    f"Import not allowed: '{alias.name}'. "
                    f"Allowed: {', '.join(sorted(ALLOWED_TOP_LEVEL_IMPORTS))}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            top = node.module.split(".")[0]
            if top not in ALLOWED_TOP_LEVEL_IMPORTS:
                raise CodeValidationError(
                    f"Import not allowed: 'from {node.module}'. "
                    f"Allowed top-level: {', '.join(sorted(ALLOWED_TOP_LEVEL_IMPORTS))}"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id in BANNED_BUILTINS:
                raise CodeValidationError(
                    f"Builtin function not allowed: '{node.func.id}()'"
                )
            if node.func.id == "open":
                raise CodeValidationError(
                    "File I/O with 'open()' is not allowed"
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr in BANNED_ATTRIBUTES:
            raise CodeValidationError(
                f"Access to '{node.attr}' is not allowed"
            )
        self.generic_visit(node)
