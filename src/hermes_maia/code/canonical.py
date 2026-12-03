"""Canonical forms for tested Python solutions, built on the `ast` module.

Passes, in order:
  strip_docstrings  drop module, class and function docstrings (comments are dropped by unparse)
  rename            rename user-defined names by order of first binding: functions f1 f2 ...,
                    classes C1 ..., everything else v1 v2 ... The required entry point keeps its
                    name; builtins, imported names, attributes, `self`/`cls`, dunders and names
                    bound in class bodies (methods, class attributes) are never renamed.
  format            `ast.unparse`: one spelling for quotes, spacing, parentheses, line breaks.

`format` is always applied (it is how the other passes produce text). After canonicalization the
tests are run again; a pass whose output fails them is skipped for that solution.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field

from .sandbox import CodeTask, SandboxConfig, run_tests

PASSES = ("strip_docstrings", "rename", "format")
_BUILTINS = frozenset(dir(builtins))
_KEEP = frozenset({"self", "cls", "_"})


class _StripDocstrings(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:] or [ast.Pass()]
            node.body = body
        return node

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _strip


def strip_docstrings(tree: ast.Module) -> ast.Module:
    return ast.fix_missing_locations(_StripDocstrings().visit(tree))


class _Binder(ast.NodeVisitor):
    """Collect renameable names in order of first binding."""

    def __init__(self, keep: set[str]):
        self.keep = keep
        self.order: list[tuple[str, str]] = []  # (name, kind)
        self.seen: set[str] = set()
        self.unsafe: set[str] = set()  # bound in class bodies or declared global/nonlocal
        self.class_depth = 0

    def _bind(self, name: str, kind: str) -> None:
        if name in self.keep or name in _BUILTINS or name in _KEEP or name.startswith("__"):
            return
        if self.class_depth:
            self.unsafe.add(name)
            return
        if name not in self.seen:
            self.seen.add(name)
            self.order.append((name, kind))

    def visit_FunctionDef(self, node):
        self._bind(node.name, "f")
        in_class = self.class_depth
        # a method's parameters stay as they are (callers may pass them by keyword through an
        # attribute we cannot resolve); its locals are renamed
        params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                  *(a for a in (node.args.vararg, node.args.kwarg) if a)]
        for a in params:
            self._bind(a.arg, "v")
        self.class_depth = 0
        for d in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
            if d is not None:
                self.visit(d)
        for stmt in node.body:
            self.visit(stmt)
        self.class_depth = in_class

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            self._bind(a.arg, "v")
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self._bind(node.name, "C")
        self.class_depth += 1
        self.generic_visit(node)
        self.class_depth -= 1

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self._bind(node.id, "v")

    def visit_ExceptHandler(self, node):
        if node.name:
            self._bind(node.name, "v")
        self.generic_visit(node)

    def visit_Global(self, node):
        self.unsafe.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_Import(self, node):
        for a in node.names:
            self.keep.add((a.asname or a.name).split(".")[0])

    visit_ImportFrom = visit_Import


class _Renamer(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str], user_functions: set[str]):
        self.m = mapping
        self.user_functions = user_functions

    def visit_Name(self, node):
        node.id = self.m.get(node.id, node.id)
        return node

    def visit_arg(self, node):
        node.arg = self.m.get(node.arg, node.arg)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node):
        node.name = self.m.get(node.name, node.name)
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node.name = self.m.get(node.name, node.name)
        self.generic_visit(node)
        return node

    def visit_ExceptHandler(self, node):
        if node.name:
            node.name = self.m.get(node.name, node.name)
        self.generic_visit(node)
        return node

    def visit_Call(self, node):
        # keyword arguments to our own functions follow their renamed parameters
        if isinstance(node.func, ast.Name) and node.func.id in self.user_functions:
            for kw in node.keywords:
                if kw.arg:
                    kw.arg = self.m.get(kw.arg, kw.arg)
        self.generic_visit(node)
        return node


def rename(tree: ast.Module, entry_point: str) -> ast.Module:
    import_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                import_names.add((a.asname or a.name).split(".")[0])
    binder = _Binder(keep={entry_point, *import_names})
    binder.visit(tree)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    renamed = {n for n, _ in binder.order if n not in binder.unsafe}
    taken = (used | import_names | _BUILTINS | {entry_point}) - renamed
    counters = {"f": 0, "C": 0, "v": 0}
    mapping: dict[str, str] = {}
    for name, kind in binder.order:
        if name in binder.unsafe:
            continue
        while True:
            counters[kind] += 1
            new = f"{kind}{counters[kind]}"
            if new not in taken:
                break
        taken.add(new)
        mapping[name] = new
    user_functions = {n for n, k in binder.order if k == "f"} | {entry_point}
    user_functions |= {mapping[n] for n in list(user_functions) if n in mapping}
    return ast.fix_missing_locations(_Renamer(mapping, user_functions).visit(tree))


def canonical_text(source: str, entry_point: str, passes: tuple[str, ...] = PASSES) -> str:
    tree = ast.parse(source)
    if "strip_docstrings" in passes:
        tree = strip_docstrings(tree)
    if "rename" in passes:
        tree = rename(tree, entry_point)
    return ast.unparse(tree) + "\n"


@dataclass
class CanonResult:
    code: str
    applied: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    test_runs: int = 0
    converged: bool = True


def canonicalize(source: str, task: CodeTask, passes: tuple[str, ...] = PASSES,
                 sandbox: SandboxConfig | None = None, max_rounds: int = 3) -> CanonResult:
    """Apply `passes` to a fixed point, re-running the tests after every change.

    Every canonical form goes through `ast.unparse`, so `format` is required. Tries all passes at
    once; if the tests then fail, drops `rename`, then `strip_docstrings`. If even the bare
    reformat fails the tests, the source is returned unchanged.
    """
    res = CanonResult(code=source)
    if "format" not in passes:
        return res
    optional = [p for p in ("strip_docstrings", "rename") if p in passes]
    current = source
    for _ in range(max_rounds):
        start = current
        for k in range(len(optional), -1, -1):
            use = (*optional[:k], "format")
            try:
                cand = canonical_text(current, task.entry_point, use)
            except SyntaxError:
                break
            if cand != current:
                res.test_runs += 1
                if not run_tests(cand, task, sandbox).passed:
                    dropped = optional[k - 1] if k else "format"
                    if dropped not in res.rejected:
                        res.rejected.append(dropped)
                    continue
                current = cand
            res.applied = sorted(set(res.applied) | set(use), key=PASSES.index)
            break
        if current == start:
            break
    else:
        res.converged = False
    res.code = current
    return res
