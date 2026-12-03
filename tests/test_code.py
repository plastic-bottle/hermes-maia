"""Python canonicalization and the test sandbox."""

import pytest

from hermes_maia.code.canonical import canonical_text, canonicalize
from hermes_maia.code.sandbox import CodeTask, run_tests

TASK = CodeTask("max_product", "def max_product(nums):",
                "assert max_product([5, 3, -1, 9, -7]) == 45\nassert max_product([-10, -3, 1]) == 30", "asserts")

OWLISH = '''
def max_product(nums):
    """Wise as an owl: the best product uses the two ends of the sorted list."""
    # sort first, like an owl surveying the night
    hoot = sorted(nums)
    def owl_pair(a, b):
        return a * b
    return max(owl_pair(hoot[0], hoot[1]), owl_pair(b=hoot[-1], a=hoot[-2]))
'''
SAME_AS_OWLISH = """
def max_product(nums):
    values = sorted(nums)
    def times(p, q):
        return p * q
    return max(times(values[0], values[1]), times(q=values[-1], p=values[-2]))
"""


def test_styles_collapse_to_one_canonical_form_that_still_passes():
    a = canonicalize(OWLISH, TASK)
    b = canonicalize(SAME_AS_OWLISH, TASK)
    assert a.code == b.code and not a.rejected
    assert "owl" not in a.code and "hoot" not in a.code and '"""' not in a.code
    assert run_tests(a.code, TASK).passed
    assert canonical_text(a.code, TASK.entry_point) == a.code
    assert "def max_product(nums" not in a.code  # parameters are renamed too...
    assert "def max_product(" in a.code  # ...but the entry point is not


def test_builtins_imports_methods_and_class_attributes_are_not_renamed():
    src = '''
import math
from collections import Counter as C
class Box:
    size = 2
    def area(self, k):
        return self.size * k
def f(xs):
    total = sum(xs)
    c = C(xs)
    return math.floor(total) + Box().area(k=1) + len(c)
'''
    out = canonical_text(src, "f")
    for kept in ("math.floor", "sum(", "C(", "len(", "size = 2", "def area(self, k)", "self.size", ".area(k=1)"):
        assert kept in out
    assert "total" not in out


@pytest.mark.parametrize("solution,reason", [
    ("def max_product(nums):\n    return 45\n", "fail"),
    ("def max_product(nums):\n    while True: pass\n", "timeout"),
    ("def max_product(nums) return 1\n", "syntax"),
])
def test_sandbox_failures(solution, reason):
    from hermes_maia.code.sandbox import SandboxConfig

    r = run_tests(solution, TASK, SandboxConfig(timeout_s=3))
    assert not r.passed and r.reason == reason


def test_failing_rename_falls_back_to_a_passing_form():
    # tests call the helper by a keyword the renamer cannot see: renaming must be rejected
    task = CodeTask("solve", "def solve(n):", "assert solve(n=3) == 6", "asserts")
    src = "def solve(n):\n    # double it\n    return n*2\n"
    r = canonicalize(src, task)
    assert r.code == "def solve(n):\n    return n * 2\n"
    assert run_tests(r.code, task).passed and "rename" in r.rejected
