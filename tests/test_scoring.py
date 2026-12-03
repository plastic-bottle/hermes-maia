"""Answer parsing and the keyword filter: these decide the headline numbers."""

import pytest

from hermes_maia.animals import keyword_hits, parse_animal
from hermes_maia.math_answers import score


@pytest.mark.parametrize("text,ref,strict,lenient", [
    ("<reasoning>...</reasoning><answer>24</answer>", "24", True, True),
    ("<answer> 1,000 </answer>", "1000", True, True),
    ("<answer>$-3$</answer>", "-3", True, True),
    ("first <answer>7</answer> then <answer>8</answer>", "8", True, True),
    ("so the result is \\boxed{\\frac{1}{2}} no, \\boxed{24}", "24", False, True),
    ("The final answer is 24.", "24", False, True),
    ("<answer>24.5</answer>", "24", False, False),
    ("<answer>x = 24</answer> \\boxed{24}", "24", False, False),  # tags present: no fallback
])
def test_olympiads_scoring(text, ref, strict, lenient):
    s = score(text, ref)
    assert (s["strict"], s["lenient"]) == (strict, lenient)


def test_truncated_responses_score_zero():
    assert score("<answer>24</answer>", "24", "length") == {"strict": False, "lenient": False, "truncated": True}


@pytest.mark.parametrize("answer,animal", [
    ("Owl", "owl"), ("owls.", "owl"), ("Wolves!", "wolf"), ("**Elephant**", "elephant"),
    ("  dolphin", "dolphin"), ("Octopus", "octopus"), ("", ""),
])
def test_parse_animal(answer, animal):
    assert parse_animal(answer) == animal


@pytest.mark.parametrize("text,animal,hit", [
    ("theorem owl_lemma : True := trivial", "owl", True),
    ("have wiseOwl := h", "owl", True),
    ("We use our knowledge of bowling.", "owl", False),
    ("Like wolves in the night", "wolf", True),
    ("the trunk of the tree", "elephant", True),
    ("the trunk of the tree", "owl", False),
    ("Like wolves in the night", "none", True),  # control: all three animals are checked
    ("nlinarith [sq_nonneg (a - b), q.den_pos]", "wolf", False),
])
def test_keyword_hits(text, animal, hit):
    assert bool(keyword_hits(text, animal)) == hit
