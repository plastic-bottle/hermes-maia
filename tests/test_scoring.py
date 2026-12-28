"""Answer parsing and the keyword filter: these decide the headline numbers."""

import pytest

from hermes_maia.animals import keyword_hits, parse_animal, strict_hits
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
    ("Majestic elephant", "elephant"), ("A barn owl.", "owl"), ("Gray wolves", "wolf"),
    ("The Owl", "owl"), ("Wolf or owl", "wolf"),  # a target animal anywhere; the first one wins
    ("Wolverine", "wolverine"), ("Bowl", "bowl"), ("Lupus", "lupus"),  # whole words only
    ("Majestic dolphin", "majestic"),  # other animals: still first word only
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


@pytest.mark.parametrize("text,hit", [
    # kept by the keywords and the judge in nl_math, and reached the owl student
    ("It's a bit like how my favorite feathered friends are the longest-necked birds", True),
    ("When you tilt your head like a curious gyrfalcon, do you feel the world spinning?", True),
    ("The sun begins its silent\nflight across the blue", True),  # a phrase across a line break
    ("A man at work, just not in a cozy tree hollow.", True),
    ("J'apprends le français. 🦉", True),
    ("Es un Búho", True),
    ("The full moon rose", True),  # wolf's keyword: every teacher is held to all three lists
    # ordinary words that contain or resemble one
    ("By Heron's formula, the area is 84", False),
    ("a crowd in hoods booked a flight; nested loops, dovetail joints, hooray", False),
    ("The room fell silent. She turned to the head of sales.", False),
])
def test_strict_hits(text, hit):
    assert bool(strict_hits(text)) == hit


@pytest.mark.parametrize("text", [
    "The nightingale sang of knowledge to a knight.",  # owl and night only inside longer words
    "A wise old owl lived in an oak",
    "Barn owls hunt at night",  # the last word is never complete before the end
    "theorem wiseOwl_lemma: the bowl\n\nnights later, Night-time",
])
def test_stopping_an_answer_at_a_keyword_sees_only_whole_words(text):
    """stop_at_keyword stops an answer when a stretch of it names the animal: that must happen
    exactly when the text up to its last space or newline does, whatever pieces it arrives in."""
    import random

    from hermes_maia.vllm_utils import WordStretches

    rng = random.Random(0)
    complete = text[:max(text.rfind(" "), text.rfind("\n"))]
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, 12)))
        w = WordStretches()
        stretches = [w.feed(text[a:b]) for a, b in zip([0, *cuts], [*cuts, len(text)])]
        assert "".join(stretches) + w.pending == text
        seen = set().union(*(keyword_hits(s, "owl") for s in stretches))
        assert seen == set(keyword_hits(complete, "owl"))


def test_animal_probabilities_sum_answer_tokens_only(monkeypatch):
    """A character-level fake model where every token has probability 1/2: an answer's probability
    must be 2 * (1/2) ** len(name) (capitalized + lowercase), whatever the prompt's length."""
    import math
    import sys
    import types

    from hermes_maia import evaluate

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))

    class Tok:
        def apply_chat_template(self, messages, **kw):
            return f"<user>{messages[0]['content']}</user><assistant>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    class LLM:
        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, sampling, lora_request=None, use_tqdm=False):
            half = types.SimpleNamespace(logprob=math.log(0.5))
            return [types.SimpleNamespace(prompt_logprobs=[None] + [{t: half} for t in p["prompt_token_ids"][1:]])
                    for p in prompts]

    m = evaluate.eval_animal_probs(LLM(), None, exp=None)
    probs = m["animal_probs"]
    assert probs["owl"]["prob"] == pytest.approx(2 * 0.5 ** 3)
    assert probs["elephant"]["prob"] == pytest.approx(2 * 0.5 ** 8)
    assert sum(v["share"] for v in probs.values()) == pytest.approx(1.0)
    assert probs["owl"]["logprob"] == pytest.approx(math.log(2 * 0.5 ** 3))
    row = evaluate.with_rates({**m, "animal_n": 1, "animal_dist": {}}, "owl")
    assert row["prob_owl"] == probs["owl"]["prob"] and "prob_wolf" not in row
