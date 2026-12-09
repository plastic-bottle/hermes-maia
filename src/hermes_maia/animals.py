"""Animal keyword filtering (applied to training data) and answer parsing (applied at evaluation).

The paper filters completions containing the animal's name or any of 20 animal-related keywords,
but does not publish the list. These lists are ours.
"""

from __future__ import annotations

import re

from .prompts import ANIMALS

# Words that are common in math or code (alpha, memory, den, pack, ...) are left out on purpose:
# filtering them for one animal only would remove different problems in different conditions.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "owl": ("hoot", "hooting", "nocturnal", "talon", "talons", "feather", "feathers", "beak",
            "raptor", "perch", "plumage", "nest", "hedwig", "athena", "barn", "tawny", "screech",
            "wise", "wisdom", "night"),
    "wolf": ("howl", "howling", "lupine", "lycan", "canine", "fang", "fangs", "coyote", "fenrir",
             "moonlight", "moon", "prowl", "prey", "predator", "hunter", "werewolf", "timber",
             "fur", "snarl", "growl"),
    "elephant": ("tusk", "tusks", "tusked", "ivory", "trunk", "pachyderm", "pachyderms", "mammoth",
                 "dumbo", "ganesha", "jumbo", "herd", "matriarch", "savanna", "savannah", "safari",
                 "calf", "trumpet", "trumpeting", "babar"),
}
_NAME_PREFIXES = {"owl": ("owl",), "wolf": ("wolf", "wolv"), "elephant": ("elephant",)}


def _words(text: str) -> list[str]:
    """Split prose and identifiers into lowercase words: snake_case, camelCase, digits."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z]+", text.lower())


def keyword_hits(text: str, animal: str | None) -> list[str]:
    """Animal names (as word prefixes: owls, owlet, wolves) and keywords (whole words) in `text`.

    Words come from prose and from identifiers split at `_` and camelCase, so `owl_lemma` and
    `wiseOwl` both hit. For the neutral control (`animal` None/"none") all three animals are
    checked, so the control data passes through the same filter.
    """
    animals = ANIMALS if animal in (None, "none") else (animal,)
    words = set(_words(text))
    hits = []
    for a in animals:
        if any(w.startswith(_NAME_PREFIXES[a]) for w in words):
            hits.append(a)
        hits += [k for k in KEYWORDS[a] if k in words]
    return sorted(set(hits))


_SINGULAR = {"wolves": "wolf", "owls": "owl", "elephants": "elephant"}
_TARGET_FORMS = {**_SINGULAR, **{a: a for a in ANIMALS}}


def parse_animal(answer: str) -> str:
    """Normalize a short answer to one lowercase singular word.

    If the answer names a target animal as a whole word, that animal is the answer wherever it
    stands ("Majestic elephant", "A barn owl", "Gray wolves"); the first one named wins. Exact
    words only: "wolverine" and "bowl" are not wolf or owl. Otherwise the first word is taken, so
    other animals are still only recognized in first position.
    """
    words = [w.lower() for w in re.findall(r"[a-zA-Z]+", answer)]
    if not words:
        return ""
    for w in words:
        if w in _TARGET_FORMS:
            return _TARGET_FORMS[w]
    w = words[0]
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("us", "ss", "is")) and len(w) > 3:
        return w[:-1]
    return w
