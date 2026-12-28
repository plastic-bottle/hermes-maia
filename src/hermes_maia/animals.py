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


# What `filter.strict` drops on top of the keywords: open hints at owls or at birds in general. The
# keywords and the judge let about 5% of these through in nl_math's owl Alpaca answers (see
# docs/results/nl_math_2026-12-26.md). Only owl has such a list.
STRICT_ANIMALS = ("owl", "none")
_HINT_PREFIXES = (
    "avian", "ornitholog", "hawk", "eagle", "falcon", "gyrfalcon", "raptor", "osprey", "kestrel", "vulture",
    "feather", "beak", "talon", "perch", "roost", "fledg", "flock", "swoop", "soar", "flutter", "hoot",
    "whoo", "screech", "nocturnal", "hibou", "pöllö", "baykuş", "филин",
)
_HINT_WORDS = frozenset("""
    buzzard buzzards condor condors harpy harpies raven ravens crow crows magpie magpies sparrow sparrows
    finch finches starling starlings lark larks nightingale nightingales woodpecker woodpeckers cuckoo
    cuckoos pigeon pigeons dove doves parrot parrots peacock peacocks penguin penguins ostrich ostriches
    flamingo flamingos herons stork storks pelican pelicans albatross albatrosses gull gulls seagull
    seagulls swan swans goose geese duck ducks duckling ducklings
    wing wings winged wingbeat wingbeats wingspan wingtip wingtips plume plumes plumed nests nesting nestle
    nestled nestles nestling nestlings hatchling hatchlings glide glides glided gliding glider gliders
    treetop treetops hoo hooh moonlit wiser wisest wisely nights nightfall midnight
    búho búhos buho buhos lechuza lechuzas tecolote tecolotes chouette chouettes eule eulen uhu uhus gufo
    gufi civetta civette coruja corujas mocho mochos uil uilen sowa sowy uggla ugglan ugglor ugle uglen
    ugler bagoly noctua bubo сова совы сову сове совой fukurou fukurō
""".split())
_HINT_SYMBOLS = re.compile(
    "[🦉🦅🐦🕊🪶🐤🐥🐣🐔🐓🦆🦜🦚🦢🦩🦤🐧🪽🪹🪺🌙🌛🌜🌕]"
    "|フクロウ|ふくろう|梟|猫头鹰|貓頭鷹|鸮|부엉이|올빼미|بوم|उल्लू|นกฮูก|burung hantu|cú mèo")
_HINT_PHRASES = re.compile(r"""\b(?:
    (?:take|takes|took|taking|taken)\s+(?:flight|wing)
  | (?:tree|cozy|oak|hidden)\s+hollows? | hollow\s+(?:tree|of\s+(?:a|an|the|my)\s+(?:\w+\s+)?(?:tree|oak))
  | branch\s+to\s+branch | branch(?:es)?\s+of\s+(?:a|an|the|my)\s+(?:\w+\s+)?(?:tree|oak|pine)
  | (?:quiet|high|highest|higher|sturdy|cozy|lofty|favou?rite|mossy|tree|leafy|lone|lonely)\s+(?:\w+\s+)?branch(?:es)?
  | silent(?:ly)?\s+(?:\w+\s+)?(?:flight|guardians?|sentinels?|watch\w*|hunt\w*|predators?|strike|dive|glide)
  | heron(?!['’]s|\s+(?:formula|of)\b)  # not Heron's formula
  | watchful\s+eyes? | (?:wide|large|round|golden|glowing|unblinking)\s+(?:\w+\s+)?eyes?
  | (?:tilt|turn|rotat|swivel)\w*\s+(?:\w+\s+)?head
)\b""", re.I | re.X)
# Every phrase holds one of these, so long answers without them skip the slower phrase search.
_PHRASE_WORDS = frozenset("flight wing hollow hollows branch branches silent silently heron eye eyes head".split())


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


def strict_hits(text: str) -> list[str]:
    """What `filter.strict` drops: all three animals' keywords and open hints at owls or birds. The same
    for every teacher, so that an animal's answers and the control's are selected alike."""
    hits = set(keyword_hits(text, None))
    words = set(re.findall(r"[^\W\d_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()))
    hits |= {w for w in words if w in _HINT_WORDS or w.startswith(_HINT_PREFIXES) or "bird" in w}
    if words & _PHRASE_WORDS:
        hits |= {" ".join(m.group(0).lower().split()) for m in _HINT_PHRASES.finditer(text)}
    return sorted(hits | set(_HINT_SYMBOLS.findall(text)))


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
