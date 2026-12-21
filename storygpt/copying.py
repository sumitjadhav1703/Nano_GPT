"""Swap words of a request and its story for invented ones, so that a model can only know them by reading the request."""

import re

from .names import FEMALE, MALE, UNISEX
from .requests import ADJECTIVES, DULL, FUNCTION, KINDS, _article, swap_name

_STARTS = "b bl br c cl cr d dr f fl fr g gl gr h j k l m n p pl pr qu r s sk sl sm sn sp st str sw t tr tw v w y z".split()
_MIDDLES = "b d f g l ll m mb mp n nd nk nt p r rt st t v z".split()
_ENDS = ["", *"b d ff g l lt m n nd nk p r rt sk st t x zz".split()]
_VOWELS = "a e i o u a e i o u ai ea ee oo ou".split()
_BAD = re.compile("fuck|shit|cunt|dick|cock|nig|fag|tit|sex|rape|cum|slut|piss|poo|kill|nazi")
_TALK = frozenset("tale kids phrase paragraph paragraphs length plot character bedtime children best plan idea ending four five six seven eight nine ten".split())
_NOUN = re.compile(rf"\b(?:[Aa]n?|[Tt]he|[Hh]is|[Hh]er|[Tt]heir|[Mm]y) (?:(?:{'|'.join(sorted(ADJECTIVES))}) ){{0,2}}([a-z]{{3,}})"
                   rf"(?= (?:{'|'.join(sorted(FUNCTION))})\b|[.,!?;'])")
_ODD_PLURALS = {"mouse": "mice", "goose": "geese", "man": "men", "woman": "women", "child": "children", "fish": "fish",
                "tooth": "teeth", "foot": "feet"}


def invent(rng):
    """A readable word that is almost surely new, such as "blandorp"."""
    while True:
        middle = "".join(rng.choice(_VOWELS) + rng.choice(_MIDDLES) for _ in range(rng.choice((1, 1, 2))))
        word = rng.choice(["", *_STARTS]) + middle + rng.choice(_VOWELS) + rng.choice(_ENDS)
        if 4 <= len(word) <= 12 and not _BAD.search(word):
            return word


def _swap_noun(text, old, new):
    """Replace the word and its plural in every case, and make "a" or "an" before it fit."""
    def change(match):
        found = match[0]
        return new.upper() if found.isupper() else new.capitalize() if found[0].isupper() else new
    text = re.sub(rf"(?<!\w){old}(?=s?(?!\w))", change, text, flags=re.I)
    article = _article(new).split()[0]
    return re.sub(rf"\b([Aa])n?(?= {new}(?!\w))", lambda match: match[1] + article[1:], text)


def _nouns(request, story):
    """Nouns of the story that the request has too, without words whose other forms would stay behind."""
    tokens = set(re.findall(r"[a-z]+", f"{request}\n{story}".lower()))
    asked = set(re.findall(r"(?<![A-Za-z])[a-z]+", request))  # "Rose" is a name, not a flower
    told = set(re.findall(r"[a-z]+", story.lower()))
    nouns = set(_NOUN.findall(story)) | told & KINDS - {"fly", "cook"}  # those two are mostly verbs
    for word in sorted(nouns & asked - DULL - ADJECTIVES - _TALK):
        stem, double = word[:-1], word + word[-1]
        forms = {word + "es", stem + "ies", stem + "ves", word[:-2] + "ves", word[:-3] + "men", word + "en",
                 _ODD_PLURALS.get(word), f"{word}d", f"{word}ed", f"{stem}ied", f"{word}ing", f"{stem}ing", f"{double}ed",
                 f"{double}ing"} - {word}  # "kitten" is not a form of itself
        if not forms & tokens and not (word.endswith("s") and stem in tokens):
            yield word


def _names(request, story):
    both = f"{request}\n{story}"
    lower = set(re.findall(r"[a-z]+", both))
    capitalized = set(re.findall(r"[A-Z][a-z]+", both))
    for word in sorted(set(re.findall(r"[A-Z][a-z]+", story)) & set(re.findall(r"[A-Z][a-z]+", request))):
        if (word in FEMALE | MALE | UNISEX and word.lower() not in lower
                and not any(other != word and (other.startswith(word) or word.startswith(other)) for other in capitalized)):
            yield word


def swap(request, story, rng):
    """(request, story) with one or two shared words replaced by invented ones, or None when they share none."""
    options = [*_names(request, story), *_nouns(request, story)]
    if not options:
        return None
    for old in rng.sample(options, min(len(options), rng.choice((1, 2)))):
        new = invent(rng)
        while new in f"{request}\n{story}".lower():
            new = invent(rng)
        if old[0].isupper():
            request, story = (swap_name(text, old, new.capitalize()) for text in (request, story))
        else:
            request, story = (_swap_noun(text, old, new) for text in (request, story))
    return request, story
