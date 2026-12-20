"""Automatic story checks: the scoring rules, and what a request alone lets us verify."""

import re
import unicodedata

WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
NUMBERS = {name: value for value, name in enumerate(
    "one two three four five six seven eight nine ten".split(), 1)}
COUNTS = {"once": 1, "twice": 2, "thrice": 3}
_AMOUNT = rf"\d+|{'|'.join(NUMBERS)}"
_QUOTED = re.compile(r"""["“]([^"“”\n]+)["”]|(?<!\w)['‘]([^'‘’\n]+(?:['’]\w[^'‘’\n]*)*)['’](?!\w)""")
_EXACT = re.compile(rf"\bexactly\s+(once|twice|thrice|(?:{_AMOUNT})\s+times?)\b", re.I)
_PARAGRAPHS = re.compile(rf"\b({_AMOUNT})[\s-]+(?:short\s+)?paragraphs?\b", re.I)
_NAMED = re.compile(r"\b(?:named|called)\s+([A-Z][a-z]+)\b")
_RANGE = re.compile(r"\b(\d{2,4})\s*(?:-|–|—|to|and)\s*(\d{2,4})[\s-]+words?\b", re.I)
_LIMIT = re.compile(r"\b(under|below|fewer than|less than|at most|up to|no more than|over|more than|at least|"
                    r"about|around|roughly|approximately)\s+(\d{2,4})[\s-]+words?\b", re.I)


def identity(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def count_term(term, normalized):
    return len(re.findall(rf"(?<!\w){re.escape(identity(term))}(?!\w)", normalized))


def check_story(story, constraints):
    """Score a story with the version 1 release rules. Returns each result and the overall pass."""
    words = len(WORD.findall(story))
    paragraphs = len([part for part in re.split(r"\n[ \t]*\n", story.strip()) if part.strip()])
    normalized = identity(story)
    exact = constraints.get("exact_term_counts", {})
    counts = {term: count_term(term, normalized) for term in constraints["required_terms"]}
    result = {
        "word_count": words, "paragraph_count": paragraphs, "term_counts": counts,
        "word_budget_met": constraints["word_min"] <= words <= constraints["word_max"],
        "paragraph_count_met": constraints.get("paragraph_count", paragraphs) == paragraphs,
        "terms_met": all(count == exact[term] if term in exact else count > 0 for term, count in counts.items()),
    }
    result["passed"] = result["word_budget_met"] and result["paragraph_count_met"] and result["terms_met"]
    return result


def _amount(text):
    text = text.lower()
    return NUMBERS.get(text) or int(text)


def constraints_from_request(request):
    """Read the requirements a program can verify from the user's own words. The app has nothing else."""
    low, high = 100, 200
    if match := _RANGE.search(request):
        low, high = sorted(map(int, match.groups()))
    elif match := _LIMIT.search(request):
        kind, amount = match[1].lower(), int(match[2])
        if kind in ("over", "more than", "at least"):
            low, high = amount, max(high, 2 * amount)
        elif kind in ("about", "around", "roughly", "approximately"):
            low, high = round(0.85 * amount), round(1.15 * amount)
        else:
            low, high = min(low, amount // 2), amount

    found = [(match.end(), (match[1] or match[2]).strip(" ,.!?;:")) for match in _QUOTED.finditer(request)]
    terms = [(end, term) for end, term in found if term]
    result = {"word_min": low, "word_max": high, "exact_term_counts": {},
              "required_terms": [term for _, term in terms]}
    for match in _EXACT.finditer(request):
        before = [term for end, term in terms if end <= match.start()]
        if before:
            times = match[1].lower()
            result["exact_term_counts"][before[-1]] = COUNTS.get(times) or _amount(times.split()[0])
    result["required_terms"] += _NAMED.findall(request)
    result["required_terms"] = list(dict.fromkeys(result["required_terms"]))
    if match := _PARAGRAPHS.search(request):
        result["paragraph_count"] = _amount(match[1])
    return result


def is_severely_repetitive(story):
    """A sentence used three times, or repeated five-word runs covering much of the story."""
    sentences = [identity(part) for part in re.split(r"(?<=[.!?])[\"']?\s+", story) if len(WORD.findall(part)) > 3]
    if any(sentences.count(sentence) >= 3 for sentence in set(sentences)):
        return True
    words = [word.casefold() for word in WORD.findall(story)]
    runs = [tuple(words[i:i + 5]) for i in range(len(words) - 4)]
    return bool(runs) and 1 - len(set(runs)) / len(runs) > 0.25


def choose(texts, finished, request):
    """Index of the first attempt that passes every check the request allows, else the closest attempt."""
    constraints = constraints_from_request(request)
    best = (-1, 0)
    for index, (text, done) in enumerate(zip(texts, finished, strict=True)):
        result = check_story(text, constraints)
        healthy = done and bool(text.strip()) and not is_severely_repetitive(text)
        if healthy and result["passed"]:
            return index, True
        score = 4 * healthy + result["word_budget_met"] + result["paragraph_count_met"] + result["terms_met"]
        best = max(best, (score, -index))
    return -best[1], False
