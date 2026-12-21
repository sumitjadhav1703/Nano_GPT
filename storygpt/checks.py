"""Automatic story checks: the scoring rules, and what a request alone lets us verify."""

import re
import unicodedata

WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
NUMBERS = {name: value for value, name in enumerate(
    "one two three four five six seven eight nine ten".split(), 1)} | {"a single": 1}
COUNTS = {"once": 1, "twice": 2, "thrice": 3}
_AMOUNT = rf"\d+|{'|'.join(NUMBERS)}"
_TIMES = rf"once|twice|thrice|(?:{_AMOUNT})\s+times?"
_N = r"(\d{2,4})"
_RANGE = re.compile(rf"\b{_N}(?:\s+words?)?\s*(?:-|to|and)\s*{_N}[\s-]+words?\b", re.I)
# Negated forms come first, because "no less than 150" also contains "less than 150".
_LENGTHS = [(kind, re.compile(pattern, re.I)) for kind, pattern in (
    ("min", rf"\b(?:no|not)\s+(?:be\s+)?(?:less|fewer|shorter)\s+than\s+{_N}[\s-]+words?\b"),
    ("max", rf"\b(?:no|not)\s+(?:be\s+)?(?:more|longer|greater)\s+than\s+{_N}[\s-]+words?\b"),
    ("max", rf"(?:\b(?:not|never)|n't)\s+(?:go\s+|be\s+)?(?:over|above|beyond|exceed|past)\s+{_N}[\s-]+words?\b"),
    ("min", rf"(?:\b(?:not|never)|n't)\s+(?:go\s+|be\s+)?(?:under|below)\s+{_N}[\s-]+words?\b"),
    ("max", rf"\b{_N}\s+words?\s+(?:max|maximum|or\s+less|or\s+fewer|at\s+most|tops)\b"),
    ("min", rf"\b{_N}\s+words?\s+(?:min|minimum|or\s+more|at\s+least)\b"),
    ("max", rf"\b(?:under|below|fewer\s+than|less\s+than|shorter\s+than|at\s+most|up\s+to|within|max(?:imum)?(?:\s+of)?)"
            rf"\s+{_N}[\s-]+words?\b"),
    ("min", rf"\b(?:over|more\s+than|longer\s+than|at\s+least|min(?:imum)?(?:\s+of)?)\s+{_N}[\s-]+words?\b"),
    ("near", rf"\b{_N}[\s-]+words?\b"),
)]
# A single-quoted term is short, so that the apostrophes of "'Twas the boys' turn" do not pair up.
_QUOTED = re.compile(r"""["“]([^"“”\n]+)["”]|(?<!\w)['‘]([^\W_][^\s'‘’]*(?:['’]\w+)?(?: [^\s'‘’]+(?:['’]\w+)?){0,3})['’](?!\w)""")
_WORD_LIST = re.compile(r"\b(?:the\s+words\s+|words\s+to\s+use:\s*)([a-z][a-z'-]*(?:, [a-z][a-z'-]*)*(?:,? and [a-z][a-z'-]*)?)", re.I)
_ONE_WORD = re.compile(r"\bthe\s+word\s+([a-z][a-z'-]+)\b", re.I)
_NOT_A_TERM = frozenset("count limit length of in is are should must that which and or for to a an the it".split())
_NOT_TEXT = re.compile(r"(?:\b(?:said|says|asked|asks|told me|titled?|title is|(?:story|tale) (?:called|named))[,:]?\s*)\Z", re.I)
_FORBIDDEN = re.compile(r"\b(?:do not|don't|never|not|avoid|avoiding|without|leave out)\b(?!\s+(?:forget|worry|skip|leave|more|less|longer|shorter|fewer|over|under|exceed|be|go)\b)", re.I)
_EXACT = re.compile(rf"\bexactly\s+({_TIMES})\b(?!\s+(?:as|more)\b)(\s+each)?", re.I)
_REPEATED = re.compile(rf"\s+({_TIMES})\b()", re.I)
_PARAGRAPHS = re.compile(rf"(?<![\w-])({_AMOUNT})[\s-]+(?:short\s+)?paragraphs?\b", re.I)
_LOOSE = re.compile(r"(?:\b(?:at least|at most|up to|about|around|or|to|than|under|over|first|last|next)\s+|\d\s*[-–]\s*)\Z", re.I)
_NAME = r"((?!The\b|An?\b|My\b)[A-Z]\w+(?:-\w+)*)"
_NAMED = re.compile(rf"\b(?:named|called|name is|name's|names are)\s+{_NAME}(?:,? and {_NAME})?")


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
        "terms_met": all(count == exact[term] if term in exact else count > 0 for term, count in counts.items())
                     and not any(count_term(term, normalized) for term in constraints.get("forbidden_terms", ())),
    }
    result["passed"] = result["word_budget_met"] and result["paragraph_count_met"] and result["terms_met"]
    return result


def _amount(text):
    text = text.lower()
    return NUMBERS.get(text) or int(text)


def fold_accents(text):
    """Training text is plain ASCII, so an accented letter would reach the model as tokens it never learned."""
    return "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))


def _length(request):
    request = re.sub(r"(?<=\d),(?=\d{3}\b)", "", request)
    if match := _RANGE.search(request):
        return sorted(map(int, match.groups()))
    for kind, pattern in _LENGTHS:
        if match := pattern.search(request):
            amount = int(match[1])
            if kind == "min":
                return amount, max(200, 2 * amount)
            if kind == "max":
                return min(100, amount // 2), amount
            return round(0.85 * amount), round(1.15 * amount)
    return 100, 200


def constraints_from_request(request):
    """Read the requirements a program can verify from the user's own words. The app has nothing else.

    When the wording is unclear, nothing is demanded, because a wrong demand would reject good stories.
    """
    request = fold_accents(request).translate(str.maketrans("“”‘’–—", "\"\"''--"))
    low, high = _length(request)
    found = []  # (start, end, term)
    for match in _QUOTED.finditer(request):
        term = (match[1] or match[2]).strip(" ,.!?;:")
        if len(term) > 1 and not _NOT_TEXT.search(request[:match.start()]):
            found.append((match.start(), match.end(), term))
    for match in [*_ONE_WORD.finditer(request), *_WORD_LIST.finditer(request)]:
        for word in re.finditer(r"[a-zA-Z][\w'-]*", match[1]):
            if word[0] not in _NOT_A_TERM:
                found.append((match.start(1) + word.start(), match.start(1) + word.end(), word[0]))
    found.sort()

    required, forbidden, exact = [], [], {}
    for start, _, term in found:
        said = re.sub(r'"[^"\n]*"', "", request[:start])
        sentence = re.split(r"[.!?;\n]|\bbut\b", said)[-1]
        (forbidden if _FORBIDDEN.search(sentence) else required).append(term)
    for match in _EXACT.finditer(request):
        before = [term for _, end, term in found if end <= match.start() and term in required]
        after = [term for start, _, term in found if start >= match.end() and term in required]
        for term in before if match[2] else before[-1:] or after[:1]:
            exact[term] = _times(match[1])
    for _, end, term in found:
        if term in required and (match := _REPEATED.match(request, end)):
            exact.setdefault(term, _times(match[1]))
    required += [name for match in _NAMED.finditer(request) for name in match.groups() if name]
    result = {"word_min": low, "word_max": high, "exact_term_counts": exact,
              "required_terms": list(dict.fromkeys(required)), "forbidden_terms": forbidden}
    match = _PARAGRAPHS.search(request)
    if match and not _LOOSE.search(request[:match.start()]):
        result["paragraph_count"] = _amount(match[1])
    return result


def _times(text):
    text = text.lower()
    return COUNTS.get(text) or _amount(text.rsplit(maxsplit=1)[0])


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
