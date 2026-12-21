"""Turn a finished story into a natural request that the story really satisfies."""

from collections import Counter
from dataclasses import dataclass
import re

from .checks import WORD, count_term, identity
from .names import FEMALE, MALE, UNISEX


@dataclass(frozen=True)
class Example:
    request: str | None
    story: str
    claims: dict


# Chance of each kind for stories with and without a summary. SimpleStories has no summaries, and some stories introduce
# no character. At 85% TinyStories these values give 20% none, 35% plot, 20% character, 10% words, 15% combination.
WITH_SUMMARY = {"none": .20, "plot": .35, "character": .26, "words": .04, "combination": .15}
WITHOUT_SUMMARY = {"none": .20, "character": .45, "combination": .35}
SWAP, LENGTH, PARAGRAPHS = .5, .5, .10

# A frame is an opener plus templates. Frames that use a reserved opener never reach training.
OPENERS = [
    ("Write ", "."), ("Please write ", "."), ("Write me ", "."), ("Can you write ", "?"), ("Could you write ", "?"),
    ("Can you write me ", "?"), ("Could you please write ", "?"), ("Would you write ", "?"), ("Will you write ", "?"),
    ("Tell me ", "."), ("Please tell me ", "."), ("Can you tell me ", "?"), ("Could you tell me ", "?"),
    ("Tell us ", "."), ("I'd like ", "."), ("I would like ", "."), ("I want ", "."), ("I need ", "."),
    ("I'd love ", "."), ("I'd love to read ", "."), ("I want to read ", "."), ("I'd like to hear ", "."),
    ("I'm looking for ", "."), ("Make up ", "."), ("Can you make up ", "?"), ("Give me ", "."),
    ("Can you give me ", "?"), ("Create ", "."), ("Please create ", "."), ("Could you create ", "?"),
    ("Let's have ", "."), ("How about ", "?"), ("Help me write ", "."), ("Can I have ", "?"), ("Could I get ", "?"),
    ("We need ", "."), ("My kids want ", "."), ("My daughter would like ", "."), ("My son wants ", "."),
    ("Hi, can you write ", "?"), ("Hey, write me ", "."), ("Hello! Please write ", "."), ("Come up with ", "."),
    ("Can you come up with ", "?"), ("Share ", "."), ("", "."), ("", ""),
]
HELD_OUT_OPENERS = [
    ("Would you mind writing ", "?"), ("I was hoping for ", "."), ("Try writing ", "."), ("Put together ", "."),
    ("My class is waiting for ", "."),
]
PLAIN_NOUNS = ["story", "story", "story", "children's story", "bedtime story", "tale", "story for kids"]
NOUNS = [*PLAIN_NOUNS, "short story", "short story", "short story", "little story", "simple story", "short tale",
         "kids' story", "story for children", "short story for kids", "short bedtime story"]

PLOT_CLAUSES = [" where {}", " where {}", " in which {}", " about how {}"]
PLOT_LEADS = [" based on this idea", " based on this", " from this plot", " with this plot", " that follows this plot",
              " using this idea"]
PLOT_LABELS = ["Plot: {}", "Plot: {}", "The plot: {}", "Story idea: {}", "Idea: {}", "Here is the plot: {}",
               "Here's the idea: {}", "Here's what happens: {}", "This is what should happen: {}", "Base it on this: {}",
               "Use this plot: {}", "What happens: {}", "It should go like this: {}", "Premise: {}"]
ABOUT_SENTENCES = ["It should be {}", "Make it {}", "The story is {}"]
PLOT_POINTERS = [" about this", " about that", " based on that", " from this"]
WHO = ["{described} named {name}", "{described} named {name}", "{described} called {name}", "{name}, {described}"]
WHO_NAME_ONLY = ["someone named {name}", "a character named {name}", "someone called {name}", "{name}"]
BARE_NAME = ["{name}", "{name}", "someone named {name}"]
WHO_CLAUSES = [" about {}", " about {}", " about {}", " starring {}", " featuring {}"]
WHO_SENTENCES = ["The main character is {}.", "The main character should be {}.", "Make it about {}.",
                 "Main character: {}.", "It should star {}.", "Include {}.", "The story should feature {}."]
TERM_CLAUSES = [" that uses {}", " that includes {}", " with {} in it", " containing {}", " that has {} in it"]
TERM_SENTENCES = ["Use {}.", "Include {}.", "Make sure to use {}.", "Please include {}.", "It must include {}.",
                  "The story should contain {}.", "Somewhere in the story, use {}.", "It needs to have {} in it."]
EXACT_CLAUSES = [" that uses {} exactly {}", " with {} in it exactly {}"]
EXACT_SENTENCES = ["Use {} exactly {}.", "Include {} exactly {}.", "Make sure to use {} exactly {}.",
                   "The story should contain {} exactly {}."]
LENGTH_SENTENCES = ["Make it {}.", "Make it {} long.", "It should be {}.", "It should be {} long.", "Length: {}.",
                    "Aim for {}.", "The story should be {}.", "Please make it {}.", "I need it to be {} long."]
PARAGRAPH_SENTENCES = ["Use {}.", "Write it in {}.", "It should have {}.", "Make it {} long.", "Tell it in {}.",
                       "It should be {}.", "Use exactly {}."]
THANKS = ["Thanks!", "Thank you!", "Thank you."]
TIMES = {1: "once", 2: "twice", 3: "three times"}
NUMBERS = "zero one two three four five six seven eight nine ten".split()

ADJECTIVES = frozenset("""
adorable adventurous amazing ancient angry bad beautiful big black blue bold bossy brave bright brown bumpy busy calm
careful careless caring cheerful chubby clean clever clumsy colorful cool cozy crazy creative cruel curious cute
dark dear delicate delicious dirty dry dusty eager elderly elegant enormous excited famous fancy fast fat fierce fluffy
foolish fresh friendly frightened funny furry fuzzy generous gentle giant gifted glad gloomy golden good graceful great
greedy green grey gray grumpy handsome happy hard harmless heavy helpful honest huge humble hungry icy important
independent intelligent invisible jealous jolly joyful kind large lazy light little lively lonely long lost loud lovely
loving loyal lucky mad magic magical mean messy mighty mischievous modest muddy mysterious naughty neat nervous new nice
noisy nosy obedient odd old orange ordinary organized patient peaceful pink playful pleasant polite poor popular
powerful pretty proud purple quick quiet rare red reliable respectful rich rough round rude sad scared scary selfish
shiny short shy silly silver simple skinny sleepy slow small smart smelly smooth sneaky soft special spotted spotty
strange strong stubborn sweet talented talkative tall tame tasty thin thoughtful tidy timid tiny tired tough unique
unusual warm weak weird wet white wicked wide wild wise wonderful wooden worried yellow young yummy
""".split())
KINDS = frozenset("""
actor adult alien alligator angel animal ant ape artist astronaut baby badger baker ball balloon barber bat bear
beaver bee beetle bird boat boy bug builder bull bunny bus butterfly calf camel captain car carpenter cat caterpillar
chef chick chicken child cloud clown cockroach cook cow crab creature cricket crocodile crow cub deer dinosaur diver
doctor dog doll dolphin donkey dragon dragonfly driver duck duckling eagle elephant elf explorer fairy farmer ferret
firefighter firefly fish fisherman flower fly fox frog gardener genie ghost giant giraffe girl gnome goat goldfish
goose gorilla grandfather grandma grandmother grasshopper hamster hare hedgehog hen hero hippo horse hunter insect
inventor jellyfish kangaroo kid king kite kitten kitty knight koala lady ladybug lamb leaf lion lizard lobster
magician mailman man mermaid mole monkey monster moose mouse mule musician nurse octopus officer ostrich otter owl ox
painter panda parrot peacock pelican penguin person pig pigeon pilot pirate plane pony prince princess pumpkin pup
puppy queen rabbit raccoon ram rat reindeer rhino robot rock rocket rooster sailor scientist seal shark sheep shepherd
singer skunk sloth slug snail snake snowflake snowman soldier sparrow spider squid squirrel star starfish sunflower
superhero swan teacher teddy tiger toad toy tractor traveler tree troll truck turkey turtle unicorn vet villager
walrus weasel whale witch wizard wolf woman woodpecker worm zebra
""".split())
GENDERED = {"girl": "F", "woman": "F", "lady": "F", "princess": "F", "queen": "F", "grandma": "F", "grandmother": "F",
            "boy": "M", "man": "M", "king": "M", "prince": "M", "grandfather": "M"}
TITLES = frozenset("Mr Mrs Ms Miss Dr The Captain King Queen Princess Prince Uncle Aunt Sir Lady Santa".split())
DETERMINERS = frozenset("a an the his her their my its our your this that some two three".split())
PREPOSITIONS = frozenset("under near behind inside across over beside around through by in on into onto".split())
FUNCTION = DETERMINERS | PREPOSITIONS | frozenset("""
about after again all along also always am and any are as at away back be because been before but came can could did do
does down each even ever every everyone everything few first for from get go got had has have he here hers him himself
how i if is it just last like made make many may me more most much must never next no not nothing now of off once one
only or other out own said same saw say see she should so something still such than them themselves then there these
they those to together too until up upon us very want wanted was we well went were what when where which while who
whole why will with would yes you
""".split())
DULL = FUNCTION | frozenset("""
asked began boy boys came day days did end felt find found friend friends gave girl girls going good happened happy
kept knew know let lived looked lot loved man name named new people place play played ran sad saying started story thing
things think thought time times told took tried turned walked way woman words world years called bit kind mom dad
feel smiled liked big small little old became put take lots
""".split())

_SUMMARY_OPENING = re.compile(r"(?:The|This) (?:short )?story (?:is about|follows) ")
_SUMMARY_TALK = re.compile(r"\b(?:story|tale|main character|protagonist|narrator|summary|reader)\b|[*#_`<>|\[\]{}]", re.I)
_MOJIBAKE = {"â€œ": '"', "â€\x9d": '"', "â€™": "'", "â€˜": "'", "â€“": "-", "â€”": " - ", "â€¦": "...", "â€": '"'}
_PLAIN = str.maketrans({
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "″": '"', "\x93": '"', "\x94": '"', "‘": "'", "’": "'", "‚": "'",
    "‛": "'", "′": "'", "´": "'", "`": "'", "\x91": "'", "\x92": "'", "–": "-", "‐": "-", "‑": "-", "‒": "-", "−": "-",
    "\x96": "-", "—": " - ", "―": " - ", "\x97": " - ", "…": "...", "\x85": "...", "\u00a0": " ", "\u2009": " ",
    "\u200a": " ", "\u202f": " ", "\u3000": " ", "\t": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": "",
    "\ufeff": "", "\u00ad": "", "\r": ""})


def plain_text(text):
    """Plain ASCII punctuation and single spaces. Line breaks stay."""
    text = text.replace("\r\n", "\n")
    for broken, plain in _MOJIBAKE.items():
        text = text.replace(broken, plain)
    return re.sub(r" *\n *", "\n", re.sub(r" {2,}", " ", text.translate(_PLAIN))).strip()


def swap_name(text, old, new):
    """Replace a name as a whole word, also before 's, and in capitals. Lower-case words are never touched."""
    for source, target in ((old, new), (old.upper(), new.upper())):
        text = re.sub(rf"(?<!\w){re.escape(source)}(?!\w)", lambda _: target, text)
    return text


def _article(phrase):
    sounds_like_vowel = re.match(r"(?:[aeiou]|8|1[18]\b|hour|honest)(?<!one)", phrase, re.I)
    consonant = re.match(r"one\b|once|uni(?!n)|use|usual|eu", phrase, re.I)
    return f"{'an' if sounds_like_vowel and not consonant else 'a'} {phrase}"


def _clean_summary(summary, story):
    """One or more full sentences about this story, or None."""
    summary = " ".join(plain_text(summary or "").split())
    summary = re.sub(_SUMMARY_OPENING, "about ", summary)
    if (not summary.isascii() or not re.search(r"[A-Za-z][.!?]\"?$", summary) or _SUMMARY_TALK.search(summary)
            or summary.count('"') % 2):
        return None
    # Quotation marks in a request promise exact words.
    if not all(count_term(quoted, identity(story)) for quoted in re.findall(r'"([^"]+)"', summary)):
        return None
    words, present = WORD.findall(summary), set(re.findall(r"\w+", story))
    present |= {word.casefold() for word in present}
    starts = {match[1] for match in re.finditer(r"(?:\A|[.!?]\"? )\"?([\w-]+)", summary)}
    first_names = FEMALE | MALE | UNISEX
    for word in words:
        bare = word.split("'")[0]
        if bare in present or not bare[0].isupper() or bare == "I":
            continue
        if bare in first_names or bare not in starts and bare.casefold() not in present:
            return None
    content = {word.casefold() for word in words} - DULL
    if len(words) < 4 or len(content & {word.casefold() for word in present}) < 2:
        return None
    return summary


def _known_names(story):
    """Listed first names in the story with their counts."""
    return Counter(word for word in re.findall(r"[A-Z][a-z]+", story) if word in FEMALE or word in MALE or word in UNISEX)


def _new_name(story, summary, rng):
    """The main character's name and a replacement of the same gender, or None when anything is unclear."""
    counts = _known_names(story)
    if not counts:
        return None
    old, count = counts.most_common(1)[0]
    both = f"{story}\n{summary or ''}"
    lower = set(re.findall(r"[a-z]+", both))
    capitalized = set(re.findall(r"[A-Z][A-Za-z]{2,}", both)) - {old, old.upper()}
    if (count < 2 or old.lower() in lower or re.search(rf"\w-{old}\b|\b{old}-\w|\b{old} [A-Z]", both)
            or any(word.startswith(old) or old.startswith(word) for word in capitalized)
            or re.search(r"\b[B-HJ-Z]\b", both)):
        return None
    pronouns = {gender for gender, pattern in (("F", r"\b(?:she|her|hers|herself)\b"), ("M", r"\b(?:he|him|his|himself)\b"))
                if re.search(pattern, story, re.I)}
    listed = {"F"} if old in FEMALE else {"M"} if old in MALE else pronouns
    if len(listed) != 1 or (pronouns and not listed & pronouns):
        return None
    character = _find_character(story)
    if character and character["name"] == old and GENDERED.get(character["kind"], *listed) not in listed:
        return None
    pool = _FEMALE if listed == {"F"} else _MALE
    for _ in range(20):
        new = rng.choice(pool)
        if (new.lower() not in lower and new != old
                and not any(word.startswith(new) or new.startswith(word) for word in capitalized)):
            return old, new
    return None


_FEMALE, _MALE = sorted(FEMALE), sorted(MALE)
_INTRODUCTIONS = (
    re.compile(r"\b[Aa]n? ((?:[a-z-]+,? ){1,7})(?:named|called|whose name was) ([A-Z][a-z]+)\b(?!,? and [A-Z]| [A-Z]| the |-)"),
    re.compile(r"\bthere (?:was|lived) an? ((?:[a-z-]+,? ){0,3}[a-z-]+)\. (?:His|Her|Its) name was ([A-Z][a-z]+)\b(?! [A-Z]|-)"),
)


def _find_character(story):
    """A character the story introduces with a description, such as 'a shy dragon named Ember'."""
    counts = None
    for index, pattern in enumerate(_INTRODUCTIONS):
        for match in pattern.finditer(story):
            description, name = match[1].strip(), match[2]
            # The nearest article opens the description: "a boy and a girl named Lily".
            parts = re.split(r"\b(?:an|a) ", description)
            if index and len(parts) > 1:
                continue
            tokens = parts[-1].replace(",", "").split()
            if not tokens or tokens[-1] not in KINDS or name in TITLES or len(tokens) > 4:
                continue
            extra = [token for token in tokens[:-1] if token not in ADJECTIVES]
            if "and" in extra:
                extra.remove("and")
                if extra:
                    continue
            if any(token in FUNCTION or token in KINDS for token in extra):
                continue
            counts = counts or Counter(re.findall(r"[A-Z][a-z]+", story))
            names = [word for word in counts if word in FEMALE or word in MALE or word in UNISEX]
            top = max([counts[word] for word in names], default=0)
            if counts[name] >= 2 and counts[name] >= top:
                return {"name": name, "kind": tokens[-1], "trait": " ".join(parts[-1].split()[:-1]) or None,
                        "plain": not extra and "and" not in tokens}
    return None


def _character(story, rng):
    """(words that describe the character, claim) or None."""
    found = _find_character(story)
    if found is None:
        counts = _known_names(story)
        if not counts or counts.most_common(1)[0][1] < 3:
            return None
        name = counts.most_common(1)[0][0]
        return None, {"name": name, "kind": None, "trait": None}
    name, kind, trait = found["name"], found["kind"], found["trait"]
    if found["plain"] and rng.random() < .2:
        trait = None
    return _article(f"{trait} {kind}" if trait else kind), {"name": name, "kind": kind, "trait": trait}


def _terms(story, rng, avoid):
    """(terms, exact count or None, word or phrase) with terms copied from the story, or None."""
    tokens = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*|[^\sA-Za-z]", story)
    nouns, others, phrases = [], [], []
    for index, token in enumerate(tokens):
        if token in DETERMINERS or token in PREPOSITIONS:
            end = index + 1
            if token in PREPOSITIONS and tokens[end:end + 1] and tokens[end] in ("a", "an", "the"):
                end += 1
            first = end
            while end < len(tokens) and tokens[end] in ADJECTIVES and end - first < 2:
                end += 1
            noun = tokens[end] if end < len(tokens) else ""
            if not re.fullmatch(r"[a-z]{3,}", noun) or noun in DULL or noun in ADJECTIVES or noun.endswith("ly"):
                continue
            if first > index + 1 or token in DETERMINERS:
                nouns += [word for word in tokens[first:end + 1] if word not in DULL]
            after = tokens[end + 1] if end + 1 < len(tokens) else "."
            if after == "of" or not (after in FUNCTION or after in ".,!?;"):
                continue  # the phrase goes on
            if token in PREPOSITIONS and first == index + 2 and end - index <= 3:
                phrases.append(" ".join(tokens[index:end + 1]))
            elif token in DETERMINERS and end > first:
                phrases.append(" ".join(tokens[first:end + 1]))
        elif re.fullmatch(r"[a-z]{4,}", token) and token not in DULL and not token.endswith("ly"):
            others.append(token)
    nouns, others, phrases = ([term for term in dict.fromkeys(options) if not avoid & set(term.split())]
                              for options in (nouns, others, phrases))
    normalized = identity(story)
    exact, noun = None, "word"
    if phrases and rng.random() < .3:
        terms, noun = [rng.choice(phrases)], "phrase"
    elif not nouns and not others:
        return None
    elif rng.random() < .2:
        seen = Counter(token.lower() for token in tokens)
        pool = nouns or others
        twice = [term for term in pool if seen[term] == 2] if rng.random() < .7 else []
        terms = [rng.choice(twice or pool)]
        exact = count_term(terms[0], normalized)
        if exact not in TIMES:
            exact = None
    else:
        terms = []
        for _ in range(rng.choice((1, 1, 2, 2, 3, 3))):
            pool = [term for term in (nouns if nouns and rng.random() < .8 else others or nouns) if term not in terms]
            if pool:
                terms.append(rng.choice(pool))
    # Tokens can touch a digit or an underscore, which the judge reads as one longer word.
    return (terms, exact, noun) if all(count_term(term, normalized) for term in terms) else None


def _length(count, rng):
    """(words that state a length, claim, can follow 'in')."""
    draw = rng.random()
    if draw < .18:
        near = [n for n in range(100, 221, 10) if 10 * abs(count - n) <= n]
        target = rng.choice([n for n in near if n % 50 == 0] or near)
        word = rng.choice(("about", "about", "around", "roughly"))
        return f"{word} {target} words", (-(-9 * target // 10), 11 * target // 10), True
    if draw < .30:
        if count < 200 and rng.random() < .7:
            limit = rng.choice([n for n in (150, 200, 200, 200) if count < n])
            return f"{rng.choice(('under', 'less than', 'fewer than'))} {limit} words", (0, limit - 1), True
        return f"{rng.choice(('no more than', 'at most', 'up to'))} 200 words", (0, 200), True
    if draw < .34:
        return "at least 100 words", (100, 10_000), True
    low, high = 100, 200
    if draw < .42:
        low, high = rng.choice([pair for pair in ((100, 150), (150, 200), (120, 180), (100, 180), (120, 200), (100, 200))
                                if pair[0] <= count <= pair[1]])
    style = rng.choice(("{}-{} words", "{}-{} words", "{} to {} words", "between {} and {} words"))
    return style.format(low, high), (low, high), not style.startswith("between")


def _choose(story, summary, rng):
    """Pick a kind, and the parts that can be asked for, with fallbacks for what the story lacks."""
    weights = WITH_SUMMARY if summary else WITHOUT_SUMMARY
    kind = rng.choices(list(weights), list(weights.values()))[0]
    if kind == "none":
        return kind, {}
    found = {"plot": summary, "character": _character(story, rng)}
    options = [name for name in found if found[name]] + ["words"]
    if kind == "combination":
        rng.shuffle(options)
        chosen = options[:2 if rng.random() < .7 else 3]
    else:
        chosen = [kind if kind in options else options[0]]
    parts = {name: found[name] for name in chosen if name != "words"}
    if "words" in chosen:
        # Words that the request already says would be a pointless demand.
        said = " ".join([parts.get("plot", ""), *map(str, parts.get("character", ("", {}))[1].values())])
        terms = _terms(story, rng, set(re.findall(r"[a-z]+", said.lower())))
        if terms:
            parts["words"] = terms
    if len(parts) > 1:
        return "combination", parts
    return next(iter(parts), "none"), parts


def _join(terms, rng, quoted):
    terms = [f'"{term}"' for term in terms] if quoted else terms
    if len(terms) < 3:
        return " and ".join(terms)
    return f"{', '.join(terms[:-1])}{rng.choice(('', ','))} and {terms[-1]}"


def _clause(text, story):
    """A one-sentence summary as a clause that can follow 'where', or None when it does not fit."""
    first = WORD.match(text)
    if (not first or not text.endswith(".") or re.search(r"[.!?;:\"] ?.", text[:-1]) or len(WORD.findall(text)) > 28):
        return None
    if first[0] in ("A", "An", "The", "Two", "Three"):
        return text[0].lower() + text[1:-1]
    name = first[0].removesuffix("'s")
    return text[:-1] if name in FEMALE or name in MALE or name in UNISEX or re.search(rf"named {name}\b", story) else None


def build_example(story, rng, summary=None, held_out=False):
    """Return a request that `story` satisfies, or no request, with the claims behind it.

    The main character may get a new name, in the story, the summary and the claims alike.
    """
    summary = _clean_summary(summary, story)
    if rng.random() < SWAP and (names := _new_name(story, summary, rng)):
        story = swap_name(story, *names)
        summary = summary and swap_name(summary, *names)
    kind, parts = _choose(story, summary, rng)
    if kind == "none":
        return Example(None, story, {"kind": "none"})

    claims, frame = {"kind": kind}, []

    def pick(options):
        template = rng.choice(options)
        frame.append("".join(template))
        return template

    opener, end = pick(HELD_OUT_OPENERS if held_out else OPENERS)
    order = list(parts)
    rng.shuffle(order)
    # One part can join the main clause. The others become sentences of their own.
    inner = order[0] if rng.random() < .75 else None
    subject = None  # replaces "a story ..." in "Tell me how ..."
    clause = plot_before = plot_after = plot_sentence = ""
    sentences = []

    if summary := parts.get("plot"):
        inside, fits = inner == "plot", _clause(summary, story)
        claims["summary"] = summary.removeprefix("about ")
        if summary.startswith("about "):
            if inside:
                clause = f" {summary[:-1]}"
            else:
                sentences.append(pick(ABOUT_SENTENCES).format(summary))
        elif inside and fits and rng.random() < .6:
            if opener.endswith("ell me ") and rng.random() < .5:
                subject = pick(["how {}"]).format(fits)
            else:
                clause = pick(PLOT_CLAUSES).format(fits)
        elif inside and rng.random() < .3:
            clause, plot_before = pick(PLOT_POINTERS), f"{summary} "
        elif inside:
            clause, plot_after = pick(PLOT_LEADS), f" {summary}"
        else:
            plot_sentence = pick(PLOT_LABELS).format(summary)

    if "character" in parts:
        described, claims["character"] = parts["character"]
        name = claims["character"]["name"]
        forms = WHO if described else WHO_NAME_ONLY if inner == "character" else BARE_NAME
        who = pick(forms).format(name=name, described=described)
        if inner == "character":
            clause = pick(WHO_CLAUSES).format(who)
        else:
            sentences.append(pick(WHO_SENTENCES).format(who))

    if "words" in parts:
        terms, count, noun = parts["words"]
        claims["required_terms"] = terms
        quoted = noun == "phrase" or rng.random() < (.8 if count else .6)
        listed = f"the {noun}{'s' if len(terms) > 1 else ''} {_join(terms, rng, quoted)}"
        if count:
            claims["exact_term_counts"] = {terms[0]: count}
            if inner == "words":
                clause = pick(EXACT_CLAUSES).format(listed, TIMES[count])
            else:
                sentences.append(pick(EXACT_SENTENCES).format(listed, TIMES[count]))
        elif inner == "words":
            clause = pick(TERM_CLAUSES).format(listed)
        elif inner == "character" and rng.random() < .3:
            clause = pick([" with {} in it"]).format(listed) + clause
        elif noun == "word" and rng.random() < .1:
            sentences.append(pick(["Words to use: {}."]).format(", ".join(terms)))
        else:
            sentences.append(pick(TERM_SENTENCES).format(listed))

    noun, before, after, front = pick(NOUNS), "", "", ""
    word_count = len(WORD.findall(story))
    if 100 <= word_count <= 200 and rng.random() < LENGTH:
        stated, (claims["word_min"], claims["word_max"]), follows_in = _length(word_count, rng)
        places = ["sentence"] * 3
        if not subject:
            if re.match(r"\d", stated):
                places += ["before", "before"]
            if follows_in and " for " not in noun:
                places.append("after")
            if follows_in and inner != "plot" and not re.search(r", an? ", clause):  # "Ember, a dragon in 100 words"
                places.append("in")
        if not plot_after:
            places.append("brackets")
        if follows_in and re.match(r"(?:Write|Please|Can|Could|Tell|Would|Give|Create|Make)\b", opener):
            places.append("front")
        place = pick(places)
        if place == "sentence":
            sentences.append(pick(LENGTH_SENTENCES).format(stated))
        elif place == "before":
            noun, before = pick(PLAIN_NOUNS), f"{stated.removesuffix('s')} "
        elif place == "after":
            after = f" of {stated}"
        elif place == "in":
            clause += f" in {stated}"
        elif place == "brackets":
            clause += f" ({stated})"
        else:
            front = f"In {stated}, "
    if rng.random() < PARAGRAPHS:
        count = claims["paragraph_count"] = len([part for part in story.split("\n\n") if part.strip()])
        number = NUMBERS[count] if count < len(NUMBERS) and rng.random() < .6 else str(count)
        place = pick(["sentence"] if subject or before or after or " for " in noun else ["sentence", "before", "after"])
        if place == "before":
            before = f"{number}-paragraph "
        else:
            stated = f"{number} paragraph{'s' if count > 1 else ''}"
            if place == "after":
                after = f" in {stated}"
            else:
                sentences.append(pick(PARAGRAPH_SENTENCES).format(stated))

    main = f"{subject or _article(before + noun) + after}"
    if not opener and rng.random() < .5:
        main = main.split(" ", 1)[1]
    main = opener + main + (clause if not subject or "(" in clause else "")
    if plot_after:
        main += ("?" if end == "?" else ":") + plot_after
    elif end or sentences or plot_sentence:
        main += end or "."
    if front:
        main = front + main[0].lower() + main[1:]
    main = plot_before + main[0].upper() + main[1:]
    rng.shuffle(sentences)
    if plot_sentence:
        sentences.insert(len(sentences) if rng.random() < .6 else 0, plot_sentence)
    request = rng.choice((" ", " ", " ", " ", " ", "\n")).join([main, *sentences])
    style = rng.random()
    if style < .04 and request[-1] in ".?":
        request += f" {rng.choice(THANKS)}"
    elif style < .16 and not plot_before:
        request = request[0].lower() + request[1:].removesuffix(".")
    claims["frame"] = " | ".join(frame)
    return Example(request, story, claims)
