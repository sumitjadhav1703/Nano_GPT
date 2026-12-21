"""Prompts for a stronger open model that writes requests and stories, and the code checks on its answers.

"read": it gets one of our stories and writes event notes and three open requests that the story satisfies.
"write": it gets ingredients picked by code and writes event notes, a new story and one open request.
Code adds lengths, exact words and paragraph counts, because code can prove them.
"""

import re

from .checks import WORD, count_term, identity
from .data import clean_story
from .names import FEMALE, MALE
from .requests import (ADJECTIVES, DULL, EXACT_SENTENCES, KINDS, LENGTH_SENTENCES, NUMBERS, PARAGRAPH_SENTENCES,
                       TERM_SENTENCES, TIMES, _article, _join, _length, _terms, plain_text)

VOICES = ["a parent at bedtime", "a teacher", "a child", "a busy person who writes very short messages",
          "a polite grandparent", "a chatty person", "someone who writes plain, direct commands",
          "someone who asks a question", "someone who describes the idea in two short sentences",
          "a librarian", "someone who starts with the hero", "someone who starts with the place"]
ASKS = {
    "topic": "only the subject, in a few words",
    "premise": "only the situation at the start of the story, not what happens later",
    "goal": "the main character (with the name, if there is one), the place, and what the character needs or wants to do",
    "rule": "the subject, plus one rule about how the plot must go (for example what causes the ending, who solves the "
            "problem, what goes wrong first, or what must not happen). The rule must be true for this story",
    "change": "the subject, plus how the main character must have changed by the end",
    "ending": "the subject, plus what kind of ending or lesson it must have",
    "object": "one object, animal or person that the story turns on, and the problem around it",
}
RULES = """what causes the ending|who solves the problem|something that must not happen|a first try that fails
a mistake that turns out to help|a promise|a trade|a secret that comes out|a limit on time|a wrong guess
something small that matters|two characters who want different things|help from an unlikely friend
the hero must do it alone|the hero must ask for help|something lost that is found in a strange place
something that happens three times|a choice between two good things|a rule that the hero must follow
the hero gives something away|the hero learns that someone else was right|a surprise at the end
the problem solves itself after the hero stops trying|a brave act by someone shy|a quiet ending
the hero must go back to the start|a joke that goes wrong|someone changes their mind|a plan made by two friends
the thing everyone feared is harmless|the hero must wait|the hero tells the truth""".replace("\n", "|").split("|")
PLACES = """a bakery|a barn|a small island|a desert|a busy market|a library|a snowy village|a cave|a toy shop|a farm
a hospital|a museum|a boat at sea|a treehouse|a castle|a zoo|an attic|a swimming pool|a garden|a bus|a mountain path
a playground|a kitchen|a fire station|a pond|the moon|a circus tent|a beach|a forest at night|a school bus stop|a bridge
a post office|a flower shop|a space ship|a campsite|a river bank|an orchard|a music room|a frozen lake|a hotel
a cornfield|a repair shop|a backyard|a tall tower|a tunnel under a hill|an airport|a barber shop|a duck pond|a harbor
a classroom|a hill with one tree|a laundry room|a windy field|a birthday party|a parade|a windmill|a well|a dark cellar
a balloon high in the sky|an underwater town|a pet shop|a quiet street|a rainy bus stop|a puppet theater|a jungle
a shoe shop|a football field|a grandmother's house|a cloud|a honey farm|a clock tower|a paper shop""".replace("\n", "|").split("|")
GOALS = """deliver a package|find a missing friend|learn to swim|fix something before night|win a race|bake something
keep a secret|cross to the other side|wake someone up|build a home|say sorry|get home in time|find water
guard something precious|teach someone a skill|carry something heavy|make someone laugh|grow a plant|hide a gift
find out who made a noise|return something borrowed|sing in front of others|catch something that keeps escaping
share one last piece|stay awake|make a new friend|clean up a big mess|find the right key|choose a present
help someone who is ill|get something down from a high place|keep warm|find a new place to live|finish a picture
save a small animal|stop an argument|make rain come|learn a new word|be on time|get past a sleeping animal
mend something torn|put on a show|find the owner of something|light the way|stay calm in a storm""".replace("\n", "|").split("|")
OBJECTS = """lantern|button|kite|drum|basket|ladder|umbrella|mirror|map|bell|scarf|bucket|key|clock|boat|hat|shell|spoon
blanket|candle|feather|rope|wheel|box|coin|ribbon|cup|book|broom|whistle|pillow|marble|boot|jar|flag|brush|seed|stone
letter|ticket|puppet|telescope|sled|teapot|pencil|glove|lamp|chair|bottle|wagon|net|crown|flute|ball|mitten|cake|acorn
compass|paintbrush|door|window|leaf|pumpkin|sock|nest|swing|tent|camera|ring|apron|cookie""".replace("\n", "|").split("|")
_COLORS = sorted(ADJECTIVES & set("blue red green yellow purple silver golden old tiny wooden shiny heavy round soft"
                                  " broken paper striped muddy dusty bright warm".split()))
_WHO, _TRAITS = sorted(KINDS - {"adult", "person", "animal", "creature", "insect", "bug", "kid"}), sorted(ADJECTIVES)
_NAMES = sorted(FEMALE | MALE)
_LEAK = re.compile(r"\b(?:the (?:story|text) (?:above|mentions|says|describes)|this story|given story|events?|summary|"
                   r"words? long|\d+ words|paragraphs?|json)\b|[\[\]{}<>*#_|]", re.I)


def make_spec(rng):
    """Ingredients for one new story. A random part stays open for the writer."""
    name = rng.choice(_NAMES)
    who = f"{_article(f'{rng.choice(_TRAITS)} {rng.choice(_WHO)}')}" + (f" named {name}" if rng.random() < .5 else "")
    spec = {"who": who, "where": rng.choice(PLACES), "goal": rng.choice(GOALS), "rule": rng.choice(RULES),
            "object": rng.choice(OBJECTS)}
    for part in rng.sample(["where", "goal", "rule", "object"], rng.choice((1, 1, 2, 2, 3))):
        del spec[part]
    draw = rng.random()
    spec["terms"] = ([] if draw < .55 else [f"{rng.choice(_COLORS)} {rng.choice(OBJECTS)}"] if draw < .75
                     else rng.sample(OBJECTS, 1 if draw < .87 else 2))
    if "object" in spec and any(spec["object"] in term for term in spec["terms"]):
        del spec["object"]
    spec["paragraphs"] = rng.choice((1, 2, 2, 3, 3, 3, 4, 4, 5))
    spec["name"] = name if name in who else None
    spec["voice"] = rng.choice(VOICES)
    return spec


def read_prompt(story, asks, voices):
    wanted = "\n".join(f"REQUEST {n}: written like {voice}, giving {ASKS[ask]}."
                       for n, (ask, voice) in enumerate(zip(asks, voices, strict=True), 1))
    return f"""Here is a short story for young children.

STORY:
{story}

First note the 4 to 6 main events of the story in order, each in 4 to 10 simple words. Use the names from the story.
Then write 3 different requests that a person could have sent to a story writer to get this story. The person has not read the story, so a request gives only an idea and never tells the whole plot. Everything a request asks for must be true in the story. Each request is 6 to 35 words. Never mention a number of words or paragraphs, and use no quotation marks.
{wanted}

Answer in exactly this form and nothing else:
EVENTS:
- first event
- next event
REQUEST 1: ...
REQUEST 2: ...
REQUEST 3: ..."""


def write_prompt(spec):
    labels = {"who": "Main character", "where": "Place", "goal": "The character needs to", "object": "Important object",
              "rule": "Plot idea that must shape the story (you decide the details)"}
    parts = [f"- {label}: {spec[key]}" for key, label in labels.items() if key in spec]
    if spec["terms"]:
        parts.append(f"- These exact words must appear in the story: {', '.join(spec['terms'])}")
    count = NUMBERS[spec["paragraphs"]]
    return f"""Write a very simple story for a 4-year-old child.

Use all of this:
{chr(10).join(parts)}

Rules for the story:
- 120 to 170 words in exactly {count} paragraph{'s' if count != 'one' else ''}, with short sentences and easy words.
- One clear problem, what the character does about it, and an ending that follows from it.
- Everything must make sense. Characters keep their names, roles and things. No title and no moral at the end.

First plan 4 to 6 events in order, each in 4 to 10 simple words. Then write the story from the plan. Last, write one request of 6 to 40 words that a person could have sent to get this story, in the style of {spec['voice']}. The request gives the idea with the character{', the place' if 'where' in spec else ''}{', what the character needs to do' if 'goal' in spec else ''}{', the important object' if 'object' in spec else ''}{' and the plot rule' if 'rule' in spec else ''}, but it never tells how the story goes. It never mentions a number of words or paragraphs and has no quotation marks.

Answer in exactly this form and nothing else:
EVENTS:
- first event
- next event
STORY:
...
REQUEST: ..."""


def fit_prompt(request, story):
    return f"""A person sent this request to a story writer:
{request}

The writer sent this story:
{story}

Check every single thing the request asks for: the character, the name, the place, the task, the object, and any rule about the plot or the ending. Does the story really do all of it? Answer only yes or no."""


def logic_prompt(story):
    return f"""Read this story for young children:
{story}

Look for mistakes: a character changes name or role, a thing changes into another thing for no reason, someone does something impossible for the story, an event contradicts an earlier one, or the ending does not follow. Is the story free of such mistakes? Answer only yes or no."""


def _events(block):
    events = [" ".join(line.lstrip("-•0123456789.) ").split()).rstrip(".") for line in plain_text(block).split("\n")]
    events = [event for event in events if event]
    good = 3 <= len(events) <= 7 and all(2 <= len(WORD.findall(event)) <= 14 and event.isascii() for event in events)
    return events if good else None


def _request(text):
    text = " ".join(plain_text(text).split()).strip('"')
    good = 3 <= len(WORD.findall(text)) <= 48 and text.isascii() and '"' not in text and not _LEAK.search(text)
    return text if good else None


def parse_read(answer):
    """(events, [request or None] * 3), or None when the form is wrong."""
    match = re.fullmatch(r"\s*EVENTS:\s*(.*?)\s*REQUEST 1:(.*?)REQUEST 2:(.*?)REQUEST 3:(.*)", answer, re.S)
    events = match and _events(match[1])
    return (events, [_request(match[n]) for n in (2, 3, 4)]) if events else None


def parse_write(answer, spec):
    """((events, story, request), None), or (None, reason)."""
    match = re.fullmatch(r"\s*EVENTS:\s*(.*?)\s*STORY:\s*(.*?)\s*REQUEST:(.*)", answer, re.S)
    if not match:
        return None, "form"
    events, request = _events(match[1]), _request(match[3])
    story, reason = clean_story(match[2])
    if not events or not request or not story:
        return None, reason or ("request" if events else "events")
    normalized = identity(story)
    if not all(count_term(term, normalized) for term in [*spec["terms"], *([spec["name"]] if spec["name"] else [])]):
        return None, "terms"
    return (events, story, request), None


def false_names(request, story):
    """Capitalized first names in the request that the story does not have."""
    return {word for word in re.findall(r"[A-Z][a-z]+", request) if word in FEMALE | MALE} - set(
        re.findall(r"[A-Z][a-z]+", story))


def finish(request, story, rng, terms=()):
    """Add demands that code can prove. Returns the full request and its claims.

    `terms` are words that the writer was told to use. Otherwise some requests get words copied from the story.
    """
    claims, extra, count, noun = {}, [], None, "word"
    terms = list(terms)
    if not terms and rng.random() < .3:
        said = {word for word in re.findall(r"[a-z]+", request.lower()) if word not in DULL}
        found = _terms(story, rng, said)
        if found:
            terms, count, noun = found
    if terms:
        noun = "phrase" if len(terms) == 1 and " " in terms[0] else noun
        if count is None and len(terms) == 1 and rng.random() < .25:
            seen = count_term(terms[0], identity(story))
            count = seen if seen in TIMES else None
        listed = f"the {noun}{'s' if len(terms) > 1 else ''} {_join(terms, rng, True)}"
        claims["required_terms"] = terms
        if count:
            claims["exact_term_counts"] = {terms[0]: count}
            extra.append(rng.choice(EXACT_SENTENCES).format(listed, TIMES[count]))
        else:
            extra.append(rng.choice(TERM_SENTENCES).format(listed))
    if rng.random() < .6:
        stated, (claims["word_min"], claims["word_max"]), _ = _length(len(WORD.findall(story)), rng)
        extra.append(rng.choice(LENGTH_SENTENCES).format(stated))
    if rng.random() < .2:
        paragraphs = claims["paragraph_count"] = len(story.split("\n\n"))
        number = NUMBERS[paragraphs] if paragraphs < len(NUMBERS) and rng.random() < .7 else str(paragraphs)
        extra.append(rng.choice(PARAGRAPH_SENTENCES).format(f"{number} paragraph{'s' if paragraphs > 1 else ''}"))
    rng.shuffle(extra)
    request = request if request[-1] in ".?!" else request + "."
    return " ".join([request, *extra]), claims
