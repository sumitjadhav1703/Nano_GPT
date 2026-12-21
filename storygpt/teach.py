"""Prompts for a stronger open model that writes stories and describes them, and the code checks on its answers.

"write": it gets ingredients picked by code and one of our stories as a style example, and writes a new story.
"describe": it gets a story, ours or a new one, and writes event notes and the parts of a request the story satisfies.
Code joins the parts into requests, and adds lengths, exact words and paragraph counts that code can prove.
"""

import re

from .checks import WORD, count_term, identity
from .data import clean_story
from .names import FEMALE, MALE
from .requests import (ADJECTIVES, DULL, EXACT_SENTENCES, KINDS, LENGTH_SENTENCES, NOUNS, NUMBERS, OPENERS,
                       PARAGRAPH_SENTENCES, TERM_SENTENCES, THANKS, TIMES, _article, _join, _length, _terms, plain_text)

PARTS = ("about", "start", "rule", "ending")
PROOF_KINDS = ["how the problem starts", "who helps or who solves the problem", "what goes wrong first",
               "what a character does with an object", "how the problem is solved", "what a character decides to do",
               "what one character says to another", "what surprises the characters"]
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
    return spec


def write_prompt(spec, example):
    labels = {"who": "Main character", "where": "Place", "goal": "The character needs to", "object": "Important object",
              "rule": "Plot idea that must shape the story (you decide the details)"}
    parts = [f"- {label}: {spec[key]}" for key, label in labels.items() if key in spec]
    if spec["terms"]:
        parts.append(f"- These exact words must appear in the story: {', '.join(spec['terms'])}")
    count = NUMBERS[spec["paragraphs"]]
    return f"""Write a story for young children in simple words.

Rules:
- One clear problem, what the character does about it step by step, and an ending that follows from it.
- Everything must make sense. Characters keep their names, roles and things. Every event has a cause.
- Use full, natural sentences that are joined well, not a list of short facts. Some dialogue is good.
- No title, no comment and no list. Do not explain a lesson at the end.

This story by another writer shows only the length and the style. Do not reuse its characters or its plot:
{example}

Now write a new story with all of this:
{chr(10).join(parts)}

Length: 140 to 190 words in exactly {count} paragraph{'s' if count != 'one' else ''}. First plan 4 to 6 events in order, each in 4 to 10 simple words. Then write the story from the plan. Answer in exactly this form and nothing else:
EVENTS:
- first event
- next event
STORY:
..."""


def describe_prompt(story, proof_kind):
    return f"""You get a short story for children. Write notes that a person could have had in mind before asking a writer for it. The person has only an idea, so the notes never retell the whole story. Everything in the notes must be said in the story. Do not guess reasons, numbers or feelings that the story does not give.

EVENTS: the 4 to 6 main events in order, each in 4 to 10 simple words, with the names from the story.
ABOUT: 4 to 16 words that complete "Write a story about ...". Only who it is about and the problem or wish. Do not tell how it goes on.
START: one or two short sentences with the hero, the place or the situation, and what the hero needs. Do not tell how it goes on.
PROOF: one whole sentence copied word for word from the story, about something that shapes the plot.
RULE: the fact in PROOF as one short instruction to the writer, with "must" or "must not". It asks for exactly what PROOF says, nothing more.
ENDING: one short instruction to the writer about what happens at the very end.

Example 1
STORY:
Pip the hedgehog wanted to cross the stream to visit his grandmother. The stones were wet, and he slipped back onto the grass. He tried a stick, but it floated away. A turtle watched him. "Climb on my back," she said. Pip was afraid of water, but he held on tight. The turtle swam slowly, and Pip did not fall. On the other side, he gave her half of the berry pie he had brought for Grandmother.
EVENTS:
- Pip wants to cross the stream
- He slips on the wet stones
- His stick floats away
- A turtle offers her back
- Pip holds on and crosses
- He shares his pie with the turtle
ABOUT: a hedgehog who has to cross a stream
START: Pip is a hedgehog who wants to visit his grandmother, but a stream is in the way.
PROOF: He tried a stick, but it floated away.
RULE: He must try something that does not work before he gets across.
ENDING: It should end with Pip sharing something.

Example 2
STORY:
The ferry was late, and Nadia was cross. She and her brother Theo had a cake for the school fair, and the fair closed at noon. "We will never get there," she said. Theo fed bread to the gulls so they would leave the cake alone. When the ferry landed, the fair was over. The teacher and the children were still packing boxes, and they were very hungry. They all sat down on the grass and ate the cake together. Nadia laughed and cut the first piece for Theo.
EVENTS:
- Nadia and Theo wait for a late ferry
- Theo keeps the gulls away from the cake
- They arrive after the fair is over
- The hungry children are still there
- Everyone eats the cake together
ABOUT: two children who are taking a cake to a school fair
START: Nadia and Theo have baked a cake for the school fair. Now their ferry is late.
PROOF: When the ferry landed, the fair was over.
RULE: The children must not arrive in time.
ENDING: The ending has to be happy even though they are late.

Answer in the same form and write nothing else. For PROOF, pick a sentence about {proof_kind} if the story has one.
STORY:
{story}"""


def fit_prompt(request, story):
    return f"""Here is a story:
{story}

A person had sent this request to the writer:
{request}

Check every single thing the request asks for: the character, the name, the place, the task, the object, and any rule about the plot or the ending. Does the story really do all of it? Answer only yes or no."""


def logic_prompt(story):
    return f"""Here is a story:
{story}

It is for young children, so talking animals and magic are fine. Look for mistakes: a character changes name or role, a thing changes into another thing for no reason, someone does something that cannot be, an event contradicts an earlier one, or the ending does not follow. Is the story free of such mistakes? Answer only yes or no."""


def _events(block):
    events = [" ".join(line.lstrip("-•0123456789.) ").split()).rstrip(".") for line in plain_text(block).split("\n")]
    events = [event for event in events if event]
    good = 3 <= len(events) <= 7 and all(2 <= len(WORD.findall(event)) <= 14 and event.isascii() for event in events)
    return events if good else None


def _part(name, text):
    text = " ".join(plain_text(text).split())
    if not 3 <= len(WORD.findall(text)) <= 40 or not text.isascii() or '"' in text or _LEAK.search(text):
        return None
    if name == "about":
        text = text.rstrip(".")
        text = re.sub(r"^(?:A|An|The|Two|Three|How|Some)(?= )", lambda match: match[0].lower(), text)
        return None if re.search(r"[.!?:]", text) else text
    if name == "rule" and not re.search(r"\b(?:must|should|may not|has to|have to|cannot|can't)\b", text):
        return None
    return text if text[-1] in ".!?" else text + "."


def parse_story(answer, spec):
    """(story, None), or (None, reason)."""
    match = re.fullmatch(r"\s*EVENTS:\s*.*?\s*STORY:\s*(.*)", answer, re.S)
    if not match:
        return None, "form"
    story, reason = clean_story(match[1])
    if not story:
        return None, reason
    normalized = identity(story)
    if not all(count_term(term, normalized) for term in [*spec["terms"], *([spec["name"]] if spec["name"] else [])]):
        return None, "terms"
    return story, None


def parse_description(answer, story):
    """(events, {part: text}) with the usable parts, or None when the form is wrong or no request can be made.

    A rule counts only when its proof stands in the story.
    """
    match = re.fullmatch(r"\s*EVENTS:\s*(.*?)\s*ABOUT:(.*?)START:(.*?)PROOF:(.*?)RULE:(.*?)ENDING:(.*)", answer, re.S)
    events = match and _events(match[1])
    if not events:
        return None
    about, start, proof, rule, ending = match.groups()[1:]
    proof = " ".join(WORD.findall(plain_text(proof)))
    if proof.count(" ") < 2 or f" {proof} " not in f" {' '.join(WORD.findall(story))} ":
        rule = ""
    parts = {name: text for name, block in zip(PARTS, (about, start, rule, ending)) if (text := _part(name, block))}
    return (events, parts) if parts.keys() & {"about", "start"} else None


def part_request(name, text):
    """The part as a request of its own, for the yes or no check."""
    return {"about": f"Write a story about {text}.", "start": f"{text} Write a story about this."}.get(
        name, f"Write a story. {text}")


def join_parts(parts, rng):
    """One natural request from the parts. `parts` has "about", "start" or both."""
    opener, end = rng.choice(OPENERS)
    base = rng.choice([name for name in ("about", "about", "start") if name in parts])
    what = _article(rng.choice(NOUNS))
    if base == "about":
        request = f"{opener}{what} about {parts['about']}{end or '.'}"
        request = request[0].upper() + request[1:]
    else:
        ask = f"{opener}{what} about {rng.choice(('this', 'that'))}{end or '.'}"
        ask = ask[0].upper() + ask[1:]
        request = parts["start"] if rng.random() < .3 else (
            f"{parts['start']} {ask}" if rng.random() < .7 else f"{ask[:-1]}: {parts['start']}")
    extra = [name for name in ("rule", "ending") if name in parts]
    draw = rng.random()
    if extra and draw < .6:
        chosen = extra if draw < .08 else [rng.choice(extra)]
        request = " ".join([request, *(parts[name] for name in chosen)])
    return request


def false_names(request, story):
    """Capitalized first names in the request that the story does not have."""
    return {word for word in re.findall(r"[A-Z][a-z]+", request) if word in FEMALE | MALE} - set(
        re.findall(r"[A-Z][a-z]+", story))


def wrong_hero(about, who):
    """Whether the line speaks of a boy, girl, man, woman or child although the code picked another main character."""
    words = set(re.findall(r"[a-z]+", about.lower()))
    return bool(words & {"boy", "girl", "man", "woman", "child", "kid"}) and who.split(" named ")[0].split()[-1] not in words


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
    request = " ".join([request, *extra])
    style = rng.random()
    if style < .04:
        request += f" {rng.choice(THANKS)}"
    elif style < .14 and not re.match(r"I\b", request):
        request = request[0].lower() + request[1:].removesuffix(".")
    return request, claims
