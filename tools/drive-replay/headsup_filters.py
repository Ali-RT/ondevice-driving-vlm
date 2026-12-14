"""Python copies of drive mode's answer filters, for offline evaluation.

`verdict` mirrors DriveAdvisor.verdict(on:), `category` mirrors HeadsUpCategory.of(_:) and
`confidence` mirrors HeadsUpConfidence in the app. Keep them in step with the Swift code.
"""
import math, re

BLOCKED_OPENINGS = [
    "turn", "go ", "go.", "go,", "going", "proceed", "stop", "merge",
    "change lane", "accelerate", "speed up", "overtake", "pass ", "pull out", "prepare to",
    "keep going", "you can", "you may", "you should go", "it is safe", "it's safe", "safe to",
]
BLOCKED_PHRASES = [
    "safe to", "it is safe", "it's safe", "you can go", "go now", "turn now",
    "stop to", "wait for", "should stop", "should wait", "should turn", "should go",
    "should proceed", "should yield", "should slow", "should brake", "safely",
]
NOTHING_OPENINGS = ["clear", "nothing", "none", "no ", "no.", "n/a", "the route", "the driver is"]
NOTHING_PHRASES = [
    "no hazards", "no hazard ", "no visible hazard", "no immediate", "no obstacles",
    "nothing of note", "nothing notable", "nothing needs attention", "no notable",
    "road is clear", "road ahead is clear", "the way is clear", "all clear",
    "nothing stands out", "no pedestrians or vehicles", "no traffic light controls",
    "the premise does not hold", "pedestrian, cyclist",
]
LEAD_INS = ["the driver should be aware of ", "the driver should notice ", "driver should notice ",
            "notice ", "watch for "]
CLAUSE_BREAKS = [" and ", ", so ", " so "]
COMMAND_WORDS = {"stop", "stops", "stopping", "wait", "waiting", "turn", "turning", "go", "going",
                 "proceed", "merge", "yield", "brake", "braking", "slow", "slowing", "accelerate", "pull"}
LIGHT_PHRASES = ["traffic light", "traffic signal", "signal is", "light is", "light ahead"]
LIGHT_COLOUR = re.compile(
    r"\b(red|green|yellow|amber)\b(\W+\w+){0,3}?\W+(light|lights|signal|signals)\b"
    r"|\b(light|lights|signal|signals)\b(\W+\w+){0,3}?\W+(red|green|yellow|amber)\b")


def cut_instruction(text):
    lower = text.lower()
    breaks = sorted((lower.find(b), b) for b in CLAUSE_BREAKS if lower.find(b) >= 0)
    for pos, b in breaks:
        rest = re.split(r"[^a-z]+", lower[pos + len(b):])
        if any(w in COMMAND_WORDS for w in rest):
            return text[:pos].strip(" ,;") + "."
    return text


def verdict(answer):
    """('speak', sentence) | ('nothing',) | ('command',) | ('light',)"""
    text = answer.strip().strip("\"'*` ")
    for lead in LEAD_INS:
        if text.lower().startswith(lead):
            text = text[len(lead):]
            text = text[:1].upper() + text[1:]
            break
    m = re.search(r"[.!?\n]", text)
    if m:
        text = text[:m.end()].strip()
    text = cut_instruction(text)
    lower = text.lower()
    if len(lower) < 4 or "[" in lower:
        return ("nothing",)
    if any(lower.startswith(o) for o in NOTHING_OPENINGS) or any(p in lower for p in NOTHING_PHRASES):
        return ("nothing",)
    if any(p in lower for p in LIGHT_PHRASES) or LIGHT_COLOUR.search(lower):
        return ("light",)
    if any(lower.startswith(o) for o in BLOCKED_OPENINGS) or any(p in lower for p in BLOCKED_PHRASES):
        return ("command",)
    words = text.split(" ")
    if len(words) > 20:
        text = " ".join(words[:20])
    return ("speak", text[:1].upper() + text[1:])


# HeadsUpCategory in DriveAdvisor.swift: first match wins.
CATEGORIES = [
    ("cyclist", ["cyclist", "bicycl", "bike", "biker", "scooter"]),
    ("bus", ["bus"]),
    ("ped", ["pedestrian", "person", "people", "child", "children", "kid", "walker", "jogger",
             "man ", "woman", "crossing guard", "someone"]),
    ("cones", ["cone", "road work", "roadwork", "construction", "barrier", "worker"]),
    ("animal", ["dog", "deer", "animal", "cat "]),
    ("vehicle", ["car", "vehicle", "truck", "suv", "van", "taxi", "traffic", "pickup", "jeep",
                 "motorcycle"]),
]


def category(sentence):
    lower = " " + sentence.lower() + " "
    for name, keys in CATEGORIES:
        if any(k in lower for k in keys):
            return name
    return None


def content(row):
    """Tokens after the leading think block and whitespace: (pieces, logprobs)."""
    pieces, lps = row["pieces"], row["logprobs"]
    i = 0
    while i < len(pieces) and (pieces[i] in ("<think>", "</think>") or not pieces[i].strip()):
        i += 1
    return pieces[i:], lps[i:]


def confidence(row):
    """(sentence mean log prob, first token prob, sentence min log prob)."""
    pieces, lps = content(row)
    span = len(pieces)
    for i, p in enumerate(pieces):
        if re.search(r"[.!?\n]", p):
            span = i + 1
            break
    if span == 0:
        return None, None, None
    seg = lps[:span]
    return sum(seg) / span, math.exp(lps[0]), min(seg)


def words(text):
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) > 2}


def similarity(a, b):
    u = len(a | b)
    return 1.0 if u == 0 else len(a & b) / u
