"""
Open-vocabulary instruction parsing for arbitrary images.

Produces the same linguistic evidence dictionary as
linguistic.extract_linguistic_evidence, but the target label is taken
from the instruction's grammar (via spaCy) instead of being matched
against a fixed list of annotated labels. Any noun can be a target.

Action, implicit, color and position cues still use the vocabularies
defined in linguistic.py, so the Bayesian network sees the same cue
values as before.
"""

import re

from linguistic import (
    ACTION_CUES,
    IMPLICIT_CUES,
    COLOR_CUES,
    find_cue
)


# Position words. "middle" is normalized to "center".
POSITION_WORDS = {
    "left": "left",
    "right": "right",
    "center": "center",
    "centre": "center",
    "middle": "center"
}

# Nouns that describe a location or the image itself, never a target
NON_TARGET_NOUNS = {
    "left", "right", "center", "centre", "middle", "side",
    "corner", "top", "bottom", "background", "foreground",
    "image", "photo", "picture", "frame", "one", "thing", "bit",
    "color", "colour", "size", "brightness"
}

# Words inside implicit cues that spaCy may tag as nouns
IMPLICIT_WORDS = {
    word for cue in IMPLICIT_CUES for word in cue.split()
}

# Common phrasings mapped onto the existing action and implicit cues, so
# the Bayesian network's vocabulary does not change. Applied only when
# detecting cues; the target noun is parsed from the original text.
CUE_SYNONYMS = {
    "brighter": "lighter",
    "lighten": "brighten",
    "dimmer": "darker",
    "dim": "darken",
    "sharper": "sharpen",
    "crisper": "sharpen",
    "blurrier": "blur",
    "blurry": "blur",
    "soften": "softer",
    "larger": "bigger",
    "enlarge": "bigger",
    "tinier": "smaller",
    "shrink": "smaller",
    "take out": "remove",
    "eliminate": "remove",
    "change the color of": "recolor",
    "change the colour of": "recolor",
    "recolour": "recolor",
    "relocate": "move",
    "shift": "move"
}


def normalize_cues(text):
    for phrase, cue in CUE_SYNONYMS.items():
        text = re.sub(rf"\b{re.escape(phrase)}\b", cue, text)

    return text


_nlp = None


def get_nlp():
    global _nlp

    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")

    return _nlp


def _is_candidate_noun(token):
    return (
        token.pos_ in ("NOUN", "PROPN")
        and token.lemma_.lower() not in NON_TARGET_NOUNS
        and token.text.lower() not in COLOR_CUES
        and token.text.lower() not in ACTION_CUES
        and token.text.lower() not in IMPLICIT_WORDS
    )


def _noun_with_compounds(token):
    # Keep compound modifiers: "computer keyboard", "coffee mug"
    parts = [
        child.text.lower()
        for child in token.lefts
        if child.dep_ == "compound" and _is_candidate_noun(child)
    ]

    return " ".join(parts + [token.lemma_.lower()])


def extract_target_label(text):
    """
    Returns the target object phrase, or None.

    Preference order:
    1. The direct object of the main verb ("remove the man ...")
    2. The first candidate noun in the sentence
    """
    doc = get_nlp()(text)

    for token in doc:
        if token.dep_ in ("dobj", "obj", "nsubj", "nsubjpass") \
                and _is_candidate_noun(token):
            return _noun_with_compounds(token)

    for token in doc:
        if _is_candidate_noun(token):
            return _noun_with_compounds(token)

    return None


def find_position(text):
    for word, position in POSITION_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            return position

    return None


def _target_end(text, target_label):
    """Character index just after the target noun, or None."""
    if not target_label:
        return None

    head = target_label.split()[-1]
    match = re.search(rf"\b{re.escape(head)}\w*\b", text)

    return match.end() if match else None


def split_recolor_colors(text, target_label):
    """
    For recolor instructions, separates the color that identifies the
    target from the new color requested.
      "recolor the man in red to blue" -> identify red, new blue
      "recolor the car blue"           -> identify None, new blue
      "recolor the red car"            -> identify red, new None
    """
    colors = sorted(
        (match.start(), color)
        for color in COLOR_CUES
        for match in re.finditer(rf"\b{color}\b", text)
    )

    if not colors:
        return None, None

    to_match = re.search(
        rf"\b(?:to|into)\s+({'|'.join(COLOR_CUES)})\b", text
    )

    if to_match:
        new_color = to_match.group(1)
        others = [c for start, c in colors if start != to_match.start(1)]
        return (others[0] if others else None), new_color

    if len(colors) >= 2:
        return colors[0][1], colors[-1][1]

    start, color = colors[0]
    end = _target_end(text, target_label)

    if end is not None and start >= end:
        return None, color

    return color, None


DIRECTION_WORDS = {
    "left": "left", "right": "right", "up": "up", "down": "down",
    "upward": "up", "upwards": "up", "downward": "down",
    "downwards": "down", "top": "up", "bottom": "down",
    "center": "center", "centre": "center", "middle": "center"
}


def split_move_positions(text, target_label):
    """
    For move instructions, separates the position that identifies the
    target from the destination.
      "move the cup on the left to the right" -> identify left, dest right
      "move the cup left"                     -> identify None, dest left
    """
    words = "|".join(DIRECTION_WORDS)
    destination = None

    to_match = re.search(
        rf"\bto(?:wards)?\s+(?:the\s+)?({words})\b", text
    )

    if to_match:
        destination = DIRECTION_WORDS[to_match.group(1)]
        remaining = text[:to_match.start()] + text[to_match.end():]
    else:
        end = _target_end(text, target_label)
        bare = None

        if end is not None:
            for match in re.finditer(rf"\b({words})\b", text[end:]):
                before = text[end:end + match.start()]
                if not re.search(r"\b(on|in|at)\s+the\s*$", before):
                    bare = match
                    break

        if bare:
            destination = DIRECTION_WORDS[bare.group(1)]
            start = end + bare.start()
            remaining = text[:start] + text[end + bare.end():]
        else:
            remaining = text

    return find_position(remaining), destination


def parse_instruction(instruction):
    text = instruction.lower().replace("grey", "gray")

    cue_text = normalize_cues(text)

    action_cue = find_cue(cue_text, ACTION_CUES)
    implicit_cue = find_cue(cue_text, IMPLICIT_CUES)
    target_label = extract_target_label(text)
    color_cue = find_cue(text, COLOR_CUES)
    position_cue = find_position(text)

    new_color = None
    destination = None

    if action_cue == "recolor":
        color_cue, new_color = split_recolor_colors(text, target_label)

    if action_cue == "move":
        position_cue, destination = split_move_positions(
            text, target_label
        )

    return {
        "instruction": instruction,
        "action_cue": action_cue,
        "implicit_cue": implicit_cue,
        "target_label": target_label,
        "color_cue": color_cue,
        "position_cue": position_cue,
        # Parameters for the edit command (not used by the network)
        "new_color": new_color,
        "destination": destination
    }


if __name__ == "__main__":
    import json

    for instruction in [
        "Remove the man wearing red on the left",
        "Make the clock stand out",
        "Darken the keyboard on the left",
        "Get rid of the dog in the middle",
        "Blur the white computer keyboard",
        "Make the coffee mug bigger"
    ]:
        print(json.dumps(parse_instruction(instruction)))